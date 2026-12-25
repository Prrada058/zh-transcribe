"""Unit tests for vocabulary replacement, collision-safe caching, and transcript formatting."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zh_transcribe.cache import (
    compute_config_fingerprint,
    compute_source_fingerprint,
    resolve_output_plan,
)
from zh_transcribe.engine import (
    _PipelineProgressTracker,
    _enable_cpu_batching,
    _ensure_writable_numba_cache,
    _resolve_cpu_threads,
    find_cached_model_dir,
)
from zh_transcribe.formatter import render_transcript
from zh_transcribe.vocab import load_vocabulary, parse_domains


class VocabEngineTests(unittest.TestCase):
    def test_ascii_boundary_in_chinese_mixed_sentence(self) -> None:
        vocab = load_vocabulary(
            hotwords_arg="陈明，阿明->陈明",
            domains=parse_domains("tech,business"),
            no_default_vocab=True,
        )
        raw = "今天阿明和陈明对齐okr指标，用chatgpt和claude code联调m c p接口，bookreview不受影响。"
        replaced = vocab.replace_text(raw)
        self.assertEqual(
            replaced,
            "今天陈明和陈明对齐OKR指标，用ChatGPT和Claude Code联调MCP接口，bookreview不受影响。",
        )

    def test_nested_chinese_target_not_doubled(self) -> None:
        vocab = load_vocabulary(
            hotwords_arg="千问->通义千问,阿明->陈明",
            no_default_vocab=True,
        )
        raw = "通义千问和千问都是陈明和阿明在测。"
        self.assertEqual(vocab.replace_text(raw), "通义千问和通义千问都是陈明和陈明在测。")

    def test_acoustic_hotword_filtering(self) -> None:
        vocab = load_vocabulary(
            hotwords_arg="星辰项目，Claude Code,OpenClaw,超长超过十个字的中文句子不应该进声学热词",
            no_default_vocab=True,
        )
        self.assertIn("星辰项目", vocab.acoustic_hotwords)
        self.assertIn("openclaw", vocab.acoustic_hotwords)
        self.assertNotIn("Claude Code", vocab.acoustic_hotwords)
        self.assertNotIn("claude code", vocab.acoustic_hotwords)
        for hw in vocab.acoustic_hotwords:
            self.assertFalse(any(c.isspace() for c in hw))


class CacheAndCollisionTests(unittest.TestCase):
    def test_handwritten_markdown_never_overwritten_or_cached(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "产品周会.m4a"
            audio.write_bytes(b"fake-audio-data")
            handwritten = root / "产品周会.md"
            handwritten.write_text("# 会议手写议程\n- 第一项\n", encoding="utf-8")

            src_fp = compute_source_fingerprint(audio)
            cfg_fp = compute_config_fingerprint(True, None, [], "sig1")
            reserved: dict[Path, Path] = {}

            plan = resolve_output_plan(
                input_path=audio,
                output_dir=None,
                source_fingerprint=src_fp,
                config_fingerprint=cfg_fp,
                force=True,
                reserved_outputs=reserved,
            )
            self.assertTrue(plan.collision_avoided)
            self.assertFalse(plan.cached_hit)
            self.assertEqual(plan.output_path.name, "产品周会.transcript.md")

    def test_twin_extension_collision_and_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m4a = root / "周会.m4a"
            mp4 = root / "周会.mp4"
            m4a.write_bytes(b"audio-1")
            mp4.write_bytes(b"video-2")

            reserved: dict[Path, Path] = {}
            p1 = resolve_output_plan(m4a, None, compute_source_fingerprint(m4a), "cfg1", False, reserved)
            p2 = resolve_output_plan(mp4, None, compute_source_fingerprint(mp4), "cfg1", False, reserved)

            self.assertEqual(p1.output_path.name, "周会.md")
            self.assertEqual(p2.output_path.name, "周会.mp4.md")
            self.assertTrue(p2.collision_avoided)


class FormatterTests(unittest.TestCase):
    def test_speaker_order_normalization_and_compact_format(self) -> None:
        vocab = load_vocabulary(domains=["tech", "business"], no_default_vocab=True)
        raw_res = [
            {
                "sentence_info": [
                    {"text": "我们先过一下okr。", "start": 1000, "end": 4000, "spk": 2},
                    {"text": "接着看mcp联调。", "start": 5000, "end": 8000, "spk": 2},
                    {"text": "好的，明白。", "start": 8500, "end": 9500, "spk": 0},
                ]
            }
        ]
        out = render_transcript(
            raw_results=raw_res,
            source_path=Path("/tmp/产品周会.m4a"),
            source_fingerprint="100:200",
            config_fingerprint="abcdef123456",
            duration_sec=10.0,
            diarize=True,
            domains=["tech", "business"],
            vocab=vocab,
        )
        self.assertEqual(out.speakers_count, 2)
        self.assertFalse(out.empty_speech)
        self.assertIn("**说话人 1** `[00:00:01 - 00:00:08]`：我们先过一下OKR。接着看MCP联调。", out.markdown)
        self.assertIn("**说话人 2** `[00:00:08 - 00:00:10]`：好的，明白。", out.markdown)

    def test_single_speaker_mode_omits_speaker_prefix(self) -> None:
        vocab = load_vocabulary(no_default_vocab=True)
        raw_res = [{"sentence_info": [{"text": "单人课程测试。", "start": 2000, "end": 5000}]}]
        out = render_transcript(
            raw_results=raw_res,
            source_path=Path("/tmp/网课.mov"),
            source_fingerprint="10:20",
            config_fingerprint="cfg123",
            duration_sec=6.0,
            diarize=False,
            domains=[],
            vocab=vocab,
        )
        self.assertEqual(out.speakers_count, 1)
        self.assertNotIn("说话人", out.markdown)
        self.assertIn("`[00:00:02 - 00:00:05]` 单人课程测试。", out.markdown)


class ModelCacheLayoutTests(unittest.TestCase):
    def test_supports_hf_snapshot_and_legacy_modelscope_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_id = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"
            snap_dir = root / "models" / "iic--speech_fsmn_vad_zh-cn-16k-common-pytorch" / "snapshots" / "v2.0.4"
            snap_dir.mkdir(parents=True)
            (snap_dir / "config.yaml").write_text("model: fsmn\n", encoding="utf-8")
            (snap_dir / "model.pt").write_bytes(b"weights")

            found = find_cached_model_dir(model_id, revision="v2.0.4", cache_root=root)
            self.assertEqual(found, snap_dir)

    def test_numba_cache_dir_falls_back_when_home_unwritable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fallback_tmp = Path(tmp) / "tmp"
            fallback_tmp.mkdir()
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()

            orig_write = Path.write_bytes

            def deny_home_probe(self_path: Path, data: bytes) -> int:
                if fake_home in self_path.parents:
                    raise OSError("read-only sandbox")
                return orig_write(self_path, data)

            env_copy = dict(os.environ)
            env_copy.pop("NUMBA_CACHE_DIR", None)
            with (
                mock.patch.dict(os.environ, env_copy, clear=True),
                mock.patch("zh_transcribe.engine.Path.home", return_value=fake_home),
                mock.patch("zh_transcribe.engine.tempfile.gettempdir", return_value=str(fallback_tmp)),
                mock.patch.object(Path, "write_bytes", deny_home_probe),
            ):
                chosen = _ensure_writable_numba_cache()
                self.assertEqual(chosen, fallback_tmp / "zh-transcribe-numba")
                self.assertEqual(os.environ.get("NUMBA_CACHE_DIR"), str(fallback_tmp / "zh-transcribe-numba"))

    def test_numba_cache_dir_respects_user_override(self) -> None:
        with mock.patch.dict(os.environ, {"NUMBA_CACHE_DIR": "/custom/numba"}, clear=False):
            chosen = _ensure_writable_numba_cache()
            self.assertEqual(chosen, Path("/custom/numba"))
            self.assertEqual(os.environ.get("NUMBA_CACHE_DIR"), "/custom/numba")

    def test_cpu_batching_patch_is_idempotent_and_safe(self) -> None:
        import types
        import zh_transcribe.engine as eng

        class FakeAutoModel:
            def inference_with_vad(self, kwargs):
                batch_size = 300
                if kwargs["device"] == "cpu":
                    batch_size = 0
                return batch_size

        fake_mod = types.SimpleNamespace(AutoModel=FakeAutoModel)
        with (
            mock.patch.object(eng, "_CPU_BATCH_PATCHED", False),
            mock.patch.dict(os.environ, {"ZH_TRANSCRIBE_CPU_BATCH": ""}, clear=False),
        ):
            self.assertTrue(_enable_cpu_batching(fake_mod))
            self.assertEqual(FakeAutoModel().inference_with_vad({"device": "cpu"}), 300)
            self.assertTrue(_enable_cpu_batching(fake_mod))

    def test_progress_tracker_emits_clean_stage_lines(self) -> None:
        logs: list[str] = []
        tracker = _PipelineProgressTracker(log_fn=logs.append, diarize=True, min_interval_sec=0.0)
        tracker.on_stage_start("vad")
        tracker.on_stage_end("vad", 0.5, result=[{"value": [[0, 60000], [65000, 125000], [130000, 190000]]}])
        tracker.on_stage_start("asr")
        tracker.on_stage_end("asr", 1.2, input_arg=[b"a", b"b"])
        tracker.on_stage_end("asr", 1.0, input_arg=[b"c"])
        tracker.on_stage_start("punc")
        tracker.on_stage_end("punc", 0.4)
        tracker.on_stage_start("cluster")
        tracker.on_stage_end("cluster", 0.1)

        joined = "\n".join(logs)
        self.assertIn("VAD 完成：共 3 段，有效语音 03:00", joined)
        self.assertIn("2/3 段（67%，第 1 批", joined)
        self.assertIn("3/3 段（100%，第 2 批", joined)
        self.assertIn("标点恢复完成", joined)
        self.assertIn("说话人聚类完成", joined)
        self.assertNotIn("\r", joined)

    def test_resolve_cpu_threads_cap_and_override(self) -> None:
        env_clean = dict(os.environ)
        env_clean.pop("ZH_TRANSCRIBE_THREADS", None)
        with (
            mock.patch.dict(os.environ, env_clean, clear=True),
            mock.patch("zh_transcribe.engine.sys.platform", "darwin"),
        ):
            self.assertEqual(_resolve_cpu_threads(10, "mps"), 2)
            self.assertEqual(_resolve_cpu_threads(4, "cpu"), 2)
            self.assertEqual(_resolve_cpu_threads(1, "mps"), 1)
        with (
            mock.patch.dict(os.environ, {"ZH_TRANSCRIBE_THREADS": "6"}, clear=False),
            mock.patch("zh_transcribe.engine.sys.platform", "darwin"),
        ):
            self.assertEqual(_resolve_cpu_threads(10, "mps"), 6)
        with (
            mock.patch.dict(os.environ, {"ZH_TRANSCRIBE_THREADS": "invalid"}, clear=False),
            mock.patch("zh_transcribe.engine.sys.platform", "darwin"),
        ):
            self.assertEqual(_resolve_cpu_threads(10, "mps"), 2)


if __name__ == "__main__":
    unittest.main()
