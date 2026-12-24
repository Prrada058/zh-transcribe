"""Offline-first FunASR pipeline loader, stdout fd isolation, and Apple Silicon execution engine."""

from __future__ import annotations

from contextlib import contextmanager
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Iterator

MODEL_SPECS: dict[str, tuple[str, str]] = {
    "asr": (
        "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        "v2.0.4",
    ),
    "vad": (
        "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
        "v2.0.4",
    ),
    "punc": (
        "iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
        "v2.0.4",
    ),
    "spk": (
        "iic/speech_campplus_sv_zh-cn_16k-common",
        "v2.0.2",
    ),
}

_WEIGHT_EXTENSIONS = {".pt", ".pth", ".pb", ".onnx", ".safetensors", ".bin"}


class ModelEngineError(Exception):
    """Raised when model downloading, loading, or inference fails (Exit Code 3)."""


@contextmanager
def isolate_stdout(verbose: bool = False) -> Iterator[None]:
    """Redirect Python sys.stdout and OS file descriptor 1 away from stdout to protect JSON output."""
    try:
        sys.stdout.flush()
    except Exception:
        pass

    saved_stdout = sys.stdout
    saved_fd: int | None = None
    devnull_file = None

    try:
        try:
            saved_fd = os.dup(1)
            if verbose:
                os.dup2(2, 1)
                sys.stdout = sys.stderr
            else:
                devnull_file = open(os.devnull, "w", encoding="utf-8")
                os.dup2(devnull_file.fileno(), 1)
                sys.stdout = devnull_file
        except OSError:
            # Fallback in environments without raw fd 1 duplication
            if verbose:
                sys.stdout = sys.stderr
            else:
                devnull_file = open(os.devnull, "w", encoding="utf-8")
                sys.stdout = devnull_file

        yield
    finally:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        if saved_fd is not None:
            try:
                os.dup2(saved_fd, 1)
            except OSError:
                pass
            finally:
                os.close(saved_fd)
        sys.stdout = saved_stdout
        if devnull_file is not None:
            devnull_file.close()


def get_model_cache_root() -> Path:
    """Resolve root model cache directory ($ZH_TRANSCRIBE_MODEL_DIR -> $MODELSCOPE_CACHE -> ~/.cache/modelscope)."""
    custom = os.environ.get("ZH_TRANSCRIBE_MODEL_DIR") or os.environ.get("MODELSCOPE_CACHE")
    if custom:
        return Path(custom).expanduser().resolve()
    return Path("~/.cache/modelscope").expanduser().resolve()


def _is_complete_model_dir(directory: Path) -> bool:
    try:
        if not directory.is_dir():
            return False
        has_config = (directory / "configuration.json").is_file() or (directory / "config.yaml").is_file()
        if not has_config:
            return False
        for child in directory.iterdir():
            if child.is_file() and child.suffix.lower() in _WEIGHT_EXTENSIONS and child.stat().st_size > 0:
                return True
    except OSError:
        return False
    return False


def find_cached_model_dir(
    model_id: str,
    revision: str | None = None,
    cache_root: Path | None = None,
) -> Path | None:
    """Check ModelScope cache layouts (both HF-style org--repo/snapshots/rev and legacy hub/org/repo)."""
    root = cache_root or get_model_cache_root()
    dashed_id = model_id.replace("/", "--")

    candidates: list[Path] = []
    for base in (root / "models" / dashed_id, root / "hub" / "models" / dashed_id, root / "hub" / dashed_id):
        if revision:
            candidates.append(base / "snapshots" / revision)
        snapshots_dir = base / "snapshots"
        if snapshots_dir.is_dir():
            candidates.extend(sorted(snapshots_dir.iterdir(), reverse=True))

    candidates.extend(
        [
            root / "hub" / "models" / model_id,
            root / "hub" / model_id,
            root / "models" / model_id,
            root / model_id,
        ]
    )

    for cand in candidates:
        if _is_complete_model_dir(cand):
            return cand
    return None


def detect_apple_silicon_perf_cores() -> int:
    """Detect physical performance core count on macOS Apple Silicon for optimal CPU thread scaling."""
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip().isdigit():
            cores = int(proc.stdout.strip())
            if cores >= 1:
                return min(max(cores, 2), 16)
    except OSError:
        pass
    fallback = os.cpu_count() or 4
    return min(max(fallback // 2, 2), 12)


def _ensure_writable_numba_cache() -> Path | None:
    """Ensure NUMBA_CACHE_DIR points to a writable directory for umap/CAM++ clustering in sandboxes."""
    existing = os.environ.get("NUMBA_CACHE_DIR")
    if existing:
        return Path(existing)

    candidates = [
        Path.home() / ".cache" / "zh-transcribe" / "numba",
        Path(tempfile.gettempdir()) / "zh-transcribe-numba",
        Path("/tmp") / "zh-transcribe-numba",
    ]
    seen: set[Path] = set()
    for cand in candidates:
        resolved = cand.expanduser()
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            resolved.mkdir(parents=True, exist_ok=True)
            probe = resolved / f".write_probe_{os.getpid()}"
            probe.write_bytes(b"")
            probe.unlink(missing_ok=True)
            os.environ["NUMBA_CACHE_DIR"] = str(resolved)
            return resolved
        except OSError:
            continue
    return None


def _configure_quiet_env(verbose: bool) -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("FUNASR_DISABLE_UPDATE", "1")
    _ensure_writable_numba_cache()
    if not verbose:
        os.environ["TQDM_DISABLE"] = "1"
        os.environ["MODELSCOPE_LOG_LEVEL"] = "40"
        for logger_name in ("funasr", "modelscope", "modelscope_hub", "jieba", "urllib3", "filelock"):
            logging.getLogger(logger_name).setLevel(logging.ERROR)


def download_all_models(verbose: bool = False, log_fn: Any = None) -> dict[str, str]:
    """Download or verify all 4 FunASR pipeline models into the local cache."""
    _configure_quiet_env(verbose)
    cache_root = get_model_cache_root()
    custom_dir = os.environ.get("ZH_TRANSCRIBE_MODEL_DIR")
    resolved_paths: dict[str, str] = {}

    for key, (model_id, revision) in MODEL_SPECS.items():
        cached = find_cached_model_dir(model_id, revision=revision, cache_root=cache_root)
        if cached is not None:
            if log_fn:
                log_fn(f"[models] {key} cached at {cached}")
            resolved_paths[key] = str(cached)
            continue

        if log_fn:
            log_fn(f"[models] Downloading {key} ({model_id} @ {revision})...")

        try:
            with isolate_stdout(verbose=verbose):
                from modelscope.hub.snapshot_download import snapshot_download

                dl_kwargs: dict[str, Any] = {"revision": revision}
                if custom_dir:
                    dl_kwargs["cache_dir"] = str(Path(custom_dir).expanduser().resolve() / "hub")
                local_dir = snapshot_download(model_id, **dl_kwargs)
                local_path = Path(local_dir).resolve()
        except Exception as exc:
            raise ModelEngineError(
                f"Failed to download model '{model_id}' ({revision}): {exc}"
            ) from exc

        if not _is_complete_model_dir(local_path):
            raise ModelEngineError(f"Downloaded model directory appears incomplete: {local_path}")
        resolved_paths[key] = str(local_path)

    return resolved_paths


class TranscriptionEngine:
    """Lazy-initialized FunASR pipeline supporting zero-network startup once models are cached."""

    def __init__(self, device: str = "cpu", verbose: bool = False, log_fn: Any = None) -> None:
        self.device = device
        self.verbose = verbose
        self.log_fn = log_fn
        self.ncpu = detect_apple_silicon_perf_cores()
        self._models: dict[bool, Any] = {}  # keyed by diarize bool

    def _resolve_component_paths(self, diarize: bool) -> dict[str, str]:
        cache_root = get_model_cache_root()
        needed_keys = ("asr", "vad", "punc", "spk") if diarize else ("asr", "vad", "punc")
        paths: dict[str, str] = {}
        missing: list[tuple[str, str, str]] = []

        for key in needed_keys:
            model_id, revision = MODEL_SPECS[key]
            cached = find_cached_model_dir(model_id, revision=revision, cache_root=cache_root)
            if cached is not None:
                paths[key] = str(cached)
            else:
                missing.append((key, model_id, revision))

        if not missing:
            return paths

        # Attempt on-demand download if network is available
        custom_dir = os.environ.get("ZH_TRANSCRIBE_MODEL_DIR")
        try:
            with isolate_stdout(verbose=self.verbose):
                from modelscope.hub.snapshot_download import snapshot_download

                for key, model_id, revision in missing:
                    if self.log_fn:
                        self.log_fn(f"[models] Pulling missing model {key} ({model_id})...")
                    dl_kwargs: dict[str, Any] = {"revision": revision}
                    if custom_dir:
                        dl_kwargs["cache_dir"] = str(Path(custom_dir).expanduser().resolve() / "hub")
                    local_dir = snapshot_download(model_id, **dl_kwargs)
                    paths[key] = str(Path(local_dir).resolve())
        except Exception as exc:
            missing_names = ", ".join(m[1] for m in missing)
            raise ModelEngineError(
                f"Local model cache missing ({missing_names}) and network download failed ({exc}). "
                "Run 'transcribe --download-models' with network access first."
            ) from exc

        return paths

    def _get_or_load_pipeline(self, diarize: bool) -> Any:
        if diarize in self._models:
            return self._models[diarize]

        _configure_quiet_env(self.verbose)
        comp_paths = self._resolve_component_paths(diarize=diarize)

        if self.log_fn:
            mode_label = "ASR+VAD+Punc+CAM++" if diarize else "ASR+VAD+Punc (single-speaker)"
            self.log_fn(f"[engine] Loading FunASR pipeline ({mode_label}, device={self.device}, threads={self.ncpu})...")

        try:
            with isolate_stdout(verbose=self.verbose):
                import torch
                from funasr import AutoModel

                if not self.verbose:
                    logging.getLogger().setLevel(logging.ERROR)
                    for logger_name in ("funasr", "modelscope", "modelscope_hub", "root"):
                        logging.getLogger(logger_name).setLevel(logging.ERROR)

                if sys.platform == "darwin":
                    # Disable oneDNN JIT primitives on macOS ARM64 (prevents _VF.lstm primitive errors in sandboxes)
                    torch.backends.mkldnn.enabled = False

                if self.device == "cpu":
                    torch.set_num_threads(self.ncpu)

                init_kwargs: dict[str, Any] = {
                    "model": comp_paths["asr"],
                    "vad_model": comp_paths["vad"],
                    "punc_model": comp_paths["punc"],
                    "device": self.device,
                    "ncpu": self.ncpu,
                    "disable_update": True,
                    "disable_pbar": True,
                    "disable_log": not self.verbose,
                }
                if diarize:
                    init_kwargs["spk_model"] = comp_paths["spk"]
                    init_kwargs["max_num_spks"] = 10

                pipeline = AutoModel(**init_kwargs)
                if not self.verbose:
                    logging.getLogger().setLevel(logging.ERROR)
        except Exception as exc:
            raise ModelEngineError(f"Failed to initialize FunASR AutoModel: {exc}") from exc

        self._models[diarize] = pipeline
        return pipeline

    def transcribe_wav(
        self,
        wav_path: Path,
        diarize: bool = True,
        speakers: int | None = None,
        hotword_string: str = "",
    ) -> list[dict[str, Any]]:
        """Run offline ASR (+ optional speaker diarization) on a standardized 16kHz mono WAV."""
        pipeline = self._get_or_load_pipeline(diarize=diarize)

        gen_kwargs: dict[str, Any] = {
            "input": str(wav_path),
            "batch_size_s": 300,
        }
        if hotword_string:
            gen_kwargs["hotword"] = hotword_string

        if not diarize:
            gen_kwargs["sentence_timestamp"] = True
        elif speakers is not None and speakers >= 2:
            gen_kwargs["preset_spk_num"] = speakers

        try:
            with isolate_stdout(verbose=self.verbose):
                return pipeline.generate(**gen_kwargs)
        except Exception as exc:
            # Fallback if preset_spk_num clustering fails on very short recordings (< N utterances)
            if diarize and "preset_spk_num" in gen_kwargs:
                fallback_kwargs = dict(gen_kwargs)
                fallback_kwargs.pop("preset_spk_num", None)
                try:
                    with isolate_stdout(verbose=self.verbose):
                        return pipeline.generate(**fallback_kwargs)
                except Exception as retry_exc:
                    raise ModelEngineError(f"FunASR inference failed: {retry_exc}") from retry_exc
            raise ModelEngineError(f"FunASR inference failed: {exc}") from exc
