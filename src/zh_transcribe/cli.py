"""Agent-friendly CLI entry point with strict stdout/stderr separation and JSON contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, NoReturn

from zh_transcribe import __version__
from zh_transcribe.audio import (
    AudioDecodeError,
    InputPathError,
    NoAudioStreamError,
    collect_input_files,
    probe_audio,
    transcode_to_wav,
)
from zh_transcribe.cache import (
    compute_config_fingerprint,
    compute_source_fingerprint,
    resolve_output_plan,
)
from zh_transcribe.engine import ModelEngineError, TranscriptionEngine, download_all_models
from zh_transcribe.formatter import format_hhmmss, render_transcript
from zh_transcribe.vocab import VocabConfigError, load_vocabulary, parse_domains

EXIT_OK = 0
EXIT_USAGE_ERROR = 1
EXIT_AUDIO_ERROR = 2
EXIT_ENGINE_ERROR = 3


class CLIUsageError(Exception):
    """Raised for invalid CLI arguments or missing input paths (Exit Code 1)."""


class _AgentArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass raising CLIUsageError (exit code 1 + JSON) instead of argparse exit 2."""

    def error(self, message: str) -> NoReturn:
        raise CLIUsageError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = _AgentArgumentParser(
        prog="transcribe",
        description="Local Chinese audio/video transcription CLI for macOS (Apple Silicon) and AI Agents.",
    )
    parser.add_argument(
        "input_paths",
        nargs="*",
        metavar="input_path",
        help="Audio/video file(s) or directory path(s) (.m4a/.mp3/.mp4/.mov/.wav/.aac/.flac)",
    )
    parser.add_argument(
        "-s",
        "--speakers",
        type=int,
        default=None,
        help="Expected number of speakers (N >= 2 for fixed clustering; 1 skips CAM++ diarization)",
    )
    parser.add_argument(
        "--no-diarize",
        action="store_true",
        help="Disable speaker diarization (equivalent to --speakers 1)",
    )
    parser.add_argument(
        "-w",
        "--hotwords",
        type=str,
        default="",
        help="Comma-separated temporary hotwords or 'wrong->right' rules for this run",
    )
    parser.add_argument(
        "-d",
        "--domain",
        type=str,
        default="",
        help="Mount built-in domain vocabularies: tech, business, tech,business, or all",
    )
    parser.add_argument(
        "-v",
        "--vocab",
        action="append",
        default=[],
        metavar="FILE",
        help="Additional custom .txt vocabulary file (may be specified multiple times)",
    )
    parser.add_argument(
        "--no-default-vocab",
        action="store_true",
        help="Do not load ~/.config/zh-transcribe/common.txt",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Custom output directory for generated .md files",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Ignore cache and re-transcribe (still avoids overwriting non-tool handwritten .md files)",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories when input_path is a directory",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Single-file pipe mode: print Markdown directly to stdout without writing .md to disk",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps"),
        default="auto",
        help="Inference device (default: auto; uses MPS hybrid on Apple Silicon when available, batched CPU fallback otherwise)",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Pre-download and verify all local FunASR models, output JSON status, and exit",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress stage progress log lines on stderr",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed model initialization and timing diagnostics to stderr",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    sys.stdout.flush()


def _make_logger(quiet: bool):
    def _log(msg: str) -> None:
        if not quiet:
            sys.stderr.write(msg.rstrip() + "\n")
            sys.stderr.flush()

    return _log


def _emit_error(
    code: str,
    message: str,
    exit_code: int,
    stdout_markdown_mode: bool,
    quiet: bool,
) -> int:
    if not quiet or stdout_markdown_mode:
        sys.stderr.write(f"[error] ({code}) {message}\n")
        sys.stderr.flush()
    if not stdout_markdown_mode:
        _emit_json(
            {
                "ok": False,
                "error": {
                    "code": code,
                    "message": message,
                },
            }
        )
    return exit_code


def run_cli(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    stdout_requested = "--stdout" in raw_argv
    quiet_requested = "-q" in raw_argv or "--quiet" in raw_argv

    parser = build_parser()
    try:
        args = parser.parse_args(raw_argv)
    except SystemExit as exc:
        # Triggered by --help or --version
        return int(exc.code) if isinstance(exc.code, int) else EXIT_OK
    except CLIUsageError as exc:
        return _emit_error("INVALID_ARGS", str(exc), EXIT_USAGE_ERROR, stdout_requested, quiet_requested)

    log = _make_logger(args.quiet and not args.verbose)

    # 1. Model pre-download mode
    if args.download_models:
        try:
            t0 = time.perf_counter()
            model_paths = download_all_models(verbose=args.verbose, log_fn=log)
            elapsed = round(time.perf_counter() - t0, 2)
            _emit_json(
                {
                    "ok": True,
                    "action": "download_models",
                    "elapsed_sec": elapsed,
                    "models": model_paths,
                }
            )
            return EXIT_OK
        except ModelEngineError as exc:
            return _emit_error("MODEL_DOWNLOAD_FAILED", str(exc), EXIT_ENGINE_ERROR, False, args.quiet)

    # 2. Validate arguments
    if not args.input_paths:
        return _emit_error(
            "MISSING_INPUT",
            "At least one input_path is required (or pass --download-models).",
            EXIT_USAGE_ERROR,
            args.stdout,
            args.quiet,
        )

    if args.speakers is not None and args.speakers < 1:
        return _emit_error(
            "INVALID_SPEAKERS",
            "--speakers must be a positive integer >= 1.",
            EXIT_USAGE_ERROR,
            args.stdout,
            args.quiet,
        )

    if args.stdout and len(args.input_paths) > 1:
        return _emit_error(
            "STDOUT_MULTI_INPUT",
            "--stdout only supports a single input media file.",
            EXIT_USAGE_ERROR,
            True,
            args.quiet,
        )

    if args.stdout and Path(args.input_paths[0]).expanduser().is_dir():
        return _emit_error(
            "STDOUT_DIR_INPUT",
            "--stdout only supports a single media file, not a directory.",
            EXIT_USAGE_ERROR,
            True,
            args.quiet,
        )

    try:
        domains = parse_domains(args.domain)
        vocab = load_vocabulary(
            hotwords_arg=args.hotwords,
            vocab_files=args.vocab,
            domains=domains,
            no_default_vocab=args.no_default_vocab,
        )
        input_files = collect_input_files(args.input_paths, recursive=args.recursive)
    except (VocabConfigError, InputPathError) as exc:
        return _emit_error("INVALID_INPUT", str(exc), EXIT_USAGE_ERROR, args.stdout, args.quiet)

    if not input_files:
        _emit_json(
            {
                "ok": True,
                "summary": {
                    "total": 0,
                    "transcribed": 0,
                    "cached": 0,
                    "empty_speech": 0,
                    "failed": 0,
                },
                "results": [],
            }
        )
        return EXIT_OK

    diarize = not args.no_diarize and (args.speakers is None or args.speakers >= 2)
    effective_speakers = args.speakers if diarize else 1
    config_fp = compute_config_fingerprint(
        diarize=diarize,
        speakers=effective_speakers,
        domains=domains,
        vocab_signature=vocab.signature,
    )

    output_dir = Path(args.output_dir).expanduser() if args.output_dir else None
    reserved_outputs: dict[Path, Path] = {}
    engine = TranscriptionEngine(device=args.device, verbose=args.verbose, log_fn=log)

    # 3. Single-file --stdout pipe mode (no disk writes)
    if args.stdout:
        media_path = input_files[0]
        src_fp = compute_source_fingerprint(media_path)
        plan = resolve_output_plan(
            input_path=media_path,
            output_dir=output_dir,
            source_fingerprint=src_fp,
            config_fingerprint=config_fp,
            force=args.force,
            reserved_outputs=reserved_outputs,
        )
        if plan.cached_hit and plan.output_path.is_file():
            log(f"[1/1] Cache hit: {media_path.name}")
            sys.stdout.write(plan.output_path.read_text(encoding="utf-8"))
            sys.stdout.flush()
            return EXIT_OK

        try:
            duration_sec = probe_audio(media_path)
            log(f"[1/1] Transcribing {media_path.name} ({format_hhmmss(duration_sec)})...")
            with transcode_to_wav(media_path) as wav_path:
                raw_res = engine.transcribe_wav(
                    wav_path=wav_path,
                    diarize=diarize,
                    speakers=args.speakers,
                    hotword_string=vocab.hotword_string,
                )
            formatted = render_transcript(
                raw_results=raw_res,
                source_path=media_path,
                source_fingerprint=src_fp,
                config_fingerprint=config_fp,
                duration_sec=duration_sec,
                diarize=diarize,
                domains=domains,
                vocab=vocab,
            )
            sys.stdout.write(formatted.markdown)
            sys.stdout.flush()
            return EXIT_OK
        except (NoAudioStreamError, AudioDecodeError) as exc:
            return _emit_error("AUDIO_DECODE_ERROR", str(exc), EXIT_AUDIO_ERROR, True, args.quiet)
        except ModelEngineError as exc:
            return _emit_error("ENGINE_ERROR", str(exc), EXIT_ENGINE_ERROR, True, args.quiet)

    # 4. Standard JSON batch / single-file disk mode
    results: list[dict[str, Any]] = []
    counts = {
        "total": len(input_files),
        "transcribed": 0,
        "cached": 0,
        "empty_speech": 0,
        "failed": 0,
    }
    has_audio_error = False
    has_engine_error = False

    for idx, media_path in enumerate(input_files, start=1):
        t0 = time.perf_counter()
        src_fp = compute_source_fingerprint(media_path)
        plan = resolve_output_plan(
            input_path=media_path,
            output_dir=output_dir,
            source_fingerprint=src_fp,
            config_fingerprint=config_fp,
            force=args.force,
            reserved_outputs=reserved_outputs,
        )

        if plan.cached_hit and plan.cached_meta is not None:
            elapsed = round(time.perf_counter() - t0, 3)
            counts["cached"] += 1
            log(f"[{idx}/{len(input_files)}] Cached: {media_path.name} -> {plan.output_path.name}")
            results.append(
                {
                    "input_path": str(media_path),
                    "output_path": str(plan.output_path),
                    "status": "cached",
                    "cached": True,
                    "collision_avoided": plan.collision_avoided,
                    "duration_sec": plan.cached_meta["duration_sec"],
                    "speakers_count": plan.cached_meta["speakers_count"],
                    "char_count": plan.cached_meta["char_count"],
                    "elapsed_sec": elapsed,
                }
            )
            continue

        try:
            duration_sec = probe_audio(media_path)
            log(
                f"[{idx}/{len(input_files)}] Transcribing {media_path.name} "
                f"({format_hhmmss(duration_sec)})..."
            )
            with transcode_to_wav(media_path) as wav_path:
                raw_res = engine.transcribe_wav(
                    wav_path=wav_path,
                    diarize=diarize,
                    speakers=args.speakers,
                    hotword_string=vocab.hotword_string,
                )

            formatted = render_transcript(
                raw_results=raw_res,
                source_path=media_path,
                source_fingerprint=src_fp,
                config_fingerprint=config_fp,
                duration_sec=duration_sec,
                diarize=diarize,
                domains=domains,
                vocab=vocab,
            )

            plan.output_path.parent.mkdir(parents=True, exist_ok=True)
            plan.output_path.write_text(formatted.markdown, encoding="utf-8")
            elapsed = round(time.perf_counter() - t0, 2)

            status = "empty_speech" if formatted.empty_speech else "transcribed"
            counts[status] += 1
            log(
                f"[{idx}/{len(input_files)}] Done: {plan.output_path.name} "
                f"({formatted.char_count} chars, {formatted.speakers_count} spk, {elapsed}s)"
            )
            results.append(
                {
                    "input_path": str(media_path),
                    "output_path": str(plan.output_path),
                    "status": status,
                    "cached": False,
                    "collision_avoided": plan.collision_avoided,
                    "duration_sec": duration_sec,
                    "speakers_count": formatted.speakers_count,
                    "char_count": formatted.char_count,
                    "elapsed_sec": elapsed,
                }
            )
        except (NoAudioStreamError, AudioDecodeError) as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            has_audio_error = True
            counts["failed"] += 1
            err_code = "NO_AUDIO_STREAM" if isinstance(exc, NoAudioStreamError) else "AUDIO_DECODE_ERROR"
            log(f"[{idx}/{len(input_files)}] Failed ({err_code}): {media_path.name} - {exc}")
            results.append(
                {
                    "input_path": str(media_path),
                    "output_path": None,
                    "status": "failed",
                    "cached": False,
                    "collision_avoided": plan.collision_avoided,
                    "elapsed_sec": elapsed,
                    "error": {
                        "code": err_code,
                        "message": str(exc),
                    },
                }
            )
        except (ModelEngineError, OSError) as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            has_engine_error = True
            counts["failed"] += 1
            log(f"[{idx}/{len(input_files)}] Failed (ENGINE_ERROR): {media_path.name} - {exc}")
            results.append(
                {
                    "input_path": str(media_path),
                    "output_path": None,
                    "status": "failed",
                    "cached": False,
                    "collision_avoided": plan.collision_avoided,
                    "elapsed_sec": elapsed,
                    "error": {
                        "code": "ENGINE_ERROR",
                        "message": str(exc),
                    },
                }
            )
            # Abort remaining files if model loading itself is unavailable (e.g. offline without cache)
            if isinstance(exc, ModelEngineError) and "Local model cache missing" in str(exc):
                for rem_path in input_files[idx:]:
                    counts["failed"] += 1
                    results.append(
                        {
                            "input_path": str(rem_path),
                            "output_path": None,
                            "status": "failed",
                            "cached": False,
                            "collision_avoided": False,
                            "elapsed_sec": 0.0,
                            "error": {
                                "code": "ENGINE_ERROR",
                                "message": str(exc),
                            },
                        }
                    )
                break

    ok = counts["failed"] == 0
    payload: dict[str, Any] = {
        "ok": ok,
        "summary": counts,
        "results": results,
    }
    if not ok and results:
        first_err = next((r["error"] for r in results if r.get("error")), None)
        if first_err:
            payload["error"] = first_err

    _emit_json(payload)

    if has_engine_error:
        return EXIT_ENGINE_ERROR
    if has_audio_error:
        return EXIT_AUDIO_ERROR
    return EXIT_OK


def main() -> None:
    try:
        code = run_cli()
    except KeyboardInterrupt:
        sys.stderr.write("\n[interrupted] Cancelled by user.\n")
        sys.stderr.flush()
        code = 130
    except Exception as exc:
        code = _emit_error("UNEXPECTED_ERROR", str(exc), EXIT_ENGINE_ERROR, False, False)
    sys.exit(code)


if __name__ == "__main__":
    main()
