"""Audio/video file discovery, ffprobe stream inspection, and 16kHz mono WAV transcoding."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Iterator

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".m4a", ".mp3", ".mp4", ".mov", ".wav", ".aac", ".flac"}
)

_FALLBACK_BIN_DIRS: tuple[Path, ...] = (
    Path("/opt/homebrew/bin"),
    Path("/usr/local/bin"),
)


class AudioError(Exception):
    """Base error for audio probing and transcoding."""


class InputPathError(AudioError):
    """Raised when an input path is missing or unsupported (Exit Code 1)."""


class NoAudioStreamError(AudioError):
    """Raised when a media container has no valid audio stream (Exit Code 2)."""


class AudioDecodeError(AudioError):
    """Raised when ffprobe or ffmpeg fails to decode the input media (Exit Code 2)."""


def find_media_binary(name: str) -> str:
    """Locate ffmpeg/ffprobe in PATH, with macOS Homebrew directory fallbacks."""
    found = shutil.which(name)
    if found:
        return found
    for directory in _FALLBACK_BIN_DIRS:
        candidate = directory / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise AudioDecodeError(
        f"Required media binary '{name}' not found in PATH, /opt/homebrew/bin, or /usr/local/bin."
    )


def collect_input_files(raw_paths: list[str], recursive: bool = False) -> list[Path]:
    """Expand file and directory arguments into a deduplicated ordered list of media files."""
    collected: list[Path] = []
    seen: set[Path] = set()

    for raw in raw_paths:
        path = Path(raw).expanduser()
        if not path.exists():
            raise InputPathError(f"Input path does not exist: {raw}")

        if path.is_file():
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
                raise InputPathError(
                    f"Unsupported file extension '{path.suffix}' for '{raw}'. Supported: {supported}"
                )
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                collected.append(resolved)
        elif path.is_dir():
            root = path.resolve()
            entries = sorted(root.rglob("*") if recursive else root.iterdir())
            for entry in entries:
                if not entry.is_file():
                    continue
                rel_parts = entry.relative_to(root).parts
                if any(part.startswith(".") or part.startswith("._") for part in rel_parts):
                    continue
                if entry.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                resolved = entry.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    collected.append(resolved)
        else:
            raise InputPathError(f"Unsupported input path type: {raw}")

    return collected


def probe_audio(input_path: Path) -> float:
    """Verify the file contains at least one audio stream and return duration in seconds."""
    ffprobe_bin = find_media_binary("ffprobe")
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_type,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(input_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise AudioDecodeError(f"Failed to execute ffprobe: {exc}") from exc

    if proc.returncode != 0:
        stderr_msg = (proc.stderr or "").strip() or "unknown ffprobe error"
        raise AudioDecodeError(f"ffprobe failed on '{input_path.name}': {stderr_msg}")

    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise AudioDecodeError(f"Invalid ffprobe output for '{input_path.name}'") from exc

    streams = payload.get("streams") or []
    if not streams:
        raise NoAudioStreamError(f"No valid audio stream found in '{input_path.name}'")

    duration_sec = 0.0
    fmt_duration = (payload.get("format") or {}).get("duration")
    stream_duration = streams[0].get("duration")
    for raw_dur in (fmt_duration, stream_duration):
        if raw_dur is not None:
            try:
                val = float(raw_dur)
                if val >= 0:
                    duration_sec = round(val, 2)
                    break
            except (TypeError, ValueError):
                continue

    return duration_sec


@contextmanager
def transcode_to_wav(input_path: Path) -> Iterator[Path]:
    """Transcode input media to a temporary 16kHz mono 16-bit PCM WAV file and clean up on exit."""
    ffmpeg_bin = find_media_binary("ffmpeg")
    fd, tmp_name = tempfile.mkstemp(prefix="zh_transcribe_", suffix=".wav")
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(input_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(tmp_path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        except OSError as exc:
            raise AudioDecodeError(f"Failed to execute ffmpeg: {exc}") from exc

        if proc.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
            stderr_msg = (proc.stderr or "").strip() or "ffmpeg produced empty output"
            raise AudioDecodeError(f"ffmpeg transcoding failed on '{input_path.name}': {stderr_msg}")

        yield tmp_path
    finally:
        tmp_path.unlink(missing_ok=True)
