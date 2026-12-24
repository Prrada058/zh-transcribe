"""Output path collision resolution and dual-fingerprint idempotent cache inspection."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any
import yaml

GENERATOR_SIGNATURE = "zh-transcribe"


@dataclass
class OutputPlan:
    input_path: Path
    output_path: Path
    collision_avoided: bool
    source_fingerprint: str
    config_fingerprint: str
    cached_hit: bool
    cached_meta: dict[str, Any] | None = None


def compute_source_fingerprint(input_path: Path) -> str:
    """Return 'size:mtime_ns' fingerprint for source media file."""
    st = input_path.stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


def compute_config_fingerprint(
    diarize: bool,
    speakers: int | None,
    domains: list[str],
    vocab_signature: str,
) -> str:
    """Return 12-char SHA-256 fingerprint for active transcription parameters."""
    payload = json.dumps(
        {
            "v": 1,
            "diarize": diarize,
            "speakers": speakers if diarize else 1,
            "domains": domains,
            "vocab": vocab_signature,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def parse_frontmatter(md_path: Path) -> tuple[dict[str, Any] | None, str]:
    """Parse YAML frontmatter and body from an existing .md file, returning (None, '') if invalid."""
    if not md_path.is_file():
        return None, ""
    try:
        content = md_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None, ""

    if not content.startswith("---\n"):
        return None, content

    end_idx = content.find("\n---\n", 4)
    if end_idx == -1:
        return None, content

    yaml_block = content[4:end_idx]
    body = content[end_idx + 5 :]
    try:
        meta = yaml.safe_load(yaml_block)
    except yaml.YAMLError:
        return None, content

    if not isinstance(meta, dict):
        return None, content
    return meta, body


def _is_same_source(meta: dict[str, Any], input_path: Path) -> bool:
    raw_src = meta.get("source")
    if not raw_src or not isinstance(raw_src, str):
        return False
    try:
        return Path(raw_src).expanduser().resolve() == input_path.resolve()
    except OSError:
        return raw_src == str(input_path)


def _estimate_body_chars(body: str) -> int:
    total = 0
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "]`：" in stripped:
            total += len(stripped.split("]`：", 1)[1])
        elif "]` " in stripped:
            total += len(stripped.split("]` ", 1)[1])
        else:
            total += len(stripped)
    return total


def resolve_output_plan(
    input_path: Path,
    output_dir: Path | None,
    source_fingerprint: str,
    config_fingerprint: str,
    force: bool,
    reserved_outputs: dict[Path, Path],
) -> OutputPlan:
    """Determine collision-safe target .md path and inspect cache hit status."""
    target_dir = (output_dir.expanduser().resolve() if output_dir else input_path.parent.resolve())
    stem = input_path.stem
    ext = input_path.suffix.lstrip(".").lower() or "media"
    short_hash = hashlib.sha256(str(input_path).encode("utf-8")).hexdigest()[:6]

    primary = target_dir / f"{stem}.md"
    transcript_alt = target_dir / f"{stem}.transcript.md"
    ext_alt = target_dir / f"{stem}.{ext}.md"
    ext_transcript_alt = target_dir / f"{stem}.{ext}.transcript.md"
    hashed_alt = target_dir / f"{stem}.{ext}.{short_hash}.md"

    candidates = [primary, transcript_alt, ext_alt, ext_transcript_alt, hashed_alt]

    # If primary is free of foreign handwritten .md, prefer ext_alt before transcript_alt on twin-media collisions
    primary_meta, _ = parse_frontmatter(primary) if primary.exists() else (None, "")
    primary_is_foreign_doc = primary.exists() and (
        primary_meta is None or primary_meta.get("generator") != GENERATOR_SIGNATURE
    )
    if not primary_is_foreign_doc:
        candidates = [primary, ext_alt, hashed_alt, transcript_alt, ext_transcript_alt]

    chosen_path = hashed_alt
    chosen_meta: dict[str, Any] | None = None
    chosen_body = ""

    for cand in candidates:
        cand_resolved = cand.resolve()
        claimed_by = reserved_outputs.get(cand_resolved)
        if claimed_by is not None and claimed_by != input_path:
            continue

        if cand.exists():
            meta, body = parse_frontmatter(cand)
            is_ours = meta is not None and meta.get("generator") == GENERATOR_SIGNATURE
            if not is_ours:
                # Never overwrite or treat user handwritten .md as cache
                continue
            if not _is_same_source(meta, input_path):
                # Owned by a different source audio file (e.g., foo.m4a vs foo.mp4)
                continue
            chosen_path = cand
            chosen_meta = meta
            chosen_body = body
            break
        else:
            chosen_path = cand
            break

    reserved_outputs[chosen_path.resolve()] = input_path
    collision_avoided = chosen_path.name != f"{stem}.md"

    cached_hit = False
    cached_summary: dict[str, Any] | None = None

    if not force and chosen_meta is not None:
        if (
            chosen_meta.get("source_fingerprint") == source_fingerprint
            and chosen_meta.get("config_fingerprint") == config_fingerprint
        ):
            cached_hit = True
            char_count = chosen_meta.get("char_count")
            if not isinstance(char_count, int):
                char_count = _estimate_body_chars(chosen_body)
            cached_summary = {
                "duration_sec": float(chosen_meta.get("duration_sec") or 0.0),
                "speakers_count": int(chosen_meta.get("speakers_count") or 0),
                "char_count": char_count,
                "empty_speech": int(chosen_meta.get("char_count") or char_count) == 0,
            }

    return OutputPlan(
        input_path=input_path,
        output_path=chosen_path,
        collision_avoided=collision_avoided,
        source_fingerprint=source_fingerprint,
        config_fingerprint=config_fingerprint,
        cached_hit=cached_hit,
        cached_meta=cached_summary,
    )
