"""Speaker normalization, sentence-end paragraph merging, YAML frontmatter, and Markdown rendering."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
import yaml

from zh_transcribe.cache import GENERATOR_SIGNATURE
from zh_transcribe.vocab import VocabularyBundle

MAX_MERGE_GAP_SEC = 5.0
SOFT_PARA_CHAR_LIMIT = 500
HARD_PARA_CHAR_LIMIT = 800
_SENTENCE_END_CHARS = frozenset("。？！.?!；;")


@dataclass
class MergedParagraph:
    speaker: str | None
    start_ms: int
    end_ms: int
    text: str


@dataclass
class FormattedTranscript:
    markdown: str
    speakers_count: int
    char_count: int
    empty_speech: bool


def format_hhmmss(seconds: float) -> str:
    """Format seconds into fixed [HH:MM:SS] representation."""
    total_sec = max(0, int(round(seconds)))
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    secs = total_sec % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _smart_join(left: str, right: str) -> str:
    l_str = left.rstrip()
    r_str = right.lstrip()
    if not l_str:
        return r_str
    if not r_str:
        return l_str
    if l_str[-1].isascii() and l_str[-1].isalnum() and r_str[0].isascii() and r_str[0].isalnum():
        return f"{l_str} {r_str}"
    return f"{l_str}{r_str}"


def _extract_raw_segments(raw_results: list[dict[str, Any]], duration_sec: float) -> list[dict[str, Any]]:
    if not raw_results:
        return []

    first = raw_results[0] or {}
    sentence_info = first.get("sentence_info") or []
    segments: list[dict[str, Any]] = []

    if sentence_info:
        for seg in sentence_info:
            txt = str(seg.get("text") or "").strip()
            if not txt:
                continue
            start_ms = int(seg.get("start") or 0)
            end_ms = int(seg.get("end") or start_ms)
            segments.append(
                {
                    "text": txt,
                    "start": max(0, start_ms),
                    "end": max(start_ms, end_ms),
                    "spk": seg.get("spk", 0),
                }
            )
        return segments

    full_text = str(first.get("text") or "").strip()
    if not full_text:
        return []

    timestamps = first.get("timestamp") or []
    if timestamps and isinstance(timestamps[0], (list, tuple)) and len(timestamps[0]) >= 2:
        start_ms = int(timestamps[0][0])
        end_ms = int(timestamps[-1][1])
    else:
        start_ms = 0
        end_ms = int(round(duration_sec * 1000))

    return [
        {
            "text": full_text,
            "start": max(0, start_ms),
            "end": max(start_ms, end_ms),
            "spk": 0,
        }
    ]


def render_transcript(
    raw_results: list[dict[str, Any]],
    source_path: Path,
    source_fingerprint: str,
    config_fingerprint: str,
    duration_sec: float,
    diarize: bool,
    domains: list[str],
    vocab: VocabularyBundle,
) -> FormattedTranscript:
    """Normalize speaker IDs, merge turns, apply safe vocab replacements, and render Markdown."""
    segments = _extract_raw_segments(raw_results, duration_sec=duration_sec)
    if not segments:
        md = _build_markdown_document(
            source_path=source_path,
            source_fingerprint=source_fingerprint,
            config_fingerprint=config_fingerprint,
            duration_sec=duration_sec,
            diarize=diarize,
            speakers_count=0,
            char_count=0,
            speaker_stats=[],
            domains=domains,
            paragraphs=[],
        )
        return FormattedTranscript(markdown=md, speakers_count=0, char_count=0, empty_speech=True)

    # 1. Normalize speaker IDs strictly by order of first appearance
    speaker_map: dict[Any, str] = {}
    speaker_talk_ms: dict[str, int] = {}
    normalized_segments: list[tuple[str | None, int, int, str]] = []

    for seg in segments:
        start_ms = seg["start"]
        end_ms = seg["end"]
        text = seg["text"]
        if diarize:
            raw_spk = seg.get("spk", 0)
            if raw_spk not in speaker_map:
                speaker_map[raw_spk] = f"说话人 {len(speaker_map) + 1}"
            spk_label = speaker_map[raw_spk]
            speaker_talk_ms[spk_label] = speaker_talk_ms.get(spk_label, 0) + max(0, end_ms - start_ms)
            normalized_segments.append((spk_label, start_ms, end_ms, text))
        else:
            normalized_segments.append((None, start_ms, end_ms, text))

    # 2. Merge adjacent segments of the same speaker with sentence-end preference
    paragraphs: list[MergedParagraph] = []
    for spk_label, start_ms, end_ms, text in normalized_segments:
        if not paragraphs:
            paragraphs.append(MergedParagraph(speaker=spk_label, start_ms=start_ms, end_ms=end_ms, text=text))
            continue

        prev = paragraphs[-1]
        gap_sec = (start_ms - prev.end_ms) / 1000.0
        at_soft_sentence_end = (
            len(prev.text) >= SOFT_PARA_CHAR_LIMIT and prev.text[-1] in _SENTENCE_END_CHARS
        )
        at_hard_limit = len(prev.text) >= HARD_PARA_CHAR_LIMIT

        if prev.speaker == spk_label and gap_sec <= MAX_MERGE_GAP_SEC and not at_soft_sentence_end and not at_hard_limit:
            prev.text = _smart_join(prev.text, text)
            prev.end_ms = max(prev.end_ms, end_ms)
        else:
            paragraphs.append(MergedParagraph(speaker=spk_label, start_ms=start_ms, end_ms=end_ms, text=text))

    # 3. Apply post-processing vocabulary replacement and count characters
    total_chars = 0
    for para in paragraphs:
        para.text = vocab.replace_text(para.text)
        total_chars += len(para.text)

    if diarize:
        speakers_count = len(speaker_map)
        speaker_stats = [
            {"id": label, "talk_time_sec": round(ms / 1000.0, 1)}
            for label, ms in speaker_talk_ms.items()
        ]
    else:
        speakers_count = 1
        speaker_stats = []

    md = _build_markdown_document(
        source_path=source_path,
        source_fingerprint=source_fingerprint,
        config_fingerprint=config_fingerprint,
        duration_sec=duration_sec,
        diarize=diarize,
        speakers_count=speakers_count,
        char_count=total_chars,
        speaker_stats=speaker_stats,
        domains=domains,
        paragraphs=paragraphs,
    )
    return FormattedTranscript(
        markdown=md,
        speakers_count=speakers_count,
        char_count=total_chars,
        empty_speech=False,
    )


def _build_markdown_document(
    source_path: Path,
    source_fingerprint: str,
    config_fingerprint: str,
    duration_sec: float,
    diarize: bool,
    speakers_count: int,
    char_count: int,
    speaker_stats: list[dict[str, Any]],
    domains: list[str],
    paragraphs: list[MergedParagraph],
) -> str:
    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
    engine_name = (
        "funasr/seaco-paraformer-large+cam++" if diarize else "funasr/seaco-paraformer-large"
    )

    frontmatter_data: dict[str, Any] = {
        "generator": GENERATOR_SIGNATURE,
        "source": str(source_path),
        "source_fingerprint": source_fingerprint,
        "config_fingerprint": config_fingerprint,
        "duration": format_hhmmss(duration_sec),
        "duration_sec": round(duration_sec, 2),
        "diarized": diarize,
        "speakers_count": speakers_count,
        "char_count": char_count,
    }
    if speaker_stats:
        frontmatter_data["speakers"] = speaker_stats
    if domains:
        frontmatter_data["domains"] = domains
    frontmatter_data["transcribed_at"] = now_iso
    frontmatter_data["engine"] = engine_name

    yaml_str = yaml.safe_dump(
        frontmatter_data,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    ).strip()

    lines: list[str] = [
        "---",
        yaml_str,
        "---",
        "",
        f"# {source_path.stem}",
    ]

    if paragraphs:
        lines.append("")
        para_lines: list[str] = []
        for para in paragraphs:
            start_ts = format_hhmmss(para.start_ms / 1000.0)
            end_ts = format_hhmmss(max(para.start_ms, para.end_ms) / 1000.0)
            if diarize and para.speaker:
                para_lines.append(f"**{para.speaker}** `[{start_ts} - {end_ts}]`：{para.text}")
            else:
                para_lines.append(f"`[{start_ts} - {end_ts}]` {para.text}")
        lines.append("\n\n".join(para_lines))

    lines.append("")
    return "\n".join(lines)
