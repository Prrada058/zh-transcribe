---
name: zh-transcribe
description: >-
  Transcribe local Chinese and Chinese-English mixed audio/video files (.m4a, .mp3, .mp4, .mov,
  .wav, .aac, .flac) offline on macOS Apple Silicon into speaker-diarized Markdown (.md) using
  the global `transcribe` CLI. Use whenever the user asks to transcribe, summarize, review, or
  search local recordings, meetings, interviews, lectures, or video files, or manage persistent
  transcription hotwords.
---

# Local Chinese Audio/Video Transcription (`transcribe`)

`transcribe` is a local offline macOS (Apple Silicon) CLI built on FunASR (`SeACo-Paraformer-Large` + `FSMN-VAD` + `CT-Punc` + `CAM++`). It outputs clean JSON metadata on `stdout` and generates compact speaker-diarized Markdown files on disk.

## 1. Quick Command Reference

```bash
# Multi-speaker tech/product meeting with dynamic hotwords
transcribe "/path/to/产品周会.m4a" --domain tech,business --hotwords "陈明,星辰项目"

# Known 2-person interview
transcribe "/path/to/访谈.mp4" --speakers 2 --hotwords "李明,王芳"

# Single-speaker lecture / voice memo (skips CAM++ diarization for ~25% speedup)
transcribe "/path/to/网课录屏.mov" --speakers 1 --domain tech

# Batch transcribe a directory recursively into a custom output folder
transcribe "/path/to/recordings/" -r -o "/path/to/transcripts/" --domain business

# Preview single file directly to stdout without writing a .md file to disk
transcribe "/path/to/备忘录.m4a" --speakers 1 --stdout
```

## 2. Agent Best Practices

1. **Inject Context Hotwords (`--hotwords`)**:
   - Extract known **person names, company names, team names, and project codenames** from the filename, user prompt, or reference files explicitly provided or mentioned by the user, and pass them via `--hotwords "词1,词2"`. Do not proactively read other files in the same directory or workspace as reference unless the user points to them.
   - Before running `transcribe`, you may briefly ask the user whether they have key names, terms, or reference files to provide.
   - You can also pass inline correction rules such as `--hotwords "阿明->陈明,open claw->OpenClaw"`.
2. **Mount Domain Vocabularies Selectively (`--domain`)**:
   - Pass `--domain tech` for software engineering / AI / internet topics.
   - Pass `--domain business` for workplace / commercial / finance meetings.
   - Pass `--domain tech,business` (or `--domain all`) when both apply.
   - Omit `--domain` for everyday conversations, medical/legal interviews, or unrelated topics to keep acoustic hotword precision high.
3. **Set `--speakers` When Known**:
   - Solo voice memos, lectures, or monologues: pass `--speakers 1` (or `--no-diarize`) to skip speaker clustering and avoid false speaker splits.
   - Known N-party conversations (e.g., 1-on-1 interviews): pass `--speakers 2` (or `N`).
4. **Persistent User Hotwords**:
   - When the user asks to permanently save frequently used names or terms, edit `~/.config/zh-transcribe/common.txt` (plain term per line, or `错词 -> 标准词`).
5. **Collision Protection & Idempotent Cache**:
   - By default, `transcribe` writes `<stem>.md` next to the input media file.
   - If a handwritten `<stem>.md` (without `generator: zh-transcribe` in YAML frontmatter) already exists, `transcribe` never overwrites it—even with `--force`—and automatically writes to `<stem>.transcript.md` instead. Always read the exact `results[i].output_path` from the `stdout` JSON response!
   - Changing `--speakers`, `--hotwords`, `--domain`, or the source media file automatically invalidates the cache without needing `--force`.

## 3. Reading Output & Handling Long Transcripts

Default `stdout` is strictly a single JSON object:

```json
{
  "ok": true,
  "summary": {"total": 1, "transcribed": 1, "cached": 0, "empty_speech": 0, "failed": 0},
  "results": [
    {
      "input_path": "/path/to/产品周会.m4a",
      "output_path": "/path/to/产品周会.md",
      "status": "transcribed",
      "cached": false,
      "collision_avoided": false,
      "duration_sec": 1842.5,
      "speakers_count": 2,
      "char_count": 6420,
      "elapsed_sec": 24.8
    }
  ]
}
```

- **Short/Medium transcripts (`char_count <= 15000`)**: Read `output_path` directly in full.
- **Long transcripts (`char_count > 15000`)**:
  1. Read the first 25 lines of `output_path` to inspect the YAML frontmatter (`duration`, `speakers`, `talk_time_sec`).
  2. Each dialogue turn in `output_path` is formatted on a single compact line:
     `**说话人 1** \`[00:00:03 - 00:00:38]\`：发言内容……`
     Use `rg` / `grep` or line-range reads to locate specific speakers, timestamps, or keywords without flooding the context window.

## 4. Exit Codes & Sandbox Troubleshooting

- `0`: All files succeeded (`transcribed`, `cached`, or `empty_speech`).
- `1`: Invalid CLI flags or missing input path.
- `2`: Media file has no audio track or `ffmpeg` failed to decode it.
- `3`: Model engine failure (e.g., models have not been downloaded yet while offline).

**Sandbox & GPU Notes**:
- Once models are cached under `~/.cache/modelscope` (or `$ZH_TRANSCRIBE_MODEL_DIR`), `transcribe` runs **100% offline** with zero network requests.
- **Strongly prefer running outside the sandbox on macOS Apple Silicon**: Sandboxes typically block Metal/MPS GPU access and force CPU fallback. **Proactively request permission to run `transcribe` outside the sandbox** (and tell the user it is to enable GPU acceleration, which is **much faster—typically 2–4× faster** than CPU fallback; e.g., a 95-minute meeting finishes in **~2 min** on MPS GPU vs **~5–8 min** on CPU).
- `transcribe` emits newline-delimited `[progress]` lines on `stderr` (`VAD → ASR+声纹 → 标点 → 聚类` with segment counts/percentages) while keeping `stdout` strictly valid JSON; pass `-q` only if you want to suppress progress logs.
- Long recordings (30–120 min) typically finish in ~1–3 minutes on MPS GPU (`mps-hybrid`) or ~3–8 minutes on CPU fallback; allow sufficient command timeout.
- If the user declines running outside the sandbox, `transcribe` still works cleanly in fallback mode (batched CPU inference + auto-selected writable `NUMBA_CACHE_DIR`), as long as it can read `~/.local/share/uv`, `~/.cache/modelscope`, and the input media path.
- If exit code `3` reports missing local model cache, run `transcribe --download-models` once with network access enabled.
