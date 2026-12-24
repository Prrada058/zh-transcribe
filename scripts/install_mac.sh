#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_DIR="${ZH_TRANSCRIBE_CONFIG_DIR:-$HOME/.config/zh-transcribe}"

echo "==> [1/4] Checking prerequisites (ffmpeg & uv)..."
if ! command -v ffmpeg >/dev/null 2>&1 && [ ! -x /opt/homebrew/bin/ffmpeg ]; then
  echo "Installing ffmpeg via Homebrew..."
  brew install ffmpeg
fi
if ! command -v uv >/dev/null 2>&1 && [ ! -x /opt/homebrew/bin/uv ]; then
  echo "Installing uv via Homebrew..."
  brew install uv
fi

echo "==> [2/4] Installing zh-transcribe globally via uv (Python 3.12)..."
uv tool install --force --python 3.12 "$ROOT_DIR"

if [ -d /opt/homebrew/bin ] && [ -w /opt/homebrew/bin ]; then
  ln -sf "$HOME/.local/bin/transcribe" /opt/homebrew/bin/transcribe
  echo "    Linked /opt/homebrew/bin/transcribe -> $HOME/.local/bin/transcribe"
fi

echo "==> [3/4] Initializing ~/.config/zh-transcribe and linking Agent SKILL.md..."
mkdir -p "$CONFIG_DIR"
if [ ! -f "$CONFIG_DIR/common.txt" ]; then
  cp "$ROOT_DIR/src/zh_transcribe/vocab_data/common.txt" "$CONFIG_DIR/common.txt"
fi
cp "$ROOT_DIR/skill/SKILL.md" "$CONFIG_DIR/SKILL.md"

for skill_root in \
  "$HOME/.gemini/config/skills/zh-transcribe" \
  "$HOME/.codex/skills/zh-transcribe" \
  "$HOME/.agents/skills/zh-transcribe"; do
  mkdir -p "$skill_root"
  ln -sf "$CONFIG_DIR/SKILL.md" "$skill_root/SKILL.md"
  echo "    Linked $skill_root/SKILL.md"
done

echo "==> [4/4] Pre-downloading and verifying local FunASR models..."
"$HOME/.local/bin/transcribe" --download-models

echo "==> Done! Run 'transcribe --help' from any directory."
