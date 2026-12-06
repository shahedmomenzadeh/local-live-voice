#!/usr/bin/env bash
set -euo pipefail

# Determine project root whether sourced or executed
if [[ -n "${BASH_SOURCE[0]:-}" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  export PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
else
  export PROJECT_ROOT="$(pwd)"
fi

export UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/.cache/uv-python"
export UV_LINK_MODE="copy"
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
export HF_HUB_CACHE="$PROJECT_ROOT/.cache/huggingface/hub"
export AVA_CACHE_DIR="$PROJECT_ROOT/.cache/huggingface"
export TORCH_HOME="$PROJECT_ROOT/.cache/torch"
export XDG_CACHE_HOME="$PROJECT_ROOT/.cache/xdg"
export PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip"
export TMPDIR="$PROJECT_ROOT/.cache/tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"

mkdir -p \
  "$UV_CACHE_DIR" \
  "$UV_PYTHON_INSTALL_DIR" \
  "$HF_HOME" \
  "$HF_HUB_CACHE" \
  "$TORCH_HOME" \
  "$XDG_CACHE_HOME" \
  "$PIP_CACHE_DIR" \
  "$TMPDIR" \
  "$PROJECT_ROOT/models/asr/shenava-rizeh-v1.6" \
  "$PROJECT_ROOT/models/tts/ava-82m"
