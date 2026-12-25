#!/usr/bin/env bash
set -euo pipefail

echo "================================================================"
echo "  GoAssist Qwen2.5-Coder-7B-Instruct Pilot Runner (Vast.ai)"
echo "================================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
fi

if command -v apt-get >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq >/dev/null 2>&1 || true
  apt-get install -y -qq libfontconfig1 libxkbcommon0 libgl1 >/dev/null 2>&1 || true
fi

echo "[1/2] Installing Python requirements (reusing pre-installed CUDA PyTorch)..."
python3 -m pip install -q -U -r infra/requirements-vast.txt

echo "[2/2] Running checkpoint-resumable 7B pilot pipeline..."
python3 -u -m ml.vast_7b_pilot "$@"

echo ""
echo "================================================================"
echo "  DONE! Download the results zip immediately,"
echo "  then DESTROY this Vast.ai instance to stop billing!"
echo "================================================================"
ls -lh goassist_7b_*.zip 2>/dev/null || true
