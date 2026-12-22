#!/usr/bin/env bash
set -euo pipefail

PID_FILE="/tmp/goassist_vllm.pid"
if [ -f "${PID_FILE}" ]; then
  PID="$(cat "${PID_FILE}")"
  if kill -0 "${PID}" 2>/dev/null; then
    echo "[GoAssist] Stopping vLLM (PID ${PID})..."
    kill "${PID}"
  fi
  rm -f "${PID_FILE}"
else
  pkill -f "vllm serve" || true
fi
echo "[GoAssist] vLLM stopped cleanly. Remember to destroy your Vast.ai instance to avoid idle billing."
