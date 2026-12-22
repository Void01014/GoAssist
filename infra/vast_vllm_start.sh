#!/usr/bin/env bash
set -euo pipefail

# Vast.ai OpenAI-compatible vLLM server launcher with optional GDScript 4 LoRA adapter
MODEL_NAME="${LLM_MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}"
LORA_DIR="${LORA_ADAPTER_PATH:-ml/artifacts/qwen-gdscript4-lora}"
PORT="${VLLM_PORT:-8000}"
PID_FILE="/tmp/goassist_vllm.pid"

echo "[GoAssist] Starting vLLM on port ${PORT} for model ${MODEL_NAME}..."

EXTRA_ARGS=()
if [ -d "${LORA_DIR}" ] && [ -f "${LORA_DIR}/adapter_config.json" ]; then
  echo "[GoAssist] Enabling LoRA adapter gdscript4=${LORA_DIR}"
  EXTRA_ARGS+=(--enable-lora --lora-modules "gdscript4=${LORA_DIR}")
fi

nohup vllm serve "${MODEL_NAME}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  "${EXTRA_ARGS[@]}" \
  > /tmp/goassist_vllm.log 2>&1 &

echo $! > "${PID_FILE}"
echo "[GoAssist] vLLM launched (PID $(cat "${PID_FILE}")). Logs: /tmp/goassist_vllm.log"
echo "[GoAssist] Point GoAssist .env to: LLM_BACKEND=vllm, LLM_BASE_URL=http://<VAST_IP>:${PORT}/v1"
