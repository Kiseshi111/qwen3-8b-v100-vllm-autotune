#!/usr/bin/env bash
# Qwen3-8B-AWQ 常驻起服，须在探测通过或 Volta fork 就绪后使用
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PACKAGE_ROOT="${PACKAGE_ROOT:-${ROOT_DIR}}"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"

if [ ! -d "${MODEL_DIR_AWQ}" ]; then
  echo "AWQ weights missing: ${MODEL_DIR_AWQ}"
  exit 2
fi

pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
sleep 2

LOG="${LOGS_DIR}/serve_qwen3_8b_awq_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "${LOGS_DIR}"

export OVERRIDE_MODEL_DIR="${MODEL_DIR_AWQ}"
export QUANTIZATION="${QUANTIZATION_AWQ}"
export OVERRIDE_SERVED_NAME="${AWQ_SERVED_NAME:-qwen3-8b-awq}"

exec bash "${SCRIPT_DIR}/serve_baseline.sh" 2>&1 | tee "${LOG}"