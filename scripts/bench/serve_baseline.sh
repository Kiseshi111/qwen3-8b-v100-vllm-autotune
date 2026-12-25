#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PACKAGE_ROOT="${PACKAGE_ROOT:-${ROOT_DIR}}"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"

export PYTHONPATH="${EXT_LIBS:-/home/aistudio/external-libraries}:${PYTHONPATH:-}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"
export PATH="${EXT_LIBS:-/home/aistudio/external-libraries}/bin:${PATH}"
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
export VLLM_PLUGINS="${VLLM_PLUGINS:-}"

mkdir -p "${VLLM_CACHE_ROOT}" "${ARTIFACTS_DIR}" "${LOGS_DIR}"

LOG_FILE="${LOGS_DIR}/serve_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-0}"
QUANTIZATION="${QUANTIZATION:-}"
OVERRIDE_MODEL_DIR="${OVERRIDE_MODEL_DIR:-${MODEL_DIR}}"
OVERRIDE_GPU_MEM_UTIL="${OVERRIDE_GPU_MEM_UTIL:-${GPU_MEM_UTIL}}"
OVERRIDE_MAX_MODEL_LEN="${OVERRIDE_MAX_MODEL_LEN:-${MAX_MODEL_LEN}}"
OVERRIDE_SERVED_NAME="${OVERRIDE_SERVED_NAME:-${SERVED_MODEL_NAME}}"

CMD=(
  python3 -m vllm.entrypoints.openai.api_server
  --model "${OVERRIDE_MODEL_DIR}"
  --served-model-name "${OVERRIDE_SERVED_NAME}"
  --dtype "${DTYPE}"
  --gpu-memory-utilization "${OVERRIDE_GPU_MEM_UTIL}"
  --max-model-len "${OVERRIDE_MAX_MODEL_LEN}"
  --enforce-eager
  --host "${HOST}"
  --port "${PORT}"
)

if [ "${ENABLE_PREFIX_CACHING}" = "1" ]; then
  CMD+=(--enable-prefix-caching)
else
  CMD+=(--no-enable-prefix-caching)
fi

if [ -n "${MAX_NUM_BATCHED_TOKENS}" ]; then
  CMD+=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}")
fi

if [ -n "${MAX_NUM_SEQS}" ]; then
  CMD+=(--max-num-seqs "${MAX_NUM_SEQS}")
fi

if [ -n "${QUANTIZATION}" ]; then
  CMD+=(--quantization "${QUANTIZATION}")
fi

echo "=== LAUNCH CMD ==="
printf '%q ' "${CMD[@]}"
echo
echo "=================="

exec "${CMD[@]}"