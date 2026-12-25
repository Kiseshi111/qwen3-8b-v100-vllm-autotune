#!/usr/bin/env bash
# Stock vLLM 0.8.5 on Volta：快速验证 AWQ 是否被拒绝（记录日志即证据）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PACKAGE_ROOT="${PACKAGE_ROOT:-${ROOT_DIR}}"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"

export PYTHONPATH="${EXT_LIBS}:${PYTHONPATH:-}"
mkdir -p "${LOGS_DIR}"
LOG="${LOGS_DIR}/quant_awq_probe_$(date +%Y%m%d_%H%M%S).log"

if [ ! -d "${MODEL_DIR_AWQ}" ]; then
  echo "AWQ weights missing: ${MODEL_DIR_AWQ}"
  echo "Run: bash scripts/setup/download_model_awq.sh"
  exit 2
fi

if ! bash "${ROOT_DIR}/scripts/setup/gpu_preflight.sh" 2>&1 | tee -a "${LOG}"; then
  echo "VERDICT=no_gpu_environment" | tee -a "${LOG}"
  exit 10
fi

pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
sleep 2

set +e
OVERRIDE_MODEL_DIR="${MODEL_DIR_AWQ}" \
QUANTIZATION="${QUANTIZATION_AWQ}" \
OVERRIDE_SERVED_NAME="qwen3-8b-awq" \
timeout 120 bash "${SCRIPT_DIR}/serve_baseline.sh" 2>&1 | tee "${LOG}"
PROBE_RC=${PIPESTATUS[0]}
set -e

if grep -qiE "huggingface-hub.*required|found huggingface-hub==" "${LOG}"; then
  echo "VERDICT=deps_pin_required" | tee -a "${LOG}"
  echo "Run: bash scripts/setup/pin_hf_deps.sh" | tee -a "${LOG}"
  exit 12
fi

if grep -qiE "libcuda\.so\.1|Failed to infer device type|UnspecifiedPlatform" "${LOG}"; then
  echo "VERDICT=no_gpu_environment" | tee -a "${LOG}"
  exit 10
fi

if grep -qiE "capability 75|Quantization method.*not supported|awq.*not supported|min capability 75" "${LOG}"; then
  echo "VERDICT=stock_awq_unsupported_on_sm70" | tee -a "${LOG}"
  exit 1
fi

if curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
  echo "VERDICT=stock_awq_started" | tee -a "${LOG}"
  exit 0
fi

echo "VERDICT=probe_failed rc=${PROBE_RC}" | tee -a "${LOG}"
exit "${PROBE_RC}"