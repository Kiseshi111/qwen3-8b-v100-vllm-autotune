#!/usr/bin/env bash
# Qwen3-14B FP16 起服边界：max_model_len=2048，成功则 closed c4 单档
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=/dev/null
source "${PACKAGE_ROOT}/configs/frozen_bench.env"
export PYTHONPATH="${EXT_LIBS}:${PYTHONPATH:-}"
export PATH="${EXT_LIBS}/bin:${PATH}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

if [ ! -d "${MODEL_DIR_14B}" ]; then
  echo "Missing ${MODEL_DIR_14B}; run: bash scripts/setup/download_model_14b.sh"
  exit 2
fi

bash "${PACKAGE_ROOT}/scripts/setup/gpu_preflight.sh"

pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
sleep 2

LOG="${LOGS_DIR}/serve_qwen3_14b_fp16.log"
mkdir -p "${LOGS_DIR}"

export OVERRIDE_MODEL_DIR="${MODEL_DIR_14B}"
export OVERRIDE_MAX_MODEL_LEN="${FP14_MAX_MODEL_LEN:-2048}"
export OVERRIDE_SERVED_NAME="${FP14_SERVED_NAME:-qwen3-14b}"
export OVERRIDE_GPU_MEM_UTIL="${GPU_MEM_UTIL}"

nohup bash "${SCRIPT_DIR}/serve_baseline.sh" >"${LOG}" 2>&1 &
SERVE_PID=$!

cleanup() {
  kill "${SERVE_PID}" 2>/dev/null || true
  pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
}
trap cleanup EXIT

if grep -qiE "CUDA out of memory|OutOfMemoryError" "${LOG}" 2>/dev/null; then
  echo "VERDICT=fp14_oom_or_failed" | tee -a "${LOG}"
  exit 1
fi

READY=0
for _ in $(seq 1 120); do
  if grep -qiE "CUDA out of memory|OutOfMemoryError" "${LOG}" 2>/dev/null; then
    echo "VERDICT=fp14_oom_or_failed" | tee -a "${LOG}"
    exit 1
  fi
  if curl -sf "${BASE_URL}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 2
done

if [ "${READY}" -ne 1 ]; then
  echo "VERDICT=fp14_serve_failed" | tee -a "${LOG}"
  exit 1
fi

echo "VERDICT=fp14_serve_ok" | tee -a "${LOG}"

export BENCH_MODEL_DIR="${MODEL_DIR_14B}"
export BENCH_SERVED_NAME="${FP14_SERVED_NAME:-qwen3-14b}"
bash "${SCRIPT_DIR}/run_bench.sh" closed 4 fp14_closed_c4

python3 "${SCRIPT_DIR}/ingest_perf_to_tsv.py" \
  --perf-dir "${PACKAGE_ROOT}/results/perf" \
  --out "${PACKAGE_ROOT}/results/tables/results_fp14_closed.tsv" \
  --tag v100_fp16_qwen3_14b \
  --only fp14_closed_c4.json

echo "[OK] 14B boundary evidence in ${LOG} and results/perf/fp14_closed_c4.json"