#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PACKAGE_ROOT="${PACKAGE_ROOT:-${ROOT_DIR}}"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"

export PYTHONPATH="${EXT_LIBS:-/home/aistudio/external-libraries}:${PYTHONPATH:-}"
export PATH="${EXT_LIBS:-/home/aistudio/external-libraries}/bin:${PATH}"

mkdir -p "${ARTIFACTS_DIR}" "${LOGS_DIR}"

LOG_FILE="${LOGS_DIR}/run_bench_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

bench_cmd() {
  if command -v vllm >/dev/null 2>&1 && vllm bench serve --help >/dev/null 2>&1; then
    echo "Using: vllm bench serve"
    vllm bench serve "$@"
    return
  fi
  echo "Using: python3 -m vllm.benchmarks.benchmark_serving"
  python3 -m vllm.benchmarks.benchmark_serving "$@"
}

MODE="${1:-}"
ARG2="${2:-}"

if [ -z "${MODE}" ]; then
  echo "Usage:"
  echo "  bash scripts/bench/run_bench.sh closed <max_concurrency> [tag]"
  echo "  REQ_RATE=4 bash scripts/bench/run_bench.sh open [tag]"
  exit 1
fi

BENCH_MODEL_DIR="${BENCH_MODEL_DIR:-${MODEL_DIR}}"
BENCH_SERVED_NAME="${BENCH_SERVED_NAME:-${SERVED_MODEL_NAME}}"

COMMON=(
  --backend openai
  --base-url "${BASE_URL}"
  --endpoint /v1/completions
  --model "${BENCH_MODEL_DIR}"
  --tokenizer "${BENCH_MODEL_DIR}"
  --served-model-name "${BENCH_SERVED_NAME}"
  --dataset-name random
  --random-input-len "${RANDOM_INPUT_LEN}"
  --random-output-len "${RANDOM_OUTPUT_LEN}"
  --seed "${BENCH_SEED}"
  --num-prompts "${NUM_PROMPTS}"
  --ignore-eos
  --goodput "ttft:${SLO_TTFT_P99_MS}" "tpot:${SLO_TPOT_P99_MS}"
  --save-result
  --result-dir "${ARTIFACTS_DIR}"
)

run_warmup() {
  echo "=== WARMUP (${WARMUP_PROMPTS} prompts) ==="
  bench_cmd \
    "${COMMON[@]}" \
  --result-filename "_warmup_discard.json" \
  --num-prompts "${WARMUP_PROMPTS}" \
  --request-rate inf \
  --max-concurrency 4 || true
  rm -f "${ARTIFACTS_DIR}/_warmup_discard.json"
}

if [ "${MODE}" = "closed" ]; then
  CONC="${ARG2:?missing max_concurrency}"
  TAG="${3:-closed_c${CONC}}"
  OUT_FILE="${TAG}.json"
  run_warmup
  echo "=== CLOSED-LOOP (max_concurrency=${CONC}) -> ${ARTIFACTS_DIR}/${OUT_FILE} ==="
  bench_cmd \
    "${COMMON[@]}" \
    --request-rate inf \
    --max-concurrency "${CONC}" \
    --result-filename "${OUT_FILE}"
elif [ "${MODE}" = "open" ]; then
  REQ_RATE="${REQ_RATE:-${DEFAULT_REQ_RATE}}"
  TAG="${ARG2:-open_r${REQ_RATE}}"
  OUT_FILE="${TAG}.json"
  run_warmup
  echo "=== OPEN-LOOP (request_rate=${REQ_RATE}) -> ${ARTIFACTS_DIR}/${OUT_FILE} ==="
  bench_cmd \
    "${COMMON[@]}" \
    --request-rate "${REQ_RATE}" \
    --result-filename "${OUT_FILE}"
else
  echo "ERROR: unknown mode '${MODE}' (expected 'closed' or 'open')"
  exit 1
fi