#!/usr/bin/env bash
# 8B FP16 开环签收二分：补扫 1.0、1.5，并按 2.0 超线情况可选 1.75 或 1.25
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=/dev/null
source "${PACKAGE_ROOT}/configs/frozen_bench.env"
export PYTHONPATH="${EXT_LIBS}:${PYTHONPATH:-}"
export PATH="${EXT_LIBS}/bin:${PATH}"
export PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

unset BENCH_MODEL_DIR BENCH_SERVED_NAME

curl -sf "${BASE_URL}/health" >/dev/null || {
  echo "ERROR: 8B FP16 server not healthy. Start:"
  echo "  bash scripts/bench/serve_baseline.sh"
  exit 1
}

REQ_RATE=1.0 bash "${SCRIPT_DIR}/run_bench.sh" open open_r1p0
REQ_RATE=1.5 bash "${SCRIPT_DIR}/run_bench.sh" open open_r1p5

EXTRA="${1:-}"
if [ "${EXTRA}" = "probe_175" ]; then
  REQ_RATE=1.75 bash "${SCRIPT_DIR}/run_bench.sh" open open_r1p75
elif [ "${EXTRA}" = "probe_125" ]; then
  REQ_RATE=1.25 bash "${SCRIPT_DIR}/run_bench.sh" open open_r1p25
else
  echo ""
  echo "After review JSON p99_tpot_ms vs ${SLO_TPOT_P99_MS}:"
  echo "  if 1.5 keep and open_r2 over SLO: bash scripts/bench/run_fp16_open_sla.sh probe_175"
  echo "  if 1.5 over SLO: bash scripts/bench/run_fp16_open_sla.sh probe_125"
fi

python3 "${SCRIPT_DIR}/summarize_fp16_sla.py" \
  --perf-dir "${PACKAGE_ROOT}/results/perf" \
  --out "${PACKAGE_ROOT}/results/tables/results_fp16_sla.tsv"

echo "[OK] -> ${PACKAGE_ROOT}/results/tables/results_fp16_sla.tsv"