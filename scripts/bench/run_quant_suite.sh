#!/usr/bin/env bash
# AWQ 流式压测：闭环三档 + 开环对齐 A10 AWQ 签收档位
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=/dev/null
source "${PACKAGE_ROOT}/configs/frozen_bench.env"
export PYTHONPATH="${EXT_LIBS}:${PYTHONPATH:-}"
export PATH="${EXT_LIBS}/bin:${PATH}"

export BENCH_MODEL_DIR="${MODEL_DIR_AWQ}"
export BENCH_SERVED_NAME="${AWQ_SERVED_NAME:-qwen3-8b-awq}"

curl -sf "${BASE_URL}/health" >/dev/null || {
  echo "ERROR: server not healthy. Start: bash scripts/bench/serve_awq.sh"
  exit 1
}

bash "${SCRIPT_DIR}/run_bench.sh" closed 4 quant_awq_closed_c4
bash "${SCRIPT_DIR}/run_bench.sh" closed 8 quant_awq_closed_c8
bash "${SCRIPT_DIR}/run_bench.sh" closed 16 quant_awq_closed_c16
REQ_RATE=2 bash "${SCRIPT_DIR}/run_bench.sh" open quant_awq_r2p0
REQ_RATE=3 bash "${SCRIPT_DIR}/run_bench.sh" open quant_awq_r3p0
REQ_RATE=4 bash "${SCRIPT_DIR}/run_bench.sh" open quant_awq_r4p0
REQ_RATE=4.5 bash "${SCRIPT_DIR}/run_bench.sh" open quant_awq_r4p5
REQ_RATE=5 bash "${SCRIPT_DIR}/run_bench.sh" open quant_awq_r5p0

python3 "${SCRIPT_DIR}/ingest_perf_to_tsv.py" \
  --perf-dir "${PACKAGE_ROOT}/results/perf" \
  --out "${PACKAGE_ROOT}/results/tables/results_quant.tsv" \
  --tag v100_awq_qwen3_8b \
  --only \
  quant_awq_closed_c4.json \
  quant_awq_closed_c8.json \
  quant_awq_closed_c16.json \
  quant_awq_r2p0.json \
  quant_awq_r3p0.json \
  quant_awq_r4p0.json \
  quant_awq_r4p5.json \
  quant_awq_r5p0.json

echo "[OK] quant suite -> ${PACKAGE_ROOT}/results/tables/results_quant.tsv"