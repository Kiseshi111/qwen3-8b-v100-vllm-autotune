#!/usr/bin/env bash
# Qwen3-8B FP16 基线：与 A10 相同闭环/开环档位（服务须已 /health OK）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=/dev/null
source "${PACKAGE_ROOT}/configs/frozen_bench.env"
export PYTHONPATH="${EXT_LIBS}:${PYTHONPATH:-}"
export PATH="${EXT_LIBS}/bin:${PATH}"

curl -sf "${BASE_URL}/health" >/dev/null || {
  echo "ERROR: server not healthy. Start: DTYPE=half bash scripts/bench/serve_baseline.sh"
  exit 1
}

bash "${SCRIPT_DIR}/run_bench.sh" closed 4 closed_c4
bash "${SCRIPT_DIR}/run_bench.sh" closed 8 closed_c8
bash "${SCRIPT_DIR}/run_bench.sh" closed 16 closed_c16
REQ_RATE=2 bash "${SCRIPT_DIR}/run_bench.sh" open open_r2
REQ_RATE=4 bash "${SCRIPT_DIR}/run_bench.sh" open open_r4

python3 "${SCRIPT_DIR}/ingest_perf_to_tsv.py" \
  --perf-dir "${PACKAGE_ROOT}/results/perf" \
  --out "${PACKAGE_ROOT}/results/tables/results_fp16.tsv" \
  --tag v100_fp16_qwen3_8b

echo "[OK] suite done -> ${PACKAGE_ROOT}/results/tables/results_fp16.tsv"