#!/usr/bin/env bash
# AWQ 阶段一键入口：验收权重、stock 探测、打印后续分支提示
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PACKAGE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=/dev/null
source "${PACKAGE_ROOT}/configs/frozen_bench.env"
export PYTHONPATH="${EXT_LIBS}:${PYTHONPATH:-}"
export PATH="${EXT_LIBS}/bin:${PATH}"

echo "=== Step 1: verify AWQ weights ==="
bash "${PACKAGE_ROOT}/scripts/setup/verify_model_awq.sh"

echo "=== Step 2: stock vLLM AWQ probe ==="
set +e
bash "${SCRIPT_DIR}/serve_quant_probe.sh"
PROBE_RC=$?
set -e

LATEST_PROBE=$(ls -t "${LOGS_DIR}"/quant_awq_probe_*.log 2>/dev/null | head -1)
if [ -z "${LATEST_PROBE}" ]; then
  echo "No probe log under ${LOGS_DIR}"
  exit 1
fi

if grep -q "VERDICT=deps_pin_required" "${LATEST_PROBE}"; then
  echo ""
  echo "transformers 与 huggingface-hub 版本不匹配。执行："
  echo "  bash scripts/setup/pin_hf_deps.sh"
  echo "然后: bash scripts/bench/run_awq_phase.sh"
  exit 12
fi

if grep -q "VERDICT=no_gpu_environment" "${LATEST_PROBE}"; then
  echo ""
  echo "GPU 未就绪，不是 AWQ 能力问题。请在带 V100 的飞桨终端执行："
  echo "  nvidia-smi"
  echo "  bash scripts/setup/gpu_preflight.sh"
  echo "  bash scripts/setup/env_check.sh"
  echo "通过后再跑: bash scripts/bench/run_awq_phase.sh"
  exit 10
fi

if grep -q "VERDICT=stock_awq_unsupported_on_sm70" "${LATEST_PROBE}"; then
  echo ""
  echo "Branch A: stock AWQ 在 sm_70 不可用。证据: ${LATEST_PROBE}"
  echo "  - 公开材料量化行写 N/A sm70 stock vLLM"
  echo "  - 或路线 2a: 安装 Volta fork 后 bash scripts/bench/serve_awq.sh"
  echo "  - 或路线 2b: Qwen3-14B FP16 见 docs/QUANT_DECISION.md"
  echo "详见 docs/QUANT_DECISION.md"
  exit "${PROBE_RC}"
fi

if grep -q "VERDICT=stock_awq_started" "${LATEST_PROBE}"; then
  echo ""
  echo "Branch B: stock AWQ 已起服。终端 1: bash scripts/bench/serve_awq.sh"
  echo "终端 2 待 health 后: bash scripts/bench/run_quant_suite.sh"
  exit 0
fi

echo "Probe inconclusive. Read: ${LATEST_PROBE}"
exit "${PROBE_RC}"