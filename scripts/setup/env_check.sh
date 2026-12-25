#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PACKAGE_ROOT="${PACKAGE_ROOT:-${ROOT_DIR}}"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"

OUT="${ENV_DIR}/env_snapshot.txt"
mkdir -p "${ENV_DIR}"

{
  echo "=== TIME ==="
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  echo "=== GPU ==="
  nvidia-smi
  echo "=== PYTHON ==="
  export PYTHONPATH="${EXT_LIBS}:${PYTHONPATH:-}"
  python3 -c "import torch, vllm, transformers; print('torch', torch.__version__, 'vllm', vllm.__version__, 'transformers', transformers.__version__, 'device', torch.cuda.get_device_name(0), 'arch', torch.cuda.get_arch_list())"
} | tee "${OUT}"

echo "[OK] ${OUT}"