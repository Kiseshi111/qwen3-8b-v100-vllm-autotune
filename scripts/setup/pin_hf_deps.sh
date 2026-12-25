#!/usr/bin/env bash
# 将 huggingface-hub / transformers / tokenizers 拉回 FP16 同套 pin，修复 hub 2.x 误升
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"

EXT_LIBS="${EXT_LIBS:-/home/aistudio/external-libraries}"
export PIP_USER=0
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/home/aistudio/pip_cache}"
mkdir -p "${EXT_LIBS}"

echo "Removing stale huggingface_hub / transformers trees under ${EXT_LIBS} ..."
rm -rf \
  "${EXT_LIBS}"/huggingface_hub \
  "${EXT_LIBS}"/huggingface_hub-*.dist-info \
  "${EXT_LIBS}"/transformers \
  "${EXT_LIBS}"/transformers-*.dist-info \
  "${EXT_LIBS}"/tokenizers \
  "${EXT_LIBS}"/tokenizers-*.dist-info \
  2>/dev/null || true

echo "Pinning into ${EXT_LIBS} ..."
pip install --target="${EXT_LIBS}" --upgrade --force-reinstall --no-cache-dir \
  "huggingface-hub==0.30.2" \
  "tokenizers==0.21.4" \
  "transformers==4.51.3"

export PYTHONPATH="${EXT_LIBS}:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1

python3 <<'PY'
import sys
print("sys.path[0:3]", sys.path[0:3])
import huggingface_hub, transformers, tokenizers
v = huggingface_hub.__version__
print("huggingface_hub", v, huggingface_hub.__file__)
if not v.startswith("0.30."):
    raise SystemExit(f"FAIL: huggingface-hub still {v}, need 0.30.2")
print("OK transformers", transformers.__version__)
print("OK tokenizers", tokenizers.__version__)
import vllm
print("OK vllm", vllm.__version__)
PY

echo "[OK] HF pin set restored. Re-run: bash scripts/bench/run_awq_phase.sh"