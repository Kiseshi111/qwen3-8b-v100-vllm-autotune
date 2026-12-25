#!/usr/bin/env bash
# 起服或探测前确认当前 shell 能看见 GPU 与 libcuda
set -euo pipefail

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "VERDICT=no_gpu_environment reason=nvidia-smi_missing"
  echo "当前终端没有 GPU 驱动工具。请在飞桨选择 V100 GPU 的专业开发环境，不要用纯 CPU Jupyter 内核。"
  exit 10
fi

if ! nvidia-smi -L >/dev/null 2>&1; then
  echo "VERDICT=no_gpu_environment reason=nvidia-smi_failed"
  nvidia-smi || true
  exit 10
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"
export PYTHONPATH="${EXT_LIBS}:${PYTHONPATH:-}"

python3 <<'PY'
import sys
try:
    import torch
except ImportError as e:
    print("VERDICT=no_gpu_environment reason=torch_missing", e)
    sys.exit(11)
if not torch.cuda.is_available():
    print("VERDICT=no_gpu_environment reason=torch_cuda_unavailable")
    print("torch.cuda.is_available()=False，常见原因：CPU 节点、或未加载 CUDA 库。")
    sys.exit(11)
name = torch.cuda.get_device_name(0)
print(f"OK gpu={name}")
PY

exit 0