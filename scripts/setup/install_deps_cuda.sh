#!/usr/bin/env bash
set -euo pipefail

# 飞桨 V100 Volta：pin vLLM 0.8.5 + transformers/tokenizers 与 A10 栈分离
EXT_LIBS="${EXT_LIBS:-/home/aistudio/external-libraries}"
export PYTHONPATH="${EXT_LIBS}:${PYTHONPATH:-}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/home/aistudio/pip_cache}"

mkdir -p "${EXT_LIBS}"

if python3 -c "import vllm, torch; print('ok', vllm.__version__, torch.__version__)" 2>/dev/null | grep -q ok; then
  python3 -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
  exit 0
fi

echo "Installing Volta pin set into ${EXT_LIBS} ..."
PIP_USER=0 pip install --target="${EXT_LIBS}" --no-cache-dir \
  "vllm==0.8.5" \
  "modelscope" \
  "transformers==4.51.3" \
  "tokenizers==0.21.4" \
  "huggingface-hub==0.30.2"

python3 -c "
import torch, vllm
arch = torch.cuda.get_arch_list()
assert 'sm_70' in arch, arch
print('vllm', vllm.__version__, 'torch', torch.__version__, 'arch', arch)
"