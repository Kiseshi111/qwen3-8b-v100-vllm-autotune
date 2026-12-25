#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"

export PYTHONPATH="${EXT_LIBS}:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1

python3 <<'PY'
import sys
for p in sys.path[:8]:
    print("path", p)
try:
    import huggingface_hub as h
    print("huggingface_hub", h.__version__, h.__file__)
except Exception as e:
    print("huggingface_hub import error", e)
try:
    import transformers as t
    print("transformers", t.__version__, t.__file__)
except Exception as e:
    print("transformers import error", e)
PY