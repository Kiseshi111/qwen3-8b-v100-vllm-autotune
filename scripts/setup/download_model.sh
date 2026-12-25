#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"
export PYTHONPATH="${EXT_LIBS}:${PYTHONPATH:-}"

mkdir -p "$(dirname "${MODEL_DIR}")"
python3 -c "
from modelscope import snapshot_download
snapshot_download('${MODEL_ID}', local_dir='${MODEL_DIR}')
print('OK', '${MODEL_DIR}')
"