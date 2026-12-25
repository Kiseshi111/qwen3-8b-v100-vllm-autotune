#!/usr/bin/env bash
# 验收 Qwen3-8B-AWQ 权重目录是否可起服
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=/dev/null
source "${ROOT_DIR}/configs/frozen_bench.env"

DIR="${MODEL_DIR_AWQ}"
if [ ! -d "${DIR}" ]; then
  echo "MISSING_DIR=${DIR}"
  echo "Run: bash scripts/setup/download_model_awq.sh"
  exit 2
fi

MISS=0
for f in config.json tokenizer_config.json; do
  if [ ! -f "${DIR}/${f}" ]; then
    echo "MISSING_FILE=${DIR}/${f}"
    MISS=1
  fi
done

SHARDS=$(find "${DIR}" -maxdepth 1 -name '*.safetensors' 2>/dev/null | wc -l | tr -d ' ')
if [ "${SHARDS}" -lt 1 ]; then
  echo "MISSING_SHARDS: no *.safetensors under ${DIR}"
  MISS=1
else
  echo "OK shard_count=${SHARDS}"
fi

if [ "${MISS}" -ne 0 ]; then
  exit 1
fi

echo "OK model_dir=${DIR}"
exit 0