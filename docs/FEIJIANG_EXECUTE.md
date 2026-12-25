# 飞桨 V100 上机执行清单

> 假定 Qwen3-8B 权重已在 /home/aistudio/models/Qwen3-8B，Volta 依赖已 pin 到 external-libraries。下列命令在飞桨专业开发终端执行，PACKAGE_ROOT 指向本实验包根目录。

## 0. 同步脚本

将仓库 adhoc_jobs/v100_cuda_autotune 同步到 /home/aistudio/v100_cuda_autotune 后执行：

```bash
cd /home/aistudio/v100_cuda_autotune
export PACKAGE_ROOT="$(pwd)"
export PYTHONPATH="/home/aistudio/external-libraries:$PYTHONPATH"
export PATH="/home/aistudio/external-libraries/bin:$PATH"
export PYTHONNOUSERSITE=1
sed -i 's/\r$//' configs/*.env scripts/**/*.sh 2>/dev/null || true
chmod +x scripts/**/*.sh
```

## 1. 起服与冒烟

```bash
bash scripts/setup/env_check.sh | tee results/env/env_snapshot.txt
bash scripts/bench/serve_baseline.sh 2>&1 | tee results/logs/serve_qwen3_8b_fp16.log
```

另一终端等待健康检查：

```bash
until curl -sf http://127.0.0.1:8000/health >/dev/null; do sleep 2; done
curl -sS http://127.0.0.1:8000/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen3-8b","prompt":"test","max_tokens":8,"temperature":0}' \
  | tee results/logs/smoke_qwen3_8b_fp16.json
```

## 2. FP16 流式压测五档

服务保持运行，新开终端：

```bash
cd /home/aistudio/v100_cuda_autotune
export PACKAGE_ROOT="$(pwd)"
export PYTHONPATH="/home/aistudio/external-libraries:$PYTHONPATH"
export PATH="/home/aistudio/external-libraries/bin:$PATH"
bash scripts/bench/run_fp16_suite.sh
```

产物为 results/perf 下 closed_c4、c8、c16 与 open_r2、open_r4 共五个 JSON，以及 results/tables/results_fp16.tsv。

## 3. 回传与本机对比

将 results 目录同步回本仓库后，在开发机执行：

```bash
python adhoc_jobs/v100_cuda_autotune/scripts/bench/compare_a10_v100.py \
  --v100-perf adhoc_jobs/v100_cuda_autotune/results/perf \
  --out adhoc_jobs/v100_cuda_autotune/results/tables/compare_a10_v100.tsv
```

## 5. AWQ W4 全流程

若 vLLM import 报 huggingface-hub 2.x 与 transformers 不兼容，先拉回 pin：

```bash
bash scripts/setup/pin_hf_deps.sh
```

下载与一键探测：

```bash
bash scripts/setup/download_model_awq.sh
bash scripts/setup/verify_model_awq.sh
bash scripts/bench/run_awq_phase.sh
```

若终端提示 Branch B，终端 1 起服：

```bash
bash scripts/bench/serve_awq.sh
```

终端 2 待 health 后压测全套：

```bash
export PACKAGE_ROOT="$(pwd)"
export PYTHONPATH="/home/aistudio/external-libraries:$PYTHONPATH"
export PATH="/home/aistudio/external-libraries/bin:$PATH"
bash scripts/bench/run_quant_suite.sh
```

若提示 Branch A，保留 `results/logs/quant_awq_probe_*.log`，按 docs/QUANT_DECISION.md 选 Volta fork 或记 N/A。

回传 results 后在本机：

```bash
python adhoc_jobs/v100_cuda_autotune/scripts/bench/compare_a10_v100_quant.py \
  --v100-perf adhoc_jobs/v100_cuda_autotune/results/perf \
  --out adhoc_jobs/v100_cuda_autotune/results/tables/compare_a10_v100_quant.tsv
```

并更新 docs/SESSION_LOG_20261225_AWQ.md 中「待回传」单元格。

## 6. 8B FP16 开环签收二分

8B FP16 服务 `/health` 正常时：

```bash
bash scripts/bench/run_fp16_open_sla.sh
```

按脚本末尾提示可再跑 `probe_175` 或 `probe_125`。产物 `results/tables/results_fp16_sla.tsv`。

## 7. Qwen3-14B FP16 边界

```bash
bash scripts/setup/download_model_14b.sh
bash scripts/bench/probe_14b_boundary.sh
```

证据见 docs/SESSION_LOG_20261225_FP16_14B.md。