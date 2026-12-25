# 飞桨 V100 32G AWQ W4 上机日志 2026-12-25

> Tesla V100-SXM2-32GB、stock vLLM 0.8.5、Qwen3-8B-AWQ 权重已就绪；stock 探测结论为 Branch A，awq 量化要求 CC 7.5，V100 为 sm_70，未产出 quant_awq 压测 JSON。跨卡量化对比写 N/A sm70 stock vLLM，FP16 账本仍以 SESSION_LOG_20261224 为准。

## 实例与环境

| 项 | 值 |
| --- | --- |
| 平台 | 百度飞桨 AI Studio 专业开发 |
| GPU | Tesla V100-SXM2-32GB，Volta sm_70 |
| vLLM | 0.8.5，VLLM_USE_V1=0 |
| AWQ 权重路径 | /home/aistudio/models/Qwen3-8B-AWQ |
| served 名称 | qwen3-8b-awq |
| 环境快照 | results/env/env_snapshot.txt，回传后补 AWQ 起服行 |

## 评测面与协议

| 类别 | 设置 |
| --- | --- |
| 压测 | benchmark_serving，goodput TTFT P99 ≤ 2000 ms，TPOT P99 ≤ 80 ms |
| 闭环 | quant_awq_closed_c4、c8、c16 |
| 开环 | 2.0、3.0、4.0、4.5、5.0 req/s，文件名 quant_awq_r*p0.json |
| A10 对照 | adhoc_jobs/a10_cuda_autotune/results/perf/quant_awq_r3p0.json 等 |

## 探测与分支

| 步骤 | 命令 | 证据路径 | 结果 |
| --- | --- | --- | --- |
| 权重验收 | bash scripts/setup/verify_model_awq.sh | 终端 stdout | OK shard_count=2 |
| stock 探测 | bash scripts/bench/run_awq_phase.sh | quant_awq_probe_20261225_103228.log | VERDICT=stock_awq_unsupported_on_sm70 |
| 裁决 | Branch A | vLLM ValueError capability 75 vs 70 | 不进行 stock run_quant_suite |

公开材料量化行写 N/A sm70 stock vLLM；若装 Volta fork 并完成路线 2a，再补本节压测表与 results/perf/quant_awq_*.json。

## 核心账本汇总

回传 results/perf/quant_awq_*.json 后在本机执行：

```bash
python adhoc_jobs/v100_cuda_autotune/scripts/bench/ingest_perf_to_tsv.py \
  --perf-dir adhoc_jobs/v100_cuda_autotune/results/perf \
  --out adhoc_jobs/v100_cuda_autotune/results/tables/results_quant.tsv \
  --tag v100_awq_qwen3_8b \
  --only quant_awq_closed_c4.json quant_awq_closed_c8.json quant_awq_closed_c16.json \
  quant_awq_r2p0.json quant_awq_r3p0.json quant_awq_r4p0.json quant_awq_r4p5.json quant_awq_r5p0.json

python adhoc_jobs/v100_cuda_autotune/scripts/bench/compare_a10_v100_quant.py \
  --v100-perf adhoc_jobs/v100_cuda_autotune/results/perf \
  --out adhoc_jobs/v100_cuda_autotune/results/tables/compare_a10_v100_quant.tsv
```

### 开环与 A10 AWQ 对照

| 到达率 | A10 goodput | V100 goodput | A10 TPOT P99 | V100 TPOT P99 | 证据文件 |
| --- | --- | --- | --- | --- | --- |
| 3.0 req/s | 2.630 req/s | 待回传 | 38.4 ms | 待回传 | quant_awq_r3p0.json |
| 4.0 req/s | 3.143 req/s | 待回传 | 63.1 ms | 待回传 | quant_awq_r4p0.json |
| 4.5 req/s | 3.198 req/s | 待回传 | 77.9 ms | 待回传 | quant_awq_r4p5.json |
| 5.0 req/s | 2.878 req/s | 待回传 | 83.1 ms | 待回传 | quant_awq_r5p0.json |

A10 数字来自已入账 perf JSON；V100 列在压测回传后替换「待回传」。

## 问题与处理

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| huggingface-hub==2.x | ModelScope 等误升 hub | bash scripts/setup/pin_hf_deps.sh |
| libcuda / Failed to infer device type | 当前终端无 GPU | 换 V100 专业开发终端，先 nvidia-smi |
| capability 75 | stock AWQ 内核门槛 | fork 或记 N/A |
| goodput 全 0 | JSON 键 request_goodput: | vllm_bench_json.py |

## 产物索引

| 类别 | 路径 |
| --- | --- |
| 探测日志 | results/logs/quant_awq_probe_*.log |
| AWQ 起服 | results/logs/serve_qwen3_8b_awq_*.log |
| 压测 JSON | results/perf/quant_awq_*.json |
| 账本 | results/tables/results_quant.tsv，compare_a10_v100_quant.tsv |