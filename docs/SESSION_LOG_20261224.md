# 飞桨 V100 32G 实测复盘 2026-12-24

> 在百度飞桨 AI Studio 完成 Qwen3-8B FP16 起服、Volta 依赖锁定、流式压测五档与 A10 同口径 cross-check。闭环 c4 与 c8 goodput 略高于 A10 BF16；闭环 c16 与开环 4.0 req/s 下 goodput 明显落后。AWQ 与质量门禁未跑。

## 实例与环境

| 项 | 值 |
| --- | --- |
| 平台 | 百度飞桨 AI Studio 专业开发，无 sudo |
| GPU 与显存 | Tesla V100-SXM2-32GB，32768 MiB 标称 |
| 架构 | Volta sm_70 |
| 驱动与 CUDA | Driver 570.148.08，CUDA 12.8 |
| Python | 3.10，conda 环境 python35-paddle120-env |
| 推理框架 | vLLM 0.8.5，VLLM_USE_V1=0，enforce-eager |
| PyTorch | 2.6.0+cu124 |
| 锁版本依赖 | transformers 4.51.3，tokenizers 0.21.4，huggingface-hub 0.30.2 |
| 模型路径 | /home/aistudio/models/Qwen3-8B |
| gpu_memory_utilization | 0.90 |
| 环境快照 | results/env/env_snapshot.txt |

## KV 显存拆分

| 项 | 值 | 证据 |
| --- | --- | --- |
| 权重加载 | 15.27 GiB | results/logs/serve_qwen3_8b_fp16.log |
| 可用 KV 缓存 | 11.79 GiB | 同上 |
| vLLM 请求显存预算 | 28.56 GiB | 31.73 GiB 可见显存 × 0.90 |
| nvidia-smi 整卡快照 | 28162 MiB / 32768 MiB | results/env/nvidia_smi_loaded.txt |

nvidia-smi 为驱动视角整卡占用，不与上表 KV 行相加对照。

## 评测面与协议

| 类别 | 设置 | 对应脚本或文件 |
| --- | --- | --- |
| 性能压测 | benchmark_serving，random 512 输入 / 256 输出，seed 42，/v1/completions | configs/frozen_bench.env，scripts/bench/run_bench.sh |
| goodput 红线 | TTFT P99 ≤ 2000 ms，TPOT P99 ≤ 80 ms | --goodput ttft:2000 tpot:80 |
| 契约冒烟 | /v1/completions 短 prompt，max_tokens 64 | results/logs/smoke_qwen3_8b_fp16.json |
| A10 开环对照 | 2.0 req/s 用 sla_r2p0.json，4.0 req/s 用 r0_baseline.json | compare_a10_v100.py |

## 核心账本汇总

### 闭环吞吐

| 并发档位 | V100 输出吞吐 | V100 goodput | TTFT P99 | TPOT P99 | 证据文件 |
| --- | --- | --- | --- | --- | --- |
| 4 | 109.68 tok/s | 0.428 req/s | 507.6 ms | 41.1 ms | results/perf/closed_c4.json |
| 8 | 191.35 tok/s | 0.747 req/s | 934.1 ms | 42.2 ms | results/perf/closed_c8.json |
| 16 | 152.77 tok/s | 0.358 req/s | 49973.0 ms | 68.6 ms | results/perf/closed_c16.json |

### 开环与 A10 同到达率

| 到达率 | A10 证据文件 | A10 goodput | V100 goodput | V100 输出吞吐 | V100 TPOT P99 |
| --- | --- | --- | --- | --- | --- |
| 2.0 req/s | sla_r2p0.json | 1.641 req/s | 1.384 req/s | 448.42 tok/s | 84.5 ms |
| 4.0 req/s | r0_baseline.json | 0.645 req/s | 0.117 req/s | 597.93 tok/s | 120.2 ms |

开环仅扫 2.0 与 4.0 req/s 两档，未做 A10 式 1.0 至 3.0 req/s 签收二分。

### 非流式初测

bench_simple.py 输出在 results/perf/qwen3_8b_fp16_*.json。仅总吞吐与端到端延迟，无 TTFT、TPOT、goodput。汇总见 results/tables/compare_a10_v100_simple.tsv。

## 问题与处理

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| ModuleNotFoundError: No module named torch | 飞桨镜像默认无 PyTorch | external-libraries 安装 vllm 0.8.5 |
| pip 报错 user 与 target 冲突 | 默认 --user | PIP_USER=0 |
| 模型分片下载超时 | 网络抖动 | 分片重试，hf-mirror 补全 |
| Qwen2Tokenizer 属性错误 | transformers 过新 | pin transformers 4.51.3 |
| tokenizers 版本冲突 | 降级残留 | pin tokenizers 0.21.4 |
| vllm 命令不存在 | bin 未入 PATH | export PATH |
| No module named vllm.benchmarks | 0.8.5 wheel 未打包 bench | 拉取 v0.8.5 benchmarks 四文件 |
| results_fp16 goodput 全 0 | JSON 键名 request_goodput: | vllm_bench_json.py |

## 产物索引

| 类别 | 路径 |
| --- | --- |
| 流式压测 JSON | results/perf/closed_c*.json，open_r*.json |
| 账本 TSV | results/tables/results_fp16.tsv，compare_a10_v100.tsv |
| 起服与压测日志 | results/logs/serve_qwen3_8b_fp16.log，run_bench_*.log |