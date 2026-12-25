# V100 实测复盘 YYYY-MM-DD

> 上机后复制本模板为 SESSION_LOG_YYYYMMDD.md。数字须与 results 一致，句式遵守 rules/skills/bestpractice_haodong_internal_docs.md 全仓库默认成文体例。

## 实例与环境

| 项 | 值 |
| --- | --- |
| 平台 | |
| GPU 与显存 | |
| 架构 | Volta sm_70 |
| 驱动与 CUDA | |
| Python | |
| 推理框架 | vLLM 版本，VLLM_USE_V1，enforce-eager |
| PyTorch | |
| 锁版本依赖 | |
| 模型路径 | |
| gpu_memory_utilization | 0.90 |
| 环境快照 | results/env/env_snapshot.txt |

## KV 显存拆分

| 项 | 值 | 证据 |
| --- | --- | --- |
| 权重加载 | GiB | results/logs/serve_*.log |
| 可用 KV 缓存 | GiB | 同上 |
| vLLM 请求显存预算 | GiB | 起服日志 Desired 或 worker 行 |
| nvidia-smi 整卡快照 | MiB / MiB | results/env/nvidia_smi_loaded.txt |

## 评测面与协议

| 类别 | 设置 | 对应脚本或文件 |
| --- | --- | --- |
| 性能压测 | random 512/256，seed 42 | configs/frozen_bench.env |
| goodput 红线 | TTFT P99，TPOT P99 | frozen_bench.env SLO |
| 契约冒烟 | | scripts/bench/smoke_test.py 或 curl 记录 |

## 核心账本汇总

### 闭环吞吐

| 并发档位 | 输出吞吐 | goodput | TTFT P99 | TPOT P99 | 证据文件 |
| --- | --- | --- | --- | --- | --- |
| 4 | | | | | results/perf/closed_c4.json |
| 8 | | | | | results/perf/closed_c8.json |
| 16 | | | | | results/perf/closed_c16.json |

### 开环签收

| 到达率 | goodput | 输出吞吐 | TTFT P99 | TPOT P99 | 判定 | 证据文件 |
| --- | --- | --- | --- | --- | --- | --- |
| | | | | | keep 或 discard | |

## 问题与处理

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| | | |

## 产物索引

| 类别 | 路径 |
| --- | --- |
| 压测 JSON | results/perf/ |
| 账本 TSV | results/tables/ |
| 日志 | results/logs/ |