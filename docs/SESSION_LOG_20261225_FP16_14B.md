# 飞桨 V100 32G FP16 签收二分与 14B 边界

> Qwen3-8B FP16 五档已完成；开环 2.0 req/s 的 TPOT P99 84.5 ms 超 80 ms 红线，签收上界低于 2.0 req/s。本页记录签收补扫命令与 14B 起服边界协议；open_r1p0 与 14B 日志待飞桨回传后补数字。

## 8B FP16 开环签收

协议与 A10 相同：TTFT P99 ≤ 2000 ms，TPOT P99 ≤ 80 ms，goodput 取 `request_goodput:`。

### 已有开环档位

| 到达率 | goodput | TTFT P99 | TPOT P99 | 判定 | 证据 |
| --- | --- | --- | --- | --- | --- |
| 2.0 req/s | 1.384 req/s | 308.9 ms | 84.5 ms | discard | results/perf/open_r2.json |
| 4.0 req/s | 0.117 req/s | 538.7 ms | 120.2 ms | discard | results/perf/open_r4.json |

2.0 req/s 已 discard，可靠签收须在 2.0 以下二分。账本见 results/tables/results_fp16_sla.tsv。

### 待补扫档位

飞桨在 8B FP16 服务 health 后执行：

```bash
bash scripts/bench/run_fp16_open_sla.sh
```

若 1.5 keep 且 2.0 discard，补跑 `bash scripts/bench/run_fp16_open_sla.sh probe_175`。若 1.5 discard，补跑 `probe_125`。

回传后本机：

```bash
python adhoc_jobs/v100_cuda_autotune/scripts/bench/summarize_fp16_sla.py \
  --perf-dir adhoc_jobs/v100_cuda_autotune/results/perf \
  --out adhoc_jobs/v100_cuda_autotune/results/tables/results_fp16_sla.tsv
```

`best_keep_req_rate` 输出即为 V100 FP16 红线内最高到达率；对应 goodput 取同档 JSON。

## Qwen3-14B FP16 边界

目标：记录在 gpu_memory_utilization=0.90、max_model_len=2048 下能否起服，不强求五档签收。

```bash
bash scripts/setup/download_model_14b.sh
bash scripts/bench/probe_14b_boundary.sh
```

成功时日志 `results/logs/serve_qwen3_14b_fp16.log` 含权重与 KV 行，压测单档 `results/perf/fp14_closed_c4.json`。失败时日志含 OOM 或 `VERDICT=fp14_serve_failed`。

## 产物索引

| 类别 | 路径 |
| --- | --- |
| 签收补扫 JSON | open_r1p0.json、open_r1p5.json 等 |
| 签收账本 | results/tables/results_fp16_sla.tsv |
| 14B 起服 | results/logs/serve_qwen3_14b_fp16.log |
| 14B 压测 | results/perf/fp14_closed_c4.json、results/tables/results_fp14_closed.tsv |