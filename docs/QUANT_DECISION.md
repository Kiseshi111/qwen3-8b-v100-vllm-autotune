# V100 量化路线决策

> stock vLLM 0.8.5 在 sm_70 上不宜假设可与 A10 相同方式加载 Qwen3-8B-AWQ。先跑探测脚本留证，再选 Volta fork 或改测 14B FP16；压测仅在与 A10 同口径 JSON 产出后横向比 goodput。

## 当前状态

| 项 | 状态 | 说明 |
| --- | --- | --- |
| AWQ 权重 | 已完成 | verify_model_awq.sh，shard_count=2 |
| stock 探测 | Branch A 已结案 | VERDICT=stock_awq_unsupported_on_sm70 |
| 量化压测 | stock 路径跳过 | vLLM 0.8.5 报 Minimum capability 75，Current 70 |
| 公开量化对照 | N/A sm70 stock vLLM | 除非路线 2a Volta fork 压测成功 |

2026-12-25 探测原文：`The quantization method awq is not supported for the current GPU. Minimum capability: 75. Current capability: 70.` 证据日志 `results/logs/quant_awq_probe_20261225_103228.log` 量级命名。

上机逐步命令见 docs/FEIJIANG_EXECUTE.md 第 5 节；复盘骨架见 docs/SESSION_LOG_20261225_AWQ.md。

## 决策表

| 步骤 | 动作 | 通过标准 |
| --- | --- | --- |
| 1 | bash scripts/setup/download_model_awq.sh | verify_model_awq.sh 退出 0 |
| 2 | bash scripts/bench/serve_quant_probe.sh | 日志含 capability 75 则记 stock AWQ 不可行 |
| 2a | 安装 Volta fork 后 bash scripts/bench/serve_awq.sh 与 run_quant_suite.sh | health 200 且产出 perf JSON |
| 2b | 下载 Qwen3-14B FP16，max_model_len 降至 2048 起服 | 记录 OOM 或可运行 |

## 与 A10 对齐说明

A10 量化签收见 adhoc_jobs/a10_cuda_autotune/results/perf/quant_awq_r3p0.json 至 quant_awq_r5p0.json。V100 仅在路线 2a 或 stock 探测 VERDICT=stock_awq_started 成功后，用 compare_a10_v100_quant.py 写 compare_a10_v100_quant.tsv；否则公开材料量化行写 N/A sm70 stock vLLM。

## 记录落点

| 文件 | 内容 |
| --- | --- |
| results/logs/quant_awq_probe_*.log | stock 探测原文与 VERDICT |
| results/logs/serve_qwen3_8b_awq_*.log | AWQ 起服与 KV 拆分 |
| results/tables/results_quant.tsv | ingest_perf_to_tsv.py |
| results/tables/compare_a10_v100_quant.tsv | compare_a10_v100_quant.py |
| docs/SESSION_LOG_20261225_AWQ.md | 人读结论与待回传表 |