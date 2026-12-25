# Qwen3-8B 单卡 V100 32G vLLM 调优与跨卡复现

> 飞桨 AI Studio、Tesla V100-SXM2-32GB、vLLM 0.8.5、Qwen3-8B，固定随机 512 输入与 256 输出，与 [a10_cuda_autotune](../a10_cuda_autotune/) 同评测面。闭环 c4 与 c8 上 FP16 输出吞吐 109.68 与 191.35 tok/s，略高于 A10 24G BF16，且 TTFT、TPOT 双达标；闭环 c16 与开环 4.0 req/s 下 goodput 远低于 A10 同档 BF16。V100 尚未跑 AWQ 签收扫描，可靠到达率不能照搬 A10 量化结论。

## 核心对比

同一套 `benchmark_serving` 负载，数据集 `random`，延迟红线 TTFT P99 ≤ 2000 ms 与 TPOT P99 ≤ 80 ms，goodput 按二者同时满足统计。对 A10 开环档位映射：2.0 req/s 用 `sla_r2p0.json`，4.0 req/s 用 `r0_baseline.json`，不用 `sla_r2p5.json`。

| 指标 | A10 BF16 闭环 c4 | V100 FP16 闭环 c4 | A10 BF16 开环 2.0 req/s | V100 FP16 开环 2.0 req/s |
| --- | --- | --- | --- | --- |
| 输出吞吐 | 101.47 tok/s | 109.68 tok/s | 420.03 tok/s | 448.42 tok/s |
| 达标吞吐 goodput | 0.396 req/s | 0.428 req/s | 1.641 req/s | 1.384 req/s |
| TTFT P99 | 531.7 ms | 507.6 ms | 489.1 ms | 308.9 ms |
| TPOT P99 | 38.9 ms | 41.1 ms | 60.9 ms | 84.5 ms |

A10 案例里对外强调的可靠到达率来自 AWQ W4 多点扫描，签收约 4.5 req/s；BF16 同负载签收约 2.5 req/s。V100 本轮仅 FP16，且开环只扫 2.0 与 4.0 req/s 两档。

## 闭环基线与同卡对账

拿到飞桨 V100 32G 后先锁 Volta 依赖与 FP16 起服，再跑闭环并发摸底。流式 JSON 在 `results/perf/closed_c*.json`，账本见 `results/tables/compare_a10_v100.tsv`。

| 并发档位 | A10 输出吞吐 | V100 输出吞吐 | A10 goodput | V100 goodput | V100 TTFT P99 | V100 TPOT P99 |
| --- | --- | --- | --- | --- | --- | --- |
| closed 4 | 101.47 tok/s | 109.68 tok/s | 0.396 req/s | 0.428 req/s | 507.6 ms | 41.1 ms |
| closed 8 | 183.16 tok/s | 191.35 tok/s | 0.715 req/s | 0.747 req/s | 934.1 ms | 42.2 ms |
| closed 16 | 310.37 tok/s | 152.77 tok/s | 1.212 req/s | 0.358 req/s | 49973.0 ms | 68.6 ms |

低并发 4 与 8 与 A10 同档对齐；16 并发时 V100 在 V0 引擎与 eager 模式下出现排队尖峰，goodput 反低于 8 并发。

非流式初测脚本 `bench_simple.py` 仅统计总吞吐与端到端延迟，无 TTFT、TPOT、goodput，JSON 文件名前缀 `qwen3_8b_fp16_*`，对照见 `results/tables/compare_a10_v100_simple.tsv`。

## 开环压力与延迟红线

V100 开环已测 2.0 与 4.0 req/s；2.0 req/s 的 TPOT P99 84.5 ms 超红线，签收上界低于 2.0 req/s。补扫脚本为 `run_fp16_open_sla.sh`，说明见 docs/SESSION_LOG_20261225_FP16_14B.md。

| 到达率 | A10 证据文件 | A10 输出吞吐 | V100 输出吞吐 | A10 goodput | V100 goodput | A10 TPOT P99 | V100 TPOT P99 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2.0 req/s | sla_r2p0.json | 420.03 tok/s | 448.42 tok/s | 1.641 req/s | 1.384 req/s | 60.9 ms | 84.5 ms |
| 4.0 req/s | r0_baseline.json | 472.08 tok/s | 597.93 tok/s | 0.645 req/s | 0.117 req/s | 100.4 ms | 120.2 ms |

2.0 req/s 下 V100 总吞吐更高，但 TPOT P99 已超 80 ms，goodput 低于 A10。4.0 req/s 下 A10 BF16 基线 TTFT P99 约 20 s、goodput 0.645；V100 总吞吐更高而 goodput 仅 0.117。

## 环境指纹与版本锁定

| 维度 | A10 24G 包 | V100 32G 包 |
| --- | --- | --- |
| 算力架构 | Ampere sm_86 | Volta sm_70 |
| 驱动与 CUDA | Driver 580，CUDA 13.0 | Driver 570.148.08，CUDA 12.8 |
| PyTorch 与 vLLM | cu130 栈，vLLM 0.27.1 | torch 2.6.0+cu124，vLLM 0.8.5 |
| 推理 dtype | bfloat16 | float16 |
| 引擎 | 默认 V1 | VLLM_USE_V1=0，enforce-eager |
| `gpu_memory_utilization` | 0.90 | 0.90 |

两包均在 `configs/frozen_bench.env` 冻结 `GPU_MEM_UTIL=0.90`。飞桨侧另 pin `transformers==4.51.3`、`tokenizers==0.21.4`、`huggingface-hub==0.30.2`，目录 `external-libraries`。

## KV 显存与起服拆分

与 A10「KV 显存瓶颈」一节同口径：数字来自 vLLM 起服日志，不是 `nvidia-smi` 表盘。

| 项 | A10 BF16 | V100 FP16 |
| --- | --- | --- |
| 权重加载 | 15.27 GiB | 15.27 GiB |
| 可用 KV 缓存 | 3.38 GiB | 11.79 GiB |
| vLLM 请求显存预算 | 20.07 GiB | 28.56 GiB |

`gpu_memory_utilization=0.90` 表示 vLLM 只使用可见显存的 90% 作为推理预算；A10 日志记为 Desired GPU memory utilization `(0.9, 20.07 GiB)`，V100 为 `31.73 GiB × 0.90 = 28.56 GiB`。预算内先占权重，余量划给 KV。

证据文件：A10 见 `results/logs/prep_manual_20261223.log` 中 `Available KV cache memory` 与 `gpu_worker` 行；V100 见 `results/logs/serve_qwen3_8b_fp16.log` 中 `model weights take` 与 `reserved for KV Cache` 行。

`nvidia-smi` 是驱动视角整卡已用/总量。V100 冒烟快照 28162 MiB / 32768 MiB 记在 `results/env/nvidia_smi_loaded.txt`，用于核对 OOM 风险，不与上表「可用 KV 缓存」相加对照。

## 工程排障记录

vLLM 0.8.5 的 pip wheel 不含 `benchmark_serving`，须从 v0.8.5 标签拉取 `benchmarks/*.py`；压测时 `--model` 与 `--tokenizer` 须指向本地 `/home/aistudio/models/Qwen3-8B`，勿用 served 别名以免访问 huggingface.co。

结果 JSON 中 goodput 键名为 `request_goodput:`，末尾带冒号；解析见 `scripts/bench/vllm_bench_json.py`。逐条报错与解法见 `docs/SESSION_LOG_20261224.md`。

## 关键结论

1. 同评测面下，V100 FP16 在闭环低并发不输 A10 BF16，高并发与高开环到达率下 goodput 明显更差。
2. 签收看 goodput 与 TTFT、TPOT 红线，不能单看 output_throughput；4.0 req/s 时 V100 总吞吐高于 A10 而 goodput 更低。
3. 与 A10 公平对比开环 4.0 req/s 时，应对照 `r0_baseline.json`，不是 `sla_r2p5.json`。
4. stock vLLM 0.8.5 在 sm_70 上 AWQ 待探测；未跑量化前不宜写「可靠到达率」对标 A10 的 4.5 req/s。

## AWQ W4 阶段

上机顺序已脚本化：`verify_model_awq.sh`、`run_awq_phase.sh`、`serve_awq.sh`、`run_quant_suite.sh`。飞桨逐步清单见 docs/FEIJIANG_EXECUTE.md 第 5 节；分支与证据路径见 docs/QUANT_DECISION.md。复盘表见 docs/SESSION_LOG_20261225_AWQ.md。

2026-12-25 stock 探测已结案：awq 要求 minimum capability 75，V100 为 70，无 quant_awq 压测 JSON。公开量化对照写 N/A sm70 stock vLLM；Volta fork 路线 2a 未在本轮执行。A10 AWQ 签收 4.5 req/s 不得横向套用到本卡 stock vLLM。

## 局限与后续

- 压测仍为 random 512/256 合成负载，未跑质量门禁与 GSM8K。
- FP16 签收补扫与 Qwen3-14B 边界脚本已就绪，待飞桨回传 open_r1p* 与 serve_qwen3_14b_fp16.log。
- Volta fork 装通后可补 AWQ 闭环与开环档位；目录上可补齐 `prompts/` 与 `results/quality/` 以对齐 A10 包。

## 复现操作

| 路径 | 职责 |
| --- | --- |
| `configs/frozen_bench.env` | 冻结评测面，加载前设置 `PACKAGE_ROOT` |
| `scripts/setup/` | 环境检查、Volta 依赖 pin、模型下载 |
| `scripts/bench/` | `run_fp16_suite.sh`、`run_fp16_open_sla.sh`、`summarize_fp16_sla.py`、`probe_14b_boundary.sh` 及 AWQ 相关脚本 |
| `scripts/eval/` | 质量脚本，复用自 A10，本轮未跑 |
| `scripts/pack/` | 回传打包 |
| `results/tables/` | `results_fp16.tsv`、`results_fp16_sla.tsv`、`results_quant.tsv`、`compare_a10_v100.tsv` |
| `results/perf/` | 流式 `closed_c*`、`open_r*` 与非流式 `qwen3_8b_fp16_*` |
| `results/env/`、`results/logs/` | 快照与起服、压测日志 |
| `docs/` | `SESSION_LOG_20261224.md`、`SESSION_LOG_20261225_AWQ.md`、`SESSION_LOG_20261225_FP16_14B.md`、`FEIJIANG_EXECUTE.md` |

飞桨专业开发终端最短路径：

```bash
cd /home/aistudio/v100_cuda_autotune
export PACKAGE_ROOT="$(pwd)"
export PYTHONPATH="/home/aistudio/external-libraries:$PYTHONPATH"
export PATH="/home/aistudio/external-libraries/bin:$PATH"
export PYTHONNOUSERSITE=1
sed -i 's/\r$//' configs/*.env scripts/**/*.sh 2>/dev/null || true
chmod +x scripts/**/*.sh

bash scripts/setup/env_check.sh | tee results/env/env_snapshot.txt
bash scripts/bench/serve_baseline.sh 2>&1 | tee results/logs/serve_qwen3_8b_fp16.log
```

另一终端：

```bash
export PACKAGE_ROOT="$(pwd)"
export PYTHONPATH="/home/aistudio/external-libraries:$PYTHONPATH"
export PATH="/home/aistudio/external-libraries/bin:$PATH"
until curl -sf http://127.0.0.1:8000/health >/dev/null; do sleep 2; done
bash scripts/bench/run_fp16_suite.sh
bash scripts/pack/pack_pull_all.sh
```

逐步清单、AWQ 探测与 FP16 签收补扫见 `docs/FEIJIANG_EXECUTE.md`。

## 公开引用

- Volta 部署约束：[vLLM production-stack V100 tutorial](https://github.com/vllm-project/production-stack/blob/main/tutorials/25-v100-legacy-gpu-deployment.md)
- sm_70 量化与 fork：[vllm-v100-2080ti-recipes Volta 说明](https://github.com/redlinedtm-jpg/vllm-v100-2080ti-recipes/blob/main/docs/volta-v100.md)
- A10 同评测面案例简述：[case_a10_qwen3_8b_brief.md](../../contexts/thought_review/case_a10_qwen3_8b_brief.md)
- 闭环低并发对账参照：[TrueFoundry vLLM benchmark](https://www.truefoundry.com/blog/vllm-benchmark)