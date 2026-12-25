# V100 16G 与 32G 操作手册

> 在 V100 上做与 A10 同构的第二案例时，先确认 Volta sm_70 约束，再按显存选模型规模与精度，最后走与 a10_cuda_autotune 相同的起服、冒烟、闭环、开环、质量抽样与账本流程。16G 与 32G 不共用同一套模型假设。

公开参考：[V100 legacy deployment](https://github.com/vllm-project/production-stack/blob/main/tutorials/25-v100-legacy-gpu-deployment.md)、[Volta sm_70 能力图](https://github.com/redlinedtm-jpg/vllm-v100-2080ti-recipes/blob/main/docs/volta-v100.md)。

## 一、Volta 硬约束检查

上机第一件事跑：

```bash
nvidia-smi
python3 -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
```

| 检查项 | 要求 | 常见失败 |
| --- | --- | --- |
| 架构列表含 sm_70 | 必须 | cu128 或 cu130 新 wheel 无 Volta，报 no kernel image |
| dtype | float16 或 half | 默认 bfloat16 启动即崩 |
| FlashAttention-2 | 不可用 | 需 XFormers 或 V0 后端 |
| vLLM 镜像或版本 | 建议 v0.8.5 或 Volta fork | latest 0.9+ 可能无 CC 7.0 内核 |
| V1 引擎 | VLLM_USE_V1=0 | V1 假设 CC 不小于 8.0 |
| CUDA Graph | 常需 enforce-eager | Volta 上 graph 不稳定 |
| stock vLLM 加 AWQ 或 GPTQ | min capability 75 | 需 fork 或 GPTQ 加 Marlin 专用构建 |

多卡 TP 时加 disable-custom-all-reduce。SM70 无 symmetric memory 路径，见社区 fork 文档。

## 二、16G 与 32G 模型选型矩阵

以下为推理 serving 粗算，实际以 nvidia-smi 权重占用与 health 后冒烟为准。上下文按 max_model_len=4096、512/256 压测面估算 KV 压力。

| 显存 | 推荐主案例 | FP16 单卡 | 量化或多卡 | 不推荐 |
| --- | --- | --- | --- | --- |
| V100 16G | Qwen2.5-7B 或 Qwen3-8B | 7B 权重约 14GiB 级，KV 余量极小，仅闭环低并发演示 | TP=2 两卡 FP16 7B，或 W4 加 Volta fork | 单卡 FP16 8B 开环 4 req/s 签收 |
| V100 32G | Qwen2.5-7B 或 Qwen3-8B | 7B 至 8B FP16 可留 KV，适合完整签收 | 14B FP16 偏紧；更大模型用 W4 加 fork 或 TP | 32B FP16 单卡 |

与 A10 案例对齐建议：

- 单卡 V100 32G：主案例可做 Qwen3-8B FP16 加量化对照；AWQ 需 fork，命令不能与 A10 逐字相同。
- 单卡 V100 16G：主案例改为 Qwen2.5-3B 至 7B 或双卡 TP=2 的 7B；文档写明硬件差异，不与 A10 数字硬比。

## 三、推荐引擎路线

按优先级选一条，写进 SESSION_LOG 环境指纹表。

| 路线 | 适用 | 命令要点 |
| --- | --- | --- |
| A. stock vLLM 0.8.5 加 FP16 | 7B 以内、32G 单卡或 16G 双卡 TP | dtype half，VLLM_USE_V1=0，enforce-eager |
| B. Volta fork 加 AWQ 或 GPTQ | 要与 A10 一样做 W4 签收 | 社区 vLLM 分支，按 fork README 装 wheel |
| C. llama.cpp 或 Ollama 对照 | fork 装不通时 | 只作容量与延迟参考，协议改为该栈 bench |

本仓库脚本默认来自 A10 包。路线 B 时改 serve_baseline.sh 的 dtype 与 quantization，并记录 fork 版本号。

## 四、标准流程

对齐 A10 包 docs/NEXT_ROUND.md。

```mermaid
flowchart TD
  env[环境指纹 sm_70 检查] --> dl[下载权重]
  dl --> serve[vllm serve FP16]
  serve --> smoke[smoke_test 等 health]
  smoke --> closed[闭环 c4 c8 c16]
  closed --> open[开环到达率扫描]
  open --> quant{量化路线可用?}
  quant -->|是| openQ[AWQ/GPTQ 再扫描]
  quant -->|否| qual[质量抽样]
  openQ --> qual
  qual --> pack[TSV JSON 日志 打包]
```

### 0. 准备

```bash
cd /path/to/adhoc_jobs
cp -r a10_cuda_autotune/scripts v100_cuda_autotune/
cd v100_cuda_autotune
cp configs/frozen_bench.env.example configs/frozen_bench.env
export PACKAGE_ROOT="$(pwd)"
sed -i 's/\r$//' configs/*.env scripts/**/*.sh 2>/dev/null || true
```

### 1. 依赖与模型

```bash
bash scripts/setup/install_deps_cuda.sh
bash scripts/setup/download_model.sh
```

Volta 上 install_deps_cuda.sh 常需改写为 vLLM 0.8.5 或 fork 安装；改写后记入 results/env/env_snapshot.txt。

### 2. 起服

```bash
pkill -9 -f "vllm serve" || true; sleep 2
DTYPE=half bash scripts/bench/serve_baseline.sh 2>&1 | tee results/logs/serve_fp16.log
until curl -sf http://127.0.0.1:8000/health >/dev/null; do sleep 2; done
python3 scripts/bench/smoke_test.py
```

serve_baseline.sh 默认 DTYPE=bfloat16；V100 须 export DTYPE=half 或改 frozen_bench.env。

### 3. 压测

health 通过后：

```bash
export PACKAGE_ROOT="$(pwd)"
bash scripts/bench/run_fp16_suite.sh
```

或逐条 run_bench.sh closed 4、8、16，以及 REQ_RATE=2 或 4 的 open。vLLM 0.8.5 上为 python3 benchmarks/benchmark_serving.py，字段与 A10 vllm bench serve 对齐。

解析用 ingest_perf_to_tsv.py 写 results/tables/results_fp16.tsv；跨卡对比用 compare_a10_v100.py。飞桨逐步清单见 FEIJIANG_EXECUTE.md。

### 4. 质量

时间紧时可只做 36 条门禁或 GSM8K limit=20 缩小版，公开案例中须声明缩减原因。

```bash
bash scripts/eval/run_quality_gate.sh bf16
```

### 5. 回传与公开

```bash
bash scripts/pack/pack_pull_all.sh
```

公开建议包含 docs/SESSION_LOG_*.md、results/tables/*.tsv、代表性 results/perf/*.json、脱敏 env_snapshot.txt。

## 五、验收清单

| 项 | 完成标准 |
| --- | --- |
| 环境 | env_snapshot.txt 含驱动、CUDA、torch arch、vLLM 版本 |
| 部署 | health 200，smoke 通过 |
| 测试 | 至少一组闭环加一组开环 JSON |
| 优化 | 记录 KV 与权重占用或 discard 的旋钮行 |
| 对外 | 填写 case_v100_brief_TEMPLATE.md |

## 六、风险与降级

| 现象 | 处理 |
| --- | --- |
| bfloat16 kernel 错误 | 改 half |
| quantization awq not supported capability 75 | 走 fork 或案例仅 FP16 加 TP |
| 压测全 0 | 未等 health，参见 A10 SESSION_LOG |
| 16G OOM 起服 | 换小模型或 TP=2 |

## 名词表

| 名词 | 说明 |
| --- | --- |
| sm_70 | Volta 计算能力，V100 |
| TP | Tensor Parallelism，权重切分到多卡 |
| V0 引擎 | vLLM 旧引擎，Volta 更可控 |