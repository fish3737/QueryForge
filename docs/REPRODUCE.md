# 从一条排名记录到双卡训练

以下命令在仓库根目录执行。只想验证 README 中的数字，可以在第一节结束。完整训练需要 Linux、两张可见的 CUDA GPU、商品语料和模型权重。

## 1. 离线复算

```bash
python3 checks/verify_results.py
```

脚本只依赖 Python 标准库。[排名记录](../results/grpo-250/ranks.jsonl)每行包含样本编号、目标商品名次和解析错误类型。每条查询只有一个目标商品。名次在前 100 时，Recall 计 1，MRR 计 `1/r`，NDCG 计 `1/log2(r+1)`。没有命中或解析失败时三项均为 0。所有分数都除以 200。

应得到 NDCG@100 为 `0.093701`、Recall@100 为 `0.300000`、MRR@100 为 `0.047568`。其中 3 条回复格式错误，仍计入分母。两组基线只有[汇总记录](../results/grpo-250/comparison.json)，核验脚本检查相对增幅与配对命中数是否自洽。若需要基线的逐条排名，可按第 4 节重新生成。

## 2. 准备并核对查询

需要 Python 3.10+、curl 和网络。脚本从固定的 Rec-R1 提交下载五份 JSON 并逐个核对 SHA-256。遇到内容不符的已有文件会停止。

```bash
python3 scripts/fetch_queries.py
python3 run.py check
python3 checks/smoke_core.py
python3 run.py prepare --train-limit 2000 --val-limit 200 --seed 42 --out data/processed/preview
python3 checks/verify_results.py --queries data/processed/preview/val.jsonl
```

先划分再采样。`others.json` 前 18,501 条是训练候选池，最后 1,000 条是验证候选池。两个池分别以种子 42 打乱后取前 2,000 和 200 条。四个领域的 1,722 条测试查询单独导出。最后一条命令还会验证查询文件哈希和样本顺序。`preview` 目录仅用于检查，训练数据另存到 `core`。

预览完整训练参数无需下载模型或打开索引。

```bash
python3 run.py train --gpus 2 --tp 2 --batch-size 4 --rollouts 4 --steps 250 \
  --save-every 25 --keep-checkpoints 1 --run-dir outputs/grpo-250 --dry-run
```

## 3. 安装训练环境并建索引

本次实验使用 **2 × NVIDIA L40**、Linux x86_64、CUDA 12.1、Python 3.10 和 Java 21。安装脚本需要 Bash、Conda、curl 和 sha256sum。先完成第 2 节的查询下载，再在支持 CUDA 的环境中执行。

```bash
bash scripts/setup-base.sh
bash scripts/setup-training.sh
bash scripts/setup-flash-attn.sh
source ./activate.sh
python checks/smoke_retrieval.py
python checks/smoke_resume.py
```

- `setup-base.sh` 将环境装到项目内的 `.conda/envs/rec-r1`。如果 Conda 不在 PATH 中，可用 `REC_R1_CONDA_SH` 指定 `etc/profile.d/conda.sh` 的绝对路径。
- `setup-training.sh` 安装 PyTorch 2.4.0、vLLM 0.6.3、Transformers 4.46.3 等依赖并运行 KL 回归测试。[Pyserini 兼容脚本](../scripts/patch-pyserini-wheel.py)校验原始 wheel 后将依赖名改为 `faiss-cpu`，保留原始 Python 与 JAR 内容。
- FlashAttention 2.6.3 默认使用与上述环境匹配的预编译 wheel。其他架构需准备对应工具链，可在计算节点执行 `REC_R1_BUILD_FLASH_ATTN=1 bash scripts/setup-flash-attn.sh`。
- 重新打开终端后，在项目根目录执行 `source ./activate.sh`。如果工作路径过长，可在激活之前用 `export REC_R1_RAY_TMPDIR="$(mktemp -d /tmp/qf.XXXXXXXX)"` 为 Ray 设置当前用户独享的短路径。

按[商品文件说明](../data/amazon_c4/raw/README.md)准备原始 JSONL，再建立一次固定的 BM25 索引。转换和建索引需要独立的空目录。

```bash
python run.py check --require-corpus
python run.py index --skip-empty-metadata --threads 4
```

参考语料共有 1,058,417 条记录，跳过 3,281 条空字符串后保留 1,055,136 件商品。重复 ID、缺失字段和非字符串描述仍会使转换失败。索引清单写入 `database/amazon_c4/index_manifest.json`。三组实验均通过 Pyserini / Lucene 查询这个索引，BM25 参数为 `k1=1.2` 和 `b=0.75`。

下载 [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) 并生成训练用 Parquet。如果已有本地权重，可以直接把 `MODEL` 指向该目录并跳过下载命令。

```bash
export MODEL="$PWD/models/Qwen2.5-3B-Instruct"
python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-3B-Instruct", local_dir=os.environ["MODEL"])'
python run.py prepare --train-limit 2000 --val-limit 200 --seed 42 \
  --parquet --tokenizer "$MODEL" --max-prompt-tokens 1024
export VAL="$PWD/data/processed/core/val.jsonl"
python checks/verify_results.py --queries "$VAL"
```

## 4. 生成两个基线

显式传入 `--queries "$VAL"`。省略此参数时，生成和评估入口默认读取独立测试集。每组使用不同输出目录，避免覆盖。

```bash
python run.py evaluate --queries "$VAL" --k 100 --out outputs/raw/metrics.json
python run.py generate --model "$MODEL" --queries "$VAL" \
  --batch-size 2 --max-new-tokens 512 --out outputs/base/predictions.jsonl
python run.py evaluate --queries "$VAL" --k 100 \
  --predictions outputs/base/predictions.jsonl --out outputs/base/metrics.json
```

第一组直接将原始需求交给 BM25。第二组使用训练前的 Qwen 改写。模型推理采用 Transformers SDPA、贪心解码、1,024 个输入 token 上限和 512 个生成 token 上限。训练后的模型也使用这些设置。

## 5. 训练与断点恢复

在分配到两张 GPU 的同一节点中启动。每步抽取 4 条查询，每条用 vLLM 采样 4 次。250 步对应 4,000 条采样序列。学习率 `1e-6`，KL 系数 `0.001`，采样温度 `0.6`，`top_p=0.95`。具体参数见[训练入口](../rec_r1/train.py)。

```bash
export RAY_ADDRESS=local
export JAVA_TOOL_OPTIONS="-Xms512m -Xmx8g -XX:ActiveProcessorCount=8"
python run.py train --model "$MODEL" --gpus 2 --tp 2 --batch-size 4 \
  --rollouts 4 --steps 250 --save-every 25 --keep-checkpoints 1 \
  --run-dir outputs/grpo-250
```

首次调试可以把步数与保存间隔都设为 2，并改用独立目录 `outputs/smoke`。正式训练会保存启动配置、控制台日志和检查点。新的检查点通过分片和步数检查后，旧检查点才会按保留数量清理。保存时需要为新旧两份状态预留空间。

<details>
<summary>中断后从最近一次完整检查点继续</summary>

读取 `latest_checkpoint.json` 指向的记录。只加载自己生成且可信的训练状态。保持原始数据目录、模型、GPU 数、批大小和每组候选数不变。`--steps` 表示累计目标步数。

```bash
RECORD=$(python -c 'import json; print(json.load(open("outputs/grpo-250/checkpoints/latest_checkpoint.json"))["resume_record"])')
python run.py train --resume-record "$RECORD" --gpus 2 --tp 2 --batch-size 4 \
  --rollouts 4 --steps 250 --save-every 25 --keep-checkpoints 1 \
  --run-dir outputs/grpo-continued
```

仅在已完成步数小于 250 时使用。续训会读取原始参考模型并恢复各进程的优化器与调度器状态。续训后，第 6 节的模型路径也要换成 `outputs/grpo-continued` 下的新检查点。

</details>

## 6. 评估训练后模型

```bash
ACTOR="$PWD/outputs/grpo-250/checkpoints/actor/global_step_250"
python run.py generate --model "$ACTOR" --queries "$VAL" \
  --batch-size 2 --max-new-tokens 512 --out outputs/trained/predictions.jsonl
python run.py evaluate --queries "$VAL" --k 100 \
  --predictions outputs/trained/predictions.jsonl --out outputs/trained/metrics.json
```

比较 `raw`、`base` 和 `trained` 下的 `metrics.json` 之前，先确认三组查询 SHA-256、索引清单哈希和样本数相同。每组的 `metrics_queries.jsonl` 记录逐条排名，可用 `sample_id` 配对统计新增与丢失的命中。

**历史实验边界**　README 报告的是一次从第 72 步恢复、再训练 178 步的验证结果。第 72 步的旧检查点未保存完整数据顺序和 vLLM 采样随机状态。当前代码增加了这些状态的保存和恢复，重新训练可能得到不同数值。仓库提供[评估配置与源码哈希](../results/grpo-250/evaluation.json)和排名记录，模型权重与优化器状态需自行生成。
