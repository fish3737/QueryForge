# <img src="docs/mark.svg" width="36" height="36" alt="" align="center"> QueryForge

**Retrieval-Guided Reinforcement Learning for E-Commerce Search**

用户常用一段话描述购物需求，商品标题却可能只包含几个关键词。QueryForge 用 **BM25 返回的目标商品排名** 训练 Qwen2.5-3B-Instruct，让模型学会将自然语言需求改写为商品搜索词。

> **一次真实改写** · [验证样本 506](results/grpo-250/ranks.jsonl#L75)<br>
> “想买个读数快、比老式款更好用的温度计。”（原需求意译）<br>
> 模型输出 `"fast-reading digital thermometer"`，目标商品在 105 万件商品中排到 **第 22 名**。

[实验记录](results/grpo-250/) · [训练指南](docs/REPRODUCE.md) · [奖励实现](rec_r1/reward.py) · [代码来源与改动](docs/UPSTREAM.md)

## 实验结果

在 Amazon-C4 的 **200 条验证查询** 上，经过 **250 步 GRPO** 训练的 Qwen 相比训练前，**NDCG@100 相对提升 78.5%**，**Recall@100 提升 13.5 个百分点**。

| 查询方式 | NDCG@100 ↑ | Recall@100 ↑ | MRR@100 ↑ | 命中数 |
| :-- | --: | --: | --: | --: |
| 原始查询 + BM25 | 0.0518 | 16.5% | 0.0263 | 33 / 200 |
| Qwen2.5-3B-Instruct 改写 | 0.0525 | 16.5% | 0.0266 | 33 / 200 |
| **Qwen + GRPO · 250 步** | **0.0937** | **30.0%** | **0.0476** | **60 / 200** |

直接让 Qwen 改写，命中总数与原始查询相同。加入检索反馈训练后，模型保留了训练前命中的 27 条，新增命中 33 条，丢失 6 条，**净增 27 条**。

三组共用同一份 BM25 索引。两组模型采用相同提示词和贪心解码，缺失或无效的输出按零分计入。四个独立测试域共 1,722 条查询，未参与上表统计。

## 如何让检索排名指导模型训练

![训练闭环示意图。Qwen 为每个需求生成四条候选查询，BM25 排名转换成奖励，GRPO 根据组内相对优势更新模型。](docs/reward-loop.svg)

1. **生成候选查询**　vLLM 为每条需求采样 4 个改写。模型只看到需求文本，目标商品 ID 仅供奖励函数使用。
2. **按检索排名打分**　固定 BM25 索引，在前 1,000 名中找到目标商品时，按排名 $r$ 给予 $0.1 + 1/\log_2(r+1)$ 的奖励。未命中得 0 分，格式错误得 −2 分。
3. **更新改写策略**　GRPO 对同一需求的 4 个奖励做组内标准化，提升高分改写的生成概率。使用 KL 惩罚约束策略偏移，在两张 NVIDIA L40 上通过 FSDP 全参数训练。

**为什么训练看前 1,000 名，评估只看前 100 名？** 假设一次改写把商品排到第 400 名。按 Top 100 打分，它和完全没找到商品的改写都得 0 分。采用 NDCG@1000 后，这次改写能拿到约 0.216 的训练奖励，GRPO 可以区分两者，缓解训练早期的奖励稀疏。最终评估仍只看前 100 名，且不计训练奖励中的额外加分。

## 从哪里读代码

| 工程问题 | 具体实现 |
| :-- | :-- |
| 训练奖励和离线指标如何对齐？ | [共享 BM25 检索器](rec_r1/retrieval.py)与[单目标排名指标](rec_r1/metrics.py)。索引或 Java 故障会中止训练，避免污染奖励。 |
| 多卡训练中断后如何恢复？ | [检查点管理](rec_r1/checkpointing.py)校验权重分片、各进程的优化器状态及步数，保存采样顺序和游标，续训时保持原始参考模型。 |
| 如何防止评估虚高？ | [划分与采样](rec_r1/prepare.py)检查跨集合的查询与商品对。按 [`sample_id` 评估](rec_r1/evaluate.py)，保留同文不同目标的样本和解析失败的预测。 |

## 本地核验

只需 Python 3.10+，无需 GPU、模型权重或商品索引。

```bash
git clone https://github.com/fish3737/QueryForge.git
cd QueryForge
python3 checks/verify_results.py
```

脚本从[逐条排名](results/grpo-250/ranks.jsonl)复算训练后的指标。两组基线仅保留[汇总数据和配对计数](results/grpo-250/comparison.json)，脚本据此核对增幅和命中数。要从原始查询重新跑三组实验，请查看[数据准备、建索引、训练与评估](docs/REPRODUCE.md)。

## 来源

QueryForge 基于 [Rec-R1](https://github.com/linjc16/Rec-R1) 和 [verl](https://github.com/volcengine/verl) 开发，聚焦 Amazon-C4 商品检索。上表来自本项目的 250 步实验。[上游版本与修改说明](docs/UPSTREAM.md) · [Apache-2.0](LICENSE)
