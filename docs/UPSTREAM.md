# 代码来源与项目改动

QueryForge 基于 [Rec-R1 固定版本](https://github.com/linjc16/Rec-R1/tree/7473e31d256aa553c21b30e5c01155b381751577) 的 Amazon-C4 稀疏检索任务构建，保留其使用的 [verl](https://github.com/volcengine/verl) 训练代码。检索反馈训练的原始方法见 [Rec-R1 论文](https://arxiv.org/abs/2503.24289)。本仓库保留 [Apache-2.0 许可证](../LICENSE)和源文件中的版权声明。

## 沿用的设计

- [提示词](../rec_r1/prompting.py)中的 `PROMPT` 和 `make_prefix` 来自上游 `sparse/subset_data.py`。解析时要求完整的 `think` 和 `answer` 标签，以及含非空 `query` 字段的 JSON。
- BM25 使用 `k1=1.2`、`b=0.75`，以 `(contents:{query})` 构建批量检索请求。保留 Pyserini 默认的文本处理方式。
- 训练采用 GRPO 组内优势、vLLM 采样、FSDP 更新和单目标检索奖励。训练截断深度为 1,000，离线报告 NDCG、Recall 和 MRR 的截断深度为 100。
- 查询文件来自上述固定提交，原始数据与模型权重由使用者从各自发布源获取。

## 本项目实现

| 位置 | 改动 |
| :-- | :-- |
| [任务入口](../run.py) · [数据处理](../rec_r1/prepare.py) | 将检查、数据划分、建索引、生成、评估与训练串成一套命令。用 tokenizer 在导出阶段检查提示长度，目标商品只进入奖励标签。 |
| [检索](../rec_r1/retrieval.py) · [奖励](../rec_r1/reward.py) · [评估](../rec_r1/evaluate.py) | 训练与评估共用检索和排名代码。逐条保存结果，缺失或无效预测计零，基础设施异常直接抛出。 |
| [训练器](../verl/trainer/ppo/ray_trainer.py) · [FSDP 工作进程](../verl/workers/fsdp_workers.py) | 按完成的更新次数计步。新增按进程保存训练状态、采样游标、完整性校验以及续训时的参考模型隔离。 |
| [Actor](../verl/workers/actor/dp_actor.py) · [数值测试](../checks/smoke_kl.py) | 在最小化的策略损失中加入正向 KL 惩罚。以零优势构造单步优化实验，验证更新后策略朝参考分布靠近。 |
| [训练主入口](../verl/trainer/main_ppo.py) · [奖励适配](../verl/utils/reward_score/amazon_c4.py) | 将奖励分发聚焦到 Amazon-C4 稀疏检索，保留框架导入接口。 |
| [安装入口](../setup.py) · [环境脚本](../scripts/) | 将数据检查与 CUDA 依赖安装分开，固定关键版本并校验第三方下载内容。 |

## 查询划分

| 文件 | 用途 | 完整条数 | 本次实验 |
| :-- | :-- | --: | :-- |
| `test_subset/others.json` 前段 | 训练 | 18,501 | 抽取 2,000 条作为训练池 |
| `test_subset/others.json` 末段 | 验证 | 1,000 | 抽取 200 条作对照 |
| `subset/Video_Games/test.json` | 独立测试 | 150 | 留出 |
| `subset/Baby/test.json` | 独立测试 | 247 | 留出 |
| `subset/Office/test.json` | 独立测试 | 577 | 留出 |
| `subset/Sports/test.json` | 独立测试 | 748 | 留出 |

本项目将四个测试域与验证集分开。Baby 中有一对记录的查询文本与目标商品相同，但 qid 不同，保留原始记录并用独立的 `sample_id` 标识。训练池大小与实际访问的不同查询数是两个统计口径，详见[运行记录说明](REPRODUCE.md)。

[返回 QueryForge](../README.md)
