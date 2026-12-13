# 生成数据

`python run.py prepare` 默认生成 `core/train.jsonl`、`core/val.jsonl`、`core/test.jsonl` 和 `core/manifest.json`。JSONL 仅保留 `sample_id`、`qid`、`query`、`item_id`、`domain` 和 `split`。

传入 `--parquet` 和 `--tokenizer` 后，脚本会检查实际提示词的 token 数，再导出训练数据。提示词只使用查询文本，目标商品 ID 存在奖励标签中。不同样本规模应使用不同的 `--out` 目录。详见[训练指南](../../docs/REPRODUCE.md)。
