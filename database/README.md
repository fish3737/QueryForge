# 检索索引

从仓库根目录执行 `python run.py index --skip-empty-metadata` 后，以下内容保存在本地。

- `amazon_c4/jsonl_docs/amazon_c4_metadata.jsonl` 存储可检索商品。
- `amazon_c4/pyserini_index/` 存储 Lucene 索引。
- `amazon_c4/index_manifest.json` 记录语料哈希、商品数、跳过的记录数、BM25 参数和 Pyserini 版本。

三组实验共用同一个索引。详见[训练指南](../docs/REPRODUCE.md)。
