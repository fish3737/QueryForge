# Amazon-C4 商品语料

从 [Rec-R1 提供的下载链接](https://drive.google.com/file/d/1duJhGbShZhQehVlDTF1W3lbwqxu8o1J7/view?usp=sharing) 获取 `sampled_item_metadata_1M.jsonl`，保存在仓库中的 `data/amazon_c4/raw/` 目录。原始数据和构建后的索引均在 Git 忽略清单内。

本次使用的文件 SHA-256 为 `c307b1017e0ff15a799e479a91ad59b55df91fd1b52bf1ea4dee01aed944cc74`。

完成[查询准备和环境安装](../../../docs/REPRODUCE.md)后，在仓库根目录运行以下命令。

```bash
python run.py check --require-corpus
python run.py index --skip-empty-metadata --threads 4
```

第一步检查查询划分和商品文件的首行。第二步逐行检查 `item_id` 和 `metadata`，跳过 3,281 条空白描述，保留 1,055,136 件商品。若仅需验证转换，在第二条命令后追加 `--convert-only --docs database/preview/docs`，避免占用正式建索引所需的空目录。
