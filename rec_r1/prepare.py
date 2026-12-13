"""Create separate train/validation/held-out test files from original queries."""
import argparse
import random
from pathlib import Path

from .common import DOMAINS, PROCESSED, ROOT, load_sources, sha256, write_json, write_jsonl
from .prompting import make_prefix


def normalize(rows, split, domain):
    return [{
        "sample_id": f"{split}/{domain}/{i}",
        "qid": str(row["qid"]),
        "query": row["query"],
        "item_id": str(row["item_id"]),
        "domain": domain,#数据所属领域
        "split": split,#属于什么集
    } for i, row in enumerate(rows)]


def training_record(row, index):
    source = "amazon_c4"
    if row["domain"] != "others":
        source += "_" + row["domain"]
    return {
        "data_source": source + "_" + row["split"],
        "prompt": [{"role": "user", "content": make_prefix(row)}],
        "ability": "product_search",
        "reward_model": {"style": "rule", "ground_truth": {"target": row["item_id"]}},
        "extra_info": {"split": row["split"], "index": index,
                       "sample_id": row["sample_id"], "qid": row["qid"]},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROCESSED)
    parser.add_argument("--train-limit", type=int, default=0, help="0 = all training queries")
    parser.add_argument("--val-limit", type=int, default=0, help="0 = all 1000 validation queries")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--parquet", action="store_true", help="Also export token-checked verl data")
    parser.add_argument("--tokenizer", help="Local model directory or Hugging Face model name")
    parser.add_argument("--max-prompt-tokens", type=int, default=1024)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.train_limit < 0 or args.val_limit < 0:
        parser.error("Limits must be non-negative")
    if args.max_prompt_tokens < 1:
        parser.error("--max-prompt-tokens must be positive")
    if args.parquet and not args.tokenizer:
        parser.error("--parquet requires --tokenizer to check actual prompt token lengths")
    if args.out.exists() and any(args.out.iterdir()) and not args.overwrite:
        parser.error(f"Output is not empty: {args.out}; use a new --out or --overwrite")
    source, paths = load_sources()
    # Preserve the upstream split boundary BEFORE seeded sampling.
    train = normalize(source["others"][:-1000], "train", "others")
    val = normalize(source["others"][-1000:], "val", "others")
    random.Random(args.seed).shuffle(train)
    if args.train_limit:
        train = train[:args.train_limit]
    if args.val_limit:
        random.Random(args.seed).shuffle(val)
        val = val[:args.val_limit]
    test = [row for domain in DOMAINS
            for row in normalize(source[domain], "test", domain)]
    splits = {"train": train, "val": val, "test": test}
    pair_sets = [{(r["query"], r["item_id"]) for r in rows} for rows in splits.values()]
    if any(pair_sets[i] & pair_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("A query/target pair overlaps across splits")
    manifest = {
        "upstream_commit": "7473e31d256aa553c21b30e5c01155b381751577",
        "seed": args.seed,
        "split_rule": "others[:-1000] -> train; others[-1000:] -> val; four domains -> test",
        "counts": {split: len(rows) for split, rows in splits.items()},
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in paths.values()},
        "test_is_in_validation": False,
    }
    parquet_rows = None
    if args.parquet:
        import pandas as pd
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        parquet_rows = {split: [training_record(row, i) for i, row in enumerate(rows)]
                        for split, rows in splits.items()}
        maxima = {}
        for split, records in parquet_rows.items():
            lengths = [len(tokenizer.encode(r["prompt"][0]["content"], add_special_tokens=False))
                       for r in records]
            maxima[split] = max(lengths)
        if max(maxima.values()) > args.max_prompt_tokens:
            raise ValueError(f"Prompt lengths {maxima} exceed {args.max_prompt_tokens}; "
                             "increase --max-prompt-tokens and the training flag; no silent truncation")
        manifest.update(tokenizer=args.tokenizer, max_prompt_tokens=args.max_prompt_tokens,
                        observed_max_prompt_tokens=maxima)
    args.out.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        write_jsonl(args.out / f"{split}.jsonl", rows)
        if parquet_rows is not None:
            pd.DataFrame(parquet_rows[split]).to_parquet(args.out / f"{split}.parquet", index=False)
    manifest["jsonl_sha256"] = {split: sha256(args.out / f"{split}.jsonl") for split in splits}
    write_json(args.out / "manifest.json", manifest)
    print("Prepared:", manifest["counts"])
    print("Output:", args.out.resolve())
    print("Parquet:", "written; prompt tokens checked" if args.parquet else "not requested")
