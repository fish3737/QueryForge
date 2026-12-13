"""Read-only inventory of downloaded queries and the optional product corpus."""
import argparse
import json
from pathlib import Path

from .common import CORPUS, DOMAINS, load_sources


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(CORPUS))
    parser.add_argument("--require-corpus", action="store_true")
    args = parser.parse_args(argv)
    rows, _ = load_sources()
    print("Original Amazon-C4 queries:")
    for domain, records in rows.items():
        print(f"  {domain}: {len(records)}")
    train = rows["others"][:-1000]
    val = rows["others"][-1000:]
    tests = [row for domain in DOMAINS for row in rows[domain]]
    key = lambda row: (row["query"], row["item_id"])
    train_keys, val_keys, test_keys = (set(map(key, r)) for r in (train, val, tests))
    overlaps = [len(train_keys & val_keys), len(train_keys & test_keys),
                len(val_keys & test_keys)]
    print(f"Full split: train={len(train)}, val={len(val)}, test={len(tests)}")
    print(f"Query/target pair overlaps (train-val, train-test, val-test): {overlaps}")
    if any(overlaps):
        raise ValueError("Overlapping split records")
    corpus = Path(args.corpus).expanduser()
    if not corpus.is_file():
        print(f"Product corpus: not downloaded yet ({corpus.name})")
        print("Code/query checks passed. See data/amazon_c4/raw/README.md for the corpus.")
        return 1 if args.require_corpus else 0
    with corpus.open(encoding="utf-8") as handle:
        first = json.loads(next(handle))
    if not isinstance(first.get("metadata"), str) or not first.get("item_id"):
        raise ValueError("Expected corpus records with item_id and metadata")
    print(f"Product corpus: present ({corpus.stat().st_size:,} bytes)")
    print("First record schema: OK (only first record inspected)")
    print("All code/query checks passed.")
