"""Stream product metadata into Lucene JSONL, then build the BM25 index."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from .common import CORPUS, INDEX, ROOT, read_jsonl, sha256, write_json


def convert(corpus, output, *, skip_empty_metadata=False, stats=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".jsonl.tmp")
    count, skipped, ids = 0, 0, set()
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for number, row in enumerate(read_jsonl(corpus), 1):
                item_id, text = row.get("item_id"), row.get("metadata")
                if not isinstance(item_id, str) or not item_id.strip():
                    raise ValueError(f"Missing/non-string item_id at record {number}")
                if item_id in ids:
                    raise ValueError(f"Duplicate item_id: {item_id}")
                ids.add(item_id)
                if skip_empty_metadata and isinstance(text, str) and not text.strip():
                    skipped += 1
                    continue
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Missing/empty metadata for {item_id}")
                handle.write(json.dumps({"id": item_id, "contents": text.strip()},
                                        ensure_ascii=False) + "\n")
                count += 1
                if count % 100000 == 0:
                    print(f"Converted {count:,} products", flush=True)
        if not count:
            raise ValueError("Empty product corpus")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    if stats is not None:
        stats.update(input_records=count + skipped, skipped_empty_metadata=skipped)
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--docs", type=Path, default=ROOT / "database/amazon_c4/jsonl_docs")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--convert-only", action="store_true")
    parser.add_argument("--skip-empty-metadata", action="store_true",
                        help="Skip blank metadata strings in the published Amazon-C4 corpus")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not args.corpus.is_file():
        parser.error(f"Missing corpus: {args.corpus}; see data/amazon_c4/raw/README.md")
    if args.index.exists() and any(args.index.iterdir()) and not args.convert_only:
        parser.error("Index is not empty; choose a new --index to avoid mixing corpora")
    if args.docs.exists() and any(args.docs.iterdir()):
        parser.error("Document directory is not empty; choose a new --docs")
    stats = {}
    count = convert(args.corpus, args.docs / "amazon_c4_metadata.jsonl",
                    skip_empty_metadata=args.skip_empty_metadata, stats=stats)
    print(f"Skipped {stats['skipped_empty_metadata']:,} blank metadata records")
    metadata = {**stats, "products": count, "corpus_sha256": sha256(args.corpus),
                "bm25_k1": 1.2, "bm25_b": 0.75,
                "query_construction": "(contents:{query})",
                "docs": str(args.docs.resolve())}
    if args.convert_only:
        write_json(args.docs.parent / "conversion_manifest.json", metadata)
        print(f"Conversion complete: {count:,} products; no index built")
        return
    command = [sys.executable, "-m", "pyserini.index.lucene", "-collection", "JsonCollection",
               "-input", str(args.docs.resolve()), "-index", str(args.index.resolve()),
               "-generator", "DefaultLuceneDocumentGenerator", "-threads", str(args.threads),
               "-storePositions", "-storeDocvectors", "-storeRaw"]
    subprocess.run(command, check=True, cwd=ROOT)
    import importlib.metadata
    metadata["pyserini_version"] = importlib.metadata.version("pyserini")
    write_json(args.index.parent / "index_manifest.json", metadata)
    print(f"Index built: {count:,} products at {args.index.resolve()}")
