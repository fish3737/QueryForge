"""Evaluate raw queries or generated responses with the same fixed BM25."""
import argparse
from collections import defaultdict
from pathlib import Path

from .common import INDEX, PROCESSED, ROOT, keyed_rows, sha256, write_json, write_jsonl
from .metrics import ndcg_at_k, target_rank
from .prompting import parse_response
from .retrieval import BM25


def evaluate_rows(rows, searcher, predictions=None, k=100, threads=4, batch_size=64):
    scored = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        resolved = []
        for row in batch:
            if predictions is None:
                query, error = row["query"], None
            elif row["sample_id"] not in predictions:
                query, error = None, "missing_prediction"
            else:
                query, error = parse_response(predictions[row["sample_id"]].get("generated_text"))
            resolved.append((row, query, error))
        valid = [query for _, query, error in resolved if error is None]
        hits = iter(searcher.search_many(valid, k=k, threads=threads))
        for row, query, error in resolved:
            retrieved = next(hits) if error is None else []
            rank = target_rank(retrieved, row["item_id"], k)
            scored.append({
                "sample_id": row["sample_id"], "domain": row["domain"],
                "retrieval_query": query, "error": error, "rank": rank,
                "ndcg": ndcg_at_k(retrieved, row["item_id"], k),
                "recall": float(rank is not None),
                "mrr": 1.0 / rank if rank is not None else 0.0,
            })
    return scored


def summarize(scored, k):
    n = len(scored)
    return {
        "queries": n,
        f"NDCG@{k}": sum(row["ndcg"] for row in scored) / n,
        f"Recall@{k}": sum(row["recall"] for row in scored) / n,
        f"MRR@{k}": sum(row["mrr"] for row in scored) / n,
        "valid_query_rate": sum(row["error"] is None for row in scored) / n,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=PROCESSED / "test.jsonl")
    parser.add_argument("--predictions", type=Path, help="Omit for the raw-query baseline")
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/raw/metrics.json")
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0, help="Debug only; use 0 for reporting")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if min(args.k, args.threads, args.batch_size) < 1 or args.limit < 0:
        parser.error("k/threads/batch-size must be positive; limit must be non-negative")
    per_query = args.out.with_name(args.out.stem + "_queries.jsonl")
    if not args.overwrite and (args.out.exists() or per_query.exists()):
        parser.error("Output exists; choose a new --out or use --overwrite")
    rows = keyed_rows(args.queries)
    if args.limit:
        rows = rows[:args.limit]
    predictions = None
    if args.predictions:
        predictions = {row["sample_id"]: row for row in keyed_rows(args.predictions)}
    scored = evaluate_rows(rows, BM25(args.index), predictions, args.k, args.threads, args.batch_size)
    by_domain = defaultdict(list)
    for row in scored:
        by_domain[row["domain"]].append(row)
    result = {
        "mode": "raw_query" if predictions is None else "model_rewrite",
        "overall": summarize(scored, args.k),
        "by_domain": {domain: summarize(records, args.k) for domain, records in by_domain.items()},
        "query_sha256": sha256(args.queries),
        "prediction_sha256": sha256(args.predictions) if args.predictions else None,
        "index_path": str(args.index.resolve()),
        "bm25": {"k1": 1.2, "b": 0.75},
        "debug_limit": args.limit,
        "invalid_and_missing_predictions_count_as_zero": True,
    }
    index_manifest = args.index.parent / "index_manifest.json"
    if index_manifest.is_file():
        result["index_manifest_sha256"] = sha256(index_manifest)
    write_jsonl(per_query, scored)
    write_json(args.out, result)
    print(result["overall"])
    print("Metrics:", args.out.resolve())
