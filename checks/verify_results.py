"""Recalculate the published GRPO validation scores with Python's standard library."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rec_r1.common import ROOT, keyed_rows, sha256
from rec_r1.evaluate import summarize

RESULTS = ROOT / "results/grpo-250"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scored_rank(row, k):
    rank, error = row["rank"], row["error"]
    if rank is not None:
        require(type(rank) is int and 1 <= rank <= k and error is None,
                f"Invalid rank or conflicting error for {row['sample_id']}")
    return {
        "ndcg": 1 / math.log2(rank + 1) if rank else 0.0,
        "mrr": 1 / rank if rank else 0.0,
        "recall": float(rank is not None),
        "error": error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, help="Also match a prepared validation JSONL")
    args = parser.parse_args()
    report = json.loads((RESULTS / "comparison.json").read_text())
    settings = json.loads((RESULTS / "evaluation.json").read_text())
    path = RESULTS / "ranks.jsonl"
    require(sha256(path) == settings["ranks_sha256"], "Published rank file changed")
    rows = keyed_rows(path)
    n, k = len(rows), settings["k"]
    require(n == settings["validation_queries"] == report["validation_queries"] == 200,
            "Unexpected validation set size")
    require(settings["query_sha256"] == report["query_sha256"], "Query hashes disagree")
    if args.queries:
        require(sha256(args.queries) == settings["query_sha256"], "Different validation data")
        require([r["sample_id"] for r in rows] == [r["sample_id"] for r in keyed_rows(args.queries)],
                "Validation IDs or ordering changed")
        print("Validation file SHA-256 and sample order match.")

    scores = summarize([scored_rank(row, k) for row in rows], k)
    errors = Counter(row["error"] for row in rows if row["error"] is not None)
    require(errors == report["trained_errors"] and sum(errors.values()) == report["trained_invalid_queries"],
            "Invalid prediction counts disagree")
    base = report["untrained_qwen"]
    require(base["queries"] == report["raw_query"]["queries"] == n, "Baseline sample count changed")
    for key in (f"NDCG@{k}", f"Recall@{k}", f"MRR@{k}", "valid_query_rate"):
        score = scores[key]
        delta = score - base[key]
        for actual, expected in (
            (score, report["grpo_250"][key]),
            (delta, report["absolute_change_vs_untrained"][key]),
            (100 * delta / base[key], report["relative_change_percent_vs_untrained"][key]),
        ):
            require(math.isclose(actual, expected, abs_tol=1e-12), f"{key} mismatch")
        print(f"{key:>16}   {score:.6f}   (base {base[key]:.6f})")

    # Only aggregate paired counts and baseline scores were archived.
    pairs = report["paired_recall_outcomes"]
    both = pairs["baseline_hit/trained_hit"]
    gained = pairs["baseline_miss/trained_hit"]
    lost = pairs["baseline_hit/trained_miss"]
    require(sum(pairs.values()) == n and both + lost == report["baseline_hit_queries"]
            and both + gained == report["trained_hit_queries"]
            and (both + lost) / n == base[f"Recall@{k}"]
            and (both + gained) / n == scores[f"Recall@{k}"], "Inconsistent hit totals")
    print(f"Verified {n} GRPO ranks. Archived baseline and paired totals are consistent.")
    print(f"Top-{k} hits: {both + lost} -> {both + gained}  (+{gained} gained, -{lost} lost)")
    print(f"Relative NDCG lift: {report['relative_change_percent_vs_untrained'][f'NDCG@{k}']:+.1f}%")


if __name__ == "__main__":
    main()
