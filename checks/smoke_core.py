"""Small CPU-only regression checks; no external services/models/index required."""
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rec_r1.common import load_sources, DOMAINS, write_jsonl
from rec_r1.evaluate import evaluate_rows, summarize
from rec_r1.index import convert
from rec_r1.metrics import ndcg_at_k, retrieval_reward
from rec_r1.prompting import make_prefix, parse_response
from rec_r1.reward import compute_score


def answer(query):
    import json
    return '<think>Find product keywords.</think><answer>' + json.dumps({"query": query}) + '</answer>'


class FixedSearch:
    def __init__(self, results):
        self.results = results
        self.cutoffs = []

    def search_many(self, queries, k=100, threads=4):
        self.cutoffs.append(k)
        return [list(self.results)[:k] for _ in queries]


class CoreChecks(unittest.TestCase):
    def test_reward_boundaries(self):
        self.assertEqual(retrieval_reward(["A"], "A", 100), 1.1)
        self.assertEqual(retrieval_reward(["B"], "A", 100), 0.0)
        self.assertEqual(retrieval_reward(["A"], "A", 100, format_valid=False), -2.0)
        results = ["X"] * 999 + ["A"]
        self.assertAlmostEqual(ndcg_at_k(results, "A", 1000), 1 / math.log2(1001))
        self.assertEqual(ndcg_at_k(results, "A", 100), 0.0)

    def test_invalid_response_does_not_open_index(self):
        for response in ("no tags", '<think>x</think><answer>[]</answer>',
                         '<think>x</think><answer>{"query":null}</answer>',
                         '<think>x</think><answer>{"query":" "}</answer>'):
            with patch("rec_r1.reward.get_reward_searcher") as searcher:
                self.assertEqual(compute_score(response, {"target": "A"}, "amazon_c4_train"), -2)
                searcher.assert_not_called()

    def test_train_and_validation_reward_cutoffs(self):
        searcher = FixedSearch(["X"] * 999 + ["A"])
        with patch("rec_r1.reward.get_reward_searcher", return_value=searcher):
            self.assertGreater(compute_score(answer("same"), {"target": "A"}, "amazon_c4_train"), 0)
            self.assertEqual(compute_score(answer("same"), {"target": "A"}, "amazon_c4_val"), 0)
        self.assertEqual(searcher.cutoffs, [1000, 100])

    def test_duplicate_queries_keep_their_own_targets(self):
        rows = [{"sample_id": str(i), "domain": "Baby", "query": "same",
                 "item_id": target} for i, target in enumerate(("A", "B"))]
        metrics = summarize(evaluate_rows(rows, FixedSearch(["A"])), 100)
        self.assertEqual(metrics["queries"], 2)
        self.assertEqual(metrics["NDCG@100"], 0.5)

    def test_missing_and_invalid_predictions_stay_in_denominator(self):
        rows = [{"sample_id": str(i), "domain": "Baby", "query": "same",
                 "item_id": "A"} for i in range(3)]
        predictions = {"0": {"generated_text": answer("same")},
                       "1": {"generated_text": "malformed"}}
        scored = evaluate_rows(rows, FixedSearch(["A"]), predictions)
        self.assertEqual(len(scored), 3)
        self.assertAlmostEqual(summarize(scored, 100)["NDCG@100"], 1 / 3)
        self.assertEqual(scored[2]["error"], "missing_prediction")

    def test_prompt_prefill_and_target_isolation(self):
        prompt = make_prefix({"query": "a comfortable controller", "item_id": "SECRET_TARGET"})
        self.assertNotIn("SECRET_TARGET", prompt)
        response = prompt + 'Find keywords.</think><answer>{"query":"comfortable controller"}</answer>'
        self.assertEqual(parse_response(response), ("comfortable controller", None))

    def test_streaming_corpus_conversion_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.jsonl"
            output = Path(directory) / "docs.jsonl"
            write_jsonl(corpus, [{"item_id": "A", "metadata": " controller "},
                                {"item_id": "B", "metadata": "headphones"}])
            self.assertEqual(convert(corpus, output), 2)
            import json
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(rows[0], {"id": "A", "contents": "controller"})
            write_jsonl(corpus, [{"item_id": "A", "metadata": "one"},
                                {"item_id": "A", "metadata": "two"}])
            with self.assertRaisesRegex(ValueError, "Duplicate item_id"):
                convert(corpus, output)
            self.assertEqual(len(output.read_text().splitlines()), 2)

    def test_corpus_skip_is_explicit_and_limited_to_blank_strings(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.jsonl"
            output = Path(directory) / "docs.jsonl"
            empty = {"item_id": "A", "metadata": "  "}
            full = {"item_id": "B", "metadata": "controller"}
            write_jsonl(corpus, [empty, full])
            with self.assertRaisesRegex(ValueError, "empty metadata"):
                convert(corpus, output)
            stats = {}
            self.assertEqual(convert(corpus, output, skip_empty_metadata=True, stats=stats), 1)
            self.assertEqual(stats, {"input_records": 2, "skipped_empty_metadata": 1})
            for rows, error in (([empty], "Empty product corpus"),
                                ([empty, empty], "Duplicate item_id"),
                                ([full, {"item_id": "C"}], "empty metadata")):
                write_jsonl(corpus, rows)
                with self.assertRaisesRegex(ValueError, error):
                    convert(corpus, output, skip_empty_metadata=True)
            self.assertEqual(len(output.read_text().splitlines()), 1)

    def test_original_split_has_no_cross_split_query_target_pairs(self):
        source, _ = load_sources()
        train, val = source["others"][:-1000], source["others"][-1000:]
        test = [r for domain in DOMAINS for r in source[domain]]
        keys = lambda rows: {(r["query"], r["item_id"]) for r in rows}
        self.assertFalse(keys(train) & keys(val))
        self.assertFalse(keys(train) & keys(test))
        self.assertFalse(keys(val) & keys(test))
        self.assertEqual([len(train), len(val), len(test)], [18501, 1000, 1722])


if __name__ == "__main__":
    unittest.main(verbosity=2)
