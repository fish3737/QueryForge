"""Build and query a three-document Lucene index using the installed environment."""
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rec_r1.evaluate import evaluate_rows, summarize
from rec_r1.retrieval import BM25


def main():
    assert importlib.metadata.version("pyserini").split("+")[0] == "0.40.0"
    with tempfile.TemporaryDirectory(prefix="retrieval-smoke-", dir=os.environ["TMPDIR"]) as temporary:
        base = Path(temporary)
        documents = base / "docs"
        documents.mkdir()
        rows = [{"id": "shoe", "contents": "waterproof trail running shoes"},
                {"id": "pen", "contents": "blue office ballpoint pen"},
                {"id": "bottle", "contents": "baby feeding bottle"}]
        (documents / "items.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows))
        subprocess.run([sys.executable, "-m", "pyserini.index.lucene",
                        "--collection", "JsonCollection", "--input", str(documents),
                        "--index", str(base / "index"),
                        "--generator", "DefaultLuceneDocumentGenerator", "--threads", "1"],
                       check=True)
        searcher = BM25(base / "index")
        try:
            queries = [{"sample_id": "smoke/0", "domain": "smoke", "query": "trail shoes",
                        "item_id": "shoe"}]
            metrics = summarize(evaluate_rows(queries, searcher), 100)
            assert metrics["NDCG@100"] == 1.0, metrics
            assert metrics["Recall@100"] == 1.0, metrics
        finally:
            # Release Lucene's mapped files before deleting the temporary NFS index.
            searcher.searcher.close()
    print("RETRIEVAL_ENVIRONMENT_READY", metrics)


if __name__ == "__main__":
    main()
