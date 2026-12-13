"""A shared BM25 implementation for raw queries, rewrites and RL rewards."""
import os
from functools import lru_cache
from pathlib import Path

from .common import INDEX


class BM25:
    def __init__(self, index=INDEX):
        self.index = Path(index).expanduser().resolve()
        if not self.index.is_dir() or not any(self.index.iterdir()):
            raise FileNotFoundError(f"Missing BM25 index: {self.index}; run 'python run.py index'")
        from pyserini.search.lucene import LuceneSearcher
        self.searcher = LuceneSearcher(str(self.index))
        self.searcher.set_bm25(1.2, 0.75)

    def search_many(self, queries, k=100, threads=4):
        if not queries:
            return []
        # Keep the upstream batch_search query construction unchanged.
        field_queries = [f"(contents:{query})" for query in queries]
        ids = [str(i) for i in range(len(queries))]
        hits = self.searcher.batch_search(field_queries, ids, k=k, threads=threads)
        # Key by row number, so identical queries with different labels stay separate.
        return [[str(hit.docid) for hit in hits.get(qid, [])] for qid in ids]


@lru_cache(maxsize=1)
def reward_searcher(index_path):
    return BM25(index_path)


def get_reward_searcher():
    return reward_searcher(os.environ.get("REC_R1_INDEX", str(INDEX)))
