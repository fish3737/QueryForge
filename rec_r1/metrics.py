"""Metrics for Amazon-C4's single target item per query."""
import math


def target_rank(retrieved_ids, target, k):
    return next((i for i, item_id in enumerate(retrieved_ids[:k], 1)
                 if str(item_id) == str(target)), None)


def ndcg_at_k(retrieved_ids, target, k):
    rank = target_rank(retrieved_ids, target, k)
    return 1.0 / math.log2(rank + 1) if rank is not None else 0.0


def retrieval_reward(retrieved_ids, target, k, format_valid=True, format_bonus=0.1):
    """Upstream rule: invalid=-2; valid miss=0; valid hit=NDCG+0.1."""
    if not format_valid:
        return -2.0
    score = ndcg_at_k(retrieved_ids, target, k)
    return score + format_bonus if score > 0 else 0.0
