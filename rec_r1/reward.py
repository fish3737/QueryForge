"""Rule-based retrieval reward, adapted from the official Amazon-C4 reward."""
from .metrics import retrieval_reward
from .prompting import parse_response
from .retrieval import get_reward_searcher


def compute_score(solution_str, ground_truth, data_source, format_reward=0.1):
    query, error = parse_response(solution_str)
    if error:
        return -2.0
    k = 100 if ("test" in data_source or "val" in data_source) else 1000
    # Infrastructure errors should stop the run, not become zero-valued rewards.
    retrieved = get_reward_searcher().search_many([query], k=k, threads=4)[0]
    return retrieval_reward(retrieved, str(ground_truth["target"]), k,
                            format_bonus=format_reward)
