"""deterministic retrieval metrics. a metric is (ranking, example) -> float | None.

none means "not applicable for this query" and is excluded from aggregation.
ndcg uses linear gain (grade / log2(rank + 1)), matching trec_eval, so numbers
are comparable to published beir baselines.
"""
from __future__ import annotations

import math
from typing import Callable

from retrieval_eval.dataset import GoldenExample

# metrics where a smaller value is the better result (rank-style metrics).
# gating and report coloring use this to get regression direction right.
LOWER_IS_BETTER = {"gold_rank", "confusers_above_gold"}


def _first_gold_index(ranking: list[str], example: GoldenExample) -> int | None:
    for i, doc_id in enumerate(ranking):
        if doc_id in example.gold:
            return i
    return None


def hit_at_k(ranking: list[str], example: GoldenExample, k: int) -> float:
    return 1.0 if any(d in example.gold for d in ranking[:k]) else 0.0


def mrr(ranking: list[str], example: GoldenExample) -> float:
    i = _first_gold_index(ranking, example)
    return 0.0 if i is None else 1.0 / (i + 1)


def ndcg_at_k(ranking: list[str], example: GoldenExample, k: int) -> float:
    dcg = sum(example.gold.get(d, 0) / math.log2(i + 2)
              for i, d in enumerate(ranking[:k]))
    ideal = sorted(example.gold.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg


def gold_rank(ranking: list[str], example: GoldenExample) -> float | None:
    # 1-based rank of the first gold doc; none if gold never surfaced.
    # aggregated mean therefore covers only queries where gold was retrieved;
    # hit@k tells you how often it surfaced at all.
    i = _first_gold_index(ranking, example)
    return None if i is None else float(i + 1)


def confusers_above_gold(ranking: list[str], example: GoldenExample) -> float | None:
    # fraction of this query's confusers that outrank the first gold doc.
    # if gold never surfaced, every retrieved confuser counts as above it.
    if not example.confusers:
        return None
    i = _first_gold_index(ranking, example)
    cutoff = i if i is not None else len(ranking)
    confuser_set = set(example.confusers)
    above = sum(1 for d in ranking[:cutoff] if d in confuser_set)
    return above / len(example.confusers)


Metric = Callable[[list[str], GoldenExample], "float | None"]

METRICS: dict[str, Metric] = {
    "hit@1": lambda r, e: hit_at_k(r, e, 1),
    "hit@3": lambda r, e: hit_at_k(r, e, 3),
    "hit@5": lambda r, e: hit_at_k(r, e, 5),
    "mrr": mrr,
    "ndcg@10": lambda r, e: ndcg_at_k(r, e, 10),
    "gold_rank": gold_rank,
    "confusers_above_gold": confusers_above_gold,
}
