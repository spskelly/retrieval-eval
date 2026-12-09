"""deterministic confuser mining: high-ranking non-gold docs are the natural
hard negatives. no llm involved; the review queue decides what gets admitted."""
from __future__ import annotations

from retrieval_eval.dataset import GoldenExample
from retrieval_eval.retriever import Retriever


def mine_confusers(retriever: Retriever, examples: list[GoldenExample],
                   corpus: dict[str, str], depth: int = 20,
                   per_query: int = 5) -> list[dict]:
    candidates = []
    for ex in sorted(examples, key=lambda e: e.query_id):
        ranking = retriever.retrieve(ex.query, depth)
        near_misses = [d for d in ranking
                       if d not in ex.gold and d not in ex.confusers][:per_query]
        for doc_id in near_misses:
            candidates.append({
                "kind": "confuser",
                "query_id": ex.query_id,
                "query": ex.query,
                "doc_id": doc_id,
                "snippet": corpus[doc_id][:300],
            })
    return candidates
