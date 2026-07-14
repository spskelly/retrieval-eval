"""retriever adapter protocol and the bm25 reference implementation."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Protocol

from rank_bm25 import BM25Okapi


class Retriever(Protocol):
    """anything that ranks doc_ids for a query. implement these three members
    and the harness can evaluate it."""

    name: str

    def retrieve(self, query: str, k: int) -> list[str]:
        """return up to k doc_ids, best first."""
        ...

    def fingerprint(self) -> str:
        """stable hash of config + corpus, so runs are comparable."""
        ...


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    def __init__(self, corpus: dict[str, str], k1: float = 1.5, b: float = 0.75):
        # non-default params surface in the name so compare columns stay distinct
        self.name = "bm25" if (k1, b) == (1.5, 0.75) else f"bm25@k1={k1:g},b={b:g}"
        self._k1, self._b = k1, b
        # sorted ids so index order and tie-breaks are deterministic
        self._ids = sorted(corpus)
        self._corpus_sha = hashlib.sha256(
            json.dumps([[i, corpus[i]] for i in self._ids]).encode()
        ).hexdigest()
        self._bm25 = BM25Okapi([tokenize(corpus[i]) for i in self._ids], k1=k1, b=b)

    def retrieve(self, query: str, k: int) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        # ties broken by doc_id so rankings never depend on index order
        order = sorted(range(len(self._ids)),
                       key=lambda j: (-scores[j], self._ids[j]))
        return [self._ids[j] for j in order[:k]]

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps({
            "class": "BM25Okapi", "k1": self._k1, "b": self._b,
            "tokenizer": "lower-alnum", "corpus": self._corpus_sha,
        }, sort_keys=True).encode()).hexdigest()


class HybridRetriever:
    """reciprocal rank fusion of two child retrievers. pure composition.
    dense_weight w splits the arms: bm25 contributes (1-w), dense contributes w;
    0.5 is classic unweighted rrf (a common scale, same ordering)."""

    def __init__(self, bm25: Retriever, dense: Retriever,
                 fusion_depth: int = 60, rrf_k: int = 60,
                 dense_weight: float = 0.5):
        self.name = "hybrid" if dense_weight == 0.5 else f"hybrid@w{dense_weight:g}"
        self._weighted = [(bm25, 1.0 - dense_weight), (dense, dense_weight)]
        self._fusion_depth = fusion_depth
        self._rrf_k = rrf_k
        self._dense_weight = dense_weight

    def retrieve(self, query: str, k: int) -> list[str]:
        scores: dict[str, float] = {}
        for child, weight in self._weighted:
            ranking = child.retrieve(query, self._fusion_depth)
            for rank, doc_id in enumerate(ranking, start=1):  # 1-based rank
                scores[doc_id] = (scores.get(doc_id, 0.0)
                                  + weight / (self._rrf_k + rank))
        order = sorted(scores, key=lambda d: (-scores[d], d))
        return order[:k]

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps({
            "class": "HybridRetriever",
            "children": [c.fingerprint() for c, _ in self._weighted],
            "rrf_k": self._rrf_k, "fusion_depth": self._fusion_depth,
            "dense_weight": self._dense_weight,
        }, sort_keys=True).encode()).hexdigest()
