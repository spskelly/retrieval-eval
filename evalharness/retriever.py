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
    name = "bm25"

    def __init__(self, corpus: dict[str, str]):
        # sorted ids so index order and tie-breaks are deterministic
        self._ids = sorted(corpus)
        self._corpus_sha = hashlib.sha256(
            json.dumps([[i, corpus[i]] for i in self._ids]).encode()
        ).hexdigest()
        self._bm25 = BM25Okapi([tokenize(corpus[i]) for i in self._ids], k1=1.5, b=0.75)

    def retrieve(self, query: str, k: int) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        # ties broken by doc_id so rankings never depend on index order
        order = sorted(range(len(self._ids)),
                       key=lambda j: (-scores[j], self._ids[j]))
        return [self._ids[j] for j in order[:k]]

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps({
            "class": "BM25Okapi", "k1": 1.5, "b": 0.75,
            "tokenizer": "lower-alnum", "corpus": self._corpus_sha,
        }, sort_keys=True).encode()).hexdigest()
