"""one-time embedding step: text -> committed cache. the only openai consumer.

everything downstream (DenseRetriever, tests) consumes the cache; nothing at
eval time touches a model or the network.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from evalharness.dense import EmbeddingCache, text_sha


def build_cache(texts: list[str],
                embed_fn: Callable[[list[str]], list[list[float]]],
                model: str, batch_size: int = 100,
                progress: Callable[[int, int], None] | None = None,
                ) -> EmbeddingCache:
    # content-hash dedupe: unchanged text is never re-embedded
    unique: list[str] = []
    seen: set[str] = set()
    for t in texts:
        h = text_sha(t)
        if h not in seen:
            seen.add(h)
            unique.append(t)
    vectors: list[list[float]] = []
    for start in range(0, len(unique), batch_size):
        vectors.extend(embed_fn(unique[start:start + batch_size]))
        if progress:
            progress(min(start + batch_size, len(unique)), len(unique))
    matrix = np.asarray(vectors, dtype=np.float32)
    matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    return EmbeddingCache(model=model, matrix=matrix.astype(np.float16),
                          hashes={text_sha(t): i for i, t in enumerate(unique)})


def openai_embed_fn(model: str) -> Callable[[list[str]], list[list[float]]]:
    from openai import OpenAI  # lazy: [dense] extra, never an eval-time import

    client = OpenAI()

    def embed(texts: list[str]) -> list[list[float]]:
        resp = client.embeddings.create(model=model, input=texts)
        return [d.embedding for d in resp.data]

    return embed
