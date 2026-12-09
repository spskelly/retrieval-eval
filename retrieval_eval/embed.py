"""one-time embedding step: text -> committed cache. the only openai consumer.

everything downstream (DenseRetriever, tests) consumes the cache; nothing at
eval time touches a model or the network.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from retrieval_eval.dense import EmbeddingCache, text_sha


def build_cache(texts: list[str],
                embed_fn: Callable[[list[str]], list[list[float]]],
                model: str, batch_size: int = 100,
                progress: Callable[[int, int], None] | None = None,
                existing: EmbeddingCache | None = None,
                ) -> EmbeddingCache:
    # content-hash dedupe: unchanged text is never re-embedded. with an
    # existing cache, its rows are carried over byte-identical so every run
    # that read the old cache stays reproducible.
    if existing is not None and existing.model != model:
        raise ValueError(
            f"existing cache was embedded with model {existing.model!r}, "
            f"refusing to extend with {model!r}; use a different --out")
    seen: set[str] = set(existing.hashes) if existing else set()
    unique: list[str] = []
    for t in texts:
        h = text_sha(t)
        if h not in seen:
            seen.add(h)
            unique.append(t)
    hashes = dict(existing.hashes) if existing else {}
    if not unique:
        return EmbeddingCache(model=model, matrix=existing.matrix,
                              hashes=hashes)
    vectors: list[list[float]] = []
    for start in range(0, len(unique), batch_size):
        vectors.extend(embed_fn(unique[start:start + batch_size]))
        if progress:
            progress(min(start + batch_size, len(unique)), len(unique))
    matrix = np.asarray(vectors, dtype=np.float32)
    matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix.astype(np.float16)
    base = len(hashes)
    hashes.update({text_sha(t): base + i for i, t in enumerate(unique)})
    if existing is not None:
        matrix = np.vstack([existing.matrix, matrix])
    return EmbeddingCache(model=model, matrix=matrix, hashes=hashes)


def openai_embed_fn(model: str) -> Callable[[list[str]], list[list[float]]]:
    from openai import OpenAI  # lazy: [dense] extra, never an eval-time import

    client = OpenAI()

    def embed(texts: list[str]) -> list[list[float]]:
        resp = client.embeddings.create(model=model, input=texts)
        return [d.embedding for d in resp.data]

    return embed
