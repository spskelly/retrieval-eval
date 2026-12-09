"""dense retrieval over precomputed embeddings, plus the cache file format.

eval-time is numpy arithmetic over committed vectors; the only model consumer
is the one-time embed step (embed.py). raw .npy + json sidecar, not .npz,
because .npz is a zip that embeds timestamps and would break byte-stable diffs.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _paths(prefix: Path) -> tuple[Path, Path, Path]:
    # string concat, not with_suffix: a prefix containing "." must not be mangled
    return (prefix.parent / (prefix.name + ".npy"),
            prefix.parent / (prefix.name + ".json"),
            prefix.parent / (prefix.name + ".manifest.json"))


@dataclass
class EmbeddingCache:
    model: str
    matrix: np.ndarray          # float16, (n, native_dim), l2-normalized rows
    hashes: dict[str, int]      # sha256(text) -> row index

    @property
    def native_dim(self) -> int:
        return int(self.matrix.shape[1])

    def content_hash(self) -> str:
        h = hashlib.sha256(self.matrix.tobytes())
        h.update(json.dumps(self.hashes, sort_keys=True).encode())
        return h.hexdigest()


def save_cache(cache: EmbeddingCache, prefix: Path, manifest: dict) -> None:
    npy, sidecar, man = _paths(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy, cache.matrix)
    sidecar.write_text(json.dumps(
        {"model": cache.model, "dim": cache.native_dim, "hashes": cache.hashes},
        indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    man.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8", newline="\n")


def load_cache(prefix: Path) -> EmbeddingCache:
    npy, sidecar, _ = _paths(prefix)
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    return EmbeddingCache(model=meta["model"], matrix=np.load(npy),
                          hashes=meta["hashes"])


class DenseRetriever:
    def __init__(self, corpus: dict[str, str], cache: EmbeddingCache,
                 dim: int | None = None,
                 embed_fn: Callable[[str], list[float]] | None = None):
        if dim is not None and dim > cache.native_dim:
            raise ValueError(
                f"dim {dim} exceeds the cache's native width {cache.native_dim}")
        self._dim = dim if dim is not None else cache.native_dim
        self.name = f"dense@{self._dim}"
        self._cache = cache
        self._embed_fn = embed_fn
        # hash of the cache as loaded; live embed_fn additions are exploratory
        # and deliberately do not alter the fingerprint
        self._cache_hash = cache.content_hash()
        self._ids = sorted(corpus)
        full = np.stack([self._full_vector(corpus[i]) for i in self._ids])
        docs = full[:, :self._dim]
        self._docs = docs / np.linalg.norm(docs, axis=1, keepdims=True)

    def _full_vector(self, text: str) -> np.ndarray:
        """native-width float32 vector for text, embedding on miss if allowed."""
        key = text_sha(text)
        if key not in self._cache.hashes:
            if self._embed_fn is None:
                raise KeyError(
                    f"no cached embedding for text {text[:80]!r} "
                    f"(sha {key[:12]}) and no embed_fn given; "
                    "run `retrieval-eval embed` to build the cache")
            vec = np.asarray(self._embed_fn(text), dtype=np.float32)
            vec = vec / np.linalg.norm(vec)
            self._cache.hashes[key] = len(self._cache.matrix)
            self._cache.matrix = np.vstack(
                [self._cache.matrix, vec.astype(np.float16)])
        return self._cache.matrix[self._cache.hashes[key]].astype(np.float32)

    def retrieve(self, query: str, k: int) -> list[str]:
        q = self._full_vector(query)[:self._dim]
        q = q / np.linalg.norm(q)
        # round to 6 decimals so last-bit float noise across platforms/BLAS
        # cannot flip a near-tie; genuine ties fall through to doc_id
        scores = np.round(self._docs @ q, 6)
        order = sorted(range(len(self._ids)),
                       key=lambda j: (-scores[j], self._ids[j]))
        return [self._ids[j] for j in order[:k]]

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps({
            "class": "DenseRetriever", "model": self._cache.model,
            "dim": self._dim, "cache": self._cache_hash,
        }, sort_keys=True).encode()).hexdigest()
