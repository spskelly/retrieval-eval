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
