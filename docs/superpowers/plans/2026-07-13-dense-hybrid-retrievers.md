# Dense and Hybrid Retrievers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `DenseRetriever` (cosine over precomputed embeddings, dimension-reducible) and `HybridRetriever` (RRF fusion), plus `embed` and `compare` CLI subcommands, per the approved spec `docs/superpowers/specs/2026-07-13-dense-hybrid-retrievers-design.md`.

**Architecture:** Embedding is split into two lifecycles: `embed` (one-time, OpenAI, output committed to git) and eval-time (numpy arithmetic over the committed cache, fully deterministic). New module `retrieval_eval/dense.py` holds the cache format and `DenseRetriever`; `HybridRetriever` goes in the existing `retrieval_eval/retriever.py` (no new deps there); `retrieval_eval/embed.py` holds cache building and the lazy OpenAI import; `render_comparison` extends `retrieval_eval/report.py`.

**Tech Stack:** Python 3.11+, numpy (promoted to core dep), openai behind a new `[dense]` extra, pytest. No torch, no ANN index.

## Global Constraints

- Eval-time code paths must import nothing beyond numpy + stdlib (openai import stays inside `openai_embed_fn`).
- All written artifacts are timestamp-free and byte-stable (sorted keys, `\n` line endings) EXCEPT `embedded_on` in the manifest, which is provenance and never enters a diffable eval artifact.
- Cosine scores are rounded to 6 decimals before the `(-score, doc_id)` sort (cross-platform float guard).
- Ties always break by `doc_id` ascending.
- Cache files per prefix: `<prefix>.npy` (float16, L2-normalized rows), `<prefix>.json` (model, dim, sha256(text)->row map), `<prefix>.manifest.json` (human provenance).
- `dim` reduction = truncate to first `dim` components, renormalize to unit length, at load time. `dim` > native width is an error.
- `name` attributes: `bm25` (existing), `dense@{effective_dim}`, `hybrid`.
- RRF: `score = sum over lists of 1/(rrf_k + rank)` with **1-based** rank; defaults `fusion_depth=60`, `rrf_k=60`.
- Run tests with `.venv/Scripts/python.exe -m pytest` from the repo root. Never system Python.
- Commit after each task passes. Match existing lowercase commit style (`feat: ...`, `test: ...`).

---

### Task 1: Embedding cache format (`retrieval_eval/dense.py`)

**Files:**
- Create: `retrieval_eval/dense.py`
- Modify: `pyproject.toml` (add numpy core dep + `[dense]` extra)
- Test: `tests/test_dense.py`

**Interfaces:**
- Produces: `text_sha(text: str) -> str` (sha256 hex of utf-8 text);
  `EmbeddingCache` dataclass with fields `model: str`, `matrix: np.ndarray` (float16, `(n, dim)`, L2-normalized rows), `hashes: dict[str, int]`, property `native_dim -> int`, method `content_hash() -> str`;
  `save_cache(cache, prefix: Path, manifest: dict) -> None`;
  `load_cache(prefix: Path) -> EmbeddingCache`.
- File naming: paths are built as `prefix.parent / (prefix.name + ".npy")` etc. — NOT `with_suffix`, which would mangle a prefix containing a dot.

- [ ] **Step 1: Update `pyproject.toml` dependencies**

```toml
dependencies = ["rank-bm25>=0.2", "numpy>=1.26"]

[project.optional-dependencies]
llm = ["anthropic>=0.40"]
dense = ["openai>=1.40"]
dev = ["pytest>=8"]
```

(Only the two lines shown change; leave the rest of the file as is.)

- [ ] **Step 2: Write the failing tests**

Create `tests/test_dense.py`:

```python
import json

import numpy as np

from retrieval_eval.dense import EmbeddingCache, load_cache, save_cache, text_sha


def make_cache(pairs, model="fake-model"):
    """pairs: list of (text, vector). rows normalized, float16, hash-keyed."""
    matrix = np.asarray([v for _, v in pairs], dtype=np.float32)
    matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    return EmbeddingCache(model=model, matrix=matrix.astype(np.float16),
                          hashes={text_sha(t): i for i, (t, _) in enumerate(pairs)})


def test_save_load_round_trip(tmp_path):
    cache = make_cache([("alpha", [1.0, 0.0, 0.0, 0.0]),
                        ("beta", [0.0, 1.0, 0.0, 0.0])])
    prefix = tmp_path / "emb"
    save_cache(cache, prefix, manifest={"embedding_model": "fake-model"})
    loaded = load_cache(prefix)
    assert loaded.model == "fake-model"
    assert loaded.matrix.dtype == np.float16
    assert loaded.matrix.shape == (2, 4)
    assert loaded.hashes == cache.hashes
    assert loaded.native_dim == 4
    manifest = json.loads((tmp_path / "emb.manifest.json").read_text(encoding="utf-8"))
    assert manifest["embedding_model"] == "fake-model"


def test_save_is_byte_stable(tmp_path):
    cache = make_cache([("alpha", [1.0, 0.0]), ("beta", [0.0, 1.0])])
    save_cache(cache, tmp_path / "a", manifest={"m": 1})
    save_cache(cache, tmp_path / "b", manifest={"m": 1})
    for ext in (".npy", ".json", ".manifest.json"):
        assert ((tmp_path / f"a{ext}").read_bytes()
                == (tmp_path / f"b{ext}").read_bytes())


def test_content_hash_tracks_content():
    a = make_cache([("alpha", [1.0, 0.0])])
    b = make_cache([("alpha", [1.0, 0.0])])
    c = make_cache([("alpha", [0.0, 1.0])])
    assert a.content_hash() == b.content_hash()
    assert a.content_hash() != c.content_hash()
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_dense.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.dense'`

- [ ] **Step 4: Write the implementation**

Create `retrieval_eval/dense.py`:

```python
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
```

- [ ] **Step 5: Install and run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pip install -e .` then `.venv/Scripts/python.exe -m pytest tests/test_dense.py -v`
Expected: 3 PASS

- [ ] **Step 6: Run the full suite**

Run: `.venv/Scripts/python.exe -m pytest`
Expected: all pass

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml retrieval_eval/dense.py tests/test_dense.py
git commit -m "feat: embedding cache format (npy + json sidecar + manifest)"
```

---

### Task 2: `DenseRetriever`

**Files:**
- Modify: `retrieval_eval/dense.py` (append)
- Test: `tests/test_dense.py` (append)

**Interfaces:**
- Consumes: `EmbeddingCache`, `text_sha` from Task 1.
- Produces: `DenseRetriever(corpus: dict[str, str], cache: EmbeddingCache, dim: int | None = None, embed_fn: Callable[[str], list[float]] | None = None)` with `name = f"dense@{effective_dim}"`, `retrieve(query, k) -> list[str]`, `fingerprint() -> str`. Raises `ValueError` if `dim > cache.native_dim`; raises `KeyError` on cache miss when `embed_fn is None`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_dense.py`:

```python
import pytest

from retrieval_eval.dense import DenseRetriever

# 4-dim toy space. axis 0 = "moon" direction, axis 1 = "sun", axis 2 = "octopus".
CORPUS = {
    "d1": "the moon orbits the earth",
    "d2": "the earth orbits the sun",
    "d3": "octopuses have three hearts",
}
# d3 keeps a small axis-1 component so truncation to dim=2 never yields a
# zero vector (which would NaN on renormalize - real 1536-dim caches can't hit this)
DOC_VECS = [("the moon orbits the earth", [1.0, 0.2, 0.0, 0.0]),
            ("the earth orbits the sun", [0.2, 1.0, 0.0, 0.0]),
            ("octopuses have three hearts", [0.0, 0.1, 1.0, 0.0])]
Q_MOON = "moon"
Q_VECS = [(Q_MOON, [1.0, 0.0, 0.0, 0.0])]


def full_cache():
    return make_cache(DOC_VECS + Q_VECS)


def test_dense_ranks_by_cosine():
    r = DenseRetriever(CORPUS, full_cache())
    assert r.name == "dense@4"
    assert r.retrieve(Q_MOON, k=3) == ["d1", "d2", "d3"]


def test_dense_tie_breaks_by_doc_id():
    # d1 and d2 get identical vectors -> identical scores -> id order
    cache = make_cache([("the moon orbits the earth", [1.0, 0.0]),
                        ("the earth orbits the sun", [1.0, 0.0]),
                        ("octopuses have three hearts", [0.0, 1.0]),
                        (Q_MOON, [1.0, 0.0])])
    r = DenseRetriever(CORPUS, cache)
    assert r.retrieve(Q_MOON, k=3) == ["d1", "d2", "d3"]


def test_rounding_stabilizes_sub_threshold_noise():
    cache = make_cache([("the moon orbits the earth", [1.0, 0.0]),
                        ("the earth orbits the sun", [1.0, 0.0]),
                        ("octopuses have three hearts", [0.0, 1.0]),
                        (Q_MOON, [1.0, 0.0])])
    r = DenseRetriever(CORPUS, cache)
    before = r.retrieve(Q_MOON, k=3)
    # simulate platform/BLAS noise below the 6-decimal rounding threshold:
    # bump d2's score-relevant component by 2e-7 (< 5e-7 half-ulp of round-6)
    r._docs[1, 0] += 2e-7
    assert r.retrieve(Q_MOON, k=3) == before


def test_dim_truncation_renormalizes_and_changes_fingerprint():
    full = DenseRetriever(CORPUS, full_cache())
    reduced = DenseRetriever(CORPUS, full_cache(), dim=2)
    assert reduced.name == "dense@2"
    assert reduced.fingerprint() != full.fingerprint()
    # truncated doc rows must be unit length again
    norms = np.linalg.norm(reduced._docs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)
    # and retrieval still works in the reduced space
    assert reduced.retrieve(Q_MOON, k=1) == ["d1"]


def test_dim_above_native_width_is_an_error():
    with pytest.raises(ValueError, match="native"):
        DenseRetriever(CORPUS, full_cache(), dim=99)


def test_cache_miss_without_embed_fn_names_the_text():
    cache = make_cache(DOC_VECS)  # query vector deliberately absent
    r = DenseRetriever(CORPUS, cache)
    with pytest.raises(KeyError, match="moon"):
        r.retrieve(Q_MOON, k=3)


def test_cache_miss_with_embed_fn_embeds_and_caches():
    calls = []

    def embed_fn(text):
        calls.append(text)
        return [1.0, 0.0, 0.0, 0.0]

    cache = make_cache(DOC_VECS)
    r = DenseRetriever(CORPUS, cache, embed_fn=embed_fn)
    assert r.retrieve(Q_MOON, k=1) == ["d1"]
    assert r.retrieve(Q_MOON, k=1) == ["d1"]
    assert calls == [Q_MOON]  # second call hit the in-memory cache


def test_fingerprint_is_stable_and_content_sensitive():
    a = DenseRetriever(CORPUS, full_cache())
    b = DenseRetriever(CORPUS, full_cache())
    assert a.fingerprint() == b.fingerprint()
    other = make_cache(
        [("the moon orbits the earth", [0.0, 1.0, 0.0, 0.0])] + DOC_VECS[1:] + Q_VECS)
    assert DenseRetriever(CORPUS, other).fingerprint() != a.fingerprint()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_dense.py -v`
Expected: new tests FAIL with `ImportError: cannot import name 'DenseRetriever'`; Task 1 tests still pass.

- [ ] **Step 3: Write the implementation**

Append to `retrieval_eval/dense.py` (add `from typing import Callable` to the imports):

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_dense.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add retrieval_eval/dense.py tests/test_dense.py
git commit -m "feat: dense retriever with matryoshka dim reduction and score rounding"
```

---

### Task 3: `HybridRetriever`

**Files:**
- Modify: `retrieval_eval/retriever.py` (append; no new imports needed — hashlib and json are already imported)
- Test: `tests/test_retriever.py` (append)

**Interfaces:**
- Consumes: any two objects satisfying the `Retriever` protocol.
- Produces: `HybridRetriever(bm25, dense, fusion_depth: int = 60, rrf_k: int = 60)` with `name = "hybrid"`, `retrieve`, `fingerprint`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_retriever.py`:

```python
from retrieval_eval.retriever import HybridRetriever


class StubRetriever:
    def __init__(self, name, ranking):
        self.name = name
        self._ranking = ranking

    def retrieve(self, query, k):
        return self._ranking[:k]

    def fingerprint(self):
        return "stub-" + self.name


def test_hybrid_rrf_math_by_hand():
    # rrf_k=60, 1-based ranks:
    #   a: 1/61                          = 0.016393...
    #   b: 1/62 + 1/61                   = 0.032524...
    #   c: 1/63 + 1/62                   = 0.032002...
    #   d: 1/63                          = 0.015873...
    h = HybridRetriever(StubRetriever("x", ["a", "b", "c"]),
                        StubRetriever("y", ["b", "c", "d"]))
    assert h.name == "hybrid"
    assert h.retrieve("q", k=4) == ["b", "c", "a", "d"]


def test_hybrid_tie_breaks_by_doc_id():
    # each doc appears once at rank 1 -> equal fused scores -> id order
    h = HybridRetriever(StubRetriever("x", ["z"]), StubRetriever("y", ["a"]))
    assert h.retrieve("q", k=2) == ["a", "z"]


def test_hybrid_fingerprint_folds_children_and_params():
    x, y = StubRetriever("x", ["a"]), StubRetriever("y", ["a"])
    base = HybridRetriever(x, y).fingerprint()
    assert HybridRetriever(x, y).fingerprint() == base
    assert HybridRetriever(x, y, rrf_k=10).fingerprint() != base
    assert HybridRetriever(x, y, fusion_depth=5).fingerprint() != base
    assert HybridRetriever(y, x).fingerprint() != base
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_retriever.py -v`
Expected: new tests FAIL with `ImportError: cannot import name 'HybridRetriever'`

- [ ] **Step 3: Write the implementation**

Append to `retrieval_eval/retriever.py`:

```python
class HybridRetriever:
    """reciprocal rank fusion of two child retrievers. pure composition."""

    name = "hybrid"

    def __init__(self, bm25: Retriever, dense: Retriever,
                 fusion_depth: int = 60, rrf_k: int = 60):
        self._children = [bm25, dense]
        self._fusion_depth = fusion_depth
        self._rrf_k = rrf_k

    def retrieve(self, query: str, k: int) -> list[str]:
        scores: dict[str, float] = {}
        for child in self._children:
            ranking = child.retrieve(query, self._fusion_depth)
            for rank, doc_id in enumerate(ranking, start=1):  # 1-based rank
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (self._rrf_k + rank)
        order = sorted(scores, key=lambda d: (-scores[d], d))
        return order[:k]

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps({
            "class": "HybridRetriever",
            "children": [c.fingerprint() for c in self._children],
            "rrf_k": self._rrf_k, "fusion_depth": self._fusion_depth,
        }, sort_keys=True).encode()).hexdigest()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_retriever.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add retrieval_eval/retriever.py tests/test_retriever.py
git commit -m "feat: hybrid retriever (reciprocal rank fusion of bm25 + dense)"
```

---

### Task 4: `build_cache` + `embed` CLI subcommand

**Files:**
- Create: `retrieval_eval/embed.py`
- Modify: `retrieval_eval/cli.py`
- Test: `tests/test_embed.py`

**Interfaces:**
- Consumes: `EmbeddingCache`, `save_cache`, `text_sha` from Task 1; `load_corpus`, `load_golden_set`, `dataset_sha` from `retrieval_eval/dataset.py`.
- Produces: `build_cache(texts: list[str], embed_fn: Callable[[list[str]], list[list[float]]], model: str, batch_size: int = 100, progress: Callable[[int, int], None] | None = None) -> EmbeddingCache` (note: batch embed_fn here, single-text embed_fn on DenseRetriever — different lifecycles); `openai_embed_fn(model: str)` factory with the lazy openai import. CLI: `retrieval-eval embed --corpus C --queries GOLDEN --out PREFIX [--model text-embedding-3-small] [--batch-size 100]`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_embed.py`:

```python
import json
from pathlib import Path

import numpy as np

from retrieval_eval.dense import load_cache, text_sha
from retrieval_eval.embed import build_cache

FIXTURES = Path(__file__).parent / "fixtures"


def fake_embed(texts):
    """deterministic 8-dim hashed bag-of-tokens; no api, no randomness."""
    import hashlib, re
    out = []
    for t in texts:
        v = [0.0] * 8
        for tok in re.findall(r"[a-z0-9]+", t.lower()):
            v[int(hashlib.sha256(tok.encode()).hexdigest(), 16) % 8] += 1.0
        out.append(v)
    return out


def test_build_cache_shape_hashes_and_dtype():
    texts = ["alpha beta", "gamma", "alpha beta"]  # duplicate must be deduped
    cache = build_cache(texts, fake_embed, model="fake-model")
    assert cache.model == "fake-model"
    assert cache.matrix.dtype == np.float16
    assert cache.matrix.shape == (2, 8)
    assert cache.hashes == {text_sha("alpha beta"): 0, text_sha("gamma"): 1}
    # rows are unit length (float16 tolerance)
    assert np.allclose(np.linalg.norm(cache.matrix.astype(np.float32), axis=1),
                       1.0, atol=1e-3)


def test_build_cache_batches_and_reports_progress():
    batches, ticks = [], []
    def embed(texts):
        batches.append(len(texts))
        return fake_embed(texts)
    texts = [f"doc number {i}" for i in range(5)]
    build_cache(texts, embed, model="m", batch_size=2,
                progress=lambda done, total: ticks.append((done, total)))
    assert batches == [2, 2, 1]
    assert ticks == [(2, 5), (4, 5), (5, 5)]


def test_embed_cli_writes_all_three_files(tmp_path, monkeypatch):
    import retrieval_eval.cli as cli
    monkeypatch.setattr(cli, "openai_embed_fn", lambda model: fake_embed)
    out = tmp_path / "emb"
    code = cli.main(["embed",
                     "--corpus", str(FIXTURES / "mini_corpus.jsonl"),
                     "--queries", str(FIXTURES / "mini_golden.jsonl"),
                     "--out", str(out)])
    assert code == 0
    cache = load_cache(out)
    manifest = json.loads((tmp_path / "emb.manifest.json").read_text(encoding="utf-8"))
    assert manifest["provider"] == "openai"
    assert manifest["native_dim"] == cache.native_dim == 8
    assert manifest["n_docs"] > 0 and manifest["n_queries"] > 0
    assert "embedded_on" in manifest and "dataset_sha" in manifest
    # every corpus doc and every query is resolvable in the cache
    from retrieval_eval.dataset import load_corpus, load_golden_set
    for text in load_corpus(FIXTURES / "mini_corpus.jsonl").values():
        assert text_sha(text) in cache.hashes
    for ex in load_golden_set(FIXTURES / "mini_golden.jsonl"):
        assert text_sha(ex.query) in cache.hashes
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_embed.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.embed'`

- [ ] **Step 3: Write `retrieval_eval/embed.py`**

```python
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
```

- [ ] **Step 4: Wire the CLI**

In `retrieval_eval/cli.py` add imports:

```python
from retrieval_eval.dataset import dataset_sha  # extend the existing dataset import line
from retrieval_eval.dense import save_cache
from retrieval_eval.embed import build_cache, openai_embed_fn
```

Add the command function (near `_cmd_fetch_scifact`):

```python
def _cmd_embed(args) -> int:
    corpus = load_corpus(Path(args.corpus))
    examples = load_golden_set(Path(args.queries))
    texts = ([corpus[i] for i in sorted(corpus)]
             + [ex.query for ex in sorted(examples, key=lambda e: e.query_id)])
    cache = build_cache(
        texts, openai_embed_fn(args.model), args.model,
        batch_size=args.batch_size,
        progress=lambda done, total: print(f"embedded {done}/{total}"))
    manifest = {
        "embedding_model": args.model, "provider": "openai",
        "native_dim": cache.native_dim, "n_docs": len(corpus),
        "n_queries": len(examples), "source": args.corpus,
        "dataset_sha": dataset_sha(examples),
        "embedded_on": date.today().isoformat(),
    }
    save_cache(cache, Path(args.out), manifest)
    print(f"wrote {args.out}.npy ({cache.matrix.shape[0]} vectors, "
          f"dim {cache.native_dim})")
    return 0
```

Add the parser (in `main`, after the `fetch-scifact` block):

```python
    p = sub.add_parser("embed", help="embed corpus + queries to a committed cache (openai, one-time)")
    p.add_argument("--corpus", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out", required=True, help="cache path prefix, e.g. data/scifact/embeddings")
    p.add_argument("--model", default="text-embedding-3-small")
    p.add_argument("--batch-size", type=int, default=100)
    p.set_defaults(fn=_cmd_embed)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_embed.py -v`
Expected: 3 PASS

- [ ] **Step 6: Commit**

```bash
git add retrieval_eval/embed.py retrieval_eval/cli.py tests/test_embed.py
git commit -m "feat: embed subcommand builds the committed embedding cache"
```

---

### Task 5: `run --retriever/--embeddings/--dim` + mini fixture

**Files:**
- Modify: `retrieval_eval/cli.py` (`_cmd_run` + `run` parser)
- Create: `tests/fixtures/make_mini_embeddings.py`, plus generated `tests/fixtures/mini_embeddings.npy`, `.json`, `.manifest.json` (committed)
- Test: `tests/test_cli.py` (append)

**Interfaces:**
- Consumes: `DenseRetriever`, `load_cache` (Task 1/2), `HybridRetriever` (Task 3).
- Produces: `run` accepts `--retriever bm25|dense|hybrid` (default `bm25`), `--embeddings PREFIX`, `--dim INT`; exits 2 with a clear message when dense/hybrid lack `--embeddings`. Fixture `tests/fixtures/mini_embeddings` covers all mini corpus docs + golden queries at native width 32.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_cli.py`:

```python
def test_run_dense_with_mini_fixture(tmp_path):
    code = main(run_args(tmp_path) + ["--retriever", "dense", "--dim", "8",
                                      "--embeddings", str(FIXTURES / "mini_embeddings")])
    assert code == 0
    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert run["retriever"] == "dense@8"


def test_run_hybrid_with_mini_fixture(tmp_path):
    code = main(run_args(tmp_path) + ["--retriever", "hybrid",
                                      "--embeddings", str(FIXTURES / "mini_embeddings")])
    assert code == 0
    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert run["retriever"] == "hybrid"


def test_run_dense_without_embeddings_is_a_clear_error(tmp_path, capsys):
    code = main(run_args(tmp_path) + ["--retriever", "dense"])
    assert code == 2
    assert "--embeddings" in capsys.readouterr().out


def test_run_default_retriever_is_still_bm25(tmp_path):
    main(run_args(tmp_path))
    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert run["retriever"] == "bm25"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_cli.py -v`
Expected: the three new dense/hybrid/error tests FAIL (unknown `--retriever` argument → SystemExit 2 from argparse for all of them, including the error-message one which fails on the missing "--embeddings" text). `test_run_default_retriever_is_still_bm25` passes already — it pins backward compatibility.

- [ ] **Step 3: Create the fixture generator and run it**

Create `tests/fixtures/make_mini_embeddings.py`:

```python
"""regenerate mini_embeddings.* deterministically. no api, no randomness.

vectors are a hashed bag-of-tokens at width 32, so dense rankings on the mini
corpus are lexical-ish and sensible rather than random. run from repo root:
    .venv/Scripts/python.exe tests/fixtures/make_mini_embeddings.py
"""
import hashlib
import re
from pathlib import Path

from retrieval_eval.dataset import dataset_sha, load_corpus, load_golden_set
from retrieval_eval.dense import save_cache
from retrieval_eval.embed import build_cache

DIM = 32
FIXTURES = Path(__file__).parent


def fake_embed(texts):
    out = []
    for t in texts:
        # 0.01 floor so any --dim truncation stays nonzero (no NaN on renormalize)
        v = [0.01] * DIM
        for tok in re.findall(r"[a-z0-9]+", t.lower()):
            v[int(hashlib.sha256(tok.encode()).hexdigest(), 16) % DIM] += 1.0
        out.append(v)
    return out


def main():
    corpus = load_corpus(FIXTURES / "mini_corpus.jsonl")
    examples = load_golden_set(FIXTURES / "mini_golden.jsonl")
    texts = ([corpus[i] for i in sorted(corpus)]
             + [ex.query for ex in sorted(examples, key=lambda e: e.query_id)])
    cache = build_cache(texts, fake_embed, model="fake-bag-of-tokens-32")
    save_cache(cache, FIXTURES / "mini_embeddings", manifest={
        "embedding_model": "fake-bag-of-tokens-32", "provider": "none",
        "native_dim": DIM, "n_docs": len(corpus), "n_queries": len(examples),
        "source": "tests/fixtures/mini_corpus.jsonl",
        "dataset_sha": dataset_sha(examples),
        "embedded_on": "2026-07-13",
    })
    print(f"wrote {FIXTURES / 'mini_embeddings'}.* ({cache.matrix.shape})")


if __name__ == "__main__":
    main()
```

Run: `.venv/Scripts/python.exe tests/fixtures/make_mini_embeddings.py`
Expected: `wrote ...mini_embeddings.* ((N, 32))` and three new files in `tests/fixtures/`.

- [ ] **Step 4: Rewrite `_cmd_run` and its parser in `retrieval_eval/cli.py`**

Add imports:

```python
from retrieval_eval.dense import DenseRetriever, load_cache, save_cache
from retrieval_eval.retriever import BM25Retriever, HybridRetriever
```

Replace `_cmd_run`:

```python
def _cmd_run(args) -> int:
    if args.retriever in ("dense", "hybrid") and not args.embeddings:
        print(f"error: --retriever {args.retriever} requires "
              "--embeddings <cache prefix> (run `retrieval-eval embed` to build one)")
        return 2
    corpus = load_corpus(Path(args.corpus))
    examples = load_golden_set(Path(args.dataset))
    if args.retriever == "bm25":
        retriever = BM25Retriever(corpus)
    else:
        dense = DenseRetriever(corpus, load_cache(Path(args.embeddings)),
                               dim=args.dim)
        retriever = (dense if args.retriever == "dense"
                     else HybridRetriever(BM25Retriever(corpus), dense))
    run = run_eval(retriever, examples, k=args.k, verify=args.verify)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out} ({run['n_queries']} queries)")
    return 0
```

Extend the `run` parser (after the existing `--k` line):

```python
    p.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="bm25")
    p.add_argument("--embeddings", help="cache prefix, required for dense/hybrid")
    p.add_argument("--dim", type=int, default=None,
                   help="embedding dimension (default: cache native width)")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_cli.py -v`
Expected: all PASS

- [ ] **Step 6: Run the full suite**

Run: `.venv/Scripts/python.exe -m pytest`
Expected: all pass

- [ ] **Step 7: Commit**

```bash
git add retrieval_eval/cli.py tests/test_cli.py tests/fixtures/make_mini_embeddings.py tests/fixtures/mini_embeddings.npy tests/fixtures/mini_embeddings.json tests/fixtures/mini_embeddings.manifest.json
git commit -m "feat: run --retriever dense|hybrid with committed mini fixture"
```

---

### Task 6: `render_comparison` + `compare` CLI subcommand

**Files:**
- Modify: `retrieval_eval/report.py`, `retrieval_eval/cli.py`
- Test: `tests/test_report.py` (append), `tests/test_cli.py` (append)

**Interfaces:**
- Consumes: run dicts as produced by `run_eval` (`retriever`, `fingerprint`, `dataset_sha`, `n_queries`, `aggregates`, `by_query_type`).
- Produces: `render_comparison(runs: list[dict]) -> str` in `report.py`; CLI `retrieval-eval compare RUN [RUN ...] --out compare.html` (exit 1 on mismatched `dataset_sha`, warning on duplicate fingerprints).

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_report.py`:

```python
from retrieval_eval.report import render_comparison


def _fake_run(retriever, fingerprint, hit3, gold_rank):
    return {
        "retriever": retriever, "fingerprint": fingerprint,
        "dataset_sha": "d" * 64, "n_queries": 4,
        "aggregates": {"hit@3": hit3, "gold_rank": gold_rank},
        "by_query_type": {"factoid": {"hit@3": hit3, "gold_rank": gold_rank}},
    }


def test_comparison_highlights_best_per_row_direction_aware():
    html = render_comparison([_fake_run("bm25", "f1", 0.5, 2.0),
                              _fake_run("dense@256", "f2", 0.75, 3.0)])
    # hit@3: higher wins -> dense's 0.75 highlighted, bm25's 0.5 not
    assert '<td class="best">0.7500</td>' in html
    assert '<td class="best">0.5000</td>' not in html
    # gold_rank: lower wins -> bm25's 2.0 highlighted
    assert '<td class="best">2.0000</td>' in html
    assert '<td class="best">3.0000</td>' not in html
    # columns labeled by each run's retriever field
    assert "dense@256" in html and "bm25" in html


def test_comparison_highlights_all_tied_best_values():
    html = render_comparison([_fake_run("a", "f1", 0.5, 2.0),
                              _fake_run("b", "f2", 0.5, 3.0)])
    assert html.count('<td class="best">0.5000</td>') == 2
```

Append to `tests/test_cli.py`:

```python
def test_compare_writes_html(tmp_path):
    main(run_args(tmp_path, "bm25.json"))
    main(run_args(tmp_path, "dense.json") + ["--retriever", "dense",
         "--embeddings", str(FIXTURES / "mini_embeddings")])
    out = tmp_path / "compare.html"
    code = main(["compare", str(tmp_path / "bm25.json"),
                 str(tmp_path / "dense.json"), "--out", str(out)])
    assert code == 0
    html = out.read_text(encoding="utf-8")
    assert "retriever comparison" in html and "dense@32" in html


def test_compare_refuses_mismatched_datasets(tmp_path, capsys):
    main(run_args(tmp_path, "a.json"))
    main(run_args(tmp_path, "b.json"))
    b = tmp_path / "b.json"
    run = json.loads(b.read_text(encoding="utf-8"))
    run["dataset_sha"] = "0" * 64
    b.write_text(json.dumps(run), encoding="utf-8")
    code = main(["compare", str(tmp_path / "a.json"), str(b),
                 "--out", str(tmp_path / "compare.html")])
    assert code == 1
    assert "dataset" in capsys.readouterr().out


def test_compare_warns_on_duplicate_fingerprints(tmp_path, capsys):
    main(run_args(tmp_path, "a.json"))
    main(run_args(tmp_path, "b.json"))
    code = main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json"),
                 "--out", str(tmp_path / "compare.html")])
    assert code == 0
    assert "fingerprint" in capsys.readouterr().out
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_report.py tests/test_cli.py -v`
Expected: new tests FAIL (`ImportError: cannot import name 'render_comparison'`; argparse SystemExit on unknown `compare` command)

- [ ] **Step 3: Extend `retrieval_eval/report.py`**

Add `.best { background: #e8f5e9; font-weight: 600; }` to the `CSS` string, then append:

```python
def _compare_table(caption: str, aggs: list[dict], labels: list[str]) -> str:
    names = sorted({n for a in aggs for n in a})
    rows = []
    for name in names:
        values = [a.get(name) for a in aggs]
        present = [v for v in values if v is not None]
        best = None
        if present:
            best = min(present) if name in LOWER_IS_BETTER else max(present)
        cells = "".join(
            f"<td class=\"best\">{_fmt(v)}</td>"
            if v is not None and v == best else f"<td>{_fmt(v)}</td>"
            for v in values)
        rows.append(f"<tr><td>{escape(name)}</td>{cells}</tr>")
    head = ("<th>metric</th>"
            + "".join(f"<th>{escape(label)}</th>" for label in labels))
    return (f"<table><caption>{escape(caption)}</caption>"
            f"<tr>{head}</tr>{''.join(rows)}</table>")


def render_comparison(runs: list[dict]) -> str:
    labels = [r["retriever"] for r in runs]
    parts = [
        "<!doctype html><html><head><meta charset=\"utf-8\">",
        "<title>retriever comparison</title>",
        f"<style>{CSS}</style></head><body>",
        "<h1>retriever comparison</h1>",
        f"<p class=\"meta\">dataset: {escape(runs[0]['dataset_sha'][:12])} | "
        f"queries: {escape(str(runs[0]['n_queries']))} | "
        "best value per row highlighted</p>",
        _compare_table("overall", [r["aggregates"] for r in runs], labels),
        "<h2>by query type</h2>",
    ]
    for qtype in sorted({t for r in runs for t in r["by_query_type"]}):
        parts.append(_compare_table(
            qtype, [r["by_query_type"].get(qtype, {}) for r in runs], labels))
    parts.append("</body></html>")
    return "".join(parts)
```

- [ ] **Step 4: Wire the CLI**

In `retrieval_eval/cli.py`, extend the report import to `from retrieval_eval.report import render_comparison, render_report`, add:

```python
def _cmd_compare(args) -> int:
    runs = [_load_json(p) for p in args.runs]
    if len({r["dataset_sha"] for r in runs}) > 1:
        print("error: runs have different dataset_sha values; "
              "numbers are not comparable")
        return 1
    fingerprints = [r["fingerprint"] for r in runs]
    if len(set(fingerprints)) < len(fingerprints):
        print("warning: two runs share a fingerprint - "
              "the same retriever may be compared against itself")
    Path(args.out).write_text(render_comparison(runs), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0
```

and the parser (after the `report` block):

```python
    p = sub.add_parser("compare", help="n-way html comparison of run files")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="compare.html")
    p.set_defaults(fn=_cmd_compare)
```

- [ ] **Step 5: Run the full suite**

Run: `.venv/Scripts/python.exe -m pytest`
Expected: all pass

- [ ] **Step 6: Commit**

```bash
git add retrieval_eval/report.py retrieval_eval/cli.py tests/test_report.py tests/test_cli.py
git commit -m "feat: compare subcommand renders n-way retriever comparison"
```

---

### Task 7: README + gitignore exception

**Files:**
- Modify: `README.md`, `.gitignore`

- [ ] **Step 1: Add the gitignore exception**

In `.gitignore`, after the `data/` line add:

```
!data/
data/*
!data/scifact/
data/scifact/*
!data/scifact/embeddings.npy
!data/scifact/embeddings.json
!data/scifact/embeddings.manifest.json
```

and remove the original bare `data/` line (git cannot re-include files inside an ignored directory, so the parent dirs must be un-ignored explicitly and their contents re-ignored). Verify with:
`git check-ignore -v data/scifact/embeddings.npy` → expected: **no output** (not ignored), and `git check-ignore -v data/scifact/corpus.jsonl` → still ignored.

- [ ] **Step 2: Document the comparison workflow in README.md**

Add a `## Comparing retrievers` section after the Quickstart, containing the spec's deliverable sequence:

```
retrieval-eval fetch-scifact --out data/scifact
retrieval-eval run --retriever bm25   --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/bm25.json
retrieval-eval run --retriever dense  --dim 256  --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/dense256.json
retrieval-eval run --retriever dense  --dim 768  --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/dense768.json
retrieval-eval run --retriever dense  --dim 1536 --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/dense1536.json
retrieval-eval run --retriever hybrid --dim 1536 --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/hybrid.json
retrieval-eval compare runs/bm25.json runs/dense256.json runs/dense768.json runs/dense1536.json runs/hybrid.json --out compare.html
```

Plus three short prose points, in the project's existing README voice: (1) no OpenAI key needed — `data/scifact/embeddings.*` is a committed full-width (1536) cache, and `--dim` derives 256/512/768 from it at load time (Matryoshka truncate + renormalize); (2) the one-time `retrieval-eval embed` step (requires `pip install -e .[dense]` and `OPENAI_API_KEY`) is how the cache was built and how you build one for your own corpus; (3) determinism holds: eval-time dense scoring is numpy over committed vectors, rounded to 6 decimals so platform float noise can't flip rankings.

- [ ] **Step 3: Commit**

```bash
git add README.md .gitignore
git commit -m "docs: retriever comparison workflow, embeddings gitignore exception"
```

---

### Task 8: Real SciFact embedding run (USER-DRIVEN — do not auto-start)

This is a paid OpenAI API run. Per the user's working style, present the preview and wait for their go-ahead. Prerequisites: `data/scifact/corpus.jsonl` + `golden.jsonl` exist (else run `retrieval-eval fetch-scifact --out data/scifact` first — network, ~3 min), `pip install -e .[dense]`, `OPENAI_API_KEY` set.

**Preview to present:**
- Command: `retrieval-eval embed --corpus data/scifact/corpus.jsonl --queries data/scifact/golden.jsonl --out data/scifact/embeddings`
- Volume: ~5,183 docs + ~300 queries ≈ 5,483 texts at full 1536 width, 55 batches of 100.
- Cost: text-embedding-3-small at $0.02/1M tokens; SciFact abstracts ≈ 250 tokens avg → roughly 1.4M tokens ≈ **$0.03**.
- Runtime: a few minutes; per-batch progress lines (`embedded 500/5483`).
- Success signal: `wrote data/scifact/embeddings.npy (5483 vectors, dim 1536)`, `.npy` ≈ 17 MB.
- Failure signals: openai auth error (key), shape/NaN errors (should not happen).

**After the user's embed run succeeds:**

- [ ] Run the five `run` commands and the `compare` command from the README section (Task 7) verbatim.
- [ ] Copy the five run files into `baselines/` (matching the existing baseline convention in that directory).
- [ ] Commit the cache, baselines, and rendered comparison:

```bash
git add data/scifact/embeddings.npy data/scifact/embeddings.json data/scifact/embeddings.manifest.json baselines/ compare.html
git commit -m "feat: committed scifact embedding cache, comparison baselines"
```

(If `compare.html` is gitignored via `report.html` patterns it isn't — only `report.html` is ignored — commit it as the demo artifact.)

---

## Self-Review Notes

- Spec coverage: retrievers (Tasks 2, 3), cache format + npy/json/manifest (Task 1), embed CLI + batching + progress (Task 4), run flags + manual guard + hybrid construction (Task 5), compare + render_comparison + dataset_sha refusal + fingerprint warning (Task 6), mini fixture (Task 5), scifact cache + baselines + compare.html (Task 8), numpy promotion + [dense] extra (Task 1), README (Task 7). Every spec test bullet has a named test.
- Types consistent: `EmbeddingCache(model, matrix, hashes)` used identically in Tasks 1, 2, 4; `load_cache(prefix) -> EmbeddingCache` in Tasks 5, 6 tests; batch `embed_fn(list[str]) -> list[list[float]]` in build_cache vs single-text `embed_fn(str) -> list[float]` on DenseRetriever is deliberate and documented in Task 4 interfaces.
- `dense@32` in Task 6's CLI test matches the fixture's native width 32 with no `--dim` flag.
