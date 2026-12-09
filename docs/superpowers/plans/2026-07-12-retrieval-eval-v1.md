# retrieval-eval v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A retrieval evaluation harness with a fully deterministic metric core, golden-set construction tooling, snapshot-to-git CI gating, and an LLM used strictly as a post-hoc auditor.

**Architecture:** A single Python package (`retrieval_eval/`) with a JSONL golden-set schema at the center. A retriever adapter protocol produces rankings; a pure-function metric registry scores them; the runner emits a canonical, timestamp-free run JSON that is the machine-readable artifact. Snapshots, diffs, gates, and the HTML report all derive from that JSON. LLM features (question generation, audit) are a separate optional layer that reads run output and never touches scores.

**Tech Stack:** Python 3.11+, stdlib everywhere possible. Runtime deps: `rank-bm25` (reference retriever). Dev dep: `pytest`. Optional extra: `anthropic` (milestone 2 LLM features only).

## Global Constraints

- Python floor: `requires-python = ">=3.11"` (needed for `tomllib`).
- Runtime dependencies: `rank-bm25` only. `anthropic` lives behind the `[llm]` optional extra. No other dependencies without explicit approval.
- All code comments and log/print messages are **lowercase**.
- No em dashes in any prose, README copy, or docstrings. Use regular hyphens.
- Every `open()` / `read_text()` / `write_text()` passes `encoding="utf-8"` explicitly (Windows defaults to cp1252).
- Determinism rules: every iteration over a dict or set is `sorted()`; every ranking tie-break is by `doc_id`; run JSON is dumped with `sort_keys=True`; **no timestamps inside any diffable artifact** (run JSON, baselines). Timestamps go in filenames or provenance fields only.
- Use the project venv: `.venv/Scripts/python.exe` on Windows. Never system Python.
- Working package name is `retrieval-eval`. Check PyPI availability and rebrand before any publish; do not spend time on naming now.
- Commit after every task. TDD: test first, watch it fail, implement, watch it pass.

## Design Decisions (answers to the handoff's open questions)

These were the section 5 open questions. Decisions made here bind all tasks.

1. **Metric interface / pluggability:** A metric is a plain function `(ranking: list[str], example: GoldenExample) -> float | None` registered in a module-level dict `METRICS`. `None` means "not applicable for this query" (e.g. confuser metrics on a query with no confusers) and is excluded from aggregation. No plugin system, no entry points, no ABC. Adding a metric is adding a function and a dict entry. A `LOWER_IS_BETTER` set marks direction so gating and report coloring work for rank-style metrics.
2. **Golden-set schema:** JSONL, one example per line: `query_id`, `query`, `gold` (dict of doc_id to integer relevance grade >= 1), `confusers` (list of doc_ids that must not outrank gold), `query_type` (free-form taxonomy tag), `provenance` (source: benchmark | llm | human, created_by, reviewed_by, reviewed_at). Validation rejects empty gold, grades < 1, confuser/gold overlap, unknown sources, duplicate query_ids.
3. **Where the LLM sits:** In a separate `retrieval-eval audit` command that consumes a *completed* run JSON plus the golden set and emits `audit.json` (suspect labels, defensible misses). Disabling the LLM is simply not running the command; the score pipeline has no code path that imports `anthropic`. Question generation (`genq`) likewise only writes *candidates* that a human review queue must approve before they enter the golden set.
4. **Retriever adapter boundary:** A 3-member protocol: `name: str`, `retrieve(query: str, k: int) -> list[str]` (doc_ids, best first), `fingerprint() -> str` (stable hash of config + corpus so runs are comparable). v1 ships one reference implementation (BM25). HTTP/subprocess adapters are v2; the protocol is documented in the README so others can implement it.
5. **Snapshot format and gating:** The run JSON is the canonical machine-readable artifact. A baseline is just a run JSON committed under `baselines/`. `diff` compares aggregate metrics and flags fingerprint/dataset mismatches. `gate` reads allowed-change thresholds from `retrieval-eval.toml` (stdlib `tomllib`), is direction-aware, and exits nonzero on violation. That exit code is the CI gate.
6. **Report vs machine-readable:** Both, with a strict hierarchy: JSON is canonical, the self-contained HTML report is a derived view (stdlib string building + `html.escape`, zero external resources). No report configuration system.
7. **Roads/LiDAR convergence:** Deliberately **not** generalized. The metric signature `(ranking, example) -> float` is already the generic "golden label + deterministic metric" core; the roads tuning loop can copy the pattern later. Building a shared abstraction now for a hypothetical second consumer is the exact 90%-and-abandon trap the brief warns about.

**Pushback recorded (from planning review):**
- "Same corpus + same queries = same numbers, forever" cannot be *guaranteed* for arbitrary external retrievers (a remote dense retriever may be nondeterministic). The harness guarantees its own determinism (sorted iteration, doc_id tie-breaks, timestamp-free artifacts) and *detects* retriever nondeterminism via `run --verify` (retrieve every query twice, fail loudly on mismatch). This is the honest, testable version of the claim.
- nDCG uses **linear gain** (`grade / log2(rank+1)`), matching trec_eval/BEIR conventions, so numbers are comparable to published baselines. For binary relevance (SciFact) linear and exponential are identical anyway.
- Do not promise to reproduce BEIR's published BM25 nDCG@10 = 0.665 on SciFact exactly: BEIR used Elasticsearch multi-field BM25; we use rank-bm25 with a naive tokenizer. Plan: assert a sanity band (0.55-0.75) in a slow test and document the exact measured number in the README with the explanation. Same ballpark is the validity signal; exact match is a different bm25 variant.

## Milestones

- **Milestone 1 (tasks 1-10): deterministic core.** Schema, metrics, BM25 reference retriever, runner, SciFact, snapshot/diff/gate, CLI, HTML report, CI. **This is a shippable release on its own.**
- **Milestone 2 (tasks 11-14): golden-set construction tooling.** Deterministic confuser mining, human review queue, LLM question generation, LLM audit pass.

## File Structure

```
retrieval-eval/
  pyproject.toml
  retrieval-eval.toml            # gate thresholds
  README.md
  .gitignore
  .github/workflows/eval.yml
  retrieval_eval/
    __init__.py
    dataset.py                # golden-set schema, jsonl io, corpus io, hashing
    metrics.py                # metric functions + METRICS registry + LOWER_IS_BETTER
    retriever.py              # Retriever protocol + BM25Retriever
    runner.py                 # run_eval -> canonical run dict
    snapshot.py               # diff_runs, check_gates
    report.py                 # render_report -> self-contained html
    beir.py                   # scifact download + conversion
    cli.py                    # argparse entrypoint, all subcommands
    mining.py                 # (m2) deterministic confuser mining
    review.py                 # (m2) human review queue
    llm.py                    # (m2) anthropic complete-fn factory + json extraction
    genq.py                   # (m2) llm question generation
    audit.py                  # (m2) llm audit pass
  tests/
    fixtures/
      mini_corpus.jsonl       # 8 docs, committed, reused by ci gate job
      mini_golden.jsonl       # 4 queries, committed
    test_dataset.py
    test_metrics.py
    test_retriever.py
    test_runner.py
    test_snapshot.py
    test_report.py
    test_beir.py
    test_cli.py
    test_mining.py
    test_review.py
    test_genq.py
    test_audit.py
  baselines/
    mini_bm25.json            # committed baseline for the ci gate demo
  docs/superpowers/plans/     # this plan
```

---

### Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`, `retrieval_eval/__init__.py`, `tests/test_dataset.py` (smoke only), `.gitignore`

**Interfaces:**
- Produces: installable package `retrieval-eval`, `pytest` configured with a `slow` marker excluded by default.

- [ ] **Step 1: Initialize repo and venv**

```powershell
git init; python -m venv .venv; .venv/Scripts/python.exe -m pip install --upgrade pip
```

- [ ] **Step 2: Write pyproject.toml**

```toml
[project]
name = "retrieval-eval"
version = "0.1.0"
description = "deterministic retrieval evaluation harness. evals as regression tests, not vibes."
requires-python = ">=3.11"
dependencies = ["rank-bm25>=0.2"]

[project.optional-dependencies]
llm = ["anthropic>=0.40"]
dev = ["pytest>=8"]

[project.scripts]
retrieval-eval = "retrieval_eval.cli:main"

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
packages = ["retrieval_eval"]

[tool.pytest.ini_options]
markers = ["slow: needs downloaded data or network; run with -m slow"]
addopts = "-m 'not slow'"
```

- [ ] **Step 3: Write .gitignore**

```
.venv/
__pycache__/
*.egg-info/
data/
runs/
report.html
```

- [ ] **Step 4: Write empty package and a smoke test**

`retrieval_eval/__init__.py`:
```python
"""deterministic retrieval evaluation harness."""
__version__ = "0.1.0"
```

`tests/test_dataset.py`:
```python
def test_package_imports():
    import retrieval_eval
    assert retrieval_eval.__version__ == "0.1.0"
```

- [ ] **Step 5: Install and run**

Run: `.venv/Scripts/python.exe -m pip install -e .[dev]` then `.venv/Scripts/python.exe -m pytest -v`
Expected: 1 passed

- [ ] **Step 6: Commit**

```powershell
git add -A; git commit -m "chore: scaffold retrieval-eval package"
```

---

### Task 2: Golden-set schema and JSONL IO

**Files:**
- Create: `retrieval_eval/dataset.py`
- Test: `tests/test_dataset.py` (extend)

**Interfaces:**
- Produces (everything downstream depends on these exact names):
  - `Provenance(source, created_by, reviewed_by=None, reviewed_at=None)` frozen dataclass
  - `GoldenExample(query_id, query, gold, provenance, confusers=(), query_type="untyped")` frozen dataclass; `gold: dict[str, int]`, `confusers: tuple[str, ...]`
  - `validate_example(ex) -> None` (raises `ValueError`)
  - `load_golden_set(path) -> list[GoldenExample]`, `save_golden_set(examples, path) -> None`
  - `dataset_sha(examples) -> str`
  - `load_corpus(path) -> dict[str, str]`, `save_corpus(corpus, path) -> None` (jsonl lines `{"doc_id": ..., "text": ...}`)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_dataset.py`:
```python
import json

import pytest

from retrieval_eval.dataset import (
    GoldenExample, Provenance, dataset_sha, load_corpus, load_golden_set,
    save_corpus, save_golden_set, validate_example,
)

PROV = Provenance(source="human", created_by="test")


def make_example(**overrides):
    base = dict(query_id="q1", query="what causes tides",
                gold={"d8": 1}, provenance=PROV,
                confusers=("d1",), query_type="factoid")
    base.update(overrides)
    return GoldenExample(**base)


def test_golden_set_round_trip(tmp_path):
    examples = [make_example(), make_example(query_id="q2", confusers=())]
    path = tmp_path / "golden.jsonl"
    save_golden_set(examples, path)
    loaded = load_golden_set(path)
    assert loaded == sorted(examples, key=lambda e: e.query_id)


def test_validate_rejects_empty_gold():
    with pytest.raises(ValueError, match="gold"):
        validate_example(make_example(gold={}))


def test_validate_rejects_grade_below_one():
    with pytest.raises(ValueError, match="grades"):
        validate_example(make_example(gold={"d8": 0}))


def test_validate_rejects_confuser_gold_overlap():
    with pytest.raises(ValueError, match="overlap"):
        validate_example(make_example(confusers=("d8",)))


def test_validate_rejects_unknown_source():
    bad = Provenance(source="vibes", created_by="test")
    with pytest.raises(ValueError, match="source"):
        validate_example(make_example(provenance=bad))


def test_load_rejects_duplicate_query_ids(tmp_path):
    path = tmp_path / "golden.jsonl"
    save_golden_set([make_example()], path)
    line = path.read_text(encoding="utf-8")
    path.write_text(line + line, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_golden_set(path)


def test_dataset_sha_is_order_independent():
    a, b = make_example(), make_example(query_id="q2")
    assert dataset_sha([a, b]) == dataset_sha([b, a])


def test_corpus_round_trip(tmp_path):
    corpus = {"d1": "the moon orbits the earth", "d2": "the earth orbits the sun"}
    path = tmp_path / "corpus.jsonl"
    save_corpus(corpus, path)
    assert load_corpus(path) == corpus
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_dataset.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.dataset'` (collection error)

- [ ] **Step 3: Implement `retrieval_eval/dataset.py`**

```python
"""golden-set schema, jsonl io, corpus io, hashing."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

VALID_SOURCES = {"benchmark", "llm", "human"}


@dataclass(frozen=True)
class Provenance:
    source: str                     # one of VALID_SOURCES
    created_by: str                 # e.g. "beir:scifact", a model id, or a username
    reviewed_by: str | None = None
    reviewed_at: str | None = None  # iso 8601 date


@dataclass(frozen=True)
class GoldenExample:
    query_id: str
    query: str
    gold: dict[str, int]            # doc_id -> relevance grade, every grade >= 1
    provenance: Provenance
    confusers: tuple[str, ...] = ()
    query_type: str = "untyped"


def validate_example(ex: GoldenExample) -> None:
    if not ex.query_id or not ex.query:
        raise ValueError(f"{ex.query_id!r}: query_id and query are required")
    if not ex.gold:
        raise ValueError(f"{ex.query_id}: at least one gold doc required")
    if any(grade < 1 for grade in ex.gold.values()):
        raise ValueError(f"{ex.query_id}: relevance grades must be >= 1")
    overlap = set(ex.confusers) & set(ex.gold)
    if overlap:
        raise ValueError(f"{ex.query_id}: confusers overlap gold: {sorted(overlap)}")
    if ex.provenance.source not in VALID_SOURCES:
        raise ValueError(f"{ex.query_id}: unknown provenance source {ex.provenance.source!r}")


def load_golden_set(path: Path) -> list[GoldenExample]:
    examples: list[GoldenExample] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            ex = GoldenExample(
                query_id=raw["query_id"],
                query=raw["query"],
                gold=raw["gold"],
                provenance=Provenance(**raw["provenance"]),
                confusers=tuple(raw.get("confusers", [])),
                query_type=raw.get("query_type", "untyped"),
            )
            validate_example(ex)
            if ex.query_id in seen:
                raise ValueError(f"duplicate query_id {ex.query_id}")
            seen.add(ex.query_id)
            examples.append(ex)
    return examples


def save_golden_set(examples: list[GoldenExample], path: Path) -> None:
    # sorted by query_id so the file diffs cleanly in git
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for ex in sorted(examples, key=lambda e: e.query_id):
            f.write(json.dumps(asdict(ex), sort_keys=True) + "\n")


def dataset_sha(examples: list[GoldenExample]) -> str:
    canonical = json.dumps(
        [asdict(ex) for ex in sorted(examples, key=lambda e: e.query_id)],
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_corpus(path: Path) -> dict[str, str]:
    corpus: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            corpus[raw["doc_id"]] = raw["text"]
    return corpus


def save_corpus(corpus: dict[str, str], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for doc_id in sorted(corpus):
            f.write(json.dumps({"doc_id": doc_id, "text": corpus[doc_id]}) + "\n")
```

Note: `test_golden_set_round_trip` compares dataclasses; `asdict` turns the confusers tuple into a json list and `load_golden_set` turns it back into a tuple, so equality holds.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_dataset.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```powershell
git add retrieval_eval/dataset.py tests/test_dataset.py; git commit -m "feat: golden-set schema with provenance and jsonl io"
```

---

### Task 3: Deterministic metric core

**Files:**
- Create: `retrieval_eval/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `GoldenExample` from `retrieval_eval.dataset`.
- Produces:
  - `hit_at_k(ranking, example, k) -> float`, `mrr(ranking, example) -> float`, `ndcg_at_k(ranking, example, k) -> float`, `gold_rank(ranking, example) -> float | None`, `confusers_above_gold(ranking, example) -> float | None`
  - `METRICS: dict[str, Callable[[list[str], GoldenExample], float | None]]` with keys exactly: `"hit@1"`, `"hit@3"`, `"hit@5"`, `"mrr"`, `"ndcg@10"`, `"gold_rank"`, `"confusers_above_gold"`
  - `LOWER_IS_BETTER = {"gold_rank", "confusers_above_gold"}`

- [ ] **Step 1: Write the failing tests**

`tests/test_metrics.py`:
```python
import pytest

from retrieval_eval.dataset import GoldenExample, Provenance
from retrieval_eval.metrics import (
    LOWER_IS_BETTER, METRICS, confusers_above_gold, gold_rank, hit_at_k,
    mrr, ndcg_at_k,
)

PROV = Provenance(source="human", created_by="test")


def ex(gold=None, confusers=()):
    return GoldenExample(query_id="q", query="q", gold=gold or {"g": 1},
                         provenance=PROV, confusers=tuple(confusers))


# ranking: gold doc "g" sits at rank 3 (index 2)
RANKING = ["a", "b", "g", "c"]


def test_hit_at_k():
    assert hit_at_k(RANKING, ex(), 1) == 0.0
    assert hit_at_k(RANKING, ex(), 3) == 1.0
    assert hit_at_k(["g"], ex(), 1) == 1.0


def test_mrr():
    assert mrr(RANKING, ex()) == pytest.approx(1 / 3)
    assert mrr(["x", "y"], ex()) == 0.0


def test_ndcg_binary_single_gold():
    # dcg = 1/log2(2+2) = 0.5, idcg = 1/log2(2) = 1.0
    assert ndcg_at_k(RANKING, ex(), 10) == pytest.approx(0.5)
    assert ndcg_at_k(["g"], ex(), 10) == pytest.approx(1.0)


def test_ndcg_graded_uses_linear_gain():
    # gold grades: d1=2, d2=1. ranking puts d2 first.
    # dcg = 1/log2(2) + 2/log2(3); idcg = 2/log2(2) + 1/log2(3)
    import math
    e = ex(gold={"d1": 2, "d2": 1})
    got = ndcg_at_k(["d2", "d1"], e, 10)
    want = (1 / math.log2(2) + 2 / math.log2(3)) / (2 / math.log2(2) + 1 / math.log2(3))
    assert got == pytest.approx(want)


def test_gold_rank():
    assert gold_rank(RANKING, ex()) == 3.0
    assert gold_rank(["x", "y"], ex()) is None


def test_confusers_above_gold():
    # confuser "a" ranks above gold, "z" does not appear
    assert confusers_above_gold(RANKING, ex(confusers=["a", "z"])) == 0.5
    # no confusers -> not applicable
    assert confusers_above_gold(RANKING, ex()) is None
    # gold missing from ranking: every retrieved confuser counts as above
    assert confusers_above_gold(["a", "b"], ex(confusers=["a", "z"])) == 0.5


def test_registry_shape():
    assert set(METRICS) == {"hit@1", "hit@3", "hit@5", "mrr", "ndcg@10",
                            "gold_rank", "confusers_above_gold"}
    assert LOWER_IS_BETTER == {"gold_rank", "confusers_above_gold"}
    # every registry entry takes (ranking, example)
    for fn in METRICS.values():
        fn(RANKING, ex())
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_metrics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.metrics'`

- [ ] **Step 3: Implement `retrieval_eval/metrics.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_metrics.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```powershell
git add retrieval_eval/metrics.py tests/test_metrics.py; git commit -m "feat: deterministic metric core with registry"
```

---

### Task 4: Retriever protocol and BM25 reference retriever

**Files:**
- Create: `retrieval_eval/retriever.py`
- Test: `tests/test_retriever.py`

**Interfaces:**
- Produces:
  - `Retriever` Protocol: `name: str`, `retrieve(query: str, k: int) -> list[str]`, `fingerprint() -> str`
  - `BM25Retriever(corpus: dict[str, str])` implementing it, `name == "bm25"`
  - `tokenize(text: str) -> list[str]`

- [ ] **Step 1: Write the failing tests**

`tests/test_retriever.py`:
```python
from retrieval_eval.retriever import BM25Retriever, tokenize

CORPUS = {
    "d1": "the moon orbits the earth every 27 days",
    "d2": "the earth orbits the sun once a year",
    "d3": "octopuses have three hearts and blue blood",
}


def test_tokenize_lowercases_and_splits():
    assert tokenize("The Moon, 27 days!") == ["the", "moon", "27", "days"]


def test_retrieve_returns_relevant_doc_first():
    r = BM25Retriever(CORPUS)
    ranking = r.retrieve("how many hearts does an octopus have", k=3)
    assert ranking[0] == "d3"
    assert len(ranking) == 3


def test_retrieve_is_deterministic_across_instances():
    a, b = BM25Retriever(CORPUS), BM25Retriever(CORPUS)
    for query in ["moon orbit", "sun", "blue blood"]:
        assert a.retrieve(query, k=3) == b.retrieve(query, k=3)


def test_fingerprint_changes_with_corpus():
    a = BM25Retriever(CORPUS)
    b = BM25Retriever({**CORPUS, "d4": "mars is the fourth planet"})
    assert a.fingerprint() == BM25Retriever(CORPUS).fingerprint()
    assert a.fingerprint() != b.fingerprint()


def test_k_larger_than_corpus_is_safe():
    r = BM25Retriever(CORPUS)
    assert len(r.retrieve("moon", k=50)) == 3
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_retriever.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.retriever'`

- [ ] **Step 3: Implement `retrieval_eval/retriever.py`**

```python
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
        self._bm25 = BM25Okapi([tokenize(corpus[i]) for i in self._ids])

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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_retriever.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```powershell
git add retrieval_eval/retriever.py tests/test_retriever.py; git commit -m "feat: retriever protocol and deterministic bm25 reference"
```

---

### Task 5: Runner with aggregation and determinism verification

**Files:**
- Create: `retrieval_eval/runner.py`, `tests/fixtures/mini_corpus.jsonl`, `tests/fixtures/mini_golden.jsonl`
- Test: `tests/test_runner.py`

**Interfaces:**
- Consumes: `METRICS`, `GoldenExample`, `Retriever`, `dataset_sha`.
- Produces: `run_eval(retriever, examples, k=10, verify=False) -> dict` returning:

```json
{
  "schema_version": 1,
  "retriever": "bm25",
  "fingerprint": "…",
  "k": 10,
  "dataset_sha": "…",
  "n_queries": 4,
  "aggregates": {"hit@1": 0.75, "...": "mean of non-null per-query values"},
  "by_query_type": {"factoid": {"hit@1": 1.0}},
  "per_query": [{"query_id": "q1", "query_type": "factoid", "ranking": ["d1"], "metrics": {"hit@1": 1.0}}]
}
```

No timestamp anywhere in this dict, by design.

- [ ] **Step 1: Create the committed fixtures**

`tests/fixtures/mini_corpus.jsonl`:
```json
{"doc_id": "d1", "text": "the moon orbits the earth every 27 days"}
{"doc_id": "d2", "text": "the earth orbits the sun once a year"}
{"doc_id": "d3", "text": "mars is the fourth planet from the sun"}
{"doc_id": "d4", "text": "a lunar eclipse happens when earth blocks sunlight from the moon"}
{"doc_id": "d5", "text": "octopuses have three hearts and blue blood"}
{"doc_id": "d6", "text": "squid have three hearts like their octopus relatives"}
{"doc_id": "d7", "text": "the sun is a main sequence star"}
{"doc_id": "d8", "text": "tides on earth are caused mainly by the moon"}
```

`tests/fixtures/mini_golden.jsonl`:
```json
{"confusers": ["d4", "d8"], "gold": {"d1": 1}, "provenance": {"created_by": "fixture", "reviewed_at": null, "reviewed_by": null, "source": "human"}, "query": "how long does the moon take to orbit the earth", "query_id": "q1", "query_type": "factoid"}
{"confusers": ["d6"], "gold": {"d5": 1}, "provenance": {"created_by": "fixture", "reviewed_at": null, "reviewed_by": null, "source": "human"}, "query": "how many hearts does an octopus have", "query_id": "q2", "query_type": "factoid"}
{"confusers": [], "gold": {"d8": 1}, "provenance": {"created_by": "fixture", "reviewed_at": null, "reviewed_by": null, "source": "human"}, "query": "what causes tides on earth", "query_id": "q3", "query_type": "factoid"}
{"confusers": ["d2"], "gold": {"d7": 1}, "provenance": {"created_by": "fixture", "reviewed_at": null, "reviewed_by": null, "source": "human"}, "query": "what kind of star is the sun", "query_id": "q4", "query_type": "lookup"}
```

- [ ] **Step 2: Write the failing tests**

`tests/test_runner.py`:
```python
import json
from pathlib import Path

import pytest

from retrieval_eval.dataset import load_corpus, load_golden_set
from retrieval_eval.retriever import BM25Retriever
from retrieval_eval.runner import run_eval

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture()
def setup():
    corpus = load_corpus(FIXTURES / "mini_corpus.jsonl")
    examples = load_golden_set(FIXTURES / "mini_golden.jsonl")
    return BM25Retriever(corpus), examples


def test_run_shape(setup):
    retriever, examples = setup
    run = run_eval(retriever, examples, k=5)
    assert run["schema_version"] == 1
    assert run["retriever"] == "bm25"
    assert run["n_queries"] == 4
    assert set(run["aggregates"]) == {"hit@1", "hit@3", "hit@5", "mrr",
                                      "ndcg@10", "gold_rank", "confusers_above_gold"}
    assert set(run["by_query_type"]) == {"factoid", "lookup"}
    assert [r["query_id"] for r in run["per_query"]] == ["q1", "q2", "q3", "q4"]
    assert "timestamp" not in json.dumps(run)


def test_run_is_deterministic(setup):
    retriever, examples = setup
    a = run_eval(retriever, examples, k=5)
    b = run_eval(retriever, examples, k=5)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_aggregates_skip_none(setup):
    retriever, examples = setup
    run = run_eval(retriever, examples, k=5)
    # q3 has no confusers, so the aggregate averages the other three queries only
    per = [r["metrics"]["confusers_above_gold"] for r in run["per_query"]
           if r["metrics"]["confusers_above_gold"] is not None]
    assert len(per) == 3
    assert run["aggregates"]["confusers_above_gold"] == pytest.approx(sum(per) / 3)


def test_verify_catches_nondeterministic_retriever(setup):
    _, examples = setup

    class Flaky:
        name = "flaky"
        def __init__(self):
            self.calls = 0
        def retrieve(self, query, k):
            self.calls += 1
            return ["d1", "d2"] if self.calls % 2 else ["d2", "d1"]
        def fingerprint(self):
            return "flaky"

    with pytest.raises(RuntimeError, match="nondeterministic"):
        run_eval(Flaky(), examples, k=2, verify=True)
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_runner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.runner'`

- [ ] **Step 4: Implement `retrieval_eval/runner.py`**

```python
"""execute an eval and produce the canonical run record.

the run dict is the machine-readable artifact everything else derives from.
it contains no timestamps: same corpus + same queries + same retriever must
produce a byte-identical record.
"""
from __future__ import annotations

from retrieval_eval.dataset import GoldenExample, dataset_sha
from retrieval_eval.metrics import METRICS
from retrieval_eval.retriever import Retriever


def _aggregate(rows: list[dict]) -> dict:
    out = {}
    for name in METRICS:
        vals = [r["metrics"][name] for r in rows if r["metrics"][name] is not None]
        out[name] = round(sum(vals) / len(vals), 6) if vals else None
    return out


def run_eval(retriever: Retriever, examples: list[GoldenExample],
             k: int = 10, verify: bool = False) -> dict:
    per_query = []
    for ex in sorted(examples, key=lambda e: e.query_id):
        ranking = retriever.retrieve(ex.query, k)
        if verify and retriever.retrieve(ex.query, k) != ranking:
            raise RuntimeError(f"nondeterministic retriever on {ex.query_id}: "
                               "two identical calls returned different rankings")
        per_query.append({
            "query_id": ex.query_id,
            "query_type": ex.query_type,
            "ranking": ranking,
            "metrics": {name: fn(ranking, ex) for name, fn in METRICS.items()},
        })
    types = sorted({r["query_type"] for r in per_query})
    return {
        "schema_version": 1,
        "retriever": retriever.name,
        "fingerprint": retriever.fingerprint(),
        "k": k,
        "dataset_sha": dataset_sha(examples),
        "n_queries": len(per_query),
        "aggregates": _aggregate(per_query),
        "by_query_type": {
            t: _aggregate([r for r in per_query if r["query_type"] == t])
            for t in types
        },
        "per_query": per_query,
    }
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_runner.py -v`
Expected: all PASS

- [ ] **Step 6: Commit**

```powershell
git add retrieval_eval/runner.py tests/test_runner.py tests/fixtures; git commit -m "feat: eval runner with timestamp-free run record and verify mode"
```

---

### Task 6: Snapshot diff and gates

**Files:**
- Create: `retrieval_eval/snapshot.py`, `retrieval-eval.toml`
- Test: `tests/test_snapshot.py`

**Interfaces:**
- Consumes: run dicts from `run_eval`, `LOWER_IS_BETTER` from metrics.
- Produces:
  - `diff_runs(baseline: dict, run: dict) -> dict` with keys `same_fingerprint: bool`, `same_dataset: bool`, `metrics: dict[str, {"baseline", "current", "delta"}]`
  - `check_gates(diff: dict, gates: dict[str, float]) -> list[str]` (empty list = pass; gates map metric name to max allowed worsening)

- [ ] **Step 1: Write the failing tests**

`tests/test_snapshot.py`:
```python
from retrieval_eval.snapshot import check_gates, diff_runs


def make_run(aggregates, fingerprint="fp", dataset_sha="ds"):
    return {"fingerprint": fingerprint, "dataset_sha": dataset_sha,
            "aggregates": aggregates}


def test_diff_computes_deltas():
    d = diff_runs(make_run({"hit@3": 0.80}), make_run({"hit@3": 0.75}))
    assert d["metrics"]["hit@3"] == {"baseline": 0.80, "current": 0.75,
                                     "delta": -0.05}
    assert d["same_fingerprint"] and d["same_dataset"]


def test_diff_flags_dataset_mismatch():
    d = diff_runs(make_run({}, dataset_sha="a"), make_run({}, dataset_sha="b"))
    assert d["same_dataset"] is False


def test_gate_passes_within_threshold():
    d = diff_runs(make_run({"hit@3": 0.80}), make_run({"hit@3": 0.79}))
    assert check_gates(d, {"hit@3": 0.02}) == []


def test_gate_fails_on_regression():
    d = diff_runs(make_run({"hit@3": 0.80}), make_run({"hit@3": 0.70}))
    violations = check_gates(d, {"hit@3": 0.02})
    assert len(violations) == 1 and "hit@3" in violations[0]


def test_gate_is_direction_aware_for_rank_metrics():
    # gold_rank going up is worse
    worse = diff_runs(make_run({"gold_rank": 2.0}), make_run({"gold_rank": 4.0}))
    better = diff_runs(make_run({"gold_rank": 4.0}), make_run({"gold_rank": 2.0}))
    assert check_gates(worse, {"gold_rank": 0.5}) != []
    assert check_gates(better, {"gold_rank": 0.5}) == []


def test_gate_fails_on_incomparable_datasets():
    d = diff_runs(make_run({"hit@3": 0.8}, dataset_sha="a"),
                  make_run({"hit@3": 0.8}, dataset_sha="b"))
    assert any("dataset" in v for v in check_gates(d, {}))


def test_gate_fails_on_missing_metric():
    d = diff_runs(make_run({}), make_run({}))
    assert any("missing" in v for v in check_gates(d, {"hit@3": 0.02}))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_snapshot.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.snapshot'`

- [ ] **Step 3: Implement `retrieval_eval/snapshot.py`**

```python
"""baseline diffing and quality gates.

a baseline is just a committed run json. gates map metric name to the maximum
allowed worsening; direction comes from metrics.LOWER_IS_BETTER.
"""
from __future__ import annotations

from retrieval_eval.metrics import LOWER_IS_BETTER


def diff_runs(baseline: dict, run: dict) -> dict:
    metrics = {}
    for name in sorted(set(baseline["aggregates"]) | set(run["aggregates"])):
        b = baseline["aggregates"].get(name)
        c = run["aggregates"].get(name)
        delta = None if b is None or c is None else round(c - b, 6)
        metrics[name] = {"baseline": b, "current": c, "delta": delta}
    return {
        "same_fingerprint": baseline.get("fingerprint") == run.get("fingerprint"),
        "same_dataset": baseline.get("dataset_sha") == run.get("dataset_sha"),
        "metrics": metrics,
    }


def check_gates(diff: dict, gates: dict[str, float]) -> list[str]:
    violations = []
    if not diff["same_dataset"]:
        violations.append("dataset changed: baseline and run are not comparable")
    for name, allowed in sorted(gates.items()):
        m = diff["metrics"].get(name)
        if m is None or m["delta"] is None:
            violations.append(f"{name}: metric missing from baseline or run")
            continue
        worse = (m["delta"] > allowed) if name in LOWER_IS_BETTER \
            else (m["delta"] < -allowed)
        if worse:
            violations.append(
                f"{name}: {m['baseline']} -> {m['current']} "
                f"(delta {m['delta']}, allowed worsening {allowed})")
    return violations
```

- [ ] **Step 4: Write `retrieval-eval.toml` (repo root)**

```toml
# quality gates: max allowed worsening per metric, checked by `retrieval-eval gate`.
# direction is metric-aware: hit@3 dropping is a regression, gold_rank rising is.
[gates]
"hit@3" = 0.02
"ndcg@10" = 0.02
"gold_rank" = 0.5
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_snapshot.py -v`
Expected: all PASS

- [ ] **Step 6: Commit**

```powershell
git add retrieval_eval/snapshot.py retrieval-eval.toml tests/test_snapshot.py; git commit -m "feat: baseline diff and direction-aware quality gates"
```

---

### Task 7: CLI with run, diff, and gate commands

**Files:**
- Create: `retrieval_eval/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: everything from tasks 2-6.
- Produces: `main(argv: list[str] | None = None) -> int`. Subcommands:
  - `retrieval-eval run --corpus C --dataset D --out O [--k 10] [--verify]`
  - `retrieval-eval diff BASELINE RUN`
  - `retrieval-eval gate BASELINE RUN [--config retrieval-eval.toml]`
- Later tasks append subcommands to the same parser (`report`, `fetch-scifact`, `mine-confusers`, `review`, `genq`, `audit`).

- [ ] **Step 1: Write the failing tests**

`tests/test_cli.py`:
```python
import json
from pathlib import Path

from retrieval_eval.cli import main

FIXTURES = Path(__file__).parent / "fixtures"


def run_args(tmp_path, out="run.json"):
    return ["run", "--corpus", str(FIXTURES / "mini_corpus.jsonl"),
            "--dataset", str(FIXTURES / "mini_golden.jsonl"),
            "--k", "5", "--out", str(tmp_path / out)]


def test_run_writes_run_json(tmp_path):
    assert main(run_args(tmp_path)) == 0
    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert run["retriever"] == "bm25" and run["n_queries"] == 4


def test_gate_passes_against_own_baseline(tmp_path):
    main(run_args(tmp_path, "baseline.json"))
    main(run_args(tmp_path, "run.json"))
    cfg = tmp_path / "retrieval-eval.toml"
    cfg.write_text('[gates]\n"hit@3" = 0.02\n', encoding="utf-8")
    code = main(["gate", str(tmp_path / "baseline.json"),
                 str(tmp_path / "run.json"), "--config", str(cfg)])
    assert code == 0


def test_gate_fails_on_regression(tmp_path, capsys):
    main(run_args(tmp_path, "baseline.json"))
    main(run_args(tmp_path, "run.json"))
    # sabotage the new run to force a regression
    run_path = tmp_path / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["aggregates"]["hit@3"] = 0.0
    run_path.write_text(json.dumps(run), encoding="utf-8")
    cfg = tmp_path / "retrieval-eval.toml"
    cfg.write_text('[gates]\n"hit@3" = 0.02\n', encoding="utf-8")
    code = main(["gate", str(tmp_path / "baseline.json"), str(run_path),
                 "--config", str(cfg)])
    assert code == 1
    assert "hit@3" in capsys.readouterr().out


def test_diff_prints_table(tmp_path, capsys):
    main(run_args(tmp_path, "baseline.json"))
    main(run_args(tmp_path, "run.json"))
    assert main(["diff", str(tmp_path / "baseline.json"),
                 str(tmp_path / "run.json")]) == 0
    out = capsys.readouterr().out
    assert "hit@3" in out and "delta" in out
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_cli.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.cli'`

- [ ] **Step 3: Implement `retrieval_eval/cli.py`**

```python
"""argparse entrypoint. every subcommand is a small function taking parsed args."""
from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

from retrieval_eval.dataset import load_corpus, load_golden_set
from retrieval_eval.retriever import BM25Retriever
from retrieval_eval.runner import run_eval
from retrieval_eval.snapshot import check_gates, diff_runs


def _load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cmd_run(args) -> int:
    corpus = load_corpus(Path(args.corpus))
    examples = load_golden_set(Path(args.dataset))
    retriever = BM25Retriever(corpus)
    run = run_eval(retriever, examples, k=args.k, verify=args.verify)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {out} ({run['n_queries']} queries)")
    return 0


def _cmd_diff(args) -> int:
    diff = diff_runs(_load_json(args.baseline), _load_json(args.run))
    print(f"{'metric':<24}{'baseline':>12}{'current':>12}{'delta':>12}")
    for name, m in diff["metrics"].items():
        base = "-" if m["baseline"] is None else f"{m['baseline']:.4f}"
        cur = "-" if m["current"] is None else f"{m['current']:.4f}"
        delta = "-" if m["delta"] is None else f"{m['delta']:+.4f}"
        print(f"{name:<24}{base:>12}{cur:>12}{delta:>12}")
    if not diff["same_fingerprint"]:
        print("note: retriever fingerprints differ")
    if not diff["same_dataset"]:
        print("warning: datasets differ, numbers are not comparable")
    return 0


def _cmd_gate(args) -> int:
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    diff = diff_runs(_load_json(args.baseline), _load_json(args.run))
    violations = check_gates(diff, cfg.get("gates", {}))
    for v in violations:
        print(f"gate violation: {v}")
    if not violations:
        print("all gates passed")
    return 1 if violations else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="retrieval-eval")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="evaluate a retriever against a golden set")
    p.add_argument("--corpus", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--verify", action="store_true",
                   help="retrieve every query twice and fail on mismatch")
    p.set_defaults(fn=_cmd_run)

    p = sub.add_parser("diff", help="compare two run files")
    p.add_argument("baseline")
    p.add_argument("run")
    p.set_defaults(fn=_cmd_diff)

    p = sub.add_parser("gate", help="fail (exit 1) if the run regresses past thresholds")
    p.add_argument("baseline")
    p.add_argument("run")
    p.add_argument("--config", default="retrieval-eval.toml")
    p.set_defaults(fn=_cmd_gate)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_cli.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```powershell
git add retrieval_eval/cli.py tests/test_cli.py; git commit -m "feat: cli with run, diff, and gate commands"
```

---

### Task 8: SciFact benchmark support

**Files:**
- Create: `retrieval_eval/beir.py`
- Modify: `retrieval_eval/cli.py` (add `fetch-scifact`)
- Test: `tests/test_beir.py`

**Interfaces:**
- Produces:
  - `convert_beir(beir_dir: Path, split: str = "test") -> tuple[dict[str, str], list[GoldenExample]]`
  - `fetch(url: str, dest_dir: Path) -> Path` (download + extract a beir zip, cached)
  - `SCIFACT_URL: str`
  - CLI: `retrieval-eval fetch-scifact --out data/scifact` writing `corpus.jsonl` and `golden.jsonl` in our formats

- [ ] **Step 1: Write the failing tests (fixture-based, no network)**

`tests/test_beir.py`:
```python
import json
from pathlib import Path

import pytest

from retrieval_eval.beir import convert_beir

BEIR_CORPUS = [
    {"_id": "c1", "title": "tides", "text": "tides are caused by the moon"},
    {"_id": "c2", "title": "", "text": "the sun is a star"},
    {"_id": "c3", "title": "mars", "text": "mars is the fourth planet"},
]
BEIR_QUERIES = [
    {"_id": "b1", "text": "what causes tides"},
    {"_id": "b2", "text": "what is the sun"},
    {"_id": "b3", "text": "query with no qrels row"},
]
QRELS = "query-id\tcorpus-id\tscore\nb1\tc1\t1\nb2\tc2\t1\nb2\tc3\t0\n"


@pytest.fixture()
def beir_dir(tmp_path):
    (tmp_path / "qrels").mkdir()
    with open(tmp_path / "corpus.jsonl", "w", encoding="utf-8") as f:
        for row in BEIR_CORPUS:
            f.write(json.dumps(row) + "\n")
    with open(tmp_path / "queries.jsonl", "w", encoding="utf-8") as f:
        for row in BEIR_QUERIES:
            f.write(json.dumps(row) + "\n")
    (tmp_path / "qrels" / "test.tsv").write_text(QRELS, encoding="utf-8")
    return tmp_path


def test_convert_builds_corpus_with_title_prefix(beir_dir):
    corpus, _ = convert_beir(beir_dir)
    assert corpus["c1"] == "tides tides are caused by the moon"
    assert corpus["c2"] == "the sun is a star"


def test_convert_only_keeps_queries_with_positive_qrels(beir_dir):
    _, examples = convert_beir(beir_dir)
    assert [e.query_id for e in examples] == ["b1", "b2"]
    # score 0 rows are non-relevant judgments, not gold
    assert examples[1].gold == {"c2": 1}


def test_convert_stamps_benchmark_provenance(beir_dir):
    _, examples = convert_beir(beir_dir)
    assert examples[0].provenance.source == "benchmark"
    assert examples[0].query_type == "benchmark"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_beir.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.beir'`

- [ ] **Step 3: Implement `retrieval_eval/beir.py`**

```python
"""download and convert beir-format benchmarks (scifact for v1)."""
from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path

from retrieval_eval.dataset import GoldenExample, Provenance

SCIFACT_URL = ("https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/"
               "datasets/scifact.zip")


def fetch(url: str, dest_dir: Path) -> Path:
    # download and extract once; reuse the cached extraction afterwards
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = url.rsplit("/", 1)[-1].removesuffix(".zip")
    extracted = dest_dir / name
    if extracted.exists():
        return extracted
    zip_path = dest_dir / f"{name}.zip"
    if not zip_path.exists():
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest_dir)
    return extracted


def convert_beir(beir_dir: Path, split: str = "test") -> tuple[dict[str, str], list[GoldenExample]]:
    corpus: dict[str, str] = {}
    with open(beir_dir / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            corpus[raw["_id"]] = (raw.get("title", "") + " " + raw["text"]).strip()

    queries: dict[str, str] = {}
    with open(beir_dir / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            queries[raw["_id"]] = raw["text"]

    gold: dict[str, dict[str, int]] = {}
    with open(beir_dir / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        next(f)  # header row
        for line in f:
            qid, did, score = line.strip().split("\t")
            if int(score) >= 1:
                gold.setdefault(qid, {})[did] = int(score)

    prov = Provenance(source="benchmark", created_by=f"beir:{beir_dir.name}")
    examples = [
        GoldenExample(query_id=qid, query=queries[qid], gold=g,
                      provenance=prov, query_type="benchmark")
        for qid, g in sorted(gold.items())
    ]
    return corpus, examples
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_beir.py -v`
Expected: all PASS

- [ ] **Step 5: Add the `fetch-scifact` subcommand**

In `retrieval_eval/cli.py`, add imports and command:

```python
from retrieval_eval.beir import SCIFACT_URL, convert_beir, fetch
from retrieval_eval.dataset import save_corpus, save_golden_set
```

```python
def _cmd_fetch_scifact(args) -> int:
    out = Path(args.out)
    beir_dir = fetch(SCIFACT_URL, out / "raw")
    corpus, examples = convert_beir(beir_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_corpus(corpus, out / "corpus.jsonl")
    save_golden_set(examples, out / "golden.jsonl")
    print(f"wrote {len(corpus)} docs and {len(examples)} queries to {out}")
    return 0
```

And in `main()`:
```python
    p = sub.add_parser("fetch-scifact", help="download scifact and convert to harness formats")
    p.add_argument("--out", default="data/scifact")
    p.set_defaults(fn=_cmd_fetch_scifact)
```

- [ ] **Step 6: Add the slow validity test**

Append to `tests/test_beir.py`:
```python
@pytest.mark.slow
def test_scifact_bm25_lands_in_published_ballpark():
    # beir paper reports bm25 (elasticsearch, multifield) ndcg@10 = 0.665 on
    # scifact. rank-bm25 with a naive tokenizer will differ; we assert the
    # ballpark and document the exact number in the readme.
    from retrieval_eval.beir import SCIFACT_URL, fetch
    from retrieval_eval.retriever import BM25Retriever
    from retrieval_eval.runner import run_eval

    beir_dir = fetch(SCIFACT_URL, Path("data") / "raw")
    corpus, examples = convert_beir(beir_dir)
    run = run_eval(BM25Retriever(corpus), examples, k=10)
    assert 0.55 <= run["aggregates"]["ndcg@10"] <= 0.75
```

- [ ] **Step 7: Run fast tests, then the slow test once locally**

Run: `.venv/Scripts/python.exe -m pytest -v` (fast suite green)
Run: `.venv/Scripts/python.exe -m pytest tests/test_beir.py -m slow -v` (downloads ~3 MB, builds a 5k-doc index; expect 1-3 minutes)
Expected: PASS. Record the measured ndcg@10 for the README (task 10).

- [ ] **Step 8: Commit**

```powershell
git add retrieval_eval/beir.py retrieval_eval/cli.py tests/test_beir.py; git commit -m "feat: scifact fetch, beir conversion, and published-baseline sanity test"
```

---

### Task 9: Self-contained HTML report

**Files:**
- Create: `retrieval_eval/report.py`
- Modify: `retrieval_eval/cli.py` (add `report`)
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: run dict, optional diff dict from `diff_runs`, `LOWER_IS_BETTER`.
- Produces:
  - `render_report(run: dict, diff: dict | None = None) -> str` (full html document, zero external resources)
  - CLI: `retrieval-eval report RUN [--baseline BASELINE] --out report.html`

- [ ] **Step 1: Write the failing tests**

`tests/test_report.py`:
```python
from pathlib import Path

from retrieval_eval.dataset import load_corpus, load_golden_set
from retrieval_eval.report import render_report
from retrieval_eval.retriever import BM25Retriever
from retrieval_eval.runner import run_eval
from retrieval_eval.snapshot import diff_runs

FIXTURES = Path(__file__).parent / "fixtures"


def make_run():
    corpus = load_corpus(FIXTURES / "mini_corpus.jsonl")
    examples = load_golden_set(FIXTURES / "mini_golden.jsonl")
    return run_eval(BM25Retriever(corpus), examples, k=5)


def test_report_contains_aggregates_and_types():
    html = render_report(make_run())
    assert "hit@3" in html and "ndcg@10" in html
    assert "factoid" in html and "lookup" in html
    assert "q1" in html  # per-query section


def test_report_is_self_contained():
    html = render_report(make_run())
    assert "<script src" not in html
    assert "<link" not in html
    assert "https://" not in html


def test_report_escapes_html_in_queries():
    run = make_run()
    run["per_query"][0]["query_id"] = "<script>alert(1)</script>"
    assert "<script>alert(1)" not in render_report(run)


def test_report_shows_regressions_when_diffed():
    baseline, run = make_run(), make_run()
    baseline["aggregates"]["hit@3"] = 1.0
    run["aggregates"]["hit@3"] = 0.5
    html = render_report(run, diff_runs(baseline, run))
    assert "regression" in html
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_report.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.report'`

- [ ] **Step 3: Implement `retrieval_eval/report.py`**

```python
"""self-contained html report derived from the run json. stdlib only."""
from __future__ import annotations

from html import escape

from retrieval_eval.metrics import LOWER_IS_BETTER

CSS = """
body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 70rem;
       padding: 0 1rem; color: #1a1a1a; }
table { border-collapse: collapse; margin: 1rem 0; width: 100%; }
th, td { border: 1px solid #ccc; padding: 0.35rem 0.6rem; text-align: left;
         font-variant-numeric: tabular-nums; }
th { background: #f2f2f2; }
.regression { background: #fde8e8; font-weight: 600; }
.improvement { background: #e8f5e9; }
caption { text-align: left; font-weight: 600; padding: 0.3rem 0; }
.meta { color: #555; font-size: 0.9rem; }
"""


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.4f}"


def _delta_class(name: str, delta) -> str:
    if delta is None or delta == 0:
        return ""
    worse = (delta > 0) if name in LOWER_IS_BETTER else (delta < 0)
    return "regression" if worse else "improvement"


def _agg_table(caption: str, aggregates: dict, diff: dict | None) -> str:
    rows = []
    for name in sorted(aggregates):
        cells = f"<td>{escape(name)}</td><td>{_fmt(aggregates[name])}</td>"
        if diff is not None:
            m = diff["metrics"].get(name, {})
            delta = m.get("delta")
            cls = _delta_class(name, delta)
            cells += (f"<td>{_fmt(m.get('baseline'))}</td>"
                      f"<td class=\"{cls}\">{_fmt(delta)}"
                      f"{' regression' if cls == 'regression' else ''}</td>")
        rows.append(f"<tr>{cells}</tr>")
    head = "<th>metric</th><th>value</th>"
    if diff is not None:
        head += "<th>baseline</th><th>delta</th>"
    return (f"<table><caption>{escape(caption)}</caption>"
            f"<tr>{head}</tr>{''.join(rows)}</table>")


def render_report(run: dict, diff: dict | None = None) -> str:
    parts = [
        "<!doctype html><html><head><meta charset=\"utf-8\">",
        f"<title>eval report: {escape(run['retriever'])}</title>",
        f"<style>{CSS}</style></head><body>",
        f"<h1>retrieval eval report</h1>",
        f"<p class=\"meta\">retriever: {escape(run['retriever'])} | "
        f"k: {run['k']} | queries: {run['n_queries']} | "
        f"fingerprint: {escape(run['fingerprint'][:12])} | "
        f"dataset: {escape(run['dataset_sha'][:12])}</p>",
        _agg_table("overall", run["aggregates"], diff),
        "<h2>by query type</h2>",
    ]
    for qtype in sorted(run["by_query_type"]):
        parts.append(_agg_table(qtype, run["by_query_type"][qtype], None))

    parts.append("<h2>per query</h2><table>"
                 "<tr><th>query id</th><th>type</th><th>gold rank</th>"
                 "<th>mrr</th><th>confusers above gold</th></tr>")
    # worst first so problems are at the top
    def sort_key(row):
        gr = row["metrics"]["gold_rank"]
        return (gr is not None, -(gr or 0))
    for row in sorted(run["per_query"], key=sort_key):
        m = row["metrics"]
        missed = m["gold_rank"] is None
        cls = " class=\"regression\"" if missed else ""
        parts.append(
            f"<tr{cls}><td>{escape(row['query_id'])}</td>"
            f"<td>{escape(row['query_type'])}</td>"
            f"<td>{'missing' if missed else _fmt(m['gold_rank'])}</td>"
            f"<td>{_fmt(m['mrr'])}</td>"
            f"<td>{_fmt(m['confusers_above_gold'])}</td></tr>")
    parts.append("</table></body></html>")
    return "".join(parts)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_report.py -v`
Expected: all PASS

- [ ] **Step 5: Add the `report` subcommand to `retrieval_eval/cli.py`**

```python
from retrieval_eval.report import render_report
```

```python
def _cmd_report(args) -> int:
    run = _load_json(args.run)
    diff = None
    if args.baseline:
        diff = diff_runs(_load_json(args.baseline), run)
    Path(args.out).write_text(render_report(run, diff), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0
```

```python
    p = sub.add_parser("report", help="render a self-contained html report")
    p.add_argument("run")
    p.add_argument("--baseline")
    p.add_argument("--out", default="report.html")
    p.set_defaults(fn=_cmd_report)
```

Add a CLI test in `tests/test_cli.py`:
```python
def test_report_command_writes_html(tmp_path):
    main(run_args(tmp_path))
    code = main(["report", str(tmp_path / "run.json"),
                 "--out", str(tmp_path / "report.html")])
    assert code == 0
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "retrieval eval report" in html
```

- [ ] **Step 6: Run the full fast suite**

Run: `.venv/Scripts/python.exe -m pytest -v`
Expected: all PASS

- [ ] **Step 7: Commit**

```powershell
git add retrieval_eval/report.py retrieval_eval/cli.py tests/test_report.py tests/test_cli.py; git commit -m "feat: self-contained html report with regression highlighting"
```

---

### Task 10: CI workflow, committed baseline, README (Milestone 1 ships here)

**Files:**
- Create: `.github/workflows/eval.yml`, `baselines/mini_bm25.json`, `README.md`

**Interfaces:**
- Consumes: the CLI and the mini fixtures (committed in task 5).
- Produces: a CI pipeline that runs tests and demonstrates the gate against a committed baseline.

- [ ] **Step 1: Generate and commit the baseline**

```powershell
.venv/Scripts/retrieval-eval.exe run --corpus tests/fixtures/mini_corpus.jsonl --dataset tests/fixtures/mini_golden.jsonl --k 5 --out baselines/mini_bm25.json
```

Then verify the gate passes against itself:
```powershell
.venv/Scripts/retrieval-eval.exe gate baselines/mini_bm25.json baselines/mini_bm25.json
```
Expected: `all gates passed`, exit code 0.

- [ ] **Step 2: Write `.github/workflows/eval.yml`**

```yaml
name: eval
on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -e .[dev]
      - run: pytest -v

  gate:
    # regenerate the run on ci and gate it against the committed baseline.
    # this doubles as a cross-platform determinism check: the baseline was
    # produced on windows, the run happens on linux.
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -e .
      - run: retrieval-eval run --corpus tests/fixtures/mini_corpus.jsonl --dataset tests/fixtures/mini_golden.jsonl --k 5 --verify --out run.json
      - run: retrieval-eval gate baselines/mini_bm25.json run.json
      - run: retrieval-eval report run.json --baseline baselines/mini_bm25.json --out report.html
      - uses: actions/upload-artifact@v4
        with:
          name: eval-report
          path: report.html
```

- [ ] **Step 3: Write `README.md`**

Fill in the measured scifact ndcg@10 from task 8 step 7 where marked. Content:

```markdown
# retrieval-eval

A retrieval evaluation harness built the way a test-framework engineer would
build it: deterministic, reproducible, CI-gated, with the LLM strictly as an
auditor. Evals as regression tests, not vibes.

## Thesis

An eval harness is a test suite for a nondeterministic system. Most eval tools
lean on LLM-as-judge, which is expensive, non-reproducible, and unauditable.
This project inverts that:

- **Deterministic first.** If a rule can compute it, a model shouldn't.
  Every score here (hit@k, MRR, nDCG, gold rank, confuser rank) is a pure
  function. Same corpus + same queries + same retriever = the same numbers,
  and `run --verify` proves your retriever holds up its end.
- **LLM as auditor, never as scorer.** The optional `audit` command flags
  suspect golden labels and defensible misses for human review. Remove it
  entirely and you still get a complete, defensible score.
- **Snapshot to git.** Runs are timestamp-free JSON. Baselines are committed,
  diffed run-over-run, and gate CI: if hit@3 regresses past your threshold,
  the build fails.
- **Retrieval only, on purpose.** Conflating retrieval quality with generation
  quality is the most common mistake in RAG evaluation; when the answer is bad
  you can't tell which half failed. This tool measures retrieval in isolation.

## Quickstart

    pip install -e .
    retrieval-eval fetch-scifact --out data/scifact
    retrieval-eval run --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/scifact_bm25.json
    retrieval-eval report runs/scifact_bm25.json --out report.html

Gate a new run against a committed baseline:

    retrieval-eval gate baselines/scifact_bm25.json runs/scifact_bm25.json

## Validity

On BEIR SciFact, the bundled BM25 retriever scores nDCG@10 = <MEASURED> against
the published Elasticsearch BM25 baseline of 0.665. The difference comes from
the BM25 variant and tokenizer, not the harness; the metric implementations
follow trec_eval conventions (linear nDCG gain).

## Evaluating your own retriever

Implement three members and pass it to `run_eval`:

    class MyRetriever:
        name = "my-retriever"
        def retrieve(self, query: str, k: int) -> list[str]: ...  # doc_ids, best first
        def fingerprint(self) -> str: ...  # stable hash of your config

## Golden-set schema

One JSON object per line:

    {"query_id": "q1", "query": "...", "gold": {"doc7": 1}, "confusers": ["doc9"],
     "query_type": "factoid",
     "provenance": {"source": "human", "created_by": "shawn", "reviewed_by": null, "reviewed_at": null}}

Confusers are hard negatives: documents that look right but aren't, which the
retriever must rank below gold. `confusers_above_gold` measures how often it
fails to. Every label carries provenance; nothing enters the set without a
source, and LLM-generated candidates require human review before admission.
```

- [ ] **Step 4: Run the full fast suite one more time**

Run: `.venv/Scripts/python.exe -m pytest -v`
Expected: all PASS

- [ ] **Step 5: Commit and tag milestone 1**

```powershell
git add -A; git commit -m "feat: ci gate workflow, committed baseline, readme"; git tag v0.1.0
```

---

### Task 11: Deterministic confuser mining (Milestone 2 starts)

**Files:**
- Create: `retrieval_eval/mining.py`
- Modify: `retrieval_eval/cli.py` (add `mine-confusers`)
- Test: `tests/test_mining.py`

**Interfaces:**
- Consumes: `Retriever`, `GoldenExample`, corpus dict.
- Produces:
  - `mine_confusers(retriever, examples, corpus, depth=20, per_query=5) -> list[dict]` where each candidate is `{"kind": "confuser", "query_id", "query", "doc_id", "snippet"}`
  - CLI: `retrieval-eval mine-confusers --corpus C --dataset D --out candidates.json [--depth 20] [--per-query 5]`
- Candidates are *proposals only*; task 12's review queue admits them.

- [ ] **Step 1: Write the failing tests**

`tests/test_mining.py`:
```python
from pathlib import Path

from retrieval_eval.dataset import load_corpus, load_golden_set
from retrieval_eval.mining import mine_confusers
from retrieval_eval.retriever import BM25Retriever

FIXTURES = Path(__file__).parent / "fixtures"


def setup():
    corpus = load_corpus(FIXTURES / "mini_corpus.jsonl")
    examples = load_golden_set(FIXTURES / "mini_golden.jsonl")
    return BM25Retriever(corpus), examples, corpus


def test_candidates_exclude_gold_and_existing_confusers():
    retriever, examples, corpus = setup()
    candidates = mine_confusers(retriever, examples, corpus, depth=8, per_query=3)
    by_query = {e.query_id: e for e in examples}
    for c in candidates:
        ex = by_query[c["query_id"]]
        assert c["doc_id"] not in ex.gold
        assert c["doc_id"] not in ex.confusers


def test_candidates_are_high_ranking_near_misses():
    retriever, examples, corpus = setup()
    candidates = mine_confusers(retriever, examples, corpus, depth=8, per_query=2)
    # every candidate must actually appear in the retriever's top `depth`
    for c in candidates:
        assert c["doc_id"] in retriever.retrieve(c["query"], 8)


def test_mining_is_deterministic():
    retriever, examples, corpus = setup()
    a = mine_confusers(retriever, examples, corpus)
    b = mine_confusers(retriever, examples, corpus)
    assert a == b


def test_candidate_shape():
    retriever, examples, corpus = setup()
    c = mine_confusers(retriever, examples, corpus, per_query=1)[0]
    assert c["kind"] == "confuser"
    assert set(c) == {"kind", "query_id", "query", "doc_id", "snippet"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_mining.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.mining'`

- [ ] **Step 3: Implement `retrieval_eval/mining.py`**

```python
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
```

- [ ] **Step 4: Add the CLI subcommand**

In `retrieval_eval/cli.py`:
```python
from retrieval_eval.mining import mine_confusers
```

```python
def _cmd_mine_confusers(args) -> int:
    corpus = load_corpus(Path(args.corpus))
    examples = load_golden_set(Path(args.dataset))
    retriever = BM25Retriever(corpus)
    candidates = mine_confusers(retriever, examples, corpus,
                                depth=args.depth, per_query=args.per_query)
    Path(args.out).write_text(json.dumps(candidates, indent=2, sort_keys=True),
                              encoding="utf-8")
    print(f"wrote {len(candidates)} candidates to {args.out}")
    return 0
```

```python
    p = sub.add_parser("mine-confusers", help="propose hard negatives for review")
    p.add_argument("--corpus", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--depth", type=int, default=20)
    p.add_argument("--per-query", type=int, default=5)
    p.set_defaults(fn=_cmd_mine_confusers)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_mining.py tests/test_cli.py -v`
Expected: all PASS

- [ ] **Step 6: Commit**

```powershell
git add retrieval_eval/mining.py retrieval_eval/cli.py tests/test_mining.py; git commit -m "feat: deterministic confuser mining"
```

---

### Task 12: Human review queue

**Files:**
- Create: `retrieval_eval/review.py`
- Modify: `retrieval_eval/cli.py` (add `review`)
- Test: `tests/test_review.py`

**Interfaces:**
- Consumes: candidate dicts (kind `"confuser"` from task 11, kind `"question"` from task 13), golden set.
- Produces:
  - `review_candidates(candidates, examples, reviewer, today, ask=input, say=print) -> list[GoldenExample]` where `ask` returns `"y"`, `"n"`, or `"q"`; approved confusers are appended to their example with `reviewed_by`/`reviewed_at` stamped; approved questions become new examples (question candidates carry `query_id`, `query`, `query_type`, `gold_doc_id`, `created_by`)
  - CLI: `retrieval-eval review --candidates FILE --dataset D --reviewer NAME`

- [ ] **Step 1: Write the failing tests**

`tests/test_review.py`:
```python
from pathlib import Path

from retrieval_eval.dataset import load_golden_set
from retrieval_eval.review import review_candidates

FIXTURES = Path(__file__).parent / "fixtures"


def examples():
    return load_golden_set(FIXTURES / "mini_golden.jsonl")


CONFUSER = {"kind": "confuser", "query_id": "q3", "query": "what causes tides on earth",
            "doc_id": "d1", "snippet": "the moon orbits the earth"}
QUESTION = {"kind": "question", "query_id": "llm-d3", "query": "which planet is fourth from the sun",
            "query_type": "factoid", "gold_doc_id": "d3", "created_by": "claude-sonnet-5"}


def scripted(answers):
    it = iter(answers)
    return lambda prompt: next(it)


def test_approved_confuser_is_added_with_review_stamp():
    result = review_candidates([CONFUSER], examples(), reviewer="shawn",
                               today="2026-07-12", ask=scripted(["y"]),
                               say=lambda *a: None)
    q3 = next(e for e in result if e.query_id == "q3")
    assert "d1" in q3.confusers
    assert q3.provenance.reviewed_by == "shawn"
    assert q3.provenance.reviewed_at == "2026-07-12"


def test_rejected_candidate_changes_nothing():
    before = examples()
    result = review_candidates([CONFUSER], before, reviewer="shawn",
                               today="2026-07-12", ask=scripted(["n"]),
                               say=lambda *a: None)
    assert sorted(result, key=lambda e: e.query_id) == before


def test_approved_question_becomes_new_example():
    result = review_candidates([QUESTION], examples(), reviewer="shawn",
                               today="2026-07-12", ask=scripted(["y"]),
                               say=lambda *a: None)
    new = next(e for e in result if e.query_id == "llm-d3")
    assert new.gold == {"d3": 1}
    assert new.provenance.source == "llm"
    assert new.provenance.created_by == "claude-sonnet-5"
    assert new.provenance.reviewed_by == "shawn"


def test_quit_stops_early():
    result = review_candidates([CONFUSER, QUESTION], examples(), reviewer="shawn",
                               today="2026-07-12", ask=scripted(["q"]),
                               say=lambda *a: None)
    assert sorted(result, key=lambda e: e.query_id) == examples()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_review.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.review'`

- [ ] **Step 3: Implement `retrieval_eval/review.py`**

```python
"""human review queue. nothing enters the golden set without a person
approving it; provenance records who and when."""
from __future__ import annotations

from dataclasses import replace

from retrieval_eval.dataset import GoldenExample, Provenance, validate_example


def review_candidates(candidates: list[dict], examples: list[GoldenExample],
                      reviewer: str, today: str,
                      ask=input, say=print) -> list[GoldenExample]:
    by_id = {e.query_id: e for e in examples}
    for i, c in enumerate(candidates, 1):
        if c["kind"] == "confuser":
            say(f"[{i}/{len(candidates)}] confuser for {c['query_id']}: {c['query']}")
            say(f"  candidate doc {c['doc_id']}: {c['snippet']}")
        else:
            say(f"[{i}/{len(candidates)}] generated question for doc {c['gold_doc_id']}:")
            say(f"  {c['query']}  (type: {c['query_type']})")
        answer = ask("approve? [y/n/q] ").strip().lower()
        if answer == "q":
            break
        if answer != "y":
            continue
        if c["kind"] == "confuser":
            ex = by_id[c["query_id"]]
            by_id[c["query_id"]] = replace(
                ex,
                confusers=ex.confusers + (c["doc_id"],),
                provenance=replace(ex.provenance, reviewed_by=reviewer,
                                   reviewed_at=today),
            )
        else:
            new = GoldenExample(
                query_id=c["query_id"],
                query=c["query"],
                gold={c["gold_doc_id"]: 1},
                provenance=Provenance(source="llm", created_by=c["created_by"],
                                      reviewed_by=reviewer, reviewed_at=today),
                query_type=c["query_type"],
            )
            validate_example(new)
            by_id[new.query_id] = new
    return list(by_id.values())
```

- [ ] **Step 4: Add the CLI subcommand**

In `retrieval_eval/cli.py`:
```python
from datetime import date

from retrieval_eval.review import review_candidates
```

```python
def _cmd_review(args) -> int:
    candidates = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    examples = load_golden_set(Path(args.dataset))
    updated = review_candidates(candidates, examples, reviewer=args.reviewer,
                                today=date.today().isoformat())
    save_golden_set(updated, Path(args.dataset))
    print(f"saved {args.dataset}")
    return 0
```

(`save_golden_set` is already imported in cli.py from task 8.)

```python
    p = sub.add_parser("review", help="interactively approve candidates into the golden set")
    p.add_argument("--candidates", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--reviewer", required=True)
    p.set_defaults(fn=_cmd_review)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_review.py -v`
Expected: all PASS

- [ ] **Step 6: Commit**

```powershell
git add retrieval_eval/review.py retrieval_eval/cli.py tests/test_review.py; git commit -m "feat: human review queue with provenance stamping"
```

---

### Task 13: LLM question generation

**Files:**
- Create: `retrieval_eval/llm.py`, `retrieval_eval/genq.py`
- Modify: `retrieval_eval/cli.py` (add `genq`)
- Test: `tests/test_genq.py`

**Interfaces:**
- Consumes: corpus dict; a `complete: Callable[[str], str]` function (the *only* LLM boundary in the codebase; tests pass a fake, the CLI wires anthropic).
- Produces:
  - `llm.extract_json(text: str) -> str` (first `{` to last `}`)
  - `llm.anthropic_complete(model: str) -> Callable[[str], str]` (imports `anthropic` lazily; raises a clear error if the extra is not installed)
  - `genq.generate_questions(corpus, n, seed, complete, model) -> list[dict]` returning question candidates: `{"kind": "question", "query_id": "llm-<doc_id>", "query", "query_type", "gold_doc_id", "created_by": model}`
  - CLI: `retrieval-eval genq --corpus C --n 20 --seed 7 --out candidates.json [--model claude-sonnet-5]`

- [ ] **Step 1: Write the failing tests**

`tests/test_genq.py`:
```python
import json

import pytest

from retrieval_eval.genq import generate_questions
from retrieval_eval.llm import extract_json

CORPUS = {"d1": "the moon orbits the earth", "d2": "octopuses have three hearts",
          "d3": "mars is the fourth planet"}


def fake_complete(prompt):
    # echo a valid reply regardless of the doc; wrap in prose to test extraction
    return 'sure! {"query": "generated question", "query_type": "factoid"} done.'


def test_extract_json_strips_surrounding_prose():
    assert json.loads(extract_json('text {"a": 1} more')) == {"a": 1}


def test_extract_json_raises_when_absent():
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_generate_questions_shape_and_provenance():
    out = generate_questions(CORPUS, n=2, seed=7, complete=fake_complete,
                             model="claude-sonnet-5")
    assert len(out) == 2
    for c in out:
        assert c["kind"] == "question"
        assert c["query_id"] == f"llm-{c['gold_doc_id']}"
        assert c["created_by"] == "claude-sonnet-5"
        assert c["gold_doc_id"] in CORPUS


def test_generate_questions_is_seed_deterministic():
    a = generate_questions(CORPUS, n=2, seed=7, complete=fake_complete, model="m")
    b = generate_questions(CORPUS, n=2, seed=7, complete=fake_complete, model="m")
    assert [c["gold_doc_id"] for c in a] == [c["gold_doc_id"] for c in b]


def test_n_larger_than_corpus_is_safe():
    out = generate_questions(CORPUS, n=50, seed=7, complete=fake_complete, model="m")
    assert len(out) == 3
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_genq.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.genq'`

- [ ] **Step 3: Implement `retrieval_eval/llm.py`**

```python
"""the single llm boundary. everything llm-shaped goes through a
complete(prompt) -> text function so tests can inject fakes and the score
pipeline never imports anthropic."""
from __future__ import annotations

from typing import Callable


def extract_json(text: str) -> str:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"no json object found in reply: {text[:120]!r}")
    return text[start:end + 1]


def anthropic_complete(model: str) -> Callable[[str], str]:
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError(
            "llm features need the optional extra: pip install retrieval-eval[llm]"
        ) from exc
    client = anthropic.Anthropic()

    def complete(prompt: str) -> str:
        resp = client.messages.create(
            model=model, max_tokens=1024,
            messages=[{"role": "user", "content": prompt}])
        return resp.content[0].text

    return complete
```

- [ ] **Step 4: Implement `retrieval_eval/genq.py`**

```python
"""llm-assisted question generation. output is candidates only; nothing
enters the golden set until the review queue approves it."""
from __future__ import annotations

import json
import random
from typing import Callable

from retrieval_eval.llm import extract_json

GENQ_PROMPT = """you are helping build a retrieval evaluation golden set.
read the document below and write one natural question that this document
answers directly. the question must be answerable from this document alone.

reply with json only:
{{"query": "the question", "query_type": "factoid" or "synthesis" or "ambiguous"}}

document ({doc_id}):
{text}
"""


def generate_questions(corpus: dict[str, str], n: int, seed: int,
                       complete: Callable[[str], str], model: str) -> list[dict]:
    rng = random.Random(seed)
    doc_ids = sorted(corpus)
    picked = sorted(rng.sample(doc_ids, min(n, len(doc_ids))))
    candidates = []
    for doc_id in picked:
        raw = complete(GENQ_PROMPT.format(doc_id=doc_id,
                                          text=corpus[doc_id][:2000]))
        parsed = json.loads(extract_json(raw))
        candidates.append({
            "kind": "question",
            "query_id": f"llm-{doc_id}",
            "query": parsed["query"],
            "query_type": parsed["query_type"],
            "gold_doc_id": doc_id,
            "created_by": model,
        })
    return candidates
```

- [ ] **Step 5: Add the CLI subcommand**

In `retrieval_eval/cli.py`:
```python
from retrieval_eval.genq import generate_questions
from retrieval_eval.llm import anthropic_complete
```

```python
def _cmd_genq(args) -> int:
    corpus = load_corpus(Path(args.corpus))
    complete = anthropic_complete(args.model)
    candidates = generate_questions(corpus, n=args.n, seed=args.seed,
                                    complete=complete, model=args.model)
    Path(args.out).write_text(json.dumps(candidates, indent=2, sort_keys=True),
                              encoding="utf-8")
    print(f"wrote {len(candidates)} question candidates to {args.out}")
    print("run `retrieval-eval review` to approve them into the golden set")
    return 0
```

```python
    p = sub.add_parser("genq", help="generate question candidates from a corpus (llm)")
    p.add_argument("--corpus", required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="claude-sonnet-5")
    p.set_defaults(fn=_cmd_genq)
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `.venv/Scripts/python.exe -m pytest tests/test_genq.py -v`
Expected: all PASS

Note: the first real `genq` run costs API money. Per working preferences, do not run it against a real corpus without the user's go-ahead; the tests use fakes.

- [ ] **Step 7: Commit**

```powershell
git add retrieval_eval/llm.py retrieval_eval/genq.py retrieval_eval/cli.py tests/test_genq.py; git commit -m "feat: llm question generation behind the review queue"
```

---

### Task 14: LLM audit pass

**Files:**
- Create: `retrieval_eval/audit.py`
- Modify: `retrieval_eval/cli.py` (add `audit`), `README.md` (golden-set tooling section)
- Test: `tests/test_audit.py`

**Interfaces:**
- Consumes: a completed run dict, golden set, corpus, `complete` function.
- Produces:
  - `find_suspects(run, rank_threshold=5) -> list[dict]` (per_query rows where gold is missing or ranks worse than threshold)
  - `audit_run(run, examples, corpus, complete, model, rank_threshold=5) -> list[dict]` returning verdicts `{"query_id", "gold_rank", "gold_label_suspect": bool, "retrieval_defensible": bool, "note": str, "auditor": model}`
  - CLI: `retrieval-eval audit RUN --corpus C --dataset D --out audit.json [--model claude-sonnet-5] [--rank-threshold 5]`
- Hard rule enforced by construction: this module never writes to run files or golden sets. It emits a separate `audit.json` for human eyes.

- [ ] **Step 1: Write the failing tests**

`tests/test_audit.py`:
```python
import json
from pathlib import Path

from retrieval_eval.audit import audit_run, find_suspects
from retrieval_eval.dataset import load_corpus, load_golden_set
from retrieval_eval.retriever import BM25Retriever
from retrieval_eval.runner import run_eval

FIXTURES = Path(__file__).parent / "fixtures"


def make_run():
    corpus = load_corpus(FIXTURES / "mini_corpus.jsonl")
    examples = load_golden_set(FIXTURES / "mini_golden.jsonl")
    return run_eval(BM25Retriever(corpus), examples, k=5), examples, corpus


def test_find_suspects_flags_missing_and_deep_gold():
    run = {"per_query": [
        {"query_id": "a", "metrics": {"gold_rank": 1.0}},
        {"query_id": "b", "metrics": {"gold_rank": None}},
        {"query_id": "c", "metrics": {"gold_rank": 9.0}},
    ]}
    assert [r["query_id"] for r in find_suspects(run, rank_threshold=5)] == ["b", "c"]


def test_audit_emits_verdicts_without_touching_run():
    run, examples, corpus = make_run()
    before = json.dumps(run, sort_keys=True)
    # force one suspect so the fake gets called
    run["per_query"][0]["metrics"]["gold_rank"] = None

    def fake_complete(prompt):
        return '{"gold_label_suspect": false, "retrieval_defensible": true, "note": "near-duplicate docs"}'

    verdicts = audit_run(run, examples, corpus, complete=fake_complete,
                         model="claude-sonnet-5")
    assert len(verdicts) == 1
    v = verdicts[0]
    assert v["query_id"] == run["per_query"][0]["query_id"]
    assert v["retrieval_defensible"] is True
    assert v["auditor"] == "claude-sonnet-5"
    # the run's scores are untouched apart from our own test mutation
    run["per_query"][0]["metrics"]["gold_rank"] = json.loads(before)["per_query"][0]["metrics"]["gold_rank"]
    assert json.dumps(run, sort_keys=True) == before


def test_audit_with_no_suspects_makes_no_llm_calls():
    run, examples, corpus = make_run()
    calls = []

    def counting_complete(prompt):
        calls.append(prompt)
        return "{}"

    # rank_threshold high enough that nothing qualifies as suspect
    audit_run(run, examples, corpus, complete=counting_complete,
              model="m", rank_threshold=100)
    assert calls == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/python.exe -m pytest tests/test_audit.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'retrieval_eval.audit'`

- [ ] **Step 3: Implement `retrieval_eval/audit.py`**

```python
"""llm audit pass. reads a completed run and flags things a human should
re-check: suspect gold labels and misses that are actually defensible.
it never modifies scores, runs, or golden sets."""
from __future__ import annotations

import json
from typing import Callable

from retrieval_eval.dataset import GoldenExample
from retrieval_eval.llm import extract_json

AUDIT_PROMPT = """you are auditing one result from a retrieval evaluation.
you do not score anything; you flag issues for a human to re-check.

query: {query}

gold document ({gold_id}), which the eval says should have ranked first:
{gold_text}

top retrieved document ({top_id}), which actually ranked first:
{top_text}

reply with json only:
{{"gold_label_suspect": true or false, "retrieval_defensible": true or false, "note": "one short sentence"}}
"""


def find_suspects(run: dict, rank_threshold: int = 5) -> list[dict]:
    suspects = []
    for row in run["per_query"]:
        rank = row["metrics"]["gold_rank"]
        if rank is None or rank > rank_threshold:
            suspects.append(row)
    return suspects


def audit_run(run: dict, examples: list[GoldenExample], corpus: dict[str, str],
              complete: Callable[[str], str], model: str,
              rank_threshold: int = 5) -> list[dict]:
    by_id = {e.query_id: e for e in examples}
    verdicts = []
    for row in find_suspects(run, rank_threshold):
        ex = by_id[row["query_id"]]
        # highest-graded gold doc, tie-broken by id for determinism
        gold_id = max(ex.gold, key=lambda d: (ex.gold[d], d))
        top_id = row["ranking"][0]
        raw = complete(AUDIT_PROMPT.format(
            query=ex.query,
            gold_id=gold_id, gold_text=corpus[gold_id][:1500],
            top_id=top_id, top_text=corpus[top_id][:1500]))
        parsed = json.loads(extract_json(raw))
        verdicts.append({
            "query_id": row["query_id"],
            "gold_rank": row["metrics"]["gold_rank"],
            "gold_label_suspect": parsed.get("gold_label_suspect"),
            "retrieval_defensible": parsed.get("retrieval_defensible"),
            "note": parsed.get("note", ""),
            "auditor": model,
        })
    return verdicts
```

- [ ] **Step 4: Add the CLI subcommand**

In `retrieval_eval/cli.py`:
```python
from retrieval_eval.audit import audit_run
```

```python
def _cmd_audit(args) -> int:
    run = _load_json(args.run)
    corpus = load_corpus(Path(args.corpus))
    examples = load_golden_set(Path(args.dataset))
    complete = anthropic_complete(args.model)
    verdicts = audit_run(run, examples, corpus, complete=complete,
                         model=args.model, rank_threshold=args.rank_threshold)
    Path(args.out).write_text(json.dumps(verdicts, indent=2, sort_keys=True),
                              encoding="utf-8")
    print(f"audited {len(verdicts)} suspect results -> {args.out}")
    return 0
```

```python
    p = sub.add_parser("audit", help="llm-audit suspect results (never changes scores)")
    p.add_argument("run")
    p.add_argument("--corpus", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", default="audit.json")
    p.add_argument("--model", default="claude-sonnet-5")
    p.add_argument("--rank-threshold", type=int, default=5)
    p.set_defaults(fn=_cmd_audit)
```

- [ ] **Step 5: Extend README with the golden-set workflow**

Append to `README.md`:

```markdown
## Building a golden set from your own corpus

    # 1. propose hard negatives deterministically (no llm)
    retrieval-eval mine-confusers --corpus corpus.jsonl --dataset golden.jsonl --out candidates.json

    # 2. optionally bootstrap questions with an llm (candidates only)
    retrieval-eval genq --corpus corpus.jsonl --n 20 --seed 7 --out qcandidates.json

    # 3. nothing enters the set without human approval
    retrieval-eval review --candidates candidates.json --dataset golden.jsonl --reviewer you

    # 4. after a run, let the llm flag suspect labels for re-review
    retrieval-eval audit runs/run.json --corpus corpus.jsonl --dataset golden.jsonl

The audit writes a separate audit.json and cannot touch scores: pull the LLM
out entirely and every number this tool produces is unchanged.
```

- [ ] **Step 6: Run the whole fast suite**

Run: `.venv/Scripts/python.exe -m pytest -v`
Expected: all PASS

- [ ] **Step 7: Commit and tag milestone 2**

```powershell
git add -A; git commit -m "feat: llm audit pass, readme golden-set workflow"; git tag v0.2.0
```

---

## Post-plan notes (not tasks)

- First real `genq`/`audit` runs cost API money: present params and expected cost, wait for the user's go-ahead (their rule: they drive the first real run).
- The full SciFact baseline (`baselines/scifact_bm25.json`) should be generated locally after milestone 1 and committed; it is ~1-2 MB of per-query detail. If size bothers you, strip `per_query` from committed baselines later; `diff`/`gate` only read `aggregates`, `fingerprint`, `dataset_sha`.
- v2 candidates deliberately excluded: dense/hybrid retriever adapters, HTTP adapter, drift tracking across many runs, second BEIR corpus, report trend charts, PyPI packaging and rename.
