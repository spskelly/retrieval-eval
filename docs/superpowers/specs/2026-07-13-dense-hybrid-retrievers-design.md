# Dense and hybrid retrievers with precomputed embeddings

**Status:** approved by user 2026-07-13 (full-width 17 MB cache confirmed);
implementation planning deferred until user resumes
**Date:** 2026-07-13

## Overview

Add two retrievers to the harness so it can demonstrate its core value:
comparing retrievers as a regression test. Today only `BM25Retriever` exists,
so the diff/gate/report machinery has nothing to compare against. This adds:

- a `DenseRetriever` (embedding similarity), parameterized by dimension so the
  same embeddings can be compared at 256 / 512 / 768 / full width, and
- a `HybridRetriever` (RRF fusion of BM25 and dense),

plus the tooling to make the comparison explorable by anyone with no API key:
a precomputed, committed embedding cache and a comparison report. Making the
embedding dimension its own comparison axis is deliberate: the quality-vs-size
tradeoff of Matryoshka embeddings is exactly the kind of thing this tool exists
to measure, not assert.

The design keeps the determinism thesis intact by splitting embedding into two
lifecycles: producing vectors from text (a one-time step that needs a model)
and using vectors (cosine, ranking) which needs only arithmetic. Eval-time and
tests are zero-new-dependency and fully deterministic; the only model consumer
is the one-time `embed` step, whose output is committed to git.

## Goals

- Three retriever types behind the existing `Retriever` protocol: bm25, dense,
  hybrid, with dense selectable at multiple embedding dimensions.
- An N-way HTML comparison report that reports each retriever's metrics side by
  side and marks the best value per row, without presupposing which wins.
- Full SciFact comparison runnable with no OpenAI key (committed cache).
- Determinism preserved: eval-time rankings are a pure function of committed
  data; provenance and fingerprints make any mismatch detectable.

## Non-goals (explicit scope cuts)

- No local embedding model backend (no torch). Embed step is hosted OpenAI only.
- No provider abstraction / pluggable-backend seam. One embed backend.
- No approximate-nearest-neighbor index. Brute-force cosine is fine at ~5k docs.
- No re-ranking stage.
- The shipped demo corpus is SciFact. Bring-your-own corpora are supported via
  `embed` + `--embeddings`, but are not a committed artifact.

## Architecture

### Retrievers

All three satisfy the existing protocol: `name: str`,
`retrieve(query: str, k: int) -> list[str]`, `fingerprint() -> str`.

**`BM25Retriever`** - unchanged, already shipped. The lexical arm.

**`DenseRetriever(corpus, cache, dim=None, embed_fn=None)`**
- `dim`: if `None`, use the cache's native (full) dimension. If smaller, truncate
  each vector to its first `dim` components and renormalize to unit length at load
  time. This is the Matryoshka reduction, valid because `text-embedding-3-small`
  is Matryoshka-trained; one full-width cache yields any lower dimension for free.
  A `dim` larger than the cache's native width is an error.
- `retrieve(query, k)`: hash the query text (sha256), look up its (dim-reduced,
  renormalized) vector; compute cosine against the doc matrix (numpy; rows
  normalized so cosine is a dot product); **round scores to 6 decimals before
  sorting**; return the top-k doc_ids, ties broken by doc_id.
- Cache miss with `embed_fn is None`: raise a clear `KeyError`/`RuntimeError`
  naming the missing text, rather than guessing.
- Cache miss with an `embed_fn`: embed live, add to the in-memory cache, proceed.
- `fingerprint()`: sha256 over `{embedding_model, dim, cache_content_hash}`, where
  `dim` is the effective (possibly reduced) dimension, so `dense@256` and
  `dense@768` fingerprint differently.
- `name = f"dense@{effective_dim}"` so the runner records a distinguishable label
  and the comparison report columns are self-identifying.

**`HybridRetriever(bm25, dense, fusion_depth=60, rrf_k=60)`**
- `retrieve(query, k)`: ask each child for `fusion_depth` results, fuse with
  reciprocal rank fusion (`score = sum over lists of 1/(rrf_k + rank)`, rank
  0-based or 1-based fixed consistently), sort by score descending then doc_id,
  return the top k. No new retrieval logic; pure composition.
- `fingerprint()`: sha256 over `{bm25.fingerprint(), dense.fingerprint(), rrf_k, fusion_depth}`.
- `name = "hybrid"`.

### Embedding cache (the committed fixture)

Three files per cache, all byte-stable and timestamp-free:

- `<name>.npy` - float16 matrix, shape `(n_vectors, dim)`, L2-normalized rows.
- `<name>.json` - machine sidecar needed to load the cache:
  `{"model": ..., "dim": ..., "hashes": {sha256(text): row_index, ...}}`,
  written with sorted keys.
- `<name>.manifest.json` - human-readable provenance (the artifact requested):
  `{embedding_model, provider, native_dim, n_docs, n_queries, source, dataset_sha,
  embedded_on}`. `native_dim` is the full stored width. `embedded_on` is a date
  string (provenance, like `Provenance.reviewed_at`); it lives only in the
  manifest, never in a diffable eval artifact. Note the manifest describes the
  cache, not any one retriever, so it carries no per-dimension fingerprint (those
  are computed by each `DenseRetriever` at its chosen `dim`).

Rationale for `.npy` + JSON rather than `.npz`: numpy's `.npz` is a zip archive
that embeds file timestamps, which would break clean git diffs and the
timestamp-free thesis. Raw `.npy` is a header plus raw bytes, deterministic
across runs.

Content-hash keying (sha256 of exact text) is the same idempotency gate the
Salesforce PoC used; a doc or query whose text is unchanged is never re-embedded.

### `embed` CLI subcommand

The only OpenAI consumer, behind an optional `[dense]` extra (installs the
openai client; no torch).

```
retrieval-eval embed --corpus C --queries GOLDEN --out data/scifact/embeddings \
    [--model text-embedding-3-small]
```

- Embeds every corpus doc and every golden-set query text at the model's full
  native width (1536 for `text-embedding-3-small`). No `--dim` here: reduction is
  a load-time concern of `DenseRetriever`, so one full-width cache serves every
  dimension. Embedding at full width once is also strictly cheaper than embedding
  per-dimension.
- Batches calls to the API; prints per-batch progress (`embedded 500/5483`).
- Writes the three cache files described above.
- Run once by the author; the result is committed. Not on any typical user path.

### `run` changes

- New `--retriever bm25|dense|hybrid` (default `bm25`, backward compatible).
- New `--embeddings <cache prefix>`, and `--dim <int>` (optional; defaults to the
  cache's native width) for dense and hybrid.
- `_cmd_run` explicitly checks that `--embeddings` is present when
  `--retriever` is `dense` or `hybrid`, and exits with a clear message if not,
  rather than failing deep in the loader. (argparse cannot conditionally require
  a flag per choice, so this is a manual guard.)
- For hybrid, `run` constructs a `BM25Retriever` and a `DenseRetriever` (at the
  chosen `--dim`) from the same corpus + cache and wraps them in `HybridRetriever`.

### `compare` CLI subcommand + `render_comparison`

```
retrieval-eval compare bm25.json dense256.json dense768.json hybrid.json --out compare.html
```

- Loads N run files, refuses if their `dataset_sha` values differ (incomparable).
- Warns (does not refuse) if two runs share a `fingerprint`, which means the same
  retriever was compared against itself by accident.
- `render_comparison(runs: list[dict]) -> str` in `report.py`: one HTML table,
  metrics as rows, retrievers as columns (labeled by each run's `retriever`
  field, e.g. `bm25`, `dense@256`, `hybrid`), best value per row highlighted
  direction-aware via `LOWER_IS_BETTER`, with the per-query-type breakdown
  underneath. Self-contained, same stdlib/escaping rules as the existing report.

### Dependencies

- Promote `numpy` to a direct core dependency (already installed transitively
  via rank-bm25; we import it directly, so declare it honestly).
- New optional extra `[dense]` = the openai client, needed only for `embed`.

## Determinism and testing

- Eval-time rankings are cosine over committed float16 vectors plus doc_id
  tie-breaks: same cache in, same numbers out. Nondeterminism is confined to the
  one-time `embed` step.
- Cross-platform guard: floating-point dot products can differ in the last bit
  across platforms and BLAS backends, which could flip a near-tie and change a
  ranking on a machine that did nothing wrong (the harness gates a Windows-built
  baseline against a Linux CI run). `DenseRetriever` rounds cosine scores to 6
  decimals before the `(-score, doc_id)` sort, so sub-threshold noise cannot
  reorder results; genuine ties fall through to the doc_id tie-break. A test
  asserts stable rankings under small perturbations below the rounding threshold.
- `DenseRetriever.fingerprint()` folds in model, dim, and cache-content hash;
  `HybridRetriever` folds in both children plus `rrf_k`/`fusion_depth`. `compare`
  refuses runs with mismatched `dataset_sha`. The existing `--verify` mode is
  unchanged and still applies.

Tests (all offline; the API is faked exactly as genq/audit tests do):
- Dense: hand-built tiny cache; assert cosine ranking and doc_id tie-break;
  assert score-rounding stabilizes rankings under sub-threshold perturbation;
  assert dim-truncation renormalizes and changes the fingerprint; assert a clear
  error on cache miss with no `embed_fn` and on `dim` above native width; assert
  the `embed_fn` fallback path caches and returns.
- Hybrid: RRF fusion math verified by hand (as the metric tests pin nDCG);
  assert doc_id tie-break on equal fused scores.
- Embed: fake embed function; assert matrix shape, sidecar hash map, manifest
  contents, and float16 round-trip; no real API calls.
- Compare: assert best-per-row direction-awareness and the incomparable-dataset
  refusal.

## Fixtures committed to git

- `tests/fixtures/mini_embeddings.*` - the 8-doc + 4-query mini cache at a small
  full width. Enables hermetic tests and a zero-setup mini comparison demo.
- `data/scifact/embeddings.*` committed as an exception to the gitignored `data/`,
  stored at full native width (1536) so every dimension is derivable from it.
  Size is about 17 MB at 1536-dim float16 for 5,183 docs + 300 queries. This is a
  confirmed, accepted repo-weight cost: it is the deliberate price of a key-free,
  any-dimension demo where a reviewer can reduce and compare dimensions across all
  three retrievers straight from the repo. Lets anyone run the full SciFact
  comparison after `fetch-scifact` with no OpenAI key. A committed comparison
  baseline set and a rendered `compare.html` round out the demo.

## Deliverable

One command sequence a reviewer can run key-free (dense shown at three
dimensions plus hybrid, to exercise both comparison axes):

```
retrieval-eval fetch-scifact --out data/scifact
retrieval-eval run --retriever bm25   --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/bm25.json
retrieval-eval run --retriever dense  --dim 256  --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/dense256.json
retrieval-eval run --retriever dense  --dim 768  --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/dense768.json
retrieval-eval run --retriever dense  --dim 1536 --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/dense1536.json
retrieval-eval run --retriever hybrid --dim 1536 --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/hybrid.json
retrieval-eval compare runs/bm25.json runs/dense256.json runs/dense768.json runs/dense1536.json runs/hybrid.json --out compare.html
```

The result is one screenshot with two stories: how retrieval quality moves with
embedding dimension, and how lexical, dense, and hybrid compare on the same
golden set at deterministic scores. The point is that the tool reports whatever
is true, including the real BEIR-consistent possibility that dense underperforms
BM25 on scientific text and hybrid only partly closes the gap. A measured result
the author did not script is a stronger portfolio artifact than a claimed win.
