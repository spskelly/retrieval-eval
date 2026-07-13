# Dense and hybrid retrievers with precomputed embeddings

**Status:** approved design, ready for implementation planning
**Date:** 2026-07-13

## Overview

Add two retrievers to the harness so it can demonstrate its core value:
comparing retrievers as a regression test. Today only `BM25Retriever` exists,
so the diff/gate/report machinery has nothing to compare against. This adds:

- a `DenseRetriever` (embedding similarity), and
- a `HybridRetriever` (RRF fusion of BM25 and dense),

plus the tooling to make a three-way comparison explorable by anyone with no
API key: precomputed, committed embedding caches and a comparison report.

The design keeps the determinism thesis intact by splitting embedding into two
lifecycles: producing vectors from text (a one-time step that needs a model)
and using vectors (cosine, ranking) which needs only arithmetic. Eval-time and
tests are zero-new-dependency and fully deterministic; the only model consumer
is the one-time `embed` step, whose output is committed to git.

## Goals

- Three retrievers behind the existing `Retriever` protocol: bm25, dense, hybrid.
- A three-way HTML comparison report that shows where each retriever wins.
- Full SciFact three-way demo runnable with no OpenAI key (committed cache).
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

**`DenseRetriever(corpus, cache, embed_fn=None)`**
- `retrieve(query, k)`: hash the query text (sha256), look up its vector in the
  cache; compute cosine against the doc matrix (numpy; rows are L2-normalized at
  cache-build time so cosine is a dot product); return the top-k doc_ids, ties
  broken by doc_id for determinism.
- Cache miss with `embed_fn is None`: raise a clear `KeyError`/`RuntimeError`
  naming the missing text, rather than guessing.
- Cache miss with an `embed_fn`: embed live, add to the in-memory cache, proceed.
- `fingerprint()`: sha256 over `{embedding_model, dim, cache_content_hash}`.
- `name = "dense"`.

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
  `{embedding_model, provider, dim, n_docs, n_queries, source, dataset_sha,
  fingerprint, embedded_on}`. `embedded_on` is a date string (provenance, like
  `Provenance.reviewed_at`); it lives only in the manifest, never in a diffable
  eval artifact.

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
evalharness embed --corpus C --queries GOLDEN --out data/scifact/embeddings \
    [--model text-embedding-3-small] [--dim 256]
```

- Embeds every corpus doc and every golden-set query text.
- Batches calls to the API; prints per-batch progress (`embedded 500/5483`).
- Writes the three cache files described above.
- Uses OpenAI's `dimensions` parameter for the Matryoshka reduction to `--dim`.
- Run once by the author; the result is committed. Not on any typical user path.

### `run` changes

- New `--retriever bm25|dense|hybrid` (default `bm25`, backward compatible).
- New `--embeddings <cache prefix>` required for dense and hybrid.
- For hybrid, `run` constructs a `BM25Retriever` and a `DenseRetriever` from the
  same corpus + cache and wraps them in `HybridRetriever`.

### `compare` CLI subcommand + `render_comparison`

```
evalharness compare bm25.json dense.json hybrid.json --out compare.html
```

- Loads N run files, refuses if their `dataset_sha` values differ (incomparable).
- `render_comparison(runs: list[dict]) -> str` in `report.py`: one HTML table,
  metrics as rows, retrievers as columns, best-per-row highlighted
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
- `DenseRetriever.fingerprint()` folds in model, dim, and cache-content hash;
  `HybridRetriever` folds in both children plus `rrf_k`/`fusion_depth`. `compare`
  refuses runs with mismatched `dataset_sha`. The existing `--verify` mode is
  unchanged and still applies.

Tests (all offline; the API is faked exactly as genq/audit tests do):
- Dense: hand-built tiny cache; assert cosine ranking and doc_id tie-break;
  assert a clear error on cache miss with no `embed_fn`; assert `embed_fn`
  fallback path caches and returns.
- Hybrid: RRF fusion math verified by hand (as the metric tests pin nDCG);
  assert doc_id tie-break on equal fused scores.
- Embed: fake embed function; assert matrix shape, sidecar hash map, manifest
  contents, and float16 round-trip; no real API calls.
- Compare: assert best-per-row direction-awareness and the incomparable-dataset
  refusal.

## Fixtures committed to git

- `tests/fixtures/mini_embeddings.*` - the 8-doc + 4-query mini cache. Enables
  hermetic tests and a zero-setup mini three-way demo.
- `data/scifact/embeddings.*` committed as an exception to the gitignored `data/`
  (about 2.8 MB at 256-dim float16 for 5,183 docs + 300 queries). Lets anyone run
  the full SciFact three-way comparison after `fetch-scifact` with no OpenAI key.
  A committed three-way baseline set and a rendered `compare.html` (or a link to
  it) round out the portfolio demo.

## Deliverable

One command sequence a reviewer can run key-free:

```
evalharness fetch-scifact --out data/scifact
evalharness run --retriever bm25   --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/bm25.json
evalharness run --retriever dense  --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/dense.json
evalharness run --retriever hybrid --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/hybrid.json
evalharness compare runs/bm25.json runs/dense.json runs/hybrid.json --out compare.html
```

The result is the screenshot that proves the thesis: three retrievers, one
golden set, deterministic scores, hybrid winning on the query types where
lexical and dense each fall short.
