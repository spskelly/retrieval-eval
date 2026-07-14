# Reranker design: cacheable, deterministic, one-time scoring

Status: DESIGN, not implemented. Written 2026-07-13 after Phase 3 promoted
dense-3large@3072. Motivation: hit@5 (0.81+) far exceeds hit@1 (0.61-0.66)
across every retriever, so the remaining headroom is ordering the shortlist,
which is exactly what a cross-encoder reranker does. Fusion is not the answer
(tuned hybrid trails plain dense on 3-large arms; see tuning-findings.md).

## The caching insight

A reranker scores (query, doc) pairs. That score depends only on (model,
query text, doc text), which is the same shape as the embedding cache: a
content-addressed map from text hashes to numbers, built once by the only
network-touching step, read forever after by deterministic eval runs.

    rerank cache: sha256(query) + sha256(doc) -> float score (6 decimals)

Everything the embedding cache bought us transfers:
- Runs are key-free, offline, byte-reproducible; CI can gate on them.
- The cache is the determinism boundary. Provider scoring is not bit-stable
  across calls, so scores are frozen at cache time; the cache is extended
  incrementally (the embed step's `existing` pattern), never rebuilt.
- Fingerprints capture (base retriever fp, rerank model, cache content hash,
  top_n), so reranked runs compare and gate like any other.

## Components

1. **`RerankedRetriever(base, cache, top_n=50)`** (retriever.py): call
   `base.retrieve(query, top_n)`, reorder those ids by cached pair score
   descending (ties break to base order, then doc_id), return top k. A pair
   missing from the cache is a hard error naming the scoring command, same as
   DenseRetriever's cache-miss error. No network path at eval time.
2. **`rerank-score` subcommand** (the only scorer): takes the corpus, a
   golden set, a base-retriever spec (same flags as `run`), `--top-n`,
   `--model`, `--out`. Regenerates the base candidate lists (deterministic),
   scores missing pairs, extends the cache. Changing the base retriever later
   only scores the new pairs it surfaces.
3. **Cache files**: `rerank-<name>.json` (pair hash -> score) plus a
   manifest (model, provider, top_n, base fingerprint, n_pairs, date).
   ~55k pairs for 1,109 queries x top-50; a few MB of json, committed.

## Provider decision (open, needs a call)

The design line so far is "single embed backend, no torch." A reranker adds
a second model dependency no matter what; the options:

| option | cost for 1,109 q x 50 docs | notes |
|---|---|---|
| Cohere rerank-v3.5 | ~$2-3 one-time | purpose-built, best quality/$ |
| Voyage rerank-2 | similar | same shape |
| LLM listwise (existing llm.py, claude) | ~$10-25 one-time | no new provider; slower, noisier |
| local cross-encoder (torch) | $0 | breaks the no-torch line, worst fit |

Recommendation: a dedicated rerank API (Cohere or Voyage), added as a lazy
import in the scoring step only, mirroring how openai is quarantined in
embed.py. The LLM path is a defensible fallback that adds zero dependencies.

## Evaluation plan (when implemented)

Base = dense-3large@3072. Score top-50 on golden-full once. Then, free:
sweep top_n in {10, 20, 50} on dev (subsetting cached pairs), sign-test vs
the dense baseline, one holdout shot for the winner. Also worth measuring:
reranking dense@256 candidates, since if rerank recovers the full-width
quality at 256-wide storage, that plus the large@256-ties-small@1536 result
is a complete cheap-index story.

## Not doing

- Reranking at eval time via live API (breaks determinism and key-free runs).
- Caching by (query_id, doc_id) instead of content hashes (silently wrong
  the moment a query or doc text changes).
- Score normalization across models in one cache file (one cache per model,
  like embeddings).
