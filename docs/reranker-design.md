# Reranker design: cacheable, deterministic, one-time scoring

Status: IMPLEMENTED 2026-07-13 (27ec72c): `retrieval_eval/rerank.py`,
`rerank-score` subcommand, `run --rerank CACHE --rerank-top-n N`, `[rerank]`
extra. Scoring passes and the bakeoff are the remaining steps. Design
written earlier the same day, after Phase 3 promoted dense-3large@3072. Motivation: hit@5 (0.81+) far exceeds hit@1 (0.61-0.66)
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

## Provider decision: local cross-encoder (DECIDED 2026-07-13)

Options considered:

| option | cost for 1,109 q x 50 docs | notes |
|---|---|---|
| local cross-encoder (torch) | $0, minutes on GPU | no vendor, re-scorable forever |
| Cohere rerank-v3.5 | ~$2-3 one-time | model can be deprecated out from under the cache |
| Voyage rerank-2 | similar | same shape |
| LLM listwise (existing llm.py) | ~$10-25 one-time | slowest, noisiest: free-text output, position bias, uncalibrated scores |

**Decision: local cross-encoder.** No vendor, no key, no deprecation risk;
with pinned open weights the scoring step is re-runnable by anyone forever,
which fits the determinism thesis better than any API. Shawn explicitly
prefers a torch dependency over another vendor.

The "no torch" design line becomes "no torch at eval time": torch and
sentence-transformers live in an optional extra (`pip install
retrieval-eval[rerank]`), lazy-imported inside `rerank-score` only, exactly how
openai is quarantined in embed.py. Eval time stays numpy-only; CI and other
machines read the committed cache and never need torch.

Models (pin the HF revision in the manifest):
- default: `BAAI/bge-reranker-v2-m3` (~568M params, ~2.3GB, near-API quality;
  fits the 8GB laptop GPU, trivial on the 3090)
- fast option: `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M params, runs fine
  on CPU; for iteration and tests)

Local-inference caveats, absorbed by the existing design:
- Float results can vary slightly across GPU/CPU/CUDA/batch size; the
  committed cache (scores rounded to 6 decimals) stays the determinism
  boundary, same as the embedding cache.
- On the desktop, set HF_HOME to S: so model weights stay off the tight C:.

## Evaluation plan (when implemented): three-model bakeoff

The rerank model is itself a swept variable, one cache per model, and local
scoring makes each additional model GPU-minutes, not dollars. Bracket:

- `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M, CPU-ok): the floor; is a tiny
  2021-era reranker already enough on short abstracts?
- `BAAI/bge-reranker-v2-m3` (568M): the expected default.
- `Qwen3-Reranker-0.6B` (600M): the newest generation at laptop-fit size
  (the 4B/8B variants are 3090-only follow-ups if 0.6B wins).

Base = dense-3large@3072. Score top-50 on golden-full once per model. Then,
free: sweep top_n in {10, 20, 50} on dev (subsetting cached pairs),
sign-test every (model, top_n) vs the dense baseline, one holdout shot for
the single declared winner (W2 applies to model selection exactly as to
parameter cells). Runs self-label as e.g. `rerank@minilm(dense3large@3072,
top50)`; fingerprints hash (base fp, model + pinned revision, cache hash,
top_n). Also worth measuring: reranking dense@256 candidates, since if
rerank recovers full-width quality at 256-wide storage, that plus
large@256-ties-small@1536 is a complete cheap-index story.

## Not doing

- Reranking at eval time (live API or live local model; both break
  determinism and cache-only eval).
- Rerank API vendors (Cohere/Voyage): rejected 2026-07-13, see decision
  above. Revisit only if local quality disappoints on holdout.
- Caching by (query_id, doc_id) instead of content hashes (silently wrong
  the moment a query or doc text changes).
- Score normalization across models in one cache file (one cache per model,
  like embeddings).
