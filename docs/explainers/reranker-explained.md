# The reranker, explained: what each piece does and why it exists

Written 2026-07-30, while the Qwen3-8B cache scored overnight. Companion to
`docs/explainers/eval-corpus-philosophy.md` (the statistics side) and
`docs/reranker-design.md` (the implementation decisions). This one explains
the pipeline itself: what a reranker is, why retrieval is staged, and what
each knob in this repo actually turns.

## The problem: fast retrieval judges texts that never met

The first-stage dense retriever is a bi-encoder: every document was run
through the embedding model ONCE, alone, and compressed into a vector. At
query time the query gets the same treatment, and relevance is approximated
by cosine similarity between the two vectors.

That design is why it is fast: 5,183 documents become one matrix multiply.
It is also the quality ceiling. Each abstract was compressed without knowing
what question would ever be asked of it, so any nuance that only matters for
a particular query (a negation, a dosage, which population a finding applies
to) may simply not survive the compression. The query and the document never
read each other; they meet only as two fixed points in vector space.

## The fix: a second stage that reads both texts together

A cross-encoder takes the literal text of the query AND the document as one
combined input. Inside the model, every query token can attend to every
document token, so it can notice exactly the query-specific detail the
bi-encoder's one-vector summary lost. It outputs a single relevance score
for the pair.

This joint reading is the entire advantage, and it is expensive by
construction: the score exists only per (query, document) pair, so nothing
can be precomputed per document. Scoring a query against the whole corpus
would take 5,183 forward passes instead of one matrix multiply.

Hence the funnel.

## The funnel: nominate cheaply, judge expensively

    5,183 docs --(dense@3072, fast)--> top 50 --(cross-encoder)--> top 50, reordered

The base retriever nominates 50 candidates; the reranker re-judges only
those. Per query that is 50 forward passes instead of 5,183, a 100x saving,
in exchange for one hard limitation worth stating twice:

**A reranker reorders; it cannot recover.** If the gold document is not in
the base's top 50, no reranker, however good, can surface it. The precise
version, since the loose one misleads: reranking can absolutely improve
recall-style metrics INSIDE the funnel (moving gold from rank 30 to rank 8
raises hit@10), but it can never improve recall AT the funnel's width
(hit@50 here is fixed by the base retriever, whatever the reranker does).
What is bounded is the candidate set, not the metric. On this corpus the
base's top-50 recall is high, which is what makes the second stage worth
paying for. On a corpus where stage one misses badly, the fix belongs in
stage one.

`--top-n` (scoring) and `--rerank-top-n` (eval) control the funnel width:
score the base's top 50 once, then experiment freely with reranking only the
top 10 or 20 by subsetting the cached pairs.

## The cache: pay the GPU cost once, eval free forever

A cross-encoder score depends on exactly three things: the model, the query
text, and the document text. Nothing about the corpus, the metric, or the
rest of the pipeline. So the expensive step runs ONCE per model
(`rerank-score`, the only code in the repo that touches torch): the base's
top-50 for all 1,109 queries, which is 55,450 submitted (query, doc) pairs
but **55,250 unique ones**, scored on GPU and committed to git as a
content-addressed cache (~8 MB). The 200-pair gap is not a typo and is
worth understanding: pairs are keyed by sha256 of the query and document
text, and a handful of SciFact queries appear under different query_ids
with byte-identical text, so their identical candidate lists collapse onto
cache entries that already exist. Both numbers are correct; they count
different things, and the campaign docs quote the unique count because that
is what the cache and its content hash actually contain.

Every experiment afterward is a dictionary lookup. No GPU, no torch, no
model download, no float nondeterminism across machines; anyone can rerun
every reranker experiment in this repo from the committed caches alone.
Overnight GPU-hours become a permanent, reproducible asset. (The embedding
caches work identically, one layer down.)

The cache is also why a killed scoring run is cheap: scores checkpoint every
2,500 pairs, and pairs are content-addressed, so a restart skips everything
already scored.

## The blend: replace the base's opinion, or consult it

Pure reranking (`--rerank-alpha 1.0`) throws away the base's ordering of the
top-n and substitutes the cross-encoder's. The campaign's 0.6B round showed
the failure mode: a mediocre reranker confidently demotes documents the base
had correctly ranked first, and its wins elsewhere do not pay for those
losses.

`--rerank-alpha` blends instead: the base's rank and the reranker's rank are
fused (reciprocal-rank interpolation, rank-based so the two score scales
never need to be comparable). a=1.0 is pure reranker, a=0.0 is pure base,
a=0.7 means "mostly trust the reranker, but the base's ordering retains a
veto's worth of weight." Ranks rather than raw scores keep the fusion
deterministic and scale-free.

The observed pattern: the weaker the reranker, the more the blend matters
(0.6B was only ever positive blended); the stronger the reranker, the less
it needs the second opinion (4B is positive even pure, though the blend
still wins). The blend is insurance against a judge that is confident and
wrong.

## What the campaign has measured with all this

- **Judge quality is everything; architecture is nothing.** Same
  cross-encoder wiring: MiniLM (22M, 2021) actively degrades a strong dense
  base at every depth, bge-v2-m3 (568M, 2024) is a wash, and the Qwen3
  family scales cleanly (0.6B mildly positive, 4B +0.0368, 8B +0.0460 best
  cells on dev, every configuration ordered by model size). The generation
  and scale gradient dwarfs every tuning knob.
- **A reranker cannot lift a strong base much, but it fully repairs a cheap
  one.** The holdout-confirmed result: dense-3large@256 (a 12x smaller
  index, far below full width alone) plus a Qwen3-0.6B blend is
  statistically indistinguishable from full-width dense. Rerank-as-repair
  beat rerank-as-improvement, and that is the practical deployment story:
  small vector store + top-20 rerank instead of a large vector store.
- **Depth tells you about the judge.** 0.6B's gains were flat in scoring
  depth; 4B's grow with it (top50 > top20 > top10 on dev): a better judge
  finds real promotions deeper in the candidate list.
- **The bigger the judge, the less the blend matters.** At 0.6B, blending
  was the only positive mode; at 8B, pure replacement won outright. The
  blend is insurance against a judge that is confident and wrong, and a
  good enough judge stops needing it.
- The round's holdout answer: the 8B candidate shrank from +0.0460 (dev) to
  +0.0278 and missed the bar at p=0.096, direction intact. Not promoted;
  the binding constraint is now the holdout's statistical power, not judge
  quality; see `docs/explainers/eval-corpus-philosophy.md` for why that
  verdict is trustworthy.

## Where the money and time actually go

| step | cost | frequency |
|---|---|---|
| embed corpus + queries | ~$0.20 API (3-large) | once per embedding model |
| score rerank pairs | GPU-hours (0.6B: <1h laptop; 4B: 2.5h; 8B: ~2.5h at the corrected batch size, and ~11h at the pathological spilled rate that prompted `docs/explainers/gpu-memory-explained.md`) | once per reranker model |
| any eval run | seconds, CPU, free | unlimited |
| any sweep/sign test | seconds, CPU, free | unlimited |

The design pushes every recurring cost to zero and concentrates all spend
into one-time, committed, reproducible artifacts. That is the same thesis as
the rest of the harness: determinism is not a constraint on experimentation,
it is what makes unlimited experimentation affordable.
