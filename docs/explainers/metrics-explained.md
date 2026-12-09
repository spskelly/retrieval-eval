# The metrics, explained: what each number rewards and what a delta means

Written 2026-07-30. Companion to `docs/explainers/reranker-explained.md` (the pipeline)
and `docs/explainers/eval-corpus-philosophy.md` (the statistics of comparing runs).
Everything here describes `retrieval_eval/metrics.py`; when in doubt, that file
is 73 lines and is the truth.

A metric here is a pure function `(ranking, example) -> float or None`:
it sees the ordered doc ids one retriever returned for one query, plus that
query's gold labels, and returns a score. `None` means "not applicable for
this query" and is excluded from the aggregate (not counted as zero). Every
run file records all seven metrics per query; the aggregate is the mean.

## The seven, from bluntest to richest

**hit@1, hit@3, hit@5** - did ANY gold doc appear in the top k? Binary per
query, so the aggregate reads directly as a percentage of queries served.
hit@5 = 0.90 means one query in ten has no gold in its top five. Blunt on
purpose: hit@k ignores position entirely inside the cutoff (rank 1 and rank
3 both count for hit@3) and sees nothing past it. Use it to answer "how
often do we find it at all"; it cannot answer "how well is it placed."

**mrr** (mean reciprocal rank) - 1 divided by the rank of the FIRST gold
doc; 0 if gold never surfaced. Position-sensitive with a cliff: rank 1
scores 1.0, rank 2 scores 0.5, rank 4 scores 0.25. That front-loaded
punishment fits interfaces where only the first answer matters (a chatbot
grabbing one context chunk). It only ever sees one gold doc per query.

**ndcg@10** - the campaign's headline. Each of the top 10 positions earns
the doc's relevance grade discounted by log2(rank + 1), summed, then divided
by the best score any ordering could have achieved (the "ideal" ranking), so
1.0 means "perfectly ordered top 10" and every query lands on the same 0-1
scale regardless of how many gold docs it has. Three properties earn it the
headline slot: it uses ALL gold docs and their grades, not just the first;
its position discount is smooth (rank 2 is mildly worse than rank 1, not
half as good, log2 discount vs mrr's 1/rank cliff); and with linear gain
(grade over log, matching trec_eval) the numbers are intended to be
directly comparable to published BEIR baselines.

One honest caveat about that comparability claim, because this corpus
cannot test it. SciFact's grades are all 1, and on binary labels linear
gain and exponential gain (2^rel - 1) are IDENTICAL, so a gain-function
mismatch against BEIR's configuration would be structurally invisible
here. The 1.3-point offset against the published Elasticsearch BM25
baseline is attributed to BM25 variant and tokenizer, which is a
reasonable reading, but "matches trec_eval conventions" is currently an
argument from the formula rather than a verified result. Converting it
into a measurement is cheap and worth doing: score one run through
`pytrec_eval` with BEIR's exact config and diff against this
implementation's `ndcg@10`. Agreement to four decimals upgrades the claim
to "validated against pytrec_eval"; disagreement finds a real bug in a
published number. Either outcome beats the assumption. The @10 window is pragmatic: roughly "the first
page of results," and the depth a RAG pipeline might actually stuff into a
context window.

**gold_rank** - the 1-based rank of the first gold doc, `None` when gold
never surfaced. Read it WITH hit@k, never alone: the mean only covers
queries where gold appeared, so a retriever that finds gold rarely but
places it first when it does will post a deceptively pretty gold_rank.

**confusers_above_gold** - of this query's hard negatives (see the
golden-set doc), what fraction outrank the first gold doc? `None` for
queries with no confusers; if gold never surfaced, every retrieved confuser
counts as above it. This is the discrimination metric: it asks not "did you
find the right doc" but "did the wrong-but-plausible docs beat it." Note the
direction: LOWER is better, and the gating and report code carry an explicit
`LOWER_IS_BETTER` set so regressions point the right way.

## How to read a delta

The single most important calibration: **most queries tie.** Two configs
that differ by one knob typically return identical rankings for 60-90% of
queries (the revisit round's best cell changed only 225 of 740 dev
queries). An aggregate delta is therefore driven by a small minority of
movers, which has two consequences:

1. Small aggregate deltas are compatible with pure noise. A +0.005 nDCG
   aggregate can be three lucky queries. This is why every findings-doc
   entry pairs the aggregate with per-query win/loss counts and a sign test
   (W/L 153/79, p < 0.0001 says something an aggregate never can).
2. The sign test deliberately ignores HOW MUCH each query moved, only which
   direction (an exact two-sided binomial on the non-tied queries). It is
   conservative: a huge gain on five queries and tiny losses on twenty reads
   as 5 wins, 20 losses. For promotion decisions that bias is correct; a
   result that needs its effect sizes to look good is fragile.

Rough scale anchors from this project's history, all nDCG@10 on SciFact:
+0.125 (bm25 to dense-3large@3072) is a generational architecture gap;
+0.05 (small@1536 to 3large@3072) is a decisive model upgrade, obvious on
any split; +0.02-0.04 is a real but hard-won tuning effect, needing hundreds
of queries to confirm; below +0.01 is indistinguishable from noise at this
eval's size, whatever the dev sweep says.

## Why several metrics instead of one

They disagree in informative ways. A reranker that promotes gold from rank
8 to rank 2 moves ndcg@10 and mrr but not hit@10; one that drags gold from
rank 30 into the top 10 moves hit-style metrics massively at small mrr
gain; one that improves ndcg while confusers_above_gold worsens is winning
on easy queries while losing the adversarial ones. The seven-metric row in
a report is a fingerprint of HOW a retriever behaves, not just how much.
Gate on the ones that match your product's failure cost: hit@k for "must
find it," mrr/ndcg for "must rank it," confusers for "must not be fooled."
