# Comparison findings: BM25 vs dense vs hybrid on SciFact

This is the harness doing the job it was built for: comparing retrievers as a
regression test and reporting whatever turns out to be true. Three retriever
types ran against the same 300-query SciFact golden set at deterministic
scores, with dense evaluated at three embedding dimensions. Every number below
is reproducible from the repo with no API key: the embedding cache is
committed, and eval-time scoring is pure arithmetic over it.

Setup: `text-embedding-3-small` embeddings (full 1536 width, one-time embed
step, ~$0.03), cosine ranking with 6-decimal score rounding, reciprocal rank
fusion for hybrid (k=60, depth 60), k=10 retrieval. Rendered table in
`compare.html`; raw runs in `baselines/scifact_*.json`.

## The numbers

| retriever | nDCG@10 | hit@1 | hit@3 | MRR | misses (gold not in top 10) |
|---|---|---|---|---|---|
| bm25 | 0.6523 | 0.5233 | 0.6933 | 0.6184 | 61 |
| dense@256 | 0.6920 | 0.5800 | 0.7133 | 0.6583 | 51 |
| dense@768 | 0.7212 | 0.6133 | 0.7300 | 0.6879 | 45 |
| dense@1536 | **0.7296** | **0.6200** | **0.7500** | **0.6971** | **41** |
| hybrid | 0.7218 | 0.6100 | 0.7500 | 0.6926 | 45 |

Three findings, one per comparison axis, and the third one is the most
interesting because it went against the obvious expectation.

## Finding 1: dense beats BM25 on scientific text, which is not what the BEIR folklore says

The BEIR paper (Thakur et al., 2021) made SciFact a standard example of dense
retrieval losing to lexical search on specialist text: their BM25 scored 0.665
nDCG@10 while contemporary dense models scored well below it (DPR 0.318, ANCE
0.507, TAS-B 0.643). That result hardened into folklore: "dense
underperforms BM25 on scientific domains."

Here dense@1536 scores 0.730 against BM25's 0.652, an 8-point margin. Per
query, dense wins 92, loses 47, and ties 161. A sign test on the 139 non-tied
queries puts the probability of a coin flip producing a split that lopsided at
about 1 in 5,900 (exact two-sided p = 0.00017; an earlier version of this doc
said 1 in 12,000, corrected 2026-12-09), so the margin is not noise. (The sign test is the simplest
honest check here: ignore the sizes of the differences, just count who wins
each query, and ask how likely that win count would be if the two retrievers
were actually equal. It throws away information, which makes it conservative;
if it fires, the effect is real.)

The right conclusion is not "BEIR was wrong." It is that the folklore had a
hidden timestamp. The 2021 dense baselines were trained on MS MARCO and
transferred poorly to scientific claims; `text-embedding-3-small` is a much
stronger, more broadly trained encoder. The claim this repo supports is
narrow and dated the same way: this embedding model beats this BM25 on this
dataset in 2026. That is exactly the kind of claim a harness should produce;
the folklore version failed precisely because it dropped the qualifiers.

BM25 is not obsolete on this data, though. It still finds the gold document on
13 queries where dense misses it entirely. That residual complementarity is
what Finding 3 is about.

## Finding 2: the Matryoshka ladder holds, and 256 dimensions is the value pick

One full-width cache serves every dimension: truncate each vector to its first
`dim` components and renormalize to unit length. This works because
`text-embedding-3-small` is Matryoshka-trained, meaning the training objective
forces the earliest components to carry the most information, so a prefix of
the vector is itself a usable embedding rather than an arbitrary slice.

The quality curve, measured rather than asserted:

- dense@256: 0.692 (95% of full-width quality at 1/6 the memory)
- dense@768: 0.721 (99%)
- dense@1536: 0.730

Full width beats 256 on 57 queries and loses 24 (sign test ~0.0002, real but
modest). The more practical observation is the tie count: 219 of 300 queries
return identical nDCG at 256 and 1536 dimensions. Dimension only matters at
the margin, and 256-dim dense still beats BM25 by 4 points. For anyone sizing
a vector store, that is the headline: the quality-vs-size tradeoff is heavily
concave, and the cheap end of the curve is already competitive.

## Finding 3: hybrid does not beat pure dense, and the per-query data shows why

The standard pitch for hybrid retrieval is that lexical and dense arms fail on
different queries, so fusing them lifts both. The first half is true here: the
arms are genuinely complementary (dense rescues 33 of BM25's misses, BM25
rescues 13 of dense's). The second half did not happen. Hybrid scores 0.722,
below dense@1536's 0.730, with a dead-even per-query record against it (53
wins, 51 losses, sign test 0.46, indistinguishable from a coin flip).

The mechanism is visible in the miss counts. Fusing added BM25's opinion to
every query, not just the ones where dense needed help: hybrid recovered gold
on 10 queries dense had missed, but pushed gold out of the top 10 on 14
queries dense had been getting right. Net effect, slightly negative. And since
hybrid's aggregate is 0.8 points below dense despite the even win/loss split,
its losses ran deeper than its wins.

This is the expected behavior of reciprocal rank fusion when the arms are not
of similar strength. RRF weights both lists equally by construction (each
contributes 1/(k + rank) with the same k), so it always pulls the fused
ranking toward the average of the two arms. When the arms are near-equal and
complementary, that average is better than either. When one arm is 8 points
stronger, averaging in the weaker arm costs more on the strong arm's wins than
it recovers on the rescues. Hybrid did beat BM25 decisively (85 wins to 28),
which confirms the fusion works as designed; it just cannot manufacture a win
over its own stronger component with equal weights.

## Implications

1. **Measure, don't inherit baselines.** The single most portfolio-relevant
   outcome: a widely repeated empirical claim (BM25 wins scientific text) was
   stale, and a $0.03 experiment falsified it for the current model
   generation. Retrieval folklore has a shelf life; a regression-test harness
   is how you notice it expired.
2. **Default to reduced dimensions until measurement says otherwise.** 256-dim
   keeps 95% of quality here at 1/6 the storage and compute per similarity.
   The harness makes the check for a new corpus one flag (`--dim`).
3. **Hybrid needs a reason, not a reflex.** With arms this unequal, unweighted
   RRF was a small net loss. The complementarity data (13 rescuable queries)
   says a smarter fusion could still pay: weighted RRF favoring the dense arm,
   or fusing only when the dense arm's scores signal low confidence. Either is
   a natural next experiment, and the committed baselines mean it gates
   against these exact numbers.
4. **The tool reported results the author did not script.** Two of the three
   headline expectations going in (dense might lose to BM25; hybrid should
   help) came out the other way. A measured surprise is worth more than a
   claimed win.

## Caveats

Stated plainly, because the project is about not overclaiming:

- One dataset, one embedding model, one fusion recipe. Nothing here
  generalizes beyond SciFact and `text-embedding-3-small` without being rerun.
- The golden labels carry known noise: the LLM audit pass previously flagged
  42 of 300 gold labels as suspect (see `docs/campaign/audit-findings.md`). That noise
  applies equally to all five retrievers, so the comparisons stand, but the
  absolute numbers inherit it.
- All 300 queries are `benchmark`-typed, so the per-query-type breakdown in
  the report is currently trivial. It becomes informative once genq-generated
  factoid/synthesis/ambiguous queries enter the golden set.
- The sign tests treat queries as independent and ignore effect sizes. They
  are the right first check, not a full statistical treatment.
