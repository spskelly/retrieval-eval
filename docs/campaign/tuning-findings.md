# Phase 2 tuning findings: BM25 k1/b and hybrid fusion sweeps

Run 2026-07-13 on the dev/holdout split (200 dev / 100 holdout, deterministic
`split --holdout-every 3`). Dev baselines committed as `baselines/dev_*.json`
(82e6d20). All runs read the committed embedding cache; zero API cost. Sign
tests computed with `scripts/signtest.py` (per-query ndcg@10, two-sided exact
binomial on non-tied queries).

Protocol per the roadmap: sweep on dev only, declare one candidate, confirm
once on holdout, record the result either way. Dev numbers below are for
context; holdout numbers are the results.

## Experiment 1: BM25 k1/b sweep. NOT PROMOTED.

Grid: k1 in {0.6, 0.9, 1.2, 1.5, 2.0} x b in {0.25, 0.4, 0.6, 0.75, 0.8, 0.9,
1.0}, 34 configs vs the default (k1=1.5, b=0.75; note the default is 1.5, not
the 1.2 the roadmap example implied).

Dev pattern: b <= 0.4 is consistently and significantly worse; every b >= 0.8
config beat the baseline aggregate, supporting the "b matters on
variable-length abstracts" guess. Dev-selected candidate: **k1=1.5, b=0.9**
(+0.0124 ndcg@10, W/L 14/1, p=0.001; the whole b=0.9 column was positive, so
it was not a lone lucky cell). Runner-up k1=0.6, b=0.9 had the biggest
aggregate (+0.0270) but a 22/14 split at p=0.24, a W8 case: aggregate driven
by a few large effects, not consistency.

Holdout confirmation: **+0.0017, W/L 6/5, p=1.0. Does not replicate.**
Textbook W2 shrinkage. BM25 stays at defaults. The lesson: a p=0.001 dev win
selected from a 34-config grid can still be inflation; the holdout exists for
exactly this.

## Experiment 2: hybrid fusion sweep (dense-weight, rrf-k). SPLIT RESULT.

Because BM25 tuning was not promoted, fusion ran against unchanged arms (W6
satisfied trivially).

Dev pattern (all vs dev baselines, dim 1536):
- Down-weighting dense hurts hard: w in {0.2, 0.3, 0.4} all significantly
  worse than default hybrid (p <= 0.001). Dense is the stronger arm.
- Up-weighting helps mildly: w in {0.6, 0.7, 0.8} all positive, none
  significant.
- Sharper rank discounting helps clearly: rrf-k=20 beat default hybrid
  (rrf-k=60) at +0.0115, W/L 15/1, p=0.0005; rrf-k=10 pushed the aggregate
  higher still.
- Best dev combo: **w=0.6, rrf-k=10** at 0.7514 (+0.0289 over dense@1536,
  W/L 35/24, p=0.19; not significant vs dense even on dev).

Holdout confirmation of w=0.6, rrf-k=10 (one shot, two questions):

1. **vs default hybrid: +0.0258, W/L 14/4, p=0.031. CONFIRMED.** The
   rrf-k=60 default discounts ranks too flatly for this corpus; k=10 with a
   0.6 dense weight is a genuinely better fusion operating point.
2. **vs dense@1536: -0.0120, W/L 15/17, p=0.86. NOT confirmed.** The +2.9
   point dev margin evaporated; on holdout dense alone (0.7440) still edges
   tuned hybrid (0.7320).

Decision: hybrid's *recommended operating point* is now `--dense-weight 0.6
--rrf-k 10`, recorded here rather than changed in code (defaults stay, so
`hybrid` keeps meaning what the committed baselines mean). The headline
conclusion is unchanged from the five-way comparison: **dense@1536 remains
the retriever to beat; fusion tuning fixes hybrid's self-inflicted losses but
does not produce a better retriever than dense alone.**

## Holdout standings (100 queries, ndcg@10)

| retriever | holdout ndcg@10 |
|---|---|
| dense@1536 | 0.7440 |
| hybrid w=0.6 rrf-k=10 | 0.7320 |
| bm25 k1=1.5 b=0.9 | 0.6764 |
| bm25 default | 0.6747 |
| hybrid default | 0.7062 |

## Reproduce

    retrieval-eval split data/scifact/golden.jsonl \
      --dev data/scifact/golden-dev.jsonl \
      --holdout data/scifact/golden-holdout.jsonl --holdout-every 3
    C="--corpus data/scifact/corpus.jsonl --dataset data/scifact/golden-dev.jsonl"
    E="--embeddings data/scifact/embeddings --dim 1536"
    # sweeps: bm25 --k1 {0.6,0.9,1.2,1.5,2.0} --b {0.25,0.4,0.6,0.75,0.8,0.9,1.0}
    # hybrid --dense-weight {0.2..0.8} at rrf-k 60; --rrf-k {5,10,20,40,100,200};
    # combos w{0.6,0.7,0.8} x k{10,20}
    # score any run: python scripts/signtest.py BASELINE.json RUN.json...
    # holdout: swap golden-dev.jsonl for golden-holdout.jsonl, one run per candidate

## Phase 3 (same day): expanded query set and text-embedding-3-large. PROMOTED.

Two instrument/model changes landed together, both run after the sweeps above:

**Query set expanded 300 -> 1,109.** The golden set had used only the BEIR
SciFact test split; the train split carries 809 more queries with the same
expert qrels. `scripts/build_golden_full.py` merges them into
`data/scifact/golden-full.jsonl` (golden.jsonl stays the published-comparable
test set). New split: 740 dev / 369 holdout. The embed step gained incremental
cache extension (old rows verified byte-identical) so growing the query set
does not invalidate the committed cache. At 740 dev queries, effects that were
unresolvable at 200 become measurable: the tuned hybrid operating point from
Experiment 2 shows +0.0172 vs dense@1536, 121/94, p=0.076 (same direction,
still short of significance; still not promoted).

**text-embedding-3-large, dimension ladder on test-300** (vs small@1536 at
0.7296):

| config | ndcg@10 | W/L vs small@1536 | p |
|---|---|---|---|
| 3large@256 | 0.7295 | 52/57 | 0.70 (tie) |
| 3large@768 | 0.7663 | 67/32 | 0.0006 |
| 3large@1536 | 0.7701 | 66/29 | 0.0002 |
| 3large@3072 | 0.7772 | 73/29 | <0.0001 |

Holdout confirmation (369 queries, one shot): **3large@3072 vs small@1536
+0.0501, W/L 84/38, p < 0.0001. PROMOTED.** The biggest single improvement of
the project, exactly as the roadmap predicted, and the first change to survive
holdout.

Two practically useful side results:
- **large@256 ties small@1536 exactly** (0.7295 vs 0.7296). For vector-store
  sizing: the large model at one sixth the vector width matches the small
  model's quality. Same-storage comparison (1536 wide): large 0.7701 vs small
  0.7296.
- **Fusion loses value as the dense arm improves.** Tuned hybrid on 3-large
  arms scores 0.7689 on expanded dev, below dense-3large alone (0.7759). The
  13-query lexical niche BM25 served under the small model has largely been
  absorbed by the better encoder. Reranking, not fusion, is the remaining
  ordering lever.

## Reranker bakeoff (2026-07-14): three models, none promoted.

Full three-model bakeoff per docs/reranker-design.md. All three committed
caches score the same 55,250 (query, doc) pairs: dense-3large@3072 top-50 on
golden-full. MiniLM scored on CPU; bge and Qwen on the 4070 with --fp16.
Dev = 740 queries, vs dense-3large@3072 at 0.7759:

| config | ndcg@10 | W/L | p |
|---|---|---|---|
| rerank@MiniLM top10 | 0.7505 (-0.0254) | 96/158 | 0.0001 |
| rerank@MiniLM top20 | 0.7431 (-0.0328) | 107/177 | <0.0001 |
| rerank@MiniLM top50 | 0.7215 (-0.0544) | 98/184 | <0.0001 |
| rerank@bge-v2-m3 top10 | 0.7805 (+0.0046) | 116/125 | 0.61 |
| rerank@bge-v2-m3 top20 | 0.7744 (-0.0015) | 125/141 | 0.36 |
| rerank@bge-v2-m3 top50 | 0.7616 (-0.0143) | 119/148 | 0.09 |
| rerank@Qwen3-0.6B top10 | 0.7929 (+0.0170) | 118/91 | 0.072 |
| rerank@Qwen3-0.6B top20 | 0.7918 (+0.0159) | 130/105 | 0.12 |
| rerank@Qwen3-0.6B top50 | 0.7903 (+0.0144) | 133/110 | 0.16 |

The model-generation gradient is clean: MiniLM (22M, 2021) actively destroys
a strong bi-encoder's ordering, monotonically worse with depth;
bge-v2-m3 (568M, 2024) is a wash; Qwen3-0.6B (2025) is positive at every
depth with no depth decay. Cross-encoder architecture buys nothing by
itself; model quality is everything.

Holdout confirmation of the declared candidate (Qwen3 top10, best of nine
configs, so maximal W2 exposure): **-0.0037, W/L 44/59, p=0.17. NOT
confirmed; not promoted.** The +1.7-point dev margin evaporated entirely,
the project's third and largest sweep-inflation catch.

Bakeoff conclusion: on chunk-sized scientific abstracts, a strong 2025
bi-encoder's top-10 ordering is already at parity with sub-1B local
cross-encoder judgment. Reranking is not where this corpus's headroom lives.
**dense-3large@3072 stands as champion.** The negative result is the
finding; every leg is reproducible offline from the committed caches, and
the bakeoff cost $0 in API spend.

## Revisit round (2026-07-14): interactions, not new stages. No promotion.

The forward passes above were greedy: each stage froze its winner. This round
went back for the interactions, all on dev, with ONE declared candidate and
ONE holdout shot at the end (holdout hygiene: it had already been consulted
four times).

**A. Blend instead of replace (`--rerank-alpha`, rank-rrf interpolation).**
Hard reranking replaces the dense ordering; the blend keeps it in the room.
Every alpha x depth config beat dense-3large@3072 on dev, the only
intervention all campaign to sweep significant: best a=0.7, top-20,
**+0.0233, W/L 137/88, p=0.0013** (740 queries). Pure Qwen rerank had failed
holdout; blending repairs its failure mode (confident demotions of correct
dense rankings).

**B. Cheap-index stack.** dense-3large@256 alone is far below full width
(-0.0443, p<1e-4), but @256 + Qwen blend top-20 is statistically
indistinguishable from full-width dense (+0.0087 at a=0.7, p=0.16; +0.0101
at a=1.0, p=0.096). A 12x smaller vector store with rerank recovers
full-width quality. Dev-level observation, unconfirmed on holdout by choice
(one-candidate rule); the practical sizing story is real either way.

**C. Fusion vs the 3-large arm (W6 loop closed).** 12-config grid: best
corner +0.0049 (p=0.073), rest flat to significantly negative. Fusion has no
role next to a strong dense arm; measured, not assumed.

**Final holdout shot** (declared candidate: blend a=0.7, top-20, @3072):
**+0.0086, W/L 54/48, p=0.62. NOT promoted.** The first rejection where the
direction survived (all prior failures flipped to zero or negative), which
reads as a small real effect the 369-query holdout is underpowered to
confirm, but the bar is the bar. Two honest paths to resolving it: more
holdout queries (genq growth), or a stronger reranker (Qwen3-4B/8B on the
3090) that widens the effect past the power floor.

Round verdict: no promotion; dense-3large@3072 stands. The round's value is
three measured answers (blend >> replace on dev; 256+rerank = full width;
fusion is done) and a fourth inflation catch, the subtlest of the campaign.

**Addendum (same day, user-directed second holdout shot): the cheap-index
stack CONFIRMED in its own role.** The @256+blend parity claim got its own
holdout consultation (the campaign's sixth; each one spends a little of the
holdout's independence, noted for the ledger):

- vs full-width champion: **-0.0048, W/L 48/55, p=0.55.** Dev said +0.0087,
  holdout says -0.0048; two tiny gaps in opposite directions is what real
  parity looks like at this sample size.
- vs bare @256: **+0.0392, W/L 77/35, p=0.0001. CONFIRMED.** The first
  reranking effect of the campaign to survive holdout. Bare @256 trails full
  width by -0.0440 (p<1e-4); the blend erases that deficit entirely.

Standing recommendation: dense-3large@3072 for maximum confirmed quality;
**dense-3large@256 + Qwen3-0.6B blend (a=0.7, top-20) for storage-constrained
deployments** - a 12x smaller index with no detectable quality loss on either
split. The reranker's role on this corpus is now precisely characterized: it
cannot improve a strong base's ordering, but it fully repairs a cheap one.

## Qwen3-4B leg (2026-07-30): first sweep where every cell wins on dev.
## Holdout PENDING, deliberately untouched.

The desktop 3090 came online, unblocking the large-reranker legs the 0.6B
blend trend justified. `rerank-qwen3-4b` committed: the same 55,250 pairs as
the three bakeoff caches (dense-3large@3072 top-50 on golden-full), scored
with `Qwen/Qwen3-Reranker-4B` at fp16, ~2.5 GPU-hours. Machine change is
covered by the determinism boundary (cache commits rounded scores), and the
desktop reproduced the committed BM25 dev baseline byte-identically before
any scoring (gate passed on regenerated data, same dataset_sha).

Dev sweep, 12 configs (top_n in {10, 20, 50} x alpha in {0.3, 0.5, 0.7,
1.0}), vs dense-3large@3072 at 0.7759 (740 queries):

| config | ndcg@10 | W/L | p |
|---|---|---|---|
| top10 a=0.3 | 0.7800 (+0.0041) | 59/19 | <0.0001 |
| top10 a=0.5 | 0.7890 (+0.0131) | 98/46 | <0.0001 |
| top10 a=0.7 | 0.8017 (+0.0258) | 130/74 | 0.0001 |
| top10 a=1.0 | 0.8016 (+0.0257) | 127/84 | 0.0037 |
| top20 a=0.3 | 0.7869 (+0.0110) | 83/25 | <0.0001 |
| top20 a=0.5 | 0.7975 (+0.0216) | 117/47 | <0.0001 |
| top20 a=0.7 | 0.8088 (+0.0329) | 148/77 | <0.0001 |
| top20 a=1.0 | 0.8074 (+0.0315) | 144/93 | 0.0011 |
| top50 a=0.3 | 0.7894 (+0.0135) | 94/31 | <0.0001 |
| top50 a=0.5 | 0.8003 (+0.0244) | 125/51 | <0.0001 |
| top50 a=0.7 | **0.8127 (+0.0368)** | 153/79 | <0.0001 |
| top50 a=1.0 | 0.8087 (+0.0328) | 145/100 | 0.0048 |

Three breaks from the 0.6B pattern:

1. **Magnitude.** Best cell +0.0368, 58% larger than the 0.6B blend's best
   dev delta (+0.0233), and more than 4x the +0.0086 that fell to the holdout
   power floor last round. The stronger-model-widens-the-effect hypothesis is
   so far behaving exactly as predicted on dev.
2. **Pure replacement works now.** a=1.0 is positive and significant at every
   depth (0.6B pure rerank was the config that failed holdout). The blend
   still beats pure at every depth, so the repair effect persists, but it is
   no longer load-bearing; with 4B it is a refinement.
3. **Gains grow with depth.** top50 > top20 > top10 at every alpha: the 4B
   model finds real promotions deep in the candidate list, where 0.6B was
   flat-to-decaying. Deeper scoring is where the extra capacity shows up.

Standard caveats, standard discipline: 12-cell sweep, so W2 inflation applies
to the best cell; every prior round shrank on holdout. The holdout has NOT
been consulted (still at six lifetime consultations). Next: score the 8B
cache on the same pairs, sweep it identically, then declare ONE candidate
across both models for the round's single holdout shot.

## Qwen3-8B leg and round verdict (2026-07-31): NOT PROMOTED at p=0.096.
## The strongest direction-held rejection yet; the eval's power is now the
## binding constraint, not the retriever.

`rerank-qwen3-8b` committed: same 55,250 pairs, scored overnight on the 3090
at fp16 (~7.5 GPU-hours across three attempts; the first hit silent sysmem
spill, the second a CUDA OOM that the new backoff caught in production,
see docs/explainers/gpu-memory-explained.md).

Dev sweep, same 12 configs, vs dense-3large@3072 at 0.7759 (740 queries),
all twelve significant:

| config | ndcg@10 | W/L | p |
|---|---|---|---|
| top10 a=0.3 | 0.7823 (+0.0063) | 66/16 | <0.0001 |
| top10 a=0.5 | 0.7911 (+0.0152) | 87/36 | <0.0001 |
| top10 a=0.7 | 0.8055 (+0.0296) | 131/66 | <0.0001 |
| top10 a=1.0 | 0.8066 (+0.0307) | 131/77 | 0.0002 |
| top20 a=0.3 | 0.7905 (+0.0146) | 89/20 | <0.0001 |
| top20 a=0.5 | 0.8014 (+0.0255) | 111/40 | <0.0001 |
| top20 a=0.7 | 0.8176 (+0.0417) | 152/68 | <0.0001 |
| top20 a=1.0 | 0.8170 (+0.0411) | 150/83 | <0.0001 |
| top50 a=0.3 | 0.7935 (+0.0175) | 94/23 | <0.0001 |
| top50 a=0.5 | 0.8054 (+0.0295) | 119/44 | <0.0001 |
| top50 a=0.7 | 0.8213 (+0.0454) | 157/68 | <0.0001 |
| top50 a=1.0 | **0.8219 (+0.0460)** | 159/85 | <0.0001 |

The model-scale gradient continued cleanly: 8B > 4B > 0.6B at every cell,
and the blend's role kept shrinking with judge quality: at 8B, pure
replacement (a=1.0) is the best cell; the base's veto no longer earns its
seat. Gains still grow with depth.

**Declared candidate** (pre-registered rule: best dev cell across both
models by aggregate delta): rerank@Qwen3-8B, top-50, a=1.0.

**Holdout shot** (369 queries, the campaign's 7th consultation, vs
dense-3large@3072 at 0.7829): **+0.0278, W/L 68/49, p=0.096. NOT
promoted.** The fifth inflation/power catch, and the most informative:
dev-to-holdout shrinkage was the usual ~40%, the direction held with a 68/49
split and a +2.8-point aggregate gap, but with 252 of 369 queries tied the
sign test has 117 deciding votes, and 68/49 is not enough of them. For
calibration: at this tie rate the holdout needs roughly a 72/45 split for
p<0.05, i.e. an effect the size of the one dev claims, undiminished. A real
effect of roughly this size likely exists (three consecutive rounds now
point the same direction with growing margins); this holdout cannot certify
it.

Round verdict: **dense-3large@3072 remains champion.** The reranker
conclusion sharpens: reranking a strong base is now clearly positive on dev
at scale 4B+, but no configuration has survived the holdout, and the
blocking factor has shifted from model quality to eval power. The next
retrieval-quality dollar goes to genq query growth (a larger holdout), not
to a larger reranker. That was the roadmap's alternative path all along;
the 3090 round has now measured its way to it.

## Holdout overlap audit (2026-12-09): both promoted results hold without the overlap.

A review for the write-up found a leak the campaign never recorded. The
3-large dimension ladder (Phase 3) was read on test-300, and when the query
set grew to 1,109 those 300 queries were merged and re-split, so **107 of the
369 holdout queries are test-300 queries**. The ladder is what pointed at 3072
(and at 256 as the small-width tie), so the champion's holdout confirmation and
the cheap-index stack's comparator both rested partly on queries that had
already informed the choice.

Rescore: every holdout run was regenerated from the committed caches (no
model, no network), each reproduced its published line above exactly, and
each comparison was then re-tested on the 262 holdout queries outside
test-300. Same metric (nDCG@10), same two-sided exact sign test.

| comparison | full holdout (369) | without overlap (262) |
|---|---|---|
| 3large@3072 vs small@1536 (promoted) | +0.0501, 84/38, p=3.8e-5 | +0.0433, 54/31, p=0.017 |
| @256 + 0.6B blend vs bare @256 (confirmed) | +0.0392, 77/35, p=9.0e-5 | +0.0464, 56/18, p=1.1e-5 |
| @256 + 0.6B blend vs 3large@3072 (parity) | -0.0048, 48/55, p=0.55 | +0.0041, 36/34, p=0.91 |
| bare @256 vs 3large@3072 | -0.0440, 24/78, p=7.7e-8 | -0.0423, 15/55, p=1.6e-6 |
| 0.6B blend @3072 vs 3large@3072 (rejected) | +0.0086, 54/48, p=0.62 | +0.0154, 40/31, p=0.34 |
| Qwen3-8B top50 a=1.0 vs 3large@3072 (rejected) | +0.0278, 68/49, p=0.096 | +0.0317, 46/34, p=0.22 |
| Qwen3-0.6B pure top10 vs 3large@3072 (rejected) | -0.0037, 44/59, p=0.17 | +0.0013, 33/38, p=0.64 |

Reading it:
- **The champion still clears p<0.05 without the overlap, but by much less**
  (p=0.017 on 85 deciding votes, against p=3.8e-5 on 122). The promotion
  stands; the margin of evidence was partly borrowed from the ladder's own
  queries.
- **The cheap-index lift gets stronger** without the overlap, and parity with
  the champion moves from a small negative to a small positive gap. Both
  readings of "parity" (no detectable difference) are unchanged.
- **No rejection flips.** Every rejected candidate stays above p=0.2.
- This is a post-hoc subset check, not a fresh holdout: the 262 queries were
  still consulted in all seven holdout shots. It removes one specific leak; it
  does not restore the holdout's independence.

Re-run (seconds per run on the desktop, CPU only, from committed caches):

    for each config: retrieval-eval run --corpus data/scifact/corpus.jsonl \
        --dataset data/scifact/golden-holdout.jsonl --retriever dense \
        --embeddings data/scifact/embeddings-3large [--dim 256] \
        [--rerank data/scifact/rerank-qwen3-0.6b --rerank-top-n 20 --rerank-alpha 0.7] \
        --out runs/holdout_<name>.json
    python scripts/overlap_signtest.py --exclude data/scifact/golden.jsonl \
        runs/holdout_<baseline>.json runs/holdout_<candidate>.json

## What this sets up

- Phase 2 structural levers (tokenizer stopwords+stemming branch,
  confidence-gated fusion) remain open; gated fusion's ceiling is now better
  understood since plain fusion at the right operating point already trails
  dense.
- Phase 3 landed same-day (see above); dense-3large@3072 is the new retriever
  to beat (0.7772 test-300, 0.7829 full-holdout).
- Next lever: reranking the top-k shortlist (see docs/reranker-design.md);
  gated fusion is deferred, its ceiling shrank further with the 3-large arm.
