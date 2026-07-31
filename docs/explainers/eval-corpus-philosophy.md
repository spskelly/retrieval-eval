# Eval corpus philosophy: getting the most out of a fixed golden set

Written 2026-07-30, mid-campaign, after four sweep-inflation catches and six
holdout consultations (updated 2026-07-31: five catches, seven
consultations, see the receipts). This doc explains the why behind the dev/holdout
discipline the other docs enforce, and the playbook for running an extensive,
long-lived tuning campaign against a golden set that is expensive to grow.

The audience is a future reader (or the author) asking: "the holdout is just
a file of queries; how does looking at it 'taint' anything? And how do I keep
experimenting for months on the same 1,109 queries without fooling myself?"

## The core idea: every measurement is quality plus luck

Run any retriever config against any finite query set and the score you get
is the sum of two things:

- its true quality: how good it would prove on the infinite population of
  questions users could ask this corpus, and
- a noise term specific to those queries: which quirky claims happen to be in
  the set, which near-ties broke its way, which of its weaknesses the set
  happens never to probe.

The noise term is not a flaw to engineer away; it is what "finite sample"
means. On this project's data it is big: at 369 holdout queries, deltas under
roughly +0.02 nDCG@10 are indistinguishable from zero no matter how real they
are.

Nothing about one measurement is biased. The bias appears the moment you
SELECT: try 12 configs, keep the one with the best score, and you have
preferentially kept the config whose noise term broke upward on those
specific queries. The winner's score is inflated by construction, because
"had a lucky draw" was part of what made it the winner. The more configs you
try, the luckier the luckiest one is.

This is the entire mechanism behind every rule in this repo. It has formal
names (multiple comparisons, selection bias, the garden of forking paths, the
winner's curse), but the plain version is: if you pick the student with the
highest score on one quiz, part of what you picked is who got lucky on that
quiz.

## Why the holdout goes stale: the experimenter is a learner too

A model overfits when it fits the noise in its training data. An
EXPERIMENTER overfits when their decisions fit the noise in their eval data.
Same phenomenon, one level up. Every time you see a result on a query set and
let it influence what you try next, you are training on that set.

That is fine for dev; dev exists to be trained on, and its numbers are
understood to be inflated by selection. The holdout's entire value is that
your choices are statistically independent of its noise term: when a
dev-selected winner also wins there, luck-on-dev is ruled out as the
explanation, because the holdout's luck is fresh.

"Tainting" is therefore not physical. The file never changes. What depletes
is the INDEPENDENCE between your decisions and those 369 noise terms. Each
consulted result teaches you something about which kinds of configs do well
on those particular queries, and your future candidate declarations tilt,
even honestly and subconsciously, toward what survives there. Enough of that
and the holdout is a second dev set: things confirmed on it are partly
selected for its quirks, and its green light stops predicting anything.

Two consequences worth internalizing:

- The cost is paid at decision time, not at run time. Running the eval and
  never letting the number reach a human costs nothing. Reading the number
  and choosing differently because of it is the spend.
- The leak is gradual, not binary. Six consultations have not ruined this
  holdout, but they have taught us real things about it (margins near +0.01
  die there; +0.04 and up survives). That knowledge already shapes which
  candidates get declared, which is exactly the slow tilt described above.
  Hence the ledger: every consultation is logged in the findings doc, so the
  leak stays visible instead of accumulating silently.

## The playbook: three pools, three budgets

**Dev (740 queries): unlimited looks.** Sweep grids, chase hunches, rerun
after every code change. Dev numbers are always context, never conclusions;
the findings docs quote them with the inflation caveat attached. If a
finding will never be promoted (a directional lesson, a dead end worth
recording), dev evidence alone is enough and costs nothing.

**Holdout (369 queries): one pre-declared shot per round.** The rules that
keep a shot honest:

1. Finish ALL selection on dev first, across every model and knob in play.
   If two legs are in flight (today: Qwen3-4B and 8B), both finish before
   anything is declared, because "best of two shots" is selection again.
2. Declare ONE candidate in writing before running: exact config, exact
   comparison, what counts as a win. Pre-declaration is what makes the
   p-value mean what it claims; it turns "best of everything I tried" into a
   single pre-registered hypothesis.
3. Run once, sign-test, record the number win or lose.
4. If it fails, the runner-up does NOT get a turn. Sequential retries against
   the same holdout are a slot machine: test enough cells at the 5% level and
   about one in twenty false effects clears the bar by luck. A failed shot
   means the effect is below this holdout's power, and the remedy is more
   power (more queries), not more attempts.

**The corpus itself (5,183 docs): fixed and shared.** Documents are not the
scarce resource; queries with trusted labels are. Everything below is about
stretching and eventually refreshing the query pool.

## Stretching a fixed set: where the multipliers are

**Batch experiments into rounds.** The single biggest lever. A holdout shot
does not confirm one experiment; it confirms the declared winner of an
arbitrarily large round of dev work. The 2026-07-14 revisit round folded a
9-cell blend sweep, a cheap-index study, and a 12-cell fusion grid into one
declaration. Today's round folds 24+ rerank configs into one. Measured in
experiments-per-consultation, discipline is cheap.

**Harvest dev-only findings.** Most of what a campaign learns never needs
promotion: fusion subtracts from a strong dense arm; a 2021-era
cross-encoder harms; reranker gains grow with candidate depth. These steer
the next round, get recorded in the findings doc, and spend nothing.
Negative results are the cheapest institutional memory this tool produces.

**Know the power floor and refuse shots below it.** Campaign history prices
the holdout: +0.0086 failed at p=0.62 with the direction intact
(underpowered, not wrong); +0.0392 confirmed at p=0.0001. Between those sits
a floor around +0.02: dev margins below it cannot clear the bar at 369
queries even when the effect is real. Expect shrinkage on top (the dev
number is the inflated best-of-sweep), so the working rule is: no shot
unless the dev margin is a comfortable multiple of the floor. A sub-floor
shot is worse than nothing; it spends independence to learn only "still
underpowered."

**Sign tests over aggregates.** A per-query win/loss count plus an exact
binomial extracts more per query than comparing two averages, and it is
robust to a few queries with huge deltas dragging the mean. This is why a
+0.5-point aggregate with a 55/52 split is reported as noise, not a win.

**Split dev again for messy exploration.** For open-ended fishing
expeditions (new retriever families, feature brainstorming), carve dev into
dev-train/dev-check with the same deterministic splitter and rehearse the
whole select-then-confirm loop without touching the real holdout. The check
half inflates as you iterate against it, but it inflates instead of the
holdout, and it can be re-split at will. Overkill for disciplined parameter
sweeps; cheap insurance for anything resembling a hunt.

**Keep runs comparable forever.** Fingerprints and dataset_sha make every
run file from any machine or month comparable-or-refused automatically. A
campaign that cannot trust old numbers re-spends eval budget re-measuring
them. Determinism is not just reproducibility hygiene; it is what lets
negative results stay spent forever.

## The ceiling effect: why progress raises the price of proof

A subtlety that only becomes visible late in a campaign: the better the
champion gets, the more evidence every further improvement costs, and it
happens through two compounding mechanisms.

First, headroom compression. At nDCG 0.65 a plausible improvement was five
points; at 0.78 it is two, and detectability scales with the square root of
sample size, so halving the effect quadruples the queries needed to certify
it. Second, and less obvious: **better systems agree more.** A query both
the champion and the challenger get exactly right is a tie, and ties
contribute nothing to the sign test. Early comparisons had hundreds of
deciding queries; the 8B holdout shot had 117 of 369, because both systems
now ace two thirds of the set. Approaching the ceiling shrinks the effect
AND the effective sample simultaneously. The 3090 round's rejection
(+0.0278, direction firmly held, p=0.096) is this arithmetic in the wild.

The wrong response is loosening the bar. The p-threshold is not a bar on
effect size; it is a cap on how often the process is allowed to fool
itself, and that error rate has no reason to grow just because progress got
harder. Late-stage gains are precisely where the temptation to round
"probably real" up to "proven" is strongest. The bar stays; the strategy
around it changes:

- **Grow deciding votes, not just votes.** All the test's information
  lives in queries where systems disagree, so new queries should be HARD
  ones: the kinds the champion gets wrong or barely right, which
  mine-confusers and typed genq can target deliberately. Enriching for
  hard queries changes what the benchmark measures, which is fine done in
  the open: new dataset_sha, one-time re-baseline, never a silent edit.
- **A sharper test, pre-declared.** The sign test discards magnitudes by
  design; a paired permutation test over per-query deltas (standard in IR)
  extracts more evidence from the same movers. Legitimate only if declared
  as the round's test BEFORE the shot: switching tests after the current
  one says no is p-hacking with better vocabulary.
- **Know the true ceiling, and when to stop.** Perfect scores are probably
  not reachable, though this project should be careful about which number
  it cites for that. The audit's 42 "gold label suspect" flags do NOT
  support a ceiling argument: W3 and the golden-set doc argue at length
  that most are a general-purpose model misreading claim-verification
  methodology, and a ceiling claim built on them would contradict our own
  reading of them. The defensible number is the 15 "retrieval defensible"
  cases, where the retrieved document answers the claim as well as the
  labeled gold, and even that is directional evidence from a single LLM
  pass rather than a measured ceiling. Near it, the campaign's ending
  question is
  allowed to change from "can we prove +0.02?" to "is +0.02 worth
  anything?" Practical significance, not statistical significance, is what
  legitimately ends a tuning campaign.

The encouraging inversion: a fixed evidence bar plus shrinking headroom is
not the eval failing; it is the eval reporting which phase the project is
in. Early on, effects were huge and 300 queries was plenty. The instrument
that certified five-point gains cheaply now needs more, harder, or
better-tested queries to certify two-point ones, and all three upgrades
cost less than the GPU-hours already spent chasing the effect they would
measure.

## Refreshing the pool: growth without handcrafting

Selection pressure only wears out what it touches: the QUERIES. And growing
the query pool does not mean authoring questions by hand. The designed path:

- `genq` drafts candidate queries from corpus documents (LLM as generator,
  never as scorer).
- `mine-confusers` proposes hard negatives deterministically.
- A human reviews each candidate through `review`; the provenance schema
  admits nothing without a reviewer. Reviewing is accept/reject at minutes
  per batch, a different order of effort from writing.
- New queries land in dev and holdout via the same deterministic split, and
  the incremental embed path extends caches without invalidating a byte of
  the old ones.

This already happened once at scale: the pool grew 300 to 1,109 by folding
in the upstream train split's expert qrels, which is what made the current
holdout strong enough to confirm +0.039. When this holdout's ledger grows
long or a real effect keeps landing under its floor, the move is the same:
mint queries no existing config was ever selected against. Fresh queries
have fresh noise, and fresh noise is the thing being budgeted.

One asymmetry to respect: expert-labeled queries (SciFact's annotators) are
irreplaceable at this project's effort level, which is why the labels are
frozen and the audit only flags, never edits. Generated-then-reviewed
queries are the renewable supplement, not a replacement for the expert core.

## The campaign's own receipts

Every rule above earned its place by catching something here:

1. BM25 k1/b: dev +0.0124 at p=0.001, best of 34 cells; holdout +0.0017,
   p=1.0. A significant-looking dev win, pure selection.
2. Tuned fusion vs dense: dev +0.0289; holdout -0.0120. Sign flip.
3. Qwen3-0.6B rerank: dev +0.0170; holdout -0.0037. Best-of-nine, gone.
4. 0.6B blend: dev +0.0233 at p=0.0013; holdout +0.0086 at p=0.62. The
   subtle one: direction held, power floor won. Real-but-small and
   luck-inflated look identical on dev.
5. 8B rerank (the 3090 round): dev +0.0460, best of 24 cells across two
   models; holdout +0.0278, 68/49, p=0.096. The teaching one: ordinary
   shrinkage, direction firmly held, aggregate gap of almost three points,
   and still short, because 252 of 369 queries tied and the sign test only
   counts movers. The power floor is higher than the naive +0.02 estimate
   for tie-heavy configs; this is why floors get measured per workload, not
   assumed.

Against that: the two promotions (3-large@3072 at +0.0501, cheap-index stack
at +0.0392) both cleared holdout on the first and only declared shot, with
dev margins far above the floor. The discipline is not decoration; it is the
only reason this project's numbers still mean something after months of
tuning against the same 1,109 queries.
