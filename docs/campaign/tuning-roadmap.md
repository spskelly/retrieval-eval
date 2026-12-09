# Tuning roadmap: solidify the eval, then improve the retrievers

Written 2026-07-13, immediately after the first five-way comparison
(`docs/campaign/comparison-findings.md`). Current state: bm25 0.652, dense@256 0.692,
dense@768 0.721, dense@1536 0.730, hybrid 0.722 nDCG@10 on the 300-query
SciFact golden set, all committed as baselines and reproducible key-free.

The ordering below is deliberate: improve the measuring instrument first, then
tune against it. Tuning retrievers against a noisy or unsplit eval set
produces numbers that go up without retrieval getting better, and the whole
point of this project is that its numbers mean something.

## Status and next command (read this first on a fresh session)

Everything through "tooling" below is DONE and committed to master (through
`f361a8b`). Do not redo it.

**Done:**
- Five-way comparison run and committed (`baselines/scifact_*.json`,
  `compare.html`, `docs/campaign/comparison-findings.md`).
- Decision: labels are FROZEN. Verified zero mismatch vs upstream SciFact
  expert qrels; the audit flags but never corrects (W3, and
  `docs/campaign/audit-findings.md`). No label-repair phase.
- Tooling for the phases below already shipped:
  - `retrieval-eval split GOLDEN --dev D --holdout H [--holdout-every N]` -
    deterministic dev/holdout split.
  - `run` flags: `--k1 --b` (bm25), `--rrf-k --dense-weight` (hybrid),
    `--dim` (dense). Non-default values self-label the retriever
    (`bm25@k1=1.2,b=0.6`, `hybrid@w0.75`) and fold into fingerprints.
  - `review --audit AUDIT.json` - one-at-a-time label review, if triage ever
    surfaces a real error. Not for bulk use.

**Also done (2026-07-13, see `docs/campaign/tuning-findings.md` for full numbers):**
- Phase 1: split (200 dev / 100 holdout, regenerate with the `split` command
  above; split files are gitignored like all generated data) and the five
  dev baselines (`baselines/dev_*.json`, 82e6d20).
- Phase 2 flag-only sweeps, all three: BM25 k1/b NOT promoted (dev winner
  failed holdout); fusion w=0.6, rrf-k=10 confirmed better than default
  hybrid on holdout but still trails dense@1536. Defaults unchanged;
  recommended hybrid operating point recorded in the findings doc.
- `scripts/signtest.py` for per-query win/loss + sign test between run files.

**Also done (2026-07-13, later the same day):**
- CI validated: first Actions run green (pytest + cross-OS mini gate).
- Query set expanded to all 1,109 SciFact queries (test 300 + train 809,
  `scripts/build_golden_full.py`); new split 740 dev / 369 holdout; embed
  gained incremental cache extension so old vectors stay byte-identical.
- Phase 3 DONE and PROMOTED: text-embedding-3-large cache committed
  (`embeddings-3large`, 3072-wide); dense-3large@3072 confirmed on holdout
  (+0.0501 vs small@1536, 84/38, p<1e-4). Ladder result: large@256 ties
  small@1536 exactly. New retriever to beat: dense-3large@3072.

**Also done (2026-07-14):** reranker implemented per
`docs/reranker-design.md` (rerank.py, `rerank-score`, `run --rerank`,
`[rerank]` extra; 109 tests). Bakeoff leg 1 (MiniLM-L6) decisively NEGATIVE:
degrades dense-3large at every top_n (findings doc). Committed cache:
`data/scifact/rerank-minilm`.

**Also done (2026-07-14): reranker bakeoff COMPLETE, none promoted.** Three
caches committed (minilm / bge-v2-m3 / qwen3-0.6b, 55,250 pairs each).
MiniLM harmful, bge a wash, Qwen3 dev-positive (+0.017, p=0.07) but FAILED
holdout (-0.004, p=0.17) - third sweep-inflation catch. dense-3large@3072
remains champion. Full table in docs/campaign/tuning-findings.md.

**Also done (2026-07-14): revisit round, no promotion.** Blend knob shipped
(`--rerank-alpha`); all 9 blend configs significant on dev (best +0.0233,
p=0.0013) but the declared candidate returned +0.0086 p=0.62 on holdout -
direction held, underpowered, not promoted (4th inflation catch). Cheap-index
finding: @256 + blend top-20 indistinguishable from full width (dev). Fusion
vs 3-large arm measured dead. See findings doc.

**Also done (2026-07-30): desktop 3090 online, Qwen3-4B leg scored and swept
on dev.** Environment reproduced from scratch (fresh venv, regenerated data,
BM25 dev gate passed byte-identical vs the laptop baseline). `rerank-qwen3-4b`
cache committed (same 55,250 pairs as the bakeoff). Dev sweep: all 12
top_n x alpha configs positive AND significant, first time in the campaign;
best top-50 a=0.7 +0.0368 (153/79, p<1e-4), 4x the margin that fell to the
power floor last round. Holdout untouched. See findings doc.

**Also done (2026-07-31): 8B leg + round verdict, NOT promoted.** All 12 dev
configs significant, best +0.0460 (pure rerank top-50); declared candidate
shrank to +0.0278 on holdout, p=0.096, fifth catch. 8B > 4B > 0.6B gradient
clean; blend obsolete at 8B scale. Champion unchanged. Full story in the
findings doc. Holdout consultations: 7.

**Remaining (reordered by what the round proved):** genq typed-query growth
is now THE priority: the holdout's power, not reranker quality, blocks
promotion (a ~+0.03 real effect cannot clear 369 tie-heavy queries), and
the growth should target HARD queries (mine-confusers / typed genq) since
only queries where systems disagree carry information; validate `ndcg@10`
against `pytrec_eval` with BEIR's config (SciFact's binary grades make a
linear-vs-exponential gain mismatch structurally invisible, so the
"comparable to published baselines" claim is currently unverified; one
hour of work either way); log the observed cross-platform score spread the
6-decimal rounding absorbs, so determinism-explained can cite a measured
margin instead of an argument; tokenizer stemming branch (optional); gated
fusion (deferred, likely dead per revisit round);
`sweep` command (candidate follow-up): automated dev grid search plus a
pre-registered selection rule applied mechanically, ending in exactly one
holdout shot per invocation and a PROMOTED / NOT PROMOTED verdict - the
promotion discipline moves from willpower into code (see
`docs/explainers/eval-corpus-philosophy.md`; do after the current round concludes).

## Warnings, all of them, up front

**W1. Eval-set overfitting.** 300 queries is small. Repeatedly tuning knobs
against all 300 until the aggregate improves will eventually fit the noise in
those specific queries rather than improve retrieval. The margin where
experiments differ is thin (219 of 300 queries scored identically at 256 vs
1536 dims), so a handful of noise-flips can masquerade as a win. The defense
is a dev/holdout split: tune on dev only, confirm on holdout only when
declaring a result, never iterate on holdout.

**W2. The sweep inflation problem (multiple comparisons).** When a grid sweep
tries 15 configurations and you pick the best dev score, that best score is
biased upward: partly real quality, partly luck of the draw on those queries.
The more configs tried, the bigger the inflation. This is why the winner of
any sweep must be confirmed on the holdout, and why the holdout number, not
the dev number, is the one that goes in a findings doc. Expect the holdout
number to be a little worse than dev; that shrinkage is normal (regression to
the mean), not a bug.

**W3. Do not "repair" expert labels; the audit misreads the task.** Earlier
drafts of this roadmap called for dropping the 42 gold labels the audit pass
flagged as suspect. That was wrong, and the reason is important. Our 300-query
golden set reproduces the upstream SciFact expert qrels with ZERO mismatches
(verified against `data/scifact/raw/scifact/qrels/test.tsv`), so a "suspect"
verdict is not a conversion bug; it is one general-purpose model disagreeing
with domain annotators who had the citation context. Worse, SciFact is a
claim-verification set: each query is a synthetic claim annotators WROTE FROM a
source paper, and the gold doc is that source. The surface topics often barely
overlap (claim 1196, "safe places to study decreasing homelessness," is gold to
a longitudinal study on homeless children's mental health), which is exactly
what makes the audit call it unrelated. The audit compares surface topics; it
does not know the labeling methodology. Neither the tool's author nor an LLM
should override expert annotations wholesale on that basis. The audit stays
valuable as a flag ("defensible miss"), never as an auto-applied edit. If a
genuine conversion or annotation error ever surfaces, it goes through the same
human `review` queue one at a time, not a bulk drop. Practical consequence: the
label-noise ceiling on measurable gains is smaller than a raw "42 suspects"
count implies, because most of those are methodology mismatches, not errors.
(Counts, once, from `docs/campaign/audit-findings.md`: 74 flagged misses, of
which 42 gold-label-suspect and 15 retrieval-defensible, categories
overlapping. Cite those rather than restating from memory; only the 15
supports any ceiling argument, and only directionally.)

**W4. Any golden-set change invalidates every baseline.** `dataset_sha` is a
hash of the full golden set, and `compare`/`diff` refuse or warn across
mismatched datasets, by design. Splitting dev/holdout changes the sha, so all
five committed baselines stop being comparable to new runs. Since we are NOT
touching labels (W3), the only golden-set change is the split, so re-baselining
happens exactly once, right after the split.

**W5. One structural change per branch; parameter values are not branches.**
Sweeping `rrf_k` or `k1` is many runs of the same code, not many branches.
Branches are for changes that alter code in conflicting ways (tokenizer,
fusion strategy). Keeping this straight is what makes parallel experiments
consolidatable: every run file carries a fingerprint and dataset_sha, so runs
from any branch or sweep can be compared as long as the dataset matches.

**W6. Tuning BM25 changes hybrid's input.** Experiments interact: a better
BM25 arm changes what fusion has to work with, so fusion conclusions drawn
against default BM25 may not hold against tuned BM25. Sequence: tune the arms
first, then re-run the fusion experiments against the tuned arms.

**W7. The committed cache is model-specific.** `data/scifact/embeddings.*` is
`text-embedding-3-small` at 1536 width. Every same-embeddings experiment below
reads it for free. A different model means a new one-time embed run, a new
cache (committed under a distinct name, e.g. `embeddings-3large`), and more
repo weight. Keep the old cache: deleting it breaks reproducibility of every
existing baseline.

**W8. Significance discipline.** Report per-query win/loss counts and a sign
test alongside any aggregate delta, as in the findings doc. A 0.5-point
aggregate gain with a 55/52 win/loss split is indistinguishable from noise;
say so rather than shipping it as a win. The sign test is conservative (it
ignores effect sizes), which is the right bias for promotion decisions.

## Phase 1: improve the eval itself

The instrument before the instrumented. This is free (no API cost). Note the
scope change from earlier drafts: we do NOT repair labels (see W3, the labels
are expert-grade), so Phase 1 is now just the split plus a one-time re-baseline.

1. **Split dev/holdout.** `retrieval-eval split data/scifact/golden.jsonl --dev
   data/scifact/golden-dev.jsonl --holdout data/scifact/golden-holdout.jsonl`.
   Deterministic by sorted query_id (every nth to holdout, `--holdout-every`,
   default 3), reproducible byte-for-byte, no randomness. All tuning runs use
   dev; holdout is touched only at promotion time.
2. **Re-baseline once.** Re-run all five retrievers on the dev set, commit as
   `baselines/dev_*.json`. These are what every experiment gates against. The
   original full-set baselines stay as the published comparison; dev baselines
   are the tuning reference. Exact commands (C and E abbreviate the shared
   corpus/dataset and embeddings args):

       C="--corpus data/scifact/corpus.jsonl --dataset data/scifact/golden-dev.jsonl"
       E="--embeddings data/scifact/embeddings"
       retrieval-eval run --retriever bm25            $C --out baselines/dev_bm25.json
       retrieval-eval run --retriever dense  --dim 256  $E $C --out baselines/dev_dense256.json
       retrieval-eval run --retriever dense  --dim 768  $E $C --out baselines/dev_dense768.json
       retrieval-eval run --retriever dense  --dim 1536 $E $C --out baselines/dev_dense1536.json
       retrieval-eval run --retriever hybrid --dim 1536 $E $C --out baselines/dev_hybrid.json
3. **(Optional, keep as a flag not an action) triage the audit's 42 suspects.**
   The discriminating question for each is "does the gold abstract plausibly
   source this claim" (reading comprehension), not "is the science correct"
   (expertise). A triage pass can separate genuine errors from methodology
   mismatches and surface only real errors to a human. Any survivor goes
   through `review --audit` one at a time. Expect few or none; this is a
   documentation exercise, not a label-cleaning one.
4. **(Later, optional) grow and type the query set.** genq-generated
   factoid/synthesis/ambiguous questions, human-reviewed as always, make the
   per-query-type report tables informative and thicken the thin margin from
   W1. More queries is the only real cure for eval-set smallness, and unlike
   label repair it adds signal without touching expert annotations.

## Phase 2: same embeddings, free levers

Everything here reads the committed cache. Zero API cost, seconds per run,
fully parallelizable.

| Lever | Change required | Expected effect | Ceiling / risk |
|---|---|---|---|
| Weighted RRF (`--dense-weight`) | none, flag shipped | recover hybrid's 14 self-inflicted misses while keeping some of the 10 rescues | 13 uniquely-BM25 queries bound the upside; W2 applies to the sweep |
| `--rrf-k` sweep | none, flag shipped | small; interacts with weight | pure sweep inflation territory, holdout mandatory |
| BM25 `--k1`, `--b` sweep | none, flags shipped | modest; `b` matters on variable-length abstracts | changes hybrid's input (W6) |
| Tokenizer: stopwords + stemming | code change (branch) | the classic cheap lexical win on scientific text | alters BM25 fingerprint/corpus processing; needs its own branch and tests |
| Confidence-gated fusion | code change (branch) | consult BM25 only when dense's top scores look unsure | ceiling is those same 13 queries; do after weighted RRF, if at all |
| `--dim` operating point | none, flag shipped | not a quality lever; a cost lever | dense@256 already keeps 95% of quality; decision, not experiment |

The three flag-only sweeps (weighted RRF, rrf_k, k1/b) need no new code; they
are just many `run` invocations on the dev set with different flag values,
each writing a self-labeled run file, then one `compare`. Run them as parallel
background processes (all read the same committed cache) and consolidate. A
starting grid for the fusion weight, the lever the comparison most directly
argues for:

    C="--corpus data/scifact/corpus.jsonl --dataset data/scifact/golden-dev.jsonl"
    E="--embeddings data/scifact/embeddings --dim 1536"
    for w in 0.2 0.3 0.4 0.5 0.6 0.7 0.8; do
      retrieval-eval run --retriever hybrid --dense-weight $w $E $C --out runs/hybrid_w$w.json
    done
    retrieval-eval compare baselines/dev_dense1536.json runs/hybrid_w*.json --out runs/weight_sweep.html

The two structural changes (tokenizer, gated fusion) DO need code, so each is
its own worktree branch with its own tests and a dev run file. These can run
as parallel subagents.

Consolidation for every experiment: verify matching dataset_sha, sign-test each
contender against the dev baseline (`docs/campaign/comparison-findings.md` has the
per-query win/loss + sign-test recipe), confirm survivors on the HOLDOUT set
before promoting, merge winners, record losers' numbers in a findings doc
before deleting their branches.

## Phase 3: different embedding model

The likely biggest single jump, and the least interesting one mechanically:
it buys a better encoder rather than learning anything about fusion or
lexical tuning. Doing Phase 2 first also means the new model lands into an
already-tuned system and a cleaned eval.

- **`text-embedding-3-large`** is the drop-in candidate: same API, same
  Matryoshka property, `retrieval-eval embed --model text-embedding-3-large`
  works today with no code change. Costs roughly 6.5x small (~$0.20 for
  SciFact, still trivial). Native width 3072 doubles the cache to ~34 MB
  committed (W7); the dimension ladder experiment (256/768/1536/3072) is then
  free and directly answers whether large-at-256 beats small-at-1536, which is
  the practically interesting question for vector-store sizing.
- **Non-OpenAI models** (Voyage, Cohere, local) were explicitly cut from the
  design (single embed backend, no provider abstraction, no torch). Revisit
  only if 3-large disappoints, and expect it to cost a design decision, not
  just a flag.
- Whatever the model, the eval side changes not at all: same cache format,
  same determinism, same comparisons. That invariance is the harness working.

## Definition of done for each experiment

An experiment is reportable when it has: a branch or sweep script that
reproduces it; a dev run file with fingerprint; win/loss counts and a sign
test against the dev baseline; a holdout confirmation if promoted; and a line
in a findings doc recording the result whether it won or lost. Negative
results get recorded too; "we tried X and it lost by N" is exactly the kind of
institutional memory this tool exists to keep.
