# Where retrieval-eval sits in the eval tool landscape

Written 2026-07-31. Compares what this project currently is against the
popular evaluation tools it is most often measured against (Ragas,
DeepEval, promptfoo, TruLens, Braintrust) plus the academic IR lineage the
space rarely mentions. Product claims checked against mid-2026 public
material; tool details drift, philosophies mostly do not.

## The one-sentence difference

Mainstream eval tools use an LLM judge to score outputs so that no labeled
dataset is required; retrieval-eval uses expert labels to score retrieval so
that no LLM is required. Each choice buys the opposite thing: they optimize
for zero-setup breadth, this optimizes for reproducible depth.

## The mainstream tools, briefly and fairly

**Ragas** is the conceptual reference for component-wise RAG metrics
(faithfulness, answer relevancy, context precision, context recall). Its
retrieval-side metrics are judged by an LLM per query ("was this chunk
useful for this question?"), which is exactly what makes it the fastest
path to a first number on an unlabeled corpus, and exactly what makes that
number non-reproducible: rerun it and the judge may vote differently;
change judge model or prompt version and history is incomparable. Its
testset generation is the same trade applied to data: synthetic questions
with no human admission gate.

**DeepEval** frames evals as pytest-style unit tests with CI integration,
which is genuinely the closest philosophical neighbor (evals as tests). The
scoring inside those tests is still predominantly LLM-judged (G-Eval,
RAG-triad style metrics), so the assertion layer is deterministic but the
measurement layer is not: a "test" can flip verdicts without any code
change. retrieval-eval's gate is the same idea with a pure-function
measurement layer underneath, which is what makes a red build mean
something.

**promptfoo** has consolidated around red-teaming and security validation
of LLM apps, config-driven and CI-friendly. Different problem: adversarial
probing of generation behavior, not retrieval quality measurement. Little
overlap in practice.

**TruLens** instruments RAG apps with "feedback functions" (mostly
LLM-judged, the RAG triad) attached to traces: observability-first,
evaluation-as-monitoring. Its unit of analysis is the traced app run, not
the committed, diffable benchmark.

**Braintrust / LangSmith / Patronus-class platforms** are hosted products:
experiment tracking, trace capture, judge orchestration, team UI,
production monitoring. Strong at collaboration and ops; the numbers are
predominantly judge-derived, the artifact store is a SaaS backend rather
than the git repo, and cost scales with usage. (Common 2026 guidance is
literally a lifecycle: Ragas to explore, DeepEval for CI, a platform for
production, which says clearly that none of them treats the eval itself as
a reproducible artifact.)

**The academic lineage (trec_eval / pytrec_eval, BEIR)** is the actual
closest kin: pure-function IR metrics against expert qrels, the same
tradition this project's nDCG matches to published baselines. What that
stack does not provide is everything around the metric: golden-set
construction tooling, provenance, hard-negative workflows, committed
caches, fingerprints, CI gates, reports, or any statistical promotion
discipline. It is a metric library; this is a testing tool built around
one.

## Dimension by dimension

| dimension | mainstream (Ragas/DeepEval/TruLens/platforms) | retrieval-eval |
|---|---|---|
| scope | full RAG + agents (retrieval, generation, tracing) | retrieval only, on purpose |
| scoring | LLM judge per example | pure functions over expert labels |
| labels | optional; synthetic generation common | required; human-admitted, provenance-tracked |
| rerun same input | scores can drift with judge/model/prompt | byte-identical, guaranteed and CI-enforced |
| cost per eval run | per-query judge tokens, forever | zero after one-time cached embed/rerank steps |
| offline / air-gapped | needs model APIs (or local judge) | fully offline from committed caches |
| golden-set construction | synthetic testset generators | LLM proposes, human admits; deterministic confuser mining |
| hard negatives | rarely a first-class concept | confusers_above_gold is a core metric |
| regression gating | assertions over judge scores (DeepEval), platform diffs | committed baselines, direction-aware gates, dataset_sha refusal |
| statistics | aggregate score deltas | per-query win/loss, sign tests, dev/holdout promotion discipline |
| artifact store | SaaS backend or local cache | the git repo itself |

## What the mainstream does that this deliberately does not

Honesty about the trade: retrieval-eval does not evaluate generation
(faithfulness, hallucination, answer quality), does not trace or monitor a
production app, has no hosted UI or team workspace, does not red-team, and
cannot give you a number on an unlabeled corpus in ten minutes the way
Ragas can. The retrieval-only scope is a stated thesis (when the answer is
bad you cannot tell which half failed unless retrieval is measured in
isolation), but it is still a scope: teams needing generation eval need a
second tool.

The label requirement is the real cost of the whole design. The mainstream
sells "no labeled dataset required" as its headline convenience; this
project's answer is that the golden set IS the product surface (tooling for
construction, provenance, review, and growth), because a measurement
anchored to nothing reproducible is a vibe. But building labels is work,
and no framing removes that.

## What this does that the mainstream structurally cannot

Not "does better": cannot, without abandoning their core architecture.

1. **Bit-identical reproducibility, forever.** A judge-scored eval cannot
   promise that a number from January means the same thing in July (judge
   models deprecate, prompts version, temperature exists). Every number
   here is a pure function of committed bytes; two machines proved it this
   week by gating identically on regenerated data.
2. **Zero-marginal-cost iteration.** Judge-based tools pay tokens per
   query per run; sweeping 12 configs x 740 queries would be a bill. Here
   the one-time GPU/API cost is committed as a cache and every sweep after
   is seconds of numpy, which is what makes the statistical discipline
   (hundreds of runs, holdout hygiene) affordable at all.
3. **Statistical promotion discipline as workflow.** No mainstream tool
   ships dev/holdout splitting, sign tests, and a sweep-inflation ledger
   as the intended usage pattern. The campaign caught four dev-significant
   results that died on holdout; a judge-scored aggregate delta would have
   shipped all four as wins.
4. **An auditable place for the LLM.** The audit pass flags suspect labels
   and defensible misses for human review and can be deleted entirely
   without changing a single score. The mainstream's LLM cannot be deleted;
   it IS the score.

## When to reach for which

Use Ragas (or a platform) when you have no labels, need generation quality
measured, or want a first signal this week. Use DeepEval when the pytest
ergonomics fit and judge drift is an acceptable cost for breadth. Use a
platform when the team needs shared dashboards and production traces. Use
retrieval-eval (or build its pattern) when retrieval quality is the question,
labels exist or are worth building, numbers must survive audits, machines,
and months, and eval spend should be one-time rather than per-run: the
regression-testing posture, which is the niche the mainstream's
architecture cannot follow it into.
