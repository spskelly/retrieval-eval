# The determinism machinery, explained: how every number stays re-derivable

Written 2026-07-30, closing the explainer series (pipeline, statistics,
metrics, labels, dense retrieval, and now the thesis that binds them). The
project's one-line identity is "evals as regression tests, not vibes"; this
doc is what that costs and buys mechanically. Implementation:
`retrieval_eval/snapshot.py` plus conventions spread across every module.

## The claim being defended

Any number this tool ever produced can be reproduced, byte for byte, by
anyone, on any machine, at any later date, from the repo alone. Not "about
the same": identical. Every design decision below exists to defend that
claim against a specific way it could fail.

## Threat 1: the same name quietly meaning different things

"dense@1536 scored 0.73" is meaningless if dense@1536 could refer to
different embeddings, different code, or different knob settings across
runs. Two mechanisms pin it down:

- **Self-labeling names.** Non-default parameters fold into the retriever
  name (`bm25@k1=1.2,b=0.6`, `rerank@Qwen3-Reranker-4B(dense@3072,top50,a0.7)`),
  so a run file's headline is never underspecified.
- **Fingerprints.** Every retriever hashes its full config, RECURSIVELY:
  the reranker's fingerprint includes the base retriever's fingerprint, the
  rerank model and revision, the content hash of the score cache, and the
  depth; the dense fingerprint includes the model, width, and the content
  hash of the embedding matrix itself. Change anything, anywhere in the
  stack, and the fingerprint changes. Two configurations can never be
  silently conflated, and `compare` warns when two runs share a fingerprint
  (you are comparing a thing to itself).

## Threat 2: comparing against different ground truth

A score is a statement about specific labels. `dataset_sha` hashes the
canonical JSON of the entire golden set into every run file, and both
`compare` and `gate` refuse or flag mismatched shas. Grow the query set and
every old baseline stops being comparable BY DESIGN, forcing the deliberate
one-time re-baseline instead of a silent drift (roadmap W4). The labels
themselves are frozen and provenance-tracked (see the golden-set doc).

## Threat 3: nondeterminism leaking into scoring

The two genuinely nondeterministic ingredients are quarantined into
one-time steps whose OUTPUTS are committed:

- Embeddings come from an API that could drift or vanish; they are fetched
  once and committed as a content-addressed cache.
- Cross-encoder scores vary across GPU, CPU, batch size, and CUDA version,
  and at fp16 that variation is far larger than it sounds: fp16's relative
  epsilon is around 1e-3, so a single-step difference on a logit near 1.0
  moves the value about a thousand times further than the cache's 1e-6
  rounding grid. Rounding does NOT tame this. What makes the rerank path
  deterministic is that the scores are computed ONCE and committed, with the
  cache's content hash as the anchor; re-scoring the same pairs on other
  hardware is not expected to reproduce them bit-for-bit, and nothing
  downstream ever re-derives them.

Eval time is pure numpy and dictionary lookups over those committed
artifacts, with two anti-noise rules at the ranking boundary: scores round
to 6 decimals before sorting and residual ties break lexicographically by
doc_id (so "equal" means the same order everywhere). A cache miss at eval
time is a hard error, never a silent model call.

The rounding is load-bearing for the DENSE path specifically, and it is
worth being precise about why: there the inputs are frozen committed bytes
and the only thing that varies is BLAS accumulation order over 3,072 fp32
terms, which lands error at roughly 1e-6 or below, i.e. at the rounding
grid. That is the case rounding was designed for. The cross-OS CI job is
the empirical check that it holds; the actual observed cross-platform
spread has not been logged as a number, so "comfortably below the decision
resolution" is currently an argument rather than a measurement, and should
be labeled as such until one is recorded.

Rounding also has a property worth naming rather than eliding: it
MANUFACTURES ties (two genuinely different scores can round to the same
value), and the doc_id tie-break then resolves them the same way every
time. That is deterministic but not neutral: it systematically favors
lower doc_ids. Harmless when doc_id correlates with nothing about
relevance, which is plausible on SciFact's arbitrary identifiers, but
"deterministic" and "unbiased" are different properties and only the first
one is guaranteed here.

This is the pattern worth stealing: draw a line through the system, put
everything nondeterministic on the far side of it, and move data across the
line only through committed, rounded, content-addressed files. The
determinism boundary is a place, not a property.

## Threat 4: the file itself lying about when or how it was made

Run files are timestamp-free JSON with sorted keys and LF newlines; golden
sets save sorted by query_id; the embedding matrix is raw .npy (not .npz,
which is a zip carrying timestamps). Identical inputs produce identical
BYTES, so `git diff` is itself an eval tool: an empty diff IS the
regression test passing. This is also why caches live in git at all;
"reproducible if you rebuild a 15 GB model environment" is not
reproducible, but "reproducible from an 11 MB committed file" is.

## Threat 5: regressions arriving unnoticed

A baseline is just a committed run file. `diff_runs` compares aggregates;
`check_gates` takes per-metric worsening allowances (direction-aware via
LOWER_IS_BETTER, so a rising gold_rank counts as worse) and returns
violations; CI runs the gate on every push, plus a small cross-OS job that
would catch a platform-dependence bug the rounding rules were supposed to
prevent. A retrieval regression fails the build exactly like a broken unit
test, which is the "regression tests, not vibes" sentence made literal.

## What all this buys

- **Two machines, one truth.** This week's proof: a fresh desktop rebuilt
  the environment from the repo, regenerated the gitignored data, and its
  first gate against a laptop-produced baseline passed with identical
  numbers. No reconciliation, no "close enough."
- **Negative results stay spent.** "We tried X and it lost by N" is only
  institutional memory if X and N still mean the same thing years later.
  Fingerprints and dataset_sha are what keep old findings citable instead
  of re-runnable-to-check.
- **The statistics stay honest.** The eval-corpus-philosophy doc's whole
  budget system assumes a measurement today and a measurement last month
  differ only in what changed on purpose. Determinism is what makes that
  assumption true; every promotion decision in the campaign rests on it.
- **The LLM stays optional.** The audit can flag, genq can propose, and
  removing every model from the system still yields the same scores. A
  number whose derivation needs a model's cooperation is a vibe with
  formatting.
