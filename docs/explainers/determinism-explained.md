# The determinism machinery, explained: how every number stays re-derivable

Written 2026-07-30, closing the explainer series (pipeline, statistics,
metrics, labels, dense retrieval, and now the thesis that binds them). The
project's one-line identity is "evals as regression tests, not vibes"; this
doc is what that costs and buys mechanically. Implementation:
`evalharness/snapshot.py` plus conventions spread across every module.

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
- Cross-encoder scores vary at the last float bit across GPU, CPU, batch
  size, and CUDA version; they are computed once, rounded to 6 decimals,
  and committed.

Eval time is pure numpy and dictionary lookups over those committed
artifacts, with two anti-noise rules at the ranking boundary: scores round
to 6 decimals before sorting (so platform float noise cannot flip a
near-tie) and residual ties break lexicographically by doc_id (so "equal"
means the same order everywhere). A cache miss at eval time is a hard
error, never a silent model call.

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
