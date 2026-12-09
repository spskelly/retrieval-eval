# The golden set, explained: what the labels mean and why they are frozen

Written 2026-07-30. Companion to `docs/explainers/metrics-explained.md` (what gets
computed against these labels) and `docs/explainers/eval-corpus-philosophy.md` (how the
query pool is split and budgeted). Schema and validation live in
`retrieval_eval/dataset.py`.

## What a golden example is

One JSON line per query:

    {"query_id": "1196", "query": "...", "gold": {"13734012": 1},
     "confusers": ["887089", "4414547"], "query_type": "untyped",
     "provenance": {"source": "benchmark", "created_by": "beir:scifact",
                    "reviewed_by": null, "reviewed_at": null}}

- **gold** maps doc_id to a relevance grade (validated >= 1; SciFact's
  grades are all 1, i.e. binary relevance, but the schema and nDCG support
  graded labels). In IR literature these labels are called "qrels" (query
  relevance judgments). A query may have several gold docs.
- **confusers** are hard negatives: documents chosen to LOOK relevant while
  being wrong. Validation guarantees they never overlap gold.
- **provenance** records where the label came from; more below.
- **query_type** exists for per-type report tables (factoid / synthesis /
  ambiguous); the SciFact set is untyped today, and typing arrives with
  genq growth.

Loading is strict: missing gold, grades below 1, confuser/gold overlap, an
unknown provenance source, or a duplicate query_id all refuse to load. Files
save sorted by query_id so git diffs stay clean, and `dataset_sha` (a sha256
over the canonical JSON of the whole set) stamps every run file. Compare and
gate refuse runs across mismatched shas: a number is only ever comparable to
numbers measured against byte-identical labels.

## The SciFact quirk everyone must know before touching a label

SciFact is a CLAIM-VERIFICATION dataset. Each query is a scientific claim
that an expert annotator WROTE while reading a specific source paper, and
the gold label points back at that source. The annotator had the citation
context; the claim is derived from the paper, not a search query someone
typed hoping to find it.

Consequence: gold pairs can look topically unrelated on the surface while
being exactly right. The canonical example from the audit round: claim 1196,
"safe places to study decreasing homelessness," is gold to a longitudinal
study of homeless children's mental health, because that study is where the
claim came from. A reviewer (human or LLM) judging by topical overlap will
confidently call this label wrong. It is not wrong.

This is why the audit's 42 "suspect" labels were NOT repaired (roadmap
warning W3): our conversion reproduces the upstream expert qrels with zero
mismatches, so a suspect verdict is one general-purpose model disagreeing
with domain annotators who had context it lacks. The audit stays valuable as
a flag ("this miss is defensible"), never as an editor. The labels are
frozen; if a genuine conversion error ever surfaces, it goes through the
human `review` queue one query at a time.

The practical habit: before "fixing" any label in any dataset, learn the
labeling methodology. What counts as relevant is defined by how the labels
were made, not by what looks related.

## Confusers: measuring "not fooled" separately from "found it"

Standard metrics reward finding gold. Nothing in them notices whether the
retriever ranked nine plausible-but-wrong documents above it, yet that
failure is exactly what makes RAG systems confidently cite the wrong paper.
Confusers make that failure measurable: `confusers_above_gold` reports the
fraction of a query's hard negatives that outrank the first gold doc.

They are mined deterministically (`mine-confusers`: high-similarity
non-gold documents, no LLM involved) and then human-reviewed before
admission like everything else. A retriever change can improve nDCG while
worsening confuser discrimination; having both numbers is what surfaces
that trade.

## Provenance: nothing enters without a source

Every example carries `source` (one of `benchmark`, `llm`, `human`),
`created_by`, and review fields. The admission rule the tooling enforces:
LLMs may PROPOSE (genq drafts queries, mine-confusers proposes negatives),
humans ADMIT (the `review` command records reviewer and date), benchmarks
import as-is with their pedigree named (`beir:scifact`). The current 1,109
queries are all benchmark-sourced expert labels; the growth path (genq)
will add llm-sourced, human-reviewed ones, and provenance is what keeps the
two populations distinguishable in perpetuity, including in per-source
report slices if the mix ever matters.

## Why frozen labels are a feature, not rigidity

Every baseline, finding, and promotion decision in this repo is a statement
about performance against these exact labels. Change one label and every
committed number silently means something different; dataset_sha exists to
make that impossible to do silently (any change refuses comparison against
every existing baseline, by design, roadmap W4). So the golden set only
moves in one direction: it GROWS, through reviewed additions that get a new
sha and a deliberate one-time re-baseline. It never mutates in place.

The eval's authority comes from exactly this: the labels are expert-grade,
their lineage is recorded, their bytes are pinned, and nothing (not an LLM
audit, not a convenient hunch mid-experiment) can quietly redefine what
"correct" means between two runs.
