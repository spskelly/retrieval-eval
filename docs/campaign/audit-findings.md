# Audit findings: what the LLM auditor caught that the metrics could not

This is a worked example of the harness's core thesis. The deterministic metric
core scores retrieval with no model involved. The optional LLM audit pass runs
afterward, reads a completed run, and flags results a human should re-check. It
never touches the score: pull the LLM out entirely and every number below is
unchanged.

Run under audit: BM25 over BEIR SciFact, 300 queries, nDCG@10 = 0.652.

## The numbers

The deterministic `find_suspects` pass flagged **74 of 300 queries** as misses
worth auditing (gold document either absent from the top 10, or ranked 6 to 10).
Those 74, and only those 74, were sent to the LLM. The auditor returned:

| Verdict | Count | Meaning |
|---|---|---|
| Clean miss | 30 | Gold label is fine, BM25 genuinely failed. The honest denominator. |
| Gold label suspect | 42 | The labeled gold document looks only tangentially related to its own query. |
| Retrieval defensible | 15 | BM25's top result is a reasonable answer even though it is not the labeled gold. |

The categories overlap: a result can be both "gold label suspect" and
"retrieval defensible." What matters for the thesis is the 15 defensible cases,
because each one is a place where a metric "miss" is arguably the retriever
being right.

A necessary caveat, stated up front because the whole project is about not
overclaiming: this is a single pass from a single model at default sampling. It
is directional, not authoritative. That is exactly why the design keeps it out
of the score and routes it to human review instead. SciFact is also a
claim-verification dataset, so its "queries" are scientific claims and gold
documents are abstracts that provide evidence for or against them. A judgment
that leans on topical overlap will call some genuinely-correct evidential labels
"tangential." Read the flagged labels as a re-review queue, not as confirmed bad
labels; the section "Caveat: the audit flags, it does not correct" below shows
why most are methodology mismatches against faithfully-converted expert
annotations, not errors.

## The 15 defensible retrievals

These are the strongest illustration of why retrieval "failures" need a second
look before they count against a system. In each, BM25 surfaced a document that
answers the query at least as directly as the labeled gold, and the metric still
scored it a miss.

### Clear label mismatches

These are the most convincing. The gold document is about a different subject
than the query, and BM25 found the on-topic one.

**Query 1280** - "The ureABIEFGH gene cluster encodes urease maturation
proteins: UreD/UreH, UreE, UreF, and UreG."
BM25's top hit discusses UreD/UreF/UreG maturation proteins directly. The gold
document is about the UreI urea channel, a different protein.

**Query 1226** - "The loss of the TET protein functions may have dire
biological consequences, such as myeloid cancers."
BM25 returned a paper on TET2 inactivation in hematopoietic malignancies, which
is precisely the claim. The gold document is about TET enzymes in embryonic stem
cell differentiation.

**Query 768** - "Mercaptopurine is anabolized into the inactive
methylmercaptopurine by thiopurine methyltransferase (TPMT)."
BM25 found a thiopurine-metabolism paper covering TPMT. The gold document is
about NT5C2 mutations driving relapse in acute lymphoblastic leukemia, a
different mechanism.

**Query 870** - "Obesity decreases life quality."
BM25 returned a study on psychological outcomes and quality of life after
bariatric surgery. The gold document is about body-mass index and mortality,
which measures a different outcome than quality of life.

### Query more general than its gold

Here the gold label points to a narrow, specific paper while the query is broad,
and BM25's more general result is a fair match.

**Query 475** - "Glycolysis is one of the primary glycometabolic pathways in
cells."
A generic statement about glycolysis. The gold document is narrowly about
vesicular glycolysis in fast axonal transport; BM25's tumor-metabolism result
fits the broad claim as well or better.

**Query 508** - "Hematopoietic Stem Cell purification reaches purity rate of up
to 50%."
BM25's top document discusses HSC purification and a specific purity rate. The
gold document is about gene-expression heterogeneity within stem cell
populations, not purity.

### Direct term match beats the gold

The retrieved document contains the exact entities the query names.

**Query 1179** - "The PRR MDA5 has a central DExD/H RNA helicase domain."
BM25's top hit explicitly names the DExD/H box RNA helicase domain of MDA5/RIG-I.
The gold document covers RIG-I-like receptors generally without that specific
detail. (Gold still ranked 9th here, so this is a ranking-order question, not a
total miss.)

**Query 36** - "A deficiency of vitamin B12 increases blood levels of
homocysteine."
BM25 returned a paper directly on the vitamin B12 to homocysteine relationship.
The gold document is about folic acid and endothelial function. (Gold ranked 6th.)

The remaining defensible cases (132, 560, 756, 800, 887, 1049, 1281) follow the
same shapes: the retrieved document is on-topic and the labeled gold is narrower,
adjacent, or, in a couple of cases, arguably no better than what BM25 found.
Full detail with document snippets is in `data/audit_defensible.json`.

## Why this matters

Two points, and they are the reason the harness is built the way it is.

First, **the score never moved.** nDCG@10 is 0.652 before the audit and 0.652
after. The audit produced a separate advisory artifact for a human. A reviewer
who distrusts LLM judgment can ignore the audit entirely and still has a
complete, reproducible number. That is the "LLM as auditor, never as scorer"
commitment made concrete.

First-class golden sets are hard precisely because of cases like these: 15 of
74 flagged misses are plausibly label problems rather than retrieval problems.
An eval that reports 0.652 and stops hides that. An eval that surfaces the 74,
triages them deterministically, and offers an optional second opinion, while
keeping the human in the loop for anything that would change the data, treats the
golden set as something to be maintained, not trusted blindly.

## Caveat: the audit flags, it does not correct, and here is why that matters

It is tempting to read "42 gold labels suspect" and bulk-drop those examples to
"clean" the eval. Do not. Two facts make that a mistake:

1. **The labels are expert annotations, faithfully converted.** This golden set
   reproduces the upstream SciFact expert qrels
   (`data/scifact/raw/scifact/qrels/test.tsv`) with zero mismatches. A "suspect"
   verdict is therefore not a conversion bug; it is one general-purpose model
   disagreeing with domain annotators who had the citation context the model
   lacks.
2. **SciFact's construction guarantees low topical overlap.** Each query is a
   synthetic claim that annotators wrote FROM a source paper, and the gold doc
   is that source. So the surface words often barely match even when the label
   is correct. Claim 1196, "the availability of safe places to study is
   effective at decreasing homelessness," is gold-labeled to a longitudinal
   study on the mental health of homeless children after rehousing. Topically
   distant, correctly labeled. The audit prompt compares surface topics and so
   calls it unrelated; it does not know the labeling methodology.

The consequence for anyone tuning retrievers against this set: the audit is a
re-review queue, not a delete list. Neither the tool's author nor a stronger
model should override expert labels wholesale on an LLM's topical judgment. If a
genuine conversion or annotation error is ever found, it goes through the human
`review --audit` queue one example at a time, with provenance recording who
made the call. The default action on a flag is a second human look, not an edit.
This is the same principle as keeping the LLM out of the score, applied one
level up: the model can point, but it cannot silently rewrite the ground truth.

## Reproducing this

    retrieval-eval run --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --k 10 --out runs/scifact_bm25.json
    retrieval-eval audit runs/scifact_bm25.json --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out data/audit.json

The `run` step is fully deterministic and free. The `audit` step calls an LLM
(74 calls for this run) and is the only part that costs money or varies between
runs.
