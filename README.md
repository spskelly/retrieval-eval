# evalharness

A retrieval evaluation harness built the way a test-framework engineer would
build it: deterministic, reproducible, CI-gated, with the LLM strictly as an
auditor. Evals as regression tests, not vibes.

## Thesis

An eval harness is a test suite for a nondeterministic system. Most eval tools
lean on LLM-as-judge, which is expensive, non-reproducible, and unauditable.
This project inverts that:

- **Deterministic first.** If a rule can compute it, a model shouldn't.
  Every score here (hit@k, MRR, nDCG, gold rank, confuser rank) is a pure
  function. Same corpus + same queries + same retriever = the same numbers,
  and `run --verify` proves your retriever holds up its end.
- **LLM as auditor, never as scorer.** The optional `audit` command flags
  suspect golden labels and defensible misses for human review. Remove it
  entirely and you still get a complete, defensible score.
- **Snapshot to git.** Runs are timestamp-free JSON. Baselines are committed,
  diffed run-over-run, and gate CI: if hit@3 regresses past your threshold,
  the build fails.
- **Retrieval only, on purpose.** Conflating retrieval quality with generation
  quality is the most common mistake in RAG evaluation; when the answer is bad
  you can't tell which half failed. This tool measures retrieval in isolation.

## Quickstart

    pip install -e .
    evalharness fetch-scifact --out data/scifact
    evalharness run --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/scifact_bm25.json
    evalharness report runs/scifact_bm25.json --out report.html

Gate a new run against a committed baseline:

    evalharness gate baselines/scifact_bm25.json runs/scifact_bm25.json

## Validity

On BEIR SciFact, the bundled BM25 retriever scores nDCG@10 = 0.652 against
the published Elasticsearch BM25 baseline of 0.665. The difference comes from
the BM25 variant and tokenizer, not the harness; the metric implementations
follow trec_eval conventions (linear nDCG gain).

## Evaluating your own retriever

Implement three members and pass it to `run_eval`:

    class MyRetriever:
        name = "my-retriever"
        def retrieve(self, query: str, k: int) -> list[str]: ...  # doc_ids, best first
        def fingerprint(self) -> str: ...  # stable hash of your config

## Golden-set schema

One JSON object per line:

    {"query_id": "q1", "query": "...", "gold": {"doc7": 1}, "confusers": ["doc9"],
     "query_type": "factoid",
     "provenance": {"source": "human", "created_by": "shawn", "reviewed_by": null, "reviewed_at": null}}

Confusers are hard negatives: documents that look right but aren't, which the
retriever must rank below gold. `confusers_above_gold` measures how often it
fails to. Every label carries provenance; nothing enters the set without a
source, and LLM-generated candidates require human review before admission.

## Building a golden set from your own corpus

    # 1. propose hard negatives deterministically (no llm)
    evalharness mine-confusers --corpus corpus.jsonl --dataset golden.jsonl --out candidates.json

    # 2. optionally bootstrap questions with an llm (candidates only)
    evalharness genq --corpus corpus.jsonl --n 20 --seed 7 --out qcandidates.json

    # 3. nothing enters the set without human approval
    evalharness review --candidates candidates.json --dataset golden.jsonl --reviewer you

    # 4. after a run, let the llm flag suspect labels for re-review
    evalharness audit runs/run.json --corpus corpus.jsonl --dataset golden.jsonl

The audit writes a separate audit.json and cannot touch scores: pull the LLM
out entirely and every number this tool produces is unchanged.
