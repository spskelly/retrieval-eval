# retrieval-eval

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

    git clone https://github.com/spskelly/retrieval-eval.git
    cd retrieval-eval
    pip install -e .
    retrieval-eval fetch-scifact --out data/scifact
    retrieval-eval run --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/scifact_bm25.json
    retrieval-eval report runs/scifact_bm25.json --out report.html

The CLI command is `retrieval-eval`; in Python the package imports as
`retrieval_eval` (hyphens aren't valid in import names).

Gate a new run against a committed baseline:

    retrieval-eval gate baselines/scifact_bm25.json runs/scifact_bm25.json

## Comparing retrievers

Three retriever types share the same protocol: `bm25` (lexical), `dense`
(embedding cosine, selectable dimension), and `hybrid` (reciprocal rank fusion
of both), plus `--rerank` to wrap any of them in a cross-encoder reranker
(below). The full SciFact comparison runs with no OpenAI key: the repo
commits two embedding caches, `data/scifact/embeddings.*`
(text-embedding-3-small, 1536-wide) and `data/scifact/embeddings-3large.*`
(text-embedding-3-large, 3072-wide), and `--dim` derives any smaller
dimension from either at load time (Matryoshka truncate + renormalize), so
the quality-vs-size tradeoff is measured, not asserted.

    retrieval-eval fetch-scifact --out data/scifact
    retrieval-eval run --retriever bm25   --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/bm25.json
    retrieval-eval run --retriever dense  --dim 256  --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/dense256.json
    retrieval-eval run --retriever dense  --dim 768  --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/dense768.json
    retrieval-eval run --retriever dense  --dim 1536 --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/dense1536.json
    retrieval-eval run --retriever hybrid --dim 1536 --embeddings data/scifact/embeddings --corpus data/scifact/corpus.jsonl --dataset data/scifact/golden.jsonl --out runs/hybrid.json
    retrieval-eval compare runs/bm25.json runs/dense256.json runs/dense768.json runs/dense1536.json runs/hybrid.json --out compare.html

The one-time `embed` step is how the cache was built, and how you build one
for your own corpus (requires `pip install -e .[dense]` and `OPENAI_API_KEY`;
nothing at eval time touches a model or the network):

    retrieval-eval embed --corpus corpus.jsonl --queries golden.jsonl --out data/mycorpus/embeddings

Determinism holds for dense too: eval-time scoring is numpy over committed
vectors, with cosine scores rounded to 6 decimals before ranking so
platform-level float noise can never flip a near-tie across machines.

## Reranking

The same cache thesis, one layer up: reranker scores depend only on (model,
query text, doc text), so a one-time local scoring step writes a committed
content-addressed cache of (query, doc) pair scores, and eval time reads it
with no model, no key, no network. The scorer is a local cross-encoder
(`pip install -e .[rerank]`, the only torch consumer; pinned open weights,
so unlike an API the cache is rebuildable by anyone, forever):

    retrieval-eval rerank-score --corpus corpus.jsonl --dataset golden.jsonl \
      --retriever dense --embeddings data/scifact/embeddings-3large --dim 3072 \
      --model BAAI/bge-reranker-v2-m3 --top-n 50 --out data/scifact/rerank-bge
    retrieval-eval run ... --rerank data/scifact/rerank-bge --rerank-top-n 20 --out runs/reranked.json

`--rerank-alpha` blends the base and reranker orderings rank-wise (1.0 =
pure rerank, 0.0 = pure base; 0.7 = mostly trust the reranker, base retains
a veto). Blending exists because a mediocre reranker's failure mode is
confidently demoting documents the base had ranked correctly.

Runs self-label (`rerank@bge-reranker-v2-m3(dense@3072,top20,a0.7)`) and
fingerprint the base retriever, model, revision, cache content, depth, and
blend, so no two configurations are ever silently conflated.

## Results so far (SciFact test-300, nDCG@10)

Full numbers, win/loss counts, and sign tests live in
`docs/campaign/comparison-findings.md` and `docs/campaign/tuning-findings.md`; every result
below was tuned on a dev split, and each promoted one was confirmed by a
single pre-declared shot on a held-out split. Across the whole campaign the
369-query holdout was consulted 7 times, each recorded in the findings. The
3072-width choice was read on test-300, and 107 of those queries sit in the
holdout; rescored on the 262 holdout queries outside test-300, both promoted
results still hold (tuning-findings.md, "Holdout overlap audit").

| retriever | ndcg@10 |
|---|---|
| bm25 | 0.652 |
| dense small@1536 | 0.730 |
| dense 3large@256 | 0.730 (ties small@1536 at 1/6 the width) |
| dense 3large@3072 | **0.777** (holdout-confirmed, the current champion) |

The other holdout-confirmed result is a deployment story rather than a table
row: **dense-3large@256 plus a Qwen3-0.6B rerank blend (a=0.7, top-20)
recovers full-width quality on a 12x smaller vector store** (+0.039 over
bare @256, p=0.0001; statistically indistinguishable from the champion on
both splits). On this corpus a reranker cannot improve a strong base's
ordering, but it fully repairs a cheap one.

Findings worth stealing: dense beats BM25 on scientific text with modern
encoders (2021-era BEIR folklore says otherwise); RRF fusion helps a weak
dense arm but subtracts from a strong one; reranker model generation is
everything and architecture is nothing (MiniLM-L6 (2021) actively degrades a
strong bi-encoder at every depth, bge-v2-m3 (2024) is a wash, Qwen3 (2025)
helps); and the eval's own statistical power was the binding constraint until
the query set grew from 300 to 1,109 expert-labeled queries. Scope note:
SciFact abstracts are already chunk-sized, so chunking strategy is out of
scope here by construction, not by oversight; measuring it would need a
long-document corpus.

**The large-reranker round (2026-07-30/31), the 3090 round:** Qwen3-4B and
8B caches scored locally and committed; both dev sweeps beat the champion in
all 12 top_n x alpha configs (first all-significant sweeps of the campaign),
with a clean scale gradient (8B +0.0460 > 4B +0.0368 > 0.6B +0.0233 best
cells) and the blend becoming unnecessary at 8B (pure replacement wins). The
declared candidate (8B, top-50, a=1.0) went **+0.0278 on holdout, W/L 68/49,
p=0.096: NOT promoted** - direction held, power fell short, the campaign's
fifth catch. dense-3large@3072 remains champion, and the finding is that the
eval's statistical power, not reranker quality, is now the binding
constraint: growing the holdout via reviewed genq queries is the next lever.

## Docs

Explainers, one concept each, written for readers new to retrieval eval:

- `docs/explainers/determinism-explained.md` - the thesis: five ways a number could
  stop being re-derivable, and the machinery defending each
- `docs/explainers/golden-set-explained.md` - qrels, confusers, provenance, and why
  labels are frozen
- `docs/explainers/metrics-explained.md` - what each metric rewards, and how to read a
  delta (most queries tie)
- `docs/explainers/dense-retrieval-explained.md` - embeddings, Matryoshka widths, the
  dimension ladder
- `docs/explainers/reranker-explained.md` - the two-stage funnel, the score cache, the
  blend
- `docs/explainers/eval-corpus-philosophy.md` - dev vs holdout, sweep inflation, and
  stretching a fixed query set
- `docs/explainers/gpu-memory-explained.md` - sizing local inference; a sysmem-fallback
  slowdown case study

Campaign records: `docs/campaign/tuning-story.md` (the narrative, start here),
`docs/campaign/tuning-findings.md` (every number and sign test),
`docs/campaign/tuning-roadmap.md` (plan, warnings, status),
`docs/campaign/comparison-findings.md` (the first five-way comparison),
`docs/reranker-design.md` (implementation decisions),
`docs/campaign/audit-findings.md` (why the LLM audit flags but never edits).

## Reports

Rendered HTML output from the harness, committed so the results can be read
without cloning or running anything (GitHub shows these as source; open the
raw file in a browser or use the portfolio links below):

- `docs/reports/compare-scifact-small-ladder.html` - bm25, dense small@256/768/1536,
  hybrid on the SciFact test-300 split
- `docs/reports/compare-scifact-3large-ladder.html` - bm25 and the 3-large
  Matryoshka ladder @256/768/1536/3072 (the champion family)
- `docs/reports/compare-holdout-qwen3-8b.html` - the declared Qwen3-8B reranker
  candidate against the champion on the 369-query holdout: +0.0278 nDCG@10,
  p=0.096, not promoted
- `docs/reports/report-holdout-qwen3-8b.html` - the same holdout run as a full
  per-query report with baseline deltas
- `docs/campaign/tuning-report.html` - the original two-day campaign summary

Run labels carry the retriever and width but not the embedding model, so the
small and 3-large ladders are rendered as separate comparisons rather than one
table with duplicate column names.

Rendered copies are served from the portfolio page:
https://shawnskelly.com/projects/retrieval-eval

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
    retrieval-eval mine-confusers --corpus corpus.jsonl --dataset golden.jsonl --out candidates.json

    # 2. optionally bootstrap questions with an llm (candidates only)
    retrieval-eval genq --corpus corpus.jsonl --n 20 --seed 7 --out qcandidates.json

    # 3. nothing enters the set without human approval
    retrieval-eval review --candidates candidates.json --dataset golden.jsonl --reviewer you

    # 4. after a run, let the llm flag suspect labels for re-review
    retrieval-eval audit runs/run.json --corpus corpus.jsonl --dataset golden.jsonl

The audit writes a separate audit.json and cannot touch scores: pull the LLM
out entirely and every number this tool produces is unchanged.

## License

MIT. See `LICENSE`.
