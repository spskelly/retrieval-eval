"""argparse entrypoint. every subcommand is a small function taking parsed args."""
from __future__ import annotations

import argparse
import json
import time
import tomllib
from datetime import date
from pathlib import Path

from retrieval_eval.audit import audit_run, find_suspects
from retrieval_eval.beir import SCIFACT_URL, convert_beir, fetch
from retrieval_eval.dataset import (dataset_sha, load_corpus, load_golden_set,
                                 save_corpus, save_golden_set)
from retrieval_eval.dense import DenseRetriever, load_cache, save_cache
from retrieval_eval.rerank import (RerankedRetriever, build_rerank_cache,
                                crossencoder_score_fn, load_rerank_cache,
                                pair_key, save_rerank_cache)
from retrieval_eval.embed import build_cache, openai_embed_fn
from retrieval_eval.genq import generate_questions
from retrieval_eval.llm import anthropic_complete
from retrieval_eval.mining import mine_confusers
from retrieval_eval.report import render_comparison, render_report
from retrieval_eval.retriever import BM25Retriever, HybridRetriever
from retrieval_eval.review import label_candidates, review_candidates
from retrieval_eval.runner import run_eval
from retrieval_eval.snapshot import check_gates, diff_runs


def _load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _build_retriever(args, corpus):
    if args.retriever == "bm25":
        return BM25Retriever(corpus, k1=args.k1, b=args.b)
    dense = DenseRetriever(corpus, load_cache(Path(args.embeddings)),
                           dim=args.dim)
    return (dense if args.retriever == "dense"
            else HybridRetriever(BM25Retriever(corpus, k1=args.k1, b=args.b),
                                 dense, rrf_k=args.rrf_k,
                                 dense_weight=args.dense_weight))


def _cmd_run(args) -> int:
    if args.retriever in ("dense", "hybrid") and not args.embeddings:
        print(f"error: --retriever {args.retriever} requires "
              "--embeddings <cache prefix> (run `retrieval-eval embed` to build one)")
        return 2
    corpus = load_corpus(Path(args.corpus))
    examples = load_golden_set(Path(args.dataset))
    retriever = _build_retriever(args, corpus)
    if args.rerank:
        retriever = RerankedRetriever(retriever, corpus,
                                      load_rerank_cache(Path(args.rerank)),
                                      top_n=args.rerank_top_n,
                                      alpha=args.rerank_alpha)
    run = run_eval(retriever, examples, k=args.k, verify=args.verify)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out} ({run['n_queries']} queries)")
    return 0


def _cmd_diff(args) -> int:
    diff = diff_runs(_load_json(args.baseline), _load_json(args.run))
    print(f"{'metric':<24}{'baseline':>12}{'current':>12}{'delta':>12}")
    for name, m in diff["metrics"].items():
        base = "-" if m["baseline"] is None else f"{m['baseline']:.4f}"
        cur = "-" if m["current"] is None else f"{m['current']:.4f}"
        delta = "-" if m["delta"] is None else f"{m['delta']:+.4f}"
        print(f"{name:<24}{base:>12}{cur:>12}{delta:>12}")
    if not diff["same_fingerprint"]:
        print("note: retriever fingerprints differ")
    if not diff["same_dataset"]:
        print("warning: datasets differ, numbers are not comparable")
    return 0


def _cmd_gate(args) -> int:
    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    diff = diff_runs(_load_json(args.baseline), _load_json(args.run))
    violations = check_gates(diff, cfg.get("gates", {}))
    for v in violations:
        print(f"gate violation: {v}")
    if not violations:
        print("all gates passed")
    return 1 if violations else 0


def _cmd_fetch_scifact(args) -> int:
    out = Path(args.out)
    beir_dir = fetch(SCIFACT_URL, out / "raw")
    corpus, examples = convert_beir(beir_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_corpus(corpus, out / "corpus.jsonl")
    save_golden_set(examples, out / "golden.jsonl")
    print(f"wrote {len(corpus)} docs and {len(examples)} queries to {out}")
    return 0


def _cmd_split(args) -> int:
    examples = load_golden_set(Path(args.golden))
    # deterministic by sorted query_id, no randomness: same input, same split
    ordered = sorted(examples, key=lambda e: e.query_id)
    holdout = ordered[args.holdout_every - 1::args.holdout_every]
    holdout_ids = {e.query_id for e in holdout}
    dev = [e for e in ordered if e.query_id not in holdout_ids]
    save_golden_set(dev, Path(args.dev))
    save_golden_set(holdout, Path(args.holdout))
    print(f"wrote {len(dev)} dev -> {args.dev}, {len(holdout)} holdout -> {args.holdout}")
    return 0


def _cmd_embed(args) -> int:
    corpus = load_corpus(Path(args.corpus))
    examples = load_golden_set(Path(args.queries))
    texts = ([corpus[i] for i in sorted(corpus)]
             + [ex.query for ex in sorted(examples, key=lambda e: e.query_id)])
    out_prefix = Path(args.out)
    existing = None
    if (out_prefix.parent / (out_prefix.name + ".json")).exists():
        existing = load_cache(out_prefix)
        print(f"extending existing cache ({existing.matrix.shape[0]} vectors)")
    cache = build_cache(
        texts, openai_embed_fn(args.model), args.model,
        batch_size=args.batch_size,
        progress=lambda done, total: print(f"embedded {done}/{total}"),
        existing=existing)
    manifest = {
        "embedding_model": args.model, "provider": "openai",
        "native_dim": cache.native_dim, "n_docs": len(corpus),
        "n_queries": len(examples), "source": args.corpus,
        "dataset_sha": dataset_sha(examples),
        "embedded_on": date.today().isoformat(),
    }
    save_cache(cache, Path(args.out), manifest)
    print(f"wrote {args.out}.npy ({cache.matrix.shape[0]} vectors, "
          f"dim {cache.native_dim})")
    return 0


def format_progress(done: int, total: int, elapsed: float,
                    baseline: int = 0) -> str:
    # baseline = pairs already cached when the run started; excluded from the
    # rate so a resume shows the true scoring speed, not a cache-skip spike.
    # clamped at zero: while skipping cached chunks, done trails baseline
    rate = max(0, done - baseline) / elapsed if elapsed > 0 else 0.0
    if rate > 0:
        secs = (total - done) / rate
        eta = (f"{int(secs // 3600)}h {int(secs % 3600 // 60):02d}m"
               if secs >= 3600 else f"{int(secs // 60)}m {int(secs % 60):02d}s")
    else:
        eta = "?"
    return f"{done}/{total} pairs | {rate:.1f} pairs/s | eta {eta}"


def _cmd_rerank_score(args) -> int:
    if args.retriever in ("dense", "hybrid") and not args.embeddings:
        print(f"error: --retriever {args.retriever} requires "
              "--embeddings <cache prefix>")
        return 2
    corpus = load_corpus(Path(args.corpus))
    examples = load_golden_set(Path(args.dataset))
    base = _build_retriever(args, corpus)
    pairs = [(ex.query, corpus[doc_id])
             for ex in sorted(examples, key=lambda e: e.query_id)
             for doc_id in base.retrieve(ex.query, args.top_n)]
    out_prefix = Path(args.out)
    cache = None
    if (out_prefix.parent / (out_prefix.name + ".json")).exists():
        cache = load_rerank_cache(out_prefix)
        print(f"extending existing cache ({len(cache.scores)} pairs)", flush=True)
    score_fn = crossencoder_score_fn(args.model, revision=args.revision,
                                     batch_size=args.batch_size, fp16=args.fp16)

    def manifest() -> dict:
        return {
            "rerank_model": args.model, "revision": args.revision,
            "provider": "local-crossencoder", "top_n": args.top_n,
            "base_fingerprint": base.fingerprint(), "base_name": base.name,
            "n_pairs": len(cache.scores), "dataset_sha": dataset_sha(examples),
            "scored_on": date.today().isoformat(),
        }

    # checkpoint every chunk: a killed run loses minutes, not hours, and the
    # next invocation resumes from the saved cache via the incremental path
    chunk = max(args.checkpoint_every, args.batch_size)
    done = 0
    # pairs already scored before this run: excluded from rate/eta so a
    # resumed run reports its true speed instead of a cache-skip spike
    already = sum(1 for q, d in pairs
                  if cache and pair_key(q, d) in cache.scores)
    t0 = time.monotonic()  # after model load, so the rate is scoring-only
    calls = 0

    def heartbeat(chunk_done: int, _chunk_total: int, offset: int) -> None:
        # every 10th batch, so long checkpoints don't read as a hung run.
        # chunk_done counts newly scored pairs; offset approximates the
        # global position (exact on fresh runs, close enough on resume).
        nonlocal calls
        calls += 1
        if calls % 10 == 0:
            print(f"  [{time.strftime('%H:%M:%S')}] "
                  f"{format_progress(offset + chunk_done, len(pairs), time.monotonic() - t0, baseline=already)}",
                  flush=True)

    for start in range(0, len(pairs), chunk):
        cache = build_rerank_cache(
            pairs[start:start + chunk], score_fn,
            model=args.model, revision=args.revision,
            batch_size=args.batch_size, existing=cache,
            progress=lambda d, t, _o=start: heartbeat(d, t, _o))
        save_rerank_cache(cache, out_prefix, manifest())
        done = min(start + chunk, len(pairs))
        print(f"[{time.strftime('%H:%M:%S')}] scored "
              f"{format_progress(done, len(pairs), time.monotonic() - t0, baseline=already)} "
              f"({len(cache.scores)} in cache, checkpoint saved)", flush=True)
    print(f"wrote {args.out}.json ({len(cache.scores)} pair scores)", flush=True)
    return 0


def _cmd_report(args) -> int:
    run = _load_json(args.run)
    diff = None
    if args.baseline:
        diff = diff_runs(_load_json(args.baseline), run)
    Path(args.out).write_text(render_report(run, diff), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def _cmd_compare(args) -> int:
    runs = [_load_json(p) for p in args.runs]
    if len({r["dataset_sha"] for r in runs}) > 1:
        print("error: runs have different dataset_sha values; "
              "numbers are not comparable")
        return 1
    fingerprints = [r["fingerprint"] for r in runs]
    if len(set(fingerprints)) < len(fingerprints):
        print("warning: two runs share a fingerprint - "
              "the same retriever may be compared against itself")
    Path(args.out).write_text(render_comparison(runs), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def _cmd_mine_confusers(args) -> int:
    corpus = load_corpus(Path(args.corpus))
    examples = load_golden_set(Path(args.dataset))
    retriever = BM25Retriever(corpus)
    candidates = mine_confusers(retriever, examples, corpus,
                                depth=args.depth, per_query=args.per_query)
    Path(args.out).write_text(json.dumps(candidates, indent=2, sort_keys=True),
                              encoding="utf-8")
    print(f"wrote {len(candidates)} candidates to {args.out}")
    return 0


def _cmd_review(args) -> int:
    if args.audit:
        candidates = label_candidates(_load_json(args.audit))
        print(f"{len(candidates)} suspect gold labels to review")
    else:
        candidates = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    examples = load_golden_set(Path(args.dataset))
    updated = review_candidates(candidates, examples, reviewer=args.reviewer,
                                today=date.today().isoformat())
    save_golden_set(updated, Path(args.dataset))
    print(f"saved {args.dataset}")
    return 0


def _cmd_genq(args) -> int:
    corpus = load_corpus(Path(args.corpus))
    complete = anthropic_complete(args.model)
    candidates = generate_questions(corpus, n=args.n, seed=args.seed,
                                    complete=complete, model=args.model)
    Path(args.out).write_text(json.dumps(candidates, indent=2, sort_keys=True),
                              encoding="utf-8")
    print(f"wrote {len(candidates)} question candidates to {args.out}")
    print("run `retrieval-eval review` to approve them into the golden set")
    return 0


def _cmd_audit(args) -> int:
    run = _load_json(args.run)
    if not find_suspects(run, rank_threshold=args.rank_threshold):
        Path(args.out).write_text(json.dumps([], indent=2, sort_keys=True),
                                  encoding="utf-8")
        print(f"no suspect results to audit -> {args.out}")
        return 0
    corpus = load_corpus(Path(args.corpus))
    examples = load_golden_set(Path(args.dataset))
    complete = anthropic_complete(args.model)
    verdicts = audit_run(run, examples, corpus, complete=complete,
                         model=args.model, rank_threshold=args.rank_threshold)
    Path(args.out).write_text(json.dumps(verdicts, indent=2, sort_keys=True),
                              encoding="utf-8")
    print(f"audited {len(verdicts)} suspect results -> {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="retrieval-eval",
        description="deterministic retrieval evaluation harness. evals as regression tests, not vibes.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="evaluate a retriever against a golden set")
    p.add_argument("--corpus", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="bm25")
    p.add_argument("--embeddings", help="cache prefix, required for dense/hybrid")
    p.add_argument("--dim", type=int, default=None,
                   help="embedding dimension (default: cache native width)")
    p.add_argument("--k1", type=float, default=1.5, help="bm25 k1")
    p.add_argument("--b", type=float, default=0.75, help="bm25 b")
    p.add_argument("--rrf-k", type=int, default=60, help="hybrid rrf constant")
    p.add_argument("--dense-weight", type=float, default=0.5,
                   help="hybrid: weight on the dense arm (bm25 gets 1-w)")
    p.add_argument("--verify", action="store_true",
                   help="retrieve every query twice and fail on mismatch")
    p.add_argument("--rerank", default=None,
                   help="rerank cache prefix; wraps the retriever (see rerank-score)")
    p.add_argument("--rerank-top-n", type=int, default=50,
                   help="rerank the base retriever's top n")
    p.add_argument("--rerank-alpha", type=float, default=1.0,
                   help="blend weight on the reranker (1.0 = replace, 0.0 = base order)")
    p.set_defaults(fn=_cmd_run)

    p = sub.add_parser("diff", help="compare two run files")
    p.add_argument("baseline")
    p.add_argument("run")
    p.set_defaults(fn=_cmd_diff)

    p = sub.add_parser("gate", help="fail (exit 1) if the run regresses past thresholds")
    p.add_argument("baseline")
    p.add_argument("run")
    p.add_argument("--config", default="retrieval-eval.toml")
    p.set_defaults(fn=_cmd_gate)

    p = sub.add_parser("fetch-scifact", help="download scifact and convert to harness formats")
    p.add_argument("--out", default="data/scifact")
    p.set_defaults(fn=_cmd_fetch_scifact)

    p = sub.add_parser("split", help="deterministic dev/holdout split of a golden set")
    p.add_argument("golden")
    p.add_argument("--dev", required=True)
    p.add_argument("--holdout", required=True)
    p.add_argument("--holdout-every", type=int, default=3,
                   help="every nth query (by sorted query_id) goes to holdout")
    p.set_defaults(fn=_cmd_split)

    p = sub.add_parser("embed", help="embed corpus + queries to a committed cache (openai, one-time)")
    p.add_argument("--corpus", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out", required=True, help="cache path prefix, e.g. data/scifact/embeddings")
    p.add_argument("--model", default="text-embedding-3-small")
    p.add_argument("--batch-size", type=int, default=100)
    p.set_defaults(fn=_cmd_embed)

    p = sub.add_parser("rerank-score",
                       help="score (query, doc) pairs with a local cross-encoder "
                            "into a committed cache ([rerank] extra, one-time)")
    p.add_argument("--corpus", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True,
                   help="cache path prefix, e.g. data/scifact/rerank-bge")
    p.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="dense")
    p.add_argument("--embeddings", help="cache prefix, required for dense/hybrid")
    p.add_argument("--dim", type=int, default=None)
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)
    p.add_argument("--rrf-k", type=int, default=60)
    p.add_argument("--dense-weight", type=float, default=0.5)
    p.add_argument("--top-n", type=int, default=50,
                   help="score the base retriever's top n per query")
    p.add_argument("--model", default="BAAI/bge-reranker-v2-m3")
    p.add_argument("--revision", default=None,
                   help="pin a hugging face model revision")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--fp16", action="store_true",
                   help="load model weights in float16 (halves vram)")
    p.add_argument("--checkpoint-every", type=int, default=2500,
                   help="save the cache after every n pairs")
    p.set_defaults(fn=_cmd_rerank_score)

    p = sub.add_parser("report", help="render a self-contained html report")
    p.add_argument("run")
    p.add_argument("--baseline")
    p.add_argument("--out", default="report.html")
    p.set_defaults(fn=_cmd_report)

    p = sub.add_parser("compare", help="n-way html comparison of run files")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="compare.html")
    p.set_defaults(fn=_cmd_compare)

    p = sub.add_parser("mine-confusers", help="propose hard negatives for review")
    p.add_argument("--corpus", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--depth", type=int, default=20)
    p.add_argument("--per-query", type=int, default=5)
    p.set_defaults(fn=_cmd_mine_confusers)

    p = sub.add_parser("review", help="interactively approve candidates into the golden set")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--candidates")
    g.add_argument("--audit", help="audit verdicts file; reviews its suspect gold labels")
    p.add_argument("--dataset", required=True)
    p.add_argument("--reviewer", required=True)
    p.set_defaults(fn=_cmd_review)

    p = sub.add_parser("genq", help="generate question candidates from a corpus (llm)")
    p.add_argument("--corpus", required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="claude-sonnet-5")
    p.set_defaults(fn=_cmd_genq)

    p = sub.add_parser("audit", help="llm-audit suspect results (never changes scores)")
    p.add_argument("run")
    p.add_argument("--corpus", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", default="audit.json")
    p.add_argument("--model", default="claude-sonnet-5")
    p.add_argument("--rank-threshold", type=int, default=5)
    p.set_defaults(fn=_cmd_audit)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
