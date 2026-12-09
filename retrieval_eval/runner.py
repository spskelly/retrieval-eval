"""execute an eval and produce the canonical run record.

the run dict is the machine-readable artifact everything else derives from.
it contains no timestamps: same corpus + same queries + same retriever must
produce a byte-identical record.
"""
from __future__ import annotations

from retrieval_eval.dataset import GoldenExample, dataset_sha
from retrieval_eval.metrics import METRICS
from retrieval_eval.retriever import Retriever


def _aggregate(rows: list[dict]) -> dict:
    out = {}
    for name in METRICS:
        vals = [r["metrics"][name] for r in rows if r["metrics"][name] is not None]
        out[name] = round(sum(vals) / len(vals), 6) if vals else None
    return out


def run_eval(retriever: Retriever, examples: list[GoldenExample],
             k: int = 10, verify: bool = False) -> dict:
    per_query = []
    for ex in sorted(examples, key=lambda e: e.query_id):
        ranking = retriever.retrieve(ex.query, k)
        if verify and retriever.retrieve(ex.query, k) != ranking:
            raise RuntimeError(f"nondeterministic retriever on {ex.query_id}: "
                               "two identical calls returned different rankings")
        per_query.append({
            "query_id": ex.query_id,
            "query_type": ex.query_type,
            "ranking": ranking,
            "metrics": {name: fn(ranking, ex) for name, fn in METRICS.items()},
        })
    types = sorted({r["query_type"] for r in per_query})
    return {
        "schema_version": 1,
        "retriever": retriever.name,
        "fingerprint": retriever.fingerprint(),
        "k": k,
        "dataset_sha": dataset_sha(examples),
        "n_queries": len(per_query),
        "aggregates": _aggregate(per_query),
        "by_query_type": {
            t: _aggregate([r for r in per_query if r["query_type"] == t])
            for t in types
        },
        "per_query": per_query,
    }
