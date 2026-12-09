"""Per-query sign test between two run files, on the full query set and with a
set of query ids excluded.

Usage: python scripts/overlap_signtest.py --exclude IDS.jsonl BASELINE.json RUN.json [RUN2.json ...]

Written for the holdout-overlap check (2026-12-09): 107 of the 369 holdout
queries are BEIR test-300 queries, the set the 3-large dimension ladder was read
on. Passing --exclude data/scifact/golden.jsonl rescores every comparison on
the 262 holdout queries outside test-300. Compares ndcg@10. Refuses mismatched
dataset_sha or query sets.
"""
import argparse
import json
import sys
from math import comb
from pathlib import Path

METRIC = "ndcg@10"
EPS = 1e-9


def sign_test(wins, losses):
    """Two-sided exact binomial p-value on non-tied queries (as scripts/signtest.py)."""
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def load_run(path):
    run = json.loads(Path(path).read_text(encoding="utf-8"))
    scores = {q["query_id"]: q["metrics"][METRIC] for q in run.get("per_query", [])}
    if not scores:
        raise ValueError(f"{path}: no per-query scores")
    # aggregates are stored rounded to 6 decimals
    if abs(sum(scores.values()) / len(scores) - run["aggregates"][METRIC]) > 5e-7:
        raise ValueError(f"{path}: aggregate {METRIC} disagrees with its per-query scores")
    return {"path": str(path), "sha": run["dataset_sha"], "scores": scores}


def load_ids(path):
    ids = set()
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            ids.add(json.loads(line)["query_id"])
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}: line {i} is not a record with query_id") from exc
    return ids


def _stats(base, cand, ids):
    d = [cand[q] - base[q] for q in ids]
    wins = sum(x > EPS for x in d)
    losses = sum(x < -EPS for x in d)
    return {"n": len(ids), "base": sum(base[q] for q in ids) / len(ids),
            "delta": sum(d) / len(d), "wins": wins, "losses": losses,
            "ties": len(ids) - wins - losses, "p": sign_test(wins, losses)}


def compare(baseline, run, excluded):
    if baseline["sha"] != run["sha"]:
        raise ValueError(f"{run['path']}: dataset_sha mismatch with baseline")
    base, cand = baseline["scores"], run["scores"]
    if base.keys() != cand.keys():
        raise ValueError(f"{run['path']}: query sets differ from baseline")
    kept = sorted(set(base) - excluded)
    if not kept:
        raise ValueError("no queries left after exclusion")
    return {"full": _stats(base, cand, sorted(base)), "kept": _stats(base, cand, kept)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exclude", required=True, help="jsonl of query ids to drop")
    ap.add_argument("baseline")
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args(argv)
    excluded = load_ids(args.exclude)
    baseline = load_run(args.baseline)
    for path in args.runs:
        rows = compare(baseline, load_run(path), excluded)
        for label, r in rows.items():
            print(f"{path} vs {args.baseline} [{label:4}] n={r['n']} base={r['base']:.4f} "
                  f"delta={r['delta']:+.4f} W/L/T {r['wins']}/{r['losses']}/{r['ties']} "
                  f"p={r['p']:.2e}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        sys.exit(f"error: {exc}")
