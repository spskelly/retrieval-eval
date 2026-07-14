"""Per-query win/loss + two-sided sign test between two run files.

Usage: python scripts/signtest.py BASELINE.json RUN.json [RUN2.json ...]
Compares ndcg@10 per query. Refuses mismatched dataset_sha.
"""
import json
import sys
from math import comb


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sign_test(wins, losses):
    """Two-sided exact binomial p-value on non-tied queries."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def main():
    baseline = load(sys.argv[1])
    base_scores = {q["query_id"]: q["metrics"]["ndcg@10"] for q in baseline["per_query"]}
    print(f"baseline: {sys.argv[1]} (ndcg@10 {baseline['aggregates']['ndcg@10']:.4f})")
    for path in sys.argv[2:]:
        run = load(path)
        if run["dataset_sha"] != baseline["dataset_sha"]:
            print(f"{path}: SKIP, dataset_sha mismatch")
            continue
        wins = losses = ties = 0
        for q in run["per_query"]:
            d = q["metrics"]["ndcg@10"] - base_scores[q["query_id"]]
            if d > 1e-9:
                wins += 1
            elif d < -1e-9:
                losses += 1
            else:
                ties += 1
        delta = run["aggregates"]["ndcg@10"] - baseline["aggregates"]["ndcg@10"]
        p = sign_test(wins, losses)
        print(
            f"{path}: ndcg@10 {run['aggregates']['ndcg@10']:.4f} "
            f"({delta:+.4f}) W/L/T {wins}/{losses}/{ties} sign-test p={p:.4f}"
        )


if __name__ == "__main__":
    main()
