"""baseline diffing and quality gates.

a baseline is just a committed run json. gates map metric name to the maximum
allowed worsening; direction comes from metrics.LOWER_IS_BETTER.
"""
from __future__ import annotations

from retrieval_eval.metrics import LOWER_IS_BETTER


def diff_runs(baseline: dict, run: dict) -> dict:
    metrics = {}
    for name in sorted(set(baseline["aggregates"]) | set(run["aggregates"])):
        b = baseline["aggregates"].get(name)
        c = run["aggregates"].get(name)
        delta = None if b is None or c is None else round(c - b, 6)
        metrics[name] = {"baseline": b, "current": c, "delta": delta}
    return {
        "same_fingerprint": baseline.get("fingerprint") == run.get("fingerprint"),
        "same_dataset": baseline.get("dataset_sha") == run.get("dataset_sha"),
        "metrics": metrics,
    }


def check_gates(diff: dict, gates: dict[str, float]) -> list[str]:
    violations = []
    if not diff["same_dataset"]:
        violations.append("dataset changed: baseline and run are not comparable")
    for name, allowed in sorted(gates.items()):
        m = diff["metrics"].get(name)
        if m is None or m["delta"] is None:
            violations.append(f"{name}: metric missing from baseline or run")
            continue
        worse = (m["delta"] > allowed) if name in LOWER_IS_BETTER \
            else (m["delta"] < -allowed)
        if worse:
            violations.append(
                f"{name}: {m['baseline']} -> {m['current']} "
                f"(delta {m['delta']}, allowed worsening {allowed})")
    return violations
