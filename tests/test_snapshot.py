from retrieval_eval.snapshot import check_gates, diff_runs


def make_run(aggregates, fingerprint="fp", dataset_sha="ds"):
    return {"fingerprint": fingerprint, "dataset_sha": dataset_sha,
            "aggregates": aggregates}


def test_diff_computes_deltas():
    d = diff_runs(make_run({"hit@3": 0.80}), make_run({"hit@3": 0.75}))
    assert d["metrics"]["hit@3"] == {"baseline": 0.80, "current": 0.75,
                                     "delta": -0.05}
    assert d["same_fingerprint"] and d["same_dataset"]


def test_diff_flags_dataset_mismatch():
    d = diff_runs(make_run({}, dataset_sha="a"), make_run({}, dataset_sha="b"))
    assert d["same_dataset"] is False


def test_gate_passes_within_threshold():
    d = diff_runs(make_run({"hit@3": 0.80}), make_run({"hit@3": 0.79}))
    assert check_gates(d, {"hit@3": 0.02}) == []


def test_gate_fails_on_regression():
    d = diff_runs(make_run({"hit@3": 0.80}), make_run({"hit@3": 0.70}))
    violations = check_gates(d, {"hit@3": 0.02})
    assert len(violations) == 1 and "hit@3" in violations[0]


def test_gate_is_direction_aware_for_rank_metrics():
    # gold_rank going up is worse
    worse = diff_runs(make_run({"gold_rank": 2.0}), make_run({"gold_rank": 4.0}))
    better = diff_runs(make_run({"gold_rank": 4.0}), make_run({"gold_rank": 2.0}))
    assert check_gates(worse, {"gold_rank": 0.5}) != []
    assert check_gates(better, {"gold_rank": 0.5}) == []


def test_gate_fails_on_incomparable_datasets():
    d = diff_runs(make_run({"hit@3": 0.8}, dataset_sha="a"),
                  make_run({"hit@3": 0.8}, dataset_sha="b"))
    assert any("dataset" in v for v in check_gates(d, {}))


def test_gate_fails_on_missing_metric():
    d = diff_runs(make_run({}), make_run({}))
    assert any("missing" in v for v in check_gates(d, {"hit@3": 0.02}))
