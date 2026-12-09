import json
from pathlib import Path

from retrieval_eval.cli import main

FIXTURES = Path(__file__).parent / "fixtures"


def run_args(tmp_path, out="run.json"):
    return ["run", "--corpus", str(FIXTURES / "mini_corpus.jsonl"),
            "--dataset", str(FIXTURES / "mini_golden.jsonl"),
            "--k", "5", "--out", str(tmp_path / out)]


def test_run_writes_run_json(tmp_path):
    assert main(run_args(tmp_path)) == 0
    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert run["retriever"] == "bm25" and run["n_queries"] == 4


def test_gate_passes_against_own_baseline(tmp_path):
    main(run_args(tmp_path, "baseline.json"))
    main(run_args(tmp_path, "run.json"))
    cfg = tmp_path / "retrieval-eval.toml"
    cfg.write_text('[gates]\n"hit@3" = 0.02\n', encoding="utf-8")
    code = main(["gate", str(tmp_path / "baseline.json"),
                 str(tmp_path / "run.json"), "--config", str(cfg)])
    assert code == 0


def test_gate_fails_on_regression(tmp_path, capsys):
    main(run_args(tmp_path, "baseline.json"))
    main(run_args(tmp_path, "run.json"))
    # sabotage the new run to force a regression
    run_path = tmp_path / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["aggregates"]["hit@3"] = 0.0
    run_path.write_text(json.dumps(run), encoding="utf-8")
    cfg = tmp_path / "retrieval-eval.toml"
    cfg.write_text('[gates]\n"hit@3" = 0.02\n', encoding="utf-8")
    code = main(["gate", str(tmp_path / "baseline.json"), str(run_path),
                 "--config", str(cfg)])
    assert code == 1
    assert "hit@3" in capsys.readouterr().out


def test_diff_prints_table(tmp_path, capsys):
    main(run_args(tmp_path, "baseline.json"))
    main(run_args(tmp_path, "run.json"))
    assert main(["diff", str(tmp_path / "baseline.json"),
                 str(tmp_path / "run.json")]) == 0
    out = capsys.readouterr().out
    assert "hit@3" in out and "delta" in out


def test_run_dense_with_mini_fixture(tmp_path):
    code = main(run_args(tmp_path) + ["--retriever", "dense", "--dim", "8",
                                      "--embeddings", str(FIXTURES / "mini_embeddings")])
    assert code == 0
    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert run["retriever"] == "dense@8"


def test_run_hybrid_with_mini_fixture(tmp_path):
    code = main(run_args(tmp_path) + ["--retriever", "hybrid",
                                      "--embeddings", str(FIXTURES / "mini_embeddings")])
    assert code == 0
    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert run["retriever"] == "hybrid"


def test_run_dense_without_embeddings_is_a_clear_error(tmp_path, capsys):
    code = main(run_args(tmp_path) + ["--retriever", "dense"])
    assert code == 2
    assert "--embeddings" in capsys.readouterr().out


def test_run_default_retriever_is_still_bm25(tmp_path):
    main(run_args(tmp_path))
    run = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert run["retriever"] == "bm25"


def test_report_command_writes_html(tmp_path):
    main(run_args(tmp_path))
    code = main(["report", str(tmp_path / "run.json"),
                 "--out", str(tmp_path / "report.html")])
    assert code == 0
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "retrieval eval report" in html


def test_split_is_deterministic_and_disjoint(tmp_path):
    dev, hold = tmp_path / "dev.jsonl", tmp_path / "holdout.jsonl"
    code = main(["split", str(FIXTURES / "mini_golden.jsonl"),
                 "--dev", str(dev), "--holdout", str(hold),
                 "--holdout-every", "2"])
    assert code == 0
    from retrieval_eval.dataset import load_golden_set
    d, h = load_golden_set(dev), load_golden_set(hold)
    all_ids = {e.query_id for e in load_golden_set(FIXTURES / "mini_golden.jsonl")}
    assert {e.query_id for e in d} | {e.query_id for e in h} == all_ids
    assert {e.query_id for e in d} & {e.query_id for e in h} == set()
    # every 2nd query (sorted by query_id) goes to holdout: positions 1, 3, ...
    ordered = sorted(all_ids)
    assert {e.query_id for e in h} == set(ordered[1::2])
    # rerunning produces byte-identical files
    before = dev.read_bytes(), hold.read_bytes()
    main(["split", str(FIXTURES / "mini_golden.jsonl"),
          "--dev", str(dev), "--holdout", str(hold), "--holdout-every", "2"])
    assert (dev.read_bytes(), hold.read_bytes()) == before


def test_compare_writes_html(tmp_path):
    main(run_args(tmp_path, "bm25.json"))
    main(run_args(tmp_path, "dense.json") + ["--retriever", "dense",
         "--embeddings", str(FIXTURES / "mini_embeddings")])
    out = tmp_path / "compare.html"
    code = main(["compare", str(tmp_path / "bm25.json"),
                 str(tmp_path / "dense.json"), "--out", str(out)])
    assert code == 0
    html = out.read_text(encoding="utf-8")
    assert "retriever comparison" in html and "dense@32" in html


def test_compare_refuses_mismatched_datasets(tmp_path, capsys):
    main(run_args(tmp_path, "a.json"))
    main(run_args(tmp_path, "b.json"))
    b = tmp_path / "b.json"
    run = json.loads(b.read_text(encoding="utf-8"))
    run["dataset_sha"] = "0" * 64
    b.write_text(json.dumps(run), encoding="utf-8")
    code = main(["compare", str(tmp_path / "a.json"), str(b),
                 "--out", str(tmp_path / "compare.html")])
    assert code == 1
    assert "dataset" in capsys.readouterr().out


def test_compare_warns_on_duplicate_fingerprints(tmp_path, capsys):
    main(run_args(tmp_path, "a.json"))
    main(run_args(tmp_path, "b.json"))
    code = main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json"),
                 "--out", str(tmp_path / "compare.html")])
    assert code == 0
    assert "fingerprint" in capsys.readouterr().out


def test_format_progress_rate_and_eta():
    from retrieval_eval.cli import format_progress
    assert format_progress(1000, 5000, 100.0) == "1000/5000 pairs | 10.0 pairs/s | eta 6m 40s"


def test_format_progress_hours_eta():
    from retrieval_eval.cli import format_progress
    assert format_progress(100, 36100, 10.0).endswith("eta 1h 00m")


def test_format_progress_no_rate_yet():
    from retrieval_eval.cli import format_progress
    assert format_progress(0, 10, 0.0) == "0/10 pairs | 0.0 pairs/s | eta ?"


def test_format_progress_resume_baseline_excluded_from_rate():
    from retrieval_eval.cli import format_progress
    # resumed run: 2500 cached at start, 1000 newly scored in 100s
    # rate must reflect only new work; eta covers what remains
    line = format_progress(3500, 5500, 100.0, baseline=2500)
    assert line == "3500/5500 pairs | 10.0 pairs/s | eta 3m 20s"


def test_format_progress_resume_start_no_new_work_yet():
    from retrieval_eval.cli import format_progress
    assert format_progress(2500, 5500, 0.5, baseline=2500).endswith("eta ?")


def test_format_progress_negative_rate_clamped_during_cache_skip():
    from retrieval_eval.cli import format_progress
    # resume: checkpoint line for a fully cached chunk reports done=2500
    # while baseline=5000; rate must clamp to zero, not go negative
    assert format_progress(2500, 5500, 0.01, baseline=5000) == "2500/5500 pairs | 0.0 pairs/s | eta ?"
