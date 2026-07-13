from pathlib import Path

from evalharness.dataset import load_corpus, load_golden_set
from evalharness.report import render_report
from evalharness.retriever import BM25Retriever
from evalharness.runner import run_eval
from evalharness.snapshot import diff_runs

FIXTURES = Path(__file__).parent / "fixtures"


def make_run():
    corpus = load_corpus(FIXTURES / "mini_corpus.jsonl")
    examples = load_golden_set(FIXTURES / "mini_golden.jsonl")
    return run_eval(BM25Retriever(corpus), examples, k=5)


def test_report_contains_aggregates_and_types():
    html = render_report(make_run())
    assert "hit@3" in html and "ndcg@10" in html
    assert "factoid" in html and "lookup" in html
    assert "q1" in html  # per-query section


def test_report_is_self_contained():
    html = render_report(make_run())
    assert "<script src" not in html
    assert "<link" not in html
    assert "https://" not in html


def test_report_escapes_html_in_queries():
    run = make_run()
    run["per_query"][0]["query_id"] = "<script>alert(1)</script>"
    assert "<script>alert(1)" not in render_report(run)


def test_report_shows_regressions_when_diffed():
    baseline, run = make_run(), make_run()
    baseline["aggregates"]["hit@3"] = 1.0
    run["aggregates"]["hit@3"] = 0.5
    html = render_report(run, diff_runs(baseline, run))
    assert "regression" in html


def test_report_escapes_injected_meta_fields():
    run = make_run()
    run["k"] = "<script>alert(1)</script>"
    assert "<script>alert(1)" not in render_report(run)
