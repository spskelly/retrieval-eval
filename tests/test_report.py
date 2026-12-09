from pathlib import Path

from retrieval_eval.dataset import load_corpus, load_golden_set
from retrieval_eval.report import render_comparison, render_report
from retrieval_eval.retriever import BM25Retriever
from retrieval_eval.runner import run_eval
from retrieval_eval.snapshot import diff_runs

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


def _fake_run(retriever, fingerprint, hit3, gold_rank):
    return {
        "retriever": retriever, "fingerprint": fingerprint,
        "dataset_sha": "d" * 64, "n_queries": 4,
        "aggregates": {"hit@3": hit3, "gold_rank": gold_rank},
        "by_query_type": {"factoid": {"hit@3": hit3, "gold_rank": gold_rank}},
    }


def test_comparison_highlights_best_per_row_direction_aware():
    html = render_comparison([_fake_run("bm25", "f1", 0.5, 2.0),
                              _fake_run("dense@256", "f2", 0.75, 3.0)])
    # hit@3: higher wins -> dense's 0.75 highlighted, bm25's 0.5 not
    assert '<td class="best">0.7500</td>' in html
    assert '<td class="best">0.5000</td>' not in html
    # gold_rank: lower wins -> bm25's 2.0 highlighted
    assert '<td class="best">2.0000</td>' in html
    assert '<td class="best">3.0000</td>' not in html
    # columns labeled by each run's retriever field
    assert "dense@256" in html and "bm25" in html


def test_comparison_highlights_all_tied_best_values():
    runs = [_fake_run("a", "f1", 0.5, 2.0), _fake_run("b", "f2", 0.5, 3.0)]
    for r in runs:
        r["by_query_type"] = {}  # keep the tie to the overall table only
    html = render_comparison(runs)
    assert html.count('<td class="best">0.5000</td>') == 2
