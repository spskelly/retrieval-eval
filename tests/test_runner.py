import json
from pathlib import Path

import pytest

from retrieval_eval.dataset import load_corpus, load_golden_set
from retrieval_eval.retriever import BM25Retriever
from retrieval_eval.runner import run_eval

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture()
def setup():
    corpus = load_corpus(FIXTURES / "mini_corpus.jsonl")
    examples = load_golden_set(FIXTURES / "mini_golden.jsonl")
    return BM25Retriever(corpus), examples


def test_run_shape(setup):
    retriever, examples = setup
    run = run_eval(retriever, examples, k=5)
    assert run["schema_version"] == 1
    assert run["retriever"] == "bm25"
    assert run["n_queries"] == 4
    assert set(run["aggregates"]) == {"hit@1", "hit@3", "hit@5", "mrr",
                                      "ndcg@10", "gold_rank", "confusers_above_gold"}
    assert set(run["by_query_type"]) == {"factoid", "lookup"}
    assert [r["query_id"] for r in run["per_query"]] == ["q1", "q2", "q3", "q4"]
    assert "timestamp" not in json.dumps(run)


def test_run_is_deterministic(setup):
    retriever, examples = setup
    a = run_eval(retriever, examples, k=5)
    b = run_eval(retriever, examples, k=5)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_aggregates_skip_none(setup):
    retriever, examples = setup
    run = run_eval(retriever, examples, k=5)
    # q3 has no confusers, so the aggregate averages the other three queries only
    per = [r["metrics"]["confusers_above_gold"] for r in run["per_query"]
           if r["metrics"]["confusers_above_gold"] is not None]
    assert len(per) == 3
    assert run["aggregates"]["confusers_above_gold"] == pytest.approx(sum(per) / 3)


def test_verify_catches_nondeterministic_retriever(setup):
    _, examples = setup

    class Flaky:
        name = "flaky"
        def __init__(self):
            self.calls = 0
        def retrieve(self, query, k):
            self.calls += 1
            return ["d1", "d2"] if self.calls % 2 else ["d2", "d1"]
        def fingerprint(self):
            return "flaky"

    with pytest.raises(RuntimeError, match="nondeterministic"):
        run_eval(Flaky(), examples, k=2, verify=True)


def test_score_pipeline_never_imports_anthropic(setup):
    # the whole thesis: remove the llm and every number is unchanged.
    # prove the score pipeline cannot even see the sdk.
    import sys
    retriever, examples = setup
    run_eval(retriever, examples, k=5)
    assert "anthropic" not in sys.modules
