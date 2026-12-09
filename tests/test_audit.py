import json
from pathlib import Path

from retrieval_eval.audit import audit_run, find_suspects
from retrieval_eval.dataset import load_corpus, load_golden_set
from retrieval_eval.retriever import BM25Retriever
from retrieval_eval.runner import run_eval

FIXTURES = Path(__file__).parent / "fixtures"


def make_run():
    corpus = load_corpus(FIXTURES / "mini_corpus.jsonl")
    examples = load_golden_set(FIXTURES / "mini_golden.jsonl")
    return run_eval(BM25Retriever(corpus), examples, k=5), examples, corpus


def test_find_suspects_flags_missing_and_deep_gold():
    run = {"per_query": [
        {"query_id": "a", "metrics": {"gold_rank": 1.0}},
        {"query_id": "b", "metrics": {"gold_rank": None}},
        {"query_id": "c", "metrics": {"gold_rank": 9.0}},
    ]}
    assert [r["query_id"] for r in find_suspects(run, rank_threshold=5)] == ["b", "c"]


def test_audit_emits_verdicts_without_touching_run():
    run, examples, corpus = make_run()
    before = json.dumps(run, sort_keys=True)
    # force one suspect so the fake gets called
    run["per_query"][0]["metrics"]["gold_rank"] = None

    def fake_complete(prompt):
        return '{"gold_label_suspect": false, "retrieval_defensible": true, "note": "near-duplicate docs"}'

    verdicts = audit_run(run, examples, corpus, complete=fake_complete,
                         model="claude-sonnet-5")
    assert len(verdicts) == 1
    v = verdicts[0]
    assert v["query_id"] == run["per_query"][0]["query_id"]
    assert v["retrieval_defensible"] is True
    assert v["auditor"] == "claude-sonnet-5"
    # the run's scores are untouched apart from our own test mutation
    run["per_query"][0]["metrics"]["gold_rank"] = json.loads(before)["per_query"][0]["metrics"]["gold_rank"]
    assert json.dumps(run, sort_keys=True) == before


def test_audit_with_no_suspects_makes_no_llm_calls():
    run, examples, corpus = make_run()
    calls = []

    def counting_complete(prompt):
        calls.append(prompt)
        return "{}"

    # rank_threshold high enough that nothing qualifies as suspect
    audit_run(run, examples, corpus, complete=counting_complete,
              model="m", rank_threshold=100)
    assert calls == []
