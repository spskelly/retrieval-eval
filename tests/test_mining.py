from pathlib import Path

from retrieval_eval.dataset import load_corpus, load_golden_set
from retrieval_eval.mining import mine_confusers
from retrieval_eval.retriever import BM25Retriever

FIXTURES = Path(__file__).parent / "fixtures"


def setup():
    corpus = load_corpus(FIXTURES / "mini_corpus.jsonl")
    examples = load_golden_set(FIXTURES / "mini_golden.jsonl")
    return BM25Retriever(corpus), examples, corpus


def test_candidates_exclude_gold_and_existing_confusers():
    retriever, examples, corpus = setup()
    candidates = mine_confusers(retriever, examples, corpus, depth=8, per_query=3)
    by_query = {e.query_id: e for e in examples}
    for c in candidates:
        ex = by_query[c["query_id"]]
        assert c["doc_id"] not in ex.gold
        assert c["doc_id"] not in ex.confusers


def test_candidates_are_high_ranking_near_misses():
    retriever, examples, corpus = setup()
    candidates = mine_confusers(retriever, examples, corpus, depth=8, per_query=2)
    # every candidate must actually appear in the retriever's top `depth`
    for c in candidates:
        assert c["doc_id"] in retriever.retrieve(c["query"], 8)


def test_mining_is_deterministic():
    retriever, examples, corpus = setup()
    a = mine_confusers(retriever, examples, corpus)
    b = mine_confusers(retriever, examples, corpus)
    assert a == b


def test_candidate_shape():
    retriever, examples, corpus = setup()
    c = mine_confusers(retriever, examples, corpus, per_query=1)[0]
    assert c["kind"] == "confuser"
    assert set(c) == {"kind", "query_id", "query", "doc_id", "snippet"}
