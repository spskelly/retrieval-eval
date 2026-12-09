import json
from pathlib import Path

import pytest

from retrieval_eval.beir import convert_beir

BEIR_CORPUS = [
    {"_id": "c1", "title": "tides", "text": "tides are caused by the moon"},
    {"_id": "c2", "title": "", "text": "the sun is a star"},
    {"_id": "c3", "title": "mars", "text": "mars is the fourth planet"},
]
BEIR_QUERIES = [
    {"_id": "b1", "text": "what causes tides"},
    {"_id": "b2", "text": "what is the sun"},
    {"_id": "b3", "text": "query with no qrels row"},
]
QRELS = "query-id\tcorpus-id\tscore\nb1\tc1\t1\nb2\tc2\t1\nb2\tc3\t0\n"


@pytest.fixture()
def beir_dir(tmp_path):
    (tmp_path / "qrels").mkdir()
    with open(tmp_path / "corpus.jsonl", "w", encoding="utf-8") as f:
        for row in BEIR_CORPUS:
            f.write(json.dumps(row) + "\n")
    with open(tmp_path / "queries.jsonl", "w", encoding="utf-8") as f:
        for row in BEIR_QUERIES:
            f.write(json.dumps(row) + "\n")
    (tmp_path / "qrels" / "test.tsv").write_text(QRELS, encoding="utf-8")
    return tmp_path


def test_convert_builds_corpus_with_title_prefix(beir_dir):
    corpus, _ = convert_beir(beir_dir)
    assert corpus["c1"] == "tides tides are caused by the moon"
    assert corpus["c2"] == "the sun is a star"


def test_convert_only_keeps_queries_with_positive_qrels(beir_dir):
    _, examples = convert_beir(beir_dir)
    assert [e.query_id for e in examples] == ["b1", "b2"]
    # score 0 rows are non-relevant judgments, not gold
    assert examples[1].gold == {"c2": 1}


def test_convert_stamps_benchmark_provenance(beir_dir):
    _, examples = convert_beir(beir_dir)
    assert examples[0].provenance.source == "benchmark"
    assert examples[0].query_type == "benchmark"


@pytest.mark.slow
def test_scifact_bm25_lands_in_published_ballpark():
    # beir paper reports bm25 (elasticsearch, multifield) ndcg@10 = 0.665 on
    # scifact. rank-bm25 with a naive tokenizer will differ; we assert the
    # ballpark and document the exact number in the readme.
    from retrieval_eval.beir import SCIFACT_URL, fetch
    from retrieval_eval.retriever import BM25Retriever
    from retrieval_eval.runner import run_eval

    beir_dir = fetch(SCIFACT_URL, Path("data") / "raw")
    corpus, examples = convert_beir(beir_dir)
    run = run_eval(BM25Retriever(corpus), examples, k=10)
    assert 0.55 <= run["aggregates"]["ndcg@10"] <= 0.75
