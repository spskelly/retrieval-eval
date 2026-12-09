import json

import pytest

from retrieval_eval.genq import generate_questions
from retrieval_eval.llm import extract_json

CORPUS = {"d1": "the moon orbits the earth", "d2": "octopuses have three hearts",
          "d3": "mars is the fourth planet"}


def fake_complete(prompt):
    # echo a valid reply regardless of the doc; wrap in prose to test extraction
    return 'sure! {"query": "generated question", "query_type": "factoid"} done.'


def test_extract_json_strips_surrounding_prose():
    assert json.loads(extract_json('text {"a": 1} more')) == {"a": 1}


def test_extract_json_raises_when_absent():
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_generate_questions_shape_and_provenance():
    out = generate_questions(CORPUS, n=2, seed=7, complete=fake_complete,
                             model="claude-sonnet-5")
    assert len(out) == 2
    for c in out:
        assert c["kind"] == "question"
        assert c["query_id"] == f"llm-{c['gold_doc_id']}"
        assert c["created_by"] == "claude-sonnet-5"
        assert c["gold_doc_id"] in CORPUS


def test_generate_questions_is_seed_deterministic():
    a = generate_questions(CORPUS, n=2, seed=7, complete=fake_complete, model="m")
    b = generate_questions(CORPUS, n=2, seed=7, complete=fake_complete, model="m")
    assert [c["gold_doc_id"] for c in a] == [c["gold_doc_id"] for c in b]


def test_n_larger_than_corpus_is_safe():
    out = generate_questions(CORPUS, n=50, seed=7, complete=fake_complete, model="m")
    assert len(out) == 3
