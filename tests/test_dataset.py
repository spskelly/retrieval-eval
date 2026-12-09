def test_package_imports():
    import retrieval_eval
    assert retrieval_eval.__version__ == "0.1.0"


import json

import pytest

from retrieval_eval.dataset import (
    GoldenExample, Provenance, dataset_sha, load_corpus, load_golden_set,
    save_corpus, save_golden_set, validate_example,
)

PROV = Provenance(source="human", created_by="test")


def make_example(**overrides):
    base = dict(query_id="q1", query="what causes tides",
                gold={"d8": 1}, provenance=PROV,
                confusers=("d1",), query_type="factoid")
    base.update(overrides)
    return GoldenExample(**base)


def test_golden_set_round_trip(tmp_path):
    examples = [make_example(), make_example(query_id="q2", confusers=())]
    path = tmp_path / "golden.jsonl"
    save_golden_set(examples, path)
    loaded = load_golden_set(path)
    assert loaded == sorted(examples, key=lambda e: e.query_id)


def test_validate_rejects_empty_gold():
    with pytest.raises(ValueError, match="gold"):
        validate_example(make_example(gold={}))


def test_validate_rejects_grade_below_one():
    with pytest.raises(ValueError, match="grades"):
        validate_example(make_example(gold={"d8": 0}))


def test_validate_rejects_confuser_gold_overlap():
    with pytest.raises(ValueError, match="overlap"):
        validate_example(make_example(confusers=("d8",)))


def test_validate_rejects_unknown_source():
    bad = Provenance(source="vibes", created_by="test")
    with pytest.raises(ValueError, match="source"):
        validate_example(make_example(provenance=bad))


def test_load_rejects_duplicate_query_ids(tmp_path):
    path = tmp_path / "golden.jsonl"
    save_golden_set([make_example()], path)
    line = path.read_text(encoding="utf-8")
    path.write_text(line + line, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_golden_set(path)


def test_dataset_sha_is_order_independent():
    a, b = make_example(), make_example(query_id="q2")
    assert dataset_sha([a, b]) == dataset_sha([b, a])


def test_corpus_round_trip(tmp_path):
    corpus = {"d1": "the moon orbits the earth", "d2": "the earth orbits the sun"}
    path = tmp_path / "corpus.jsonl"
    save_corpus(corpus, path)
    assert load_corpus(path) == corpus
