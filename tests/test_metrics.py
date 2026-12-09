import pytest

from retrieval_eval.dataset import GoldenExample, Provenance
from retrieval_eval.metrics import (
    LOWER_IS_BETTER, METRICS, confusers_above_gold, gold_rank, hit_at_k,
    mrr, ndcg_at_k,
)

PROV = Provenance(source="human", created_by="test")


def ex(gold=None, confusers=()):
    return GoldenExample(query_id="q", query="q", gold=gold or {"g": 1},
                         provenance=PROV, confusers=tuple(confusers))


# ranking: gold doc "g" sits at rank 3 (index 2)
RANKING = ["a", "b", "g", "c"]


def test_hit_at_k():
    assert hit_at_k(RANKING, ex(), 1) == 0.0
    assert hit_at_k(RANKING, ex(), 3) == 1.0
    assert hit_at_k(["g"], ex(), 1) == 1.0


def test_mrr():
    assert mrr(RANKING, ex()) == pytest.approx(1 / 3)
    assert mrr(["x", "y"], ex()) == 0.0


def test_ndcg_binary_single_gold():
    # dcg = 1/log2(2+2) = 0.5, idcg = 1/log2(2) = 1.0
    assert ndcg_at_k(RANKING, ex(), 10) == pytest.approx(0.5)
    assert ndcg_at_k(["g"], ex(), 10) == pytest.approx(1.0)


def test_ndcg_graded_uses_linear_gain():
    # gold grades: d1=2, d2=1. ranking puts d2 first.
    # dcg = 1/log2(2) + 2/log2(3); idcg = 2/log2(2) + 1/log2(3)
    import math
    e = ex(gold={"d1": 2, "d2": 1})
    got = ndcg_at_k(["d2", "d1"], e, 10)
    want = (1 / math.log2(2) + 2 / math.log2(3)) / (2 / math.log2(2) + 1 / math.log2(3))
    assert got == pytest.approx(want)


def test_gold_rank():
    assert gold_rank(RANKING, ex()) == 3.0
    assert gold_rank(["x", "y"], ex()) is None


def test_confusers_above_gold():
    # confuser "a" ranks above gold, "z" does not appear
    assert confusers_above_gold(RANKING, ex(confusers=["a", "z"])) == 0.5
    # no confusers -> not applicable
    assert confusers_above_gold(RANKING, ex()) is None
    # gold missing from ranking: every retrieved confuser counts as above
    assert confusers_above_gold(["a", "b"], ex(confusers=["a", "z"])) == 0.5


def test_registry_shape():
    assert set(METRICS) == {"hit@1", "hit@3", "hit@5", "mrr", "ndcg@10",
                            "gold_rank", "confusers_above_gold"}
    assert LOWER_IS_BETTER == {"gold_rank", "confusers_above_gold"}
    # every registry entry takes (ranking, example)
    for fn in METRICS.values():
        fn(RANKING, ex())
