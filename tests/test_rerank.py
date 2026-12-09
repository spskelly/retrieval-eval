import json
from pathlib import Path

import pytest

from retrieval_eval.dense import text_sha
from retrieval_eval.rerank import (RerankCache, RerankedRetriever,
                                build_rerank_cache, load_rerank_cache,
                                pair_key, save_rerank_cache)
from retrieval_eval.retriever import BM25Retriever

FIXTURES = Path(__file__).parent / "fixtures"

CORPUS = {
    "d1": "aspirin reduces heart attack risk",
    "d2": "vitamin c cures the common cold",
    "d3": "exercise improves cardiovascular health",
    "d4": "aspirin causes stomach bleeding",
}


def fake_score(pairs):
    """deterministic overlap count; no torch, no network."""
    out = []
    for q, d in pairs:
        out.append(float(len(set(q.lower().split()) & set(d.lower().split()))))
    return out


def make_cache(queries, corpus=CORPUS, model="fake/mini"):
    pairs = [(q, d) for q in queries for d in corpus.values()]
    return build_rerank_cache(pairs, fake_score, model=model)


def test_pair_key_is_content_addressed():
    assert pair_key("q", "d") == f"{text_sha('q')}:{text_sha('d')}"


def test_cache_roundtrip(tmp_path):
    cache = make_cache(["aspirin heart"])
    save_rerank_cache(cache, tmp_path / "rr", manifest={"x": 1})
    loaded = load_rerank_cache(tmp_path / "rr")
    assert loaded.model == cache.model
    assert loaded.scores == cache.scores
    assert loaded.content_hash() == cache.content_hash()
    manifest = json.loads((tmp_path / "rr.manifest.json").read_text(encoding="utf-8"))
    assert manifest == {"x": 1}


def test_build_cache_dedupes_and_extends_incrementally():
    scored = []

    def counting(pairs):
        scored.extend(pairs)
        return fake_score(pairs)

    existing = build_rerank_cache([("q1", "d")], counting, model="m")
    assert len(scored) == 1
    scored.clear()
    cache = build_rerank_cache([("q1", "d"), ("q1", "d"), ("q2", "d")],
                               counting, model="m", existing=existing)
    assert scored == [("q2", "d")]  # cached and duplicate pairs never re-scored
    assert cache.scores[pair_key("q1", "d")] == existing.scores[pair_key("q1", "d")]
    assert len(cache.scores) == 2


def test_build_cache_rejects_model_mismatch():
    existing = build_rerank_cache([("q", "d")], fake_score, model="m1")
    with pytest.raises(ValueError, match="model"):
        build_rerank_cache([("q", "e")], fake_score, model="m2", existing=existing)


def test_reranked_retriever_reorders_by_score():
    base = BM25Retriever(CORPUS)
    query = "aspirin heart attack"
    cache = make_cache([query])
    rr = RerankedRetriever(base, CORPUS, cache, top_n=4)
    ranking = rr.retrieve(query, k=4)
    # d1 shares 3 tokens, d4 shares 1, others 0; ties keep base order
    assert ranking[0] == "d1"
    assert ranking[1] == "d4"
    base_rest = [d for d in base.retrieve(query, 4) if d not in ("d1", "d4")]
    assert ranking[2:] == base_rest


def test_reranked_retriever_leaves_tail_beyond_top_n():
    base = BM25Retriever(CORPUS)
    query = "aspirin heart attack"
    cache = make_cache([query])
    rr = RerankedRetriever(base, CORPUS, cache, top_n=2)
    base_ids = base.retrieve(query, 4)
    ranking = rr.retrieve(query, k=4)
    assert set(ranking[:2]) == set(base_ids[:2])  # only the head is reranked
    assert ranking[2:] == base_ids[2:]            # tail untouched


def test_reranked_retriever_missing_pair_is_a_hard_error():
    base = BM25Retriever(CORPUS)
    cache = make_cache(["some other query"])
    rr = RerankedRetriever(base, CORPUS, cache, top_n=4)
    with pytest.raises(KeyError, match="rerank-score"):
        rr.retrieve("aspirin heart attack", k=2)


def test_name_and_fingerprint_capture_config():
    base = BM25Retriever(CORPUS)
    query = "aspirin heart attack"
    cache = make_cache([query], model="org/model-x")
    a = RerankedRetriever(base, CORPUS, cache, top_n=4)
    b = RerankedRetriever(base, CORPUS, cache, top_n=2)
    assert a.name == "rerank@model-x(bm25,top4)"
    assert a.fingerprint() != b.fingerprint()
    other = make_cache([query, "another"], model="org/model-x")
    c = RerankedRetriever(base, CORPUS, other, top_n=4)
    assert a.fingerprint() != c.fingerprint()  # cache content is fingerprinted


def test_blend_alpha_zero_keeps_base_order():
    base = BM25Retriever(CORPUS)
    query = "aspirin heart attack"
    cache = make_cache([query])
    rr = RerankedRetriever(base, CORPUS, cache, top_n=4, alpha=0.0)
    assert rr.retrieve(query, k=4) == base.retrieve(query, 4)


def test_blend_alpha_one_matches_pure_rerank():
    base = BM25Retriever(CORPUS)
    query = "aspirin heart attack"
    cache = make_cache([query])
    pure = RerankedRetriever(base, CORPUS, cache, top_n=4)
    blended = RerankedRetriever(base, CORPUS, cache, top_n=4, alpha=1.0)
    assert blended.retrieve(query, k=4) == pure.retrieve(query, k=4)


def test_blend_intermediate_alpha_mixes_both_orderings():
    # ce ranks d1 first (3 shared tokens) while bm25's top hit differs;
    # at alpha=0.5 a doc ranked well by BOTH beats one ranked well by only one
    base = BM25Retriever(CORPUS)
    query = "aspirin heart attack"
    cache = make_cache([query])
    mixed = RerankedRetriever(base, CORPUS, cache, top_n=4, alpha=0.5)
    ranking = mixed.retrieve(query, k=4)
    assert ranking[0] == "d1"  # top by ce AND high in bm25: wins at any alpha
    assert set(ranking) == set(base.retrieve(query, 4))


def test_blend_alpha_in_name_and_fingerprint():
    base = BM25Retriever(CORPUS)
    query = "aspirin heart attack"
    cache = make_cache([query], model="org/model-x")
    pure = RerankedRetriever(base, CORPUS, cache, top_n=4)
    half = RerankedRetriever(base, CORPUS, cache, top_n=4, alpha=0.5)
    assert pure.name == "rerank@model-x(bm25,top4)"
    assert half.name == "rerank@model-x(bm25,top4,a0.5)"
    assert pure.fingerprint() != half.fingerprint()


def test_rerank_score_cli_writes_cache_and_is_incremental(tmp_path, monkeypatch):
    import retrieval_eval.cli as cli
    calls = []

    def fake_fn(model, revision=None, batch_size=32, **kw):
        def score(pairs):
            calls.append(len(pairs))
            return fake_score(pairs)
        return score

    monkeypatch.setattr(cli, "crossencoder_score_fn", fake_fn)
    out = tmp_path / "rr"
    args = ["rerank-score",
            "--corpus", str(FIXTURES / "mini_corpus.jsonl"),
            "--dataset", str(FIXTURES / "mini_golden.jsonl"),
            "--retriever", "bm25", "--top-n", "3",
            "--model", "fake/mini", "--out", str(out)]
    assert cli.main(args) == 0
    cache = load_rerank_cache(out)
    manifest = json.loads((tmp_path / "rr.manifest.json").read_text(encoding="utf-8"))
    assert manifest["rerank_model"] == "fake/mini"
    assert manifest["top_n"] == 3
    assert manifest["n_pairs"] == len(cache.scores) > 0
    n_first = sum(calls)
    calls.clear()
    assert cli.main(args) == 0  # rerun: fully cached, zero scoring calls
    assert sum(calls) == 0
    assert n_first > 0


def test_run_cli_with_rerank(tmp_path, monkeypatch):
    import retrieval_eval.cli as cli

    def fake_fn(model, revision=None, batch_size=32, **kw):
        return lambda pairs: fake_score(pairs)

    monkeypatch.setattr(cli, "crossencoder_score_fn", fake_fn)
    rr = tmp_path / "rr"
    assert cli.main(["rerank-score",
                     "--corpus", str(FIXTURES / "mini_corpus.jsonl"),
                     "--dataset", str(FIXTURES / "mini_golden.jsonl"),
                     "--retriever", "bm25", "--top-n", "3",
                     "--model", "fake/mini", "--out", str(rr)]) == 0
    run_out = tmp_path / "run.json"
    assert cli.main(["run",
                     "--corpus", str(FIXTURES / "mini_corpus.jsonl"),
                     "--dataset", str(FIXTURES / "mini_golden.jsonl"),
                     "--retriever", "bm25", "--rerank", str(rr),
                     "--rerank-top-n", "3", "--out", str(run_out)]) == 0
    run = json.loads(run_out.read_text(encoding="utf-8"))
    assert run["retriever"] == "rerank@mini(bm25,top3)"
    assert run["n_queries"] > 0


def test_score_with_backoff_halves_batch_on_oom_and_sticks():
    from retrieval_eval.rerank import _score_with_backoff
    calls = []

    def predict(pairs, batch_size):
        calls.append(batch_size)
        if batch_size > 8:
            raise RuntimeError("CUDA out of memory. Tried to allocate ...")
        return [0.5] * len(pairs)

    state = {"batch_size": 32}
    out = _score_with_backoff(predict, [("q", "d")] * 4, state)
    assert out == [0.5] * 4
    assert calls == [32, 16, 8]          # halved until it fits
    assert state["batch_size"] == 8      # reduction sticks for later calls
    _score_with_backoff(predict, [("q", "d")], state)
    assert calls[-1] == 8                # no re-thrash on the next call


def test_score_with_backoff_reraises_non_oom_and_at_floor():
    from retrieval_eval.rerank import _score_with_backoff
    import pytest

    def bad(pairs, batch_size):
        raise RuntimeError("device-side assert triggered")

    with pytest.raises(RuntimeError, match="assert"):
        _score_with_backoff(bad, [("q", "d")], {"batch_size": 32})

    def always_oom(pairs, batch_size):
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        _score_with_backoff(always_oom, [("q", "d")], {"batch_size": 1})
