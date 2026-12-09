import json
from pathlib import Path

import numpy as np

from retrieval_eval.dense import load_cache, text_sha
from retrieval_eval.embed import build_cache

FIXTURES = Path(__file__).parent / "fixtures"


def fake_embed(texts):
    """deterministic 8-dim hashed bag-of-tokens; no api, no randomness."""
    import hashlib, re
    out = []
    for t in texts:
        v = [0.0] * 8
        for tok in re.findall(r"[a-z0-9]+", t.lower()):
            v[int(hashlib.sha256(tok.encode()).hexdigest(), 16) % 8] += 1.0
        out.append(v)
    return out


def test_build_cache_shape_hashes_and_dtype():
    texts = ["alpha beta", "gamma", "alpha beta"]  # duplicate must be deduped
    cache = build_cache(texts, fake_embed, model="fake-model")
    assert cache.model == "fake-model"
    assert cache.matrix.dtype == np.float16
    assert cache.matrix.shape == (2, 8)
    assert cache.hashes == {text_sha("alpha beta"): 0, text_sha("gamma"): 1}
    # rows are unit length (float16 tolerance)
    assert np.allclose(np.linalg.norm(cache.matrix.astype(np.float32), axis=1),
                       1.0, atol=1e-3)


def test_build_cache_batches_and_reports_progress():
    batches, ticks = [], []

    def embed(texts):
        batches.append(len(texts))
        return fake_embed(texts)

    texts = [f"doc number {i}" for i in range(5)]
    build_cache(texts, embed, model="m", batch_size=2,
                progress=lambda done, total: ticks.append((done, total)))
    assert batches == [2, 2, 1]
    assert ticks == [(2, 5), (4, 5), (5, 5)]


def test_build_cache_extends_existing_without_reembedding():
    existing = build_cache(["alpha beta", "gamma"], fake_embed, model="m")
    frozen = existing.matrix.copy()
    embedded = []

    def counting_embed(texts):
        embedded.extend(texts)
        return fake_embed(texts)

    cache = build_cache(["alpha beta", "gamma", "delta"], counting_embed,
                        model="m", existing=existing)
    assert embedded == ["delta"]  # cached texts are never re-embedded
    # existing rows are byte-identical: reproducibility of old runs survives
    assert cache.matrix[:2].tobytes() == frozen.tobytes()
    assert cache.hashes[text_sha("delta")] == 2
    assert cache.matrix.shape == (3, 8)


def test_build_cache_extend_rejects_model_mismatch():
    import pytest
    existing = build_cache(["alpha"], fake_embed, model="m1")
    with pytest.raises(ValueError, match="model"):
        build_cache(["beta"], fake_embed, model="m2", existing=existing)


def test_embed_cli_reuses_existing_cache(tmp_path, monkeypatch):
    import retrieval_eval.cli as cli
    calls = []

    def counting(model):
        def embed(texts):
            calls.append(len(texts))
            return fake_embed(texts)
        return embed

    monkeypatch.setattr(cli, "openai_embed_fn", counting)
    out = tmp_path / "emb"
    args = ["embed", "--corpus", str(FIXTURES / "mini_corpus.jsonl"),
            "--queries", str(FIXTURES / "mini_golden.jsonl"), "--out", str(out)]
    assert cli.main(args) == 0
    first = load_cache(out)
    n_first = sum(calls)
    calls.clear()
    assert cli.main(args) == 0  # rerun: everything cached, zero api calls
    assert sum(calls) == 0
    second = load_cache(out)
    assert second.matrix.tobytes() == first.matrix.tobytes()
    assert second.hashes == first.hashes
    assert n_first > 0


def test_embed_cli_writes_all_three_files(tmp_path, monkeypatch):
    import retrieval_eval.cli as cli
    monkeypatch.setattr(cli, "openai_embed_fn", lambda model: fake_embed)
    out = tmp_path / "emb"
    code = cli.main(["embed",
                     "--corpus", str(FIXTURES / "mini_corpus.jsonl"),
                     "--queries", str(FIXTURES / "mini_golden.jsonl"),
                     "--out", str(out)])
    assert code == 0
    cache = load_cache(out)
    manifest = json.loads((tmp_path / "emb.manifest.json").read_text(encoding="utf-8"))
    assert manifest["provider"] == "openai"
    assert manifest["native_dim"] == cache.native_dim == 8
    assert manifest["n_docs"] > 0 and manifest["n_queries"] > 0
    assert "embedded_on" in manifest and "dataset_sha" in manifest
    # every corpus doc and every query is resolvable in the cache
    from retrieval_eval.dataset import load_corpus, load_golden_set
    for text in load_corpus(FIXTURES / "mini_corpus.jsonl").values():
        assert text_sha(text) in cache.hashes
    for ex in load_golden_set(FIXTURES / "mini_golden.jsonl"):
        assert text_sha(ex.query) in cache.hashes
