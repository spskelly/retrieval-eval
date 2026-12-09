import json

import numpy as np
import pytest

from retrieval_eval.dense import (DenseRetriever, EmbeddingCache, load_cache,
                               save_cache, text_sha)


def make_cache(pairs, model="fake-model"):
    """pairs: list of (text, vector). rows normalized, float16, hash-keyed."""
    matrix = np.asarray([v for _, v in pairs], dtype=np.float32)
    matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    return EmbeddingCache(model=model, matrix=matrix.astype(np.float16),
                          hashes={text_sha(t): i for i, (t, _) in enumerate(pairs)})


def test_save_load_round_trip(tmp_path):
    cache = make_cache([("alpha", [1.0, 0.0, 0.0, 0.0]),
                        ("beta", [0.0, 1.0, 0.0, 0.0])])
    prefix = tmp_path / "emb"
    save_cache(cache, prefix, manifest={"embedding_model": "fake-model"})
    loaded = load_cache(prefix)
    assert loaded.model == "fake-model"
    assert loaded.matrix.dtype == np.float16
    assert loaded.matrix.shape == (2, 4)
    assert loaded.hashes == cache.hashes
    assert loaded.native_dim == 4
    manifest = json.loads((tmp_path / "emb.manifest.json").read_text(encoding="utf-8"))
    assert manifest["embedding_model"] == "fake-model"


def test_save_is_byte_stable(tmp_path):
    cache = make_cache([("alpha", [1.0, 0.0]), ("beta", [0.0, 1.0])])
    save_cache(cache, tmp_path / "a", manifest={"m": 1})
    save_cache(cache, tmp_path / "b", manifest={"m": 1})
    for ext in (".npy", ".json", ".manifest.json"):
        assert ((tmp_path / f"a{ext}").read_bytes()
                == (tmp_path / f"b{ext}").read_bytes())


def test_content_hash_tracks_content():
    a = make_cache([("alpha", [1.0, 0.0])])
    b = make_cache([("alpha", [1.0, 0.0])])
    c = make_cache([("alpha", [0.0, 1.0])])
    assert a.content_hash() == b.content_hash()
    assert a.content_hash() != c.content_hash()


# 4-dim toy space. axis 0 = "moon" direction, axis 1 = "sun", axis 2 = "octopus".
CORPUS = {
    "d1": "the moon orbits the earth",
    "d2": "the earth orbits the sun",
    "d3": "octopuses have three hearts",
}
# d3 keeps a small axis-1 component so truncation to dim=2 never yields a
# zero vector (which would NaN on renormalize; real 1536-dim caches can't hit this)
DOC_VECS = [("the moon orbits the earth", [1.0, 0.2, 0.0, 0.0]),
            ("the earth orbits the sun", [0.2, 1.0, 0.0, 0.0]),
            ("octopuses have three hearts", [0.0, 0.1, 1.0, 0.0])]
Q_MOON = "moon"
Q_VECS = [(Q_MOON, [1.0, 0.0, 0.0, 0.0])]


def full_cache():
    return make_cache(DOC_VECS + Q_VECS)


def test_dense_ranks_by_cosine():
    r = DenseRetriever(CORPUS, full_cache())
    assert r.name == "dense@4"
    assert r.retrieve(Q_MOON, k=3) == ["d1", "d2", "d3"]


def test_dense_tie_breaks_by_doc_id():
    # d1 and d2 get identical vectors -> identical scores -> id order
    cache = make_cache([("the moon orbits the earth", [1.0, 0.0]),
                        ("the earth orbits the sun", [1.0, 0.0]),
                        ("octopuses have three hearts", [0.0, 1.0]),
                        (Q_MOON, [1.0, 0.0])])
    r = DenseRetriever(CORPUS, cache)
    assert r.retrieve(Q_MOON, k=3) == ["d1", "d2", "d3"]


def test_rounding_stabilizes_sub_threshold_noise():
    cache = make_cache([("the moon orbits the earth", [1.0, 0.0]),
                        ("the earth orbits the sun", [1.0, 0.0]),
                        ("octopuses have three hearts", [0.0, 1.0]),
                        (Q_MOON, [1.0, 0.0])])
    r = DenseRetriever(CORPUS, cache)
    before = r.retrieve(Q_MOON, k=3)
    # simulate platform/BLAS noise below the 6-decimal rounding threshold:
    # bump d2's score-relevant component by 2e-7 (< 5e-7 half-ulp of round-6)
    r._docs[1, 0] += 2e-7
    assert r.retrieve(Q_MOON, k=3) == before


def test_dim_truncation_renormalizes_and_changes_fingerprint():
    full = DenseRetriever(CORPUS, full_cache())
    reduced = DenseRetriever(CORPUS, full_cache(), dim=2)
    assert reduced.name == "dense@2"
    assert reduced.fingerprint() != full.fingerprint()
    # truncated doc rows must be unit length again
    norms = np.linalg.norm(reduced._docs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)
    # and retrieval still works in the reduced space
    assert reduced.retrieve(Q_MOON, k=1) == ["d1"]


def test_dim_above_native_width_is_an_error():
    with pytest.raises(ValueError, match="native"):
        DenseRetriever(CORPUS, full_cache(), dim=99)


def test_cache_miss_without_embed_fn_names_the_text():
    cache = make_cache(DOC_VECS)  # query vector deliberately absent
    r = DenseRetriever(CORPUS, cache)
    with pytest.raises(KeyError, match="moon"):
        r.retrieve(Q_MOON, k=3)


def test_cache_miss_with_embed_fn_embeds_and_caches():
    calls = []

    def embed_fn(text):
        calls.append(text)
        return [1.0, 0.0, 0.0, 0.0]

    cache = make_cache(DOC_VECS)
    r = DenseRetriever(CORPUS, cache, embed_fn=embed_fn)
    assert r.retrieve(Q_MOON, k=1) == ["d1"]
    assert r.retrieve(Q_MOON, k=1) == ["d1"]
    assert calls == [Q_MOON]  # second call hit the in-memory cache


def test_fingerprint_is_stable_and_content_sensitive():
    a = DenseRetriever(CORPUS, full_cache())
    b = DenseRetriever(CORPUS, full_cache())
    assert a.fingerprint() == b.fingerprint()
    other = make_cache(
        [("the moon orbits the earth", [0.0, 1.0, 0.0, 0.0])] + DOC_VECS[1:] + Q_VECS)
    assert DenseRetriever(CORPUS, other).fingerprint() != a.fingerprint()
