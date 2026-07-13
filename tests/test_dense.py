import json

import numpy as np

from evalharness.dense import EmbeddingCache, load_cache, save_cache, text_sha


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
