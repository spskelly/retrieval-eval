"""regenerate mini_embeddings.* deterministically. no api, no randomness.

vectors are a hashed bag-of-tokens at width 32, so dense rankings on the mini
corpus are lexical-ish and sensible rather than random. run from repo root:
    .venv/Scripts/python.exe tests/fixtures/make_mini_embeddings.py
"""
import hashlib
import re
from pathlib import Path

from retrieval_eval.dataset import dataset_sha, load_corpus, load_golden_set
from retrieval_eval.dense import save_cache
from retrieval_eval.embed import build_cache

DIM = 32
FIXTURES = Path(__file__).parent


def fake_embed(texts):
    out = []
    for t in texts:
        # 0.01 floor so any --dim truncation stays nonzero (no NaN on renormalize)
        v = [0.01] * DIM
        for tok in re.findall(r"[a-z0-9]+", t.lower()):
            v[int(hashlib.sha256(tok.encode()).hexdigest(), 16) % DIM] += 1.0
        out.append(v)
    return out


def main():
    corpus = load_corpus(FIXTURES / "mini_corpus.jsonl")
    examples = load_golden_set(FIXTURES / "mini_golden.jsonl")
    texts = ([corpus[i] for i in sorted(corpus)]
             + [ex.query for ex in sorted(examples, key=lambda e: e.query_id)])
    cache = build_cache(texts, fake_embed, model="fake-bag-of-tokens-32")
    save_cache(cache, FIXTURES / "mini_embeddings", manifest={
        "embedding_model": "fake-bag-of-tokens-32", "provider": "none",
        "native_dim": DIM, "n_docs": len(corpus), "n_queries": len(examples),
        "source": "tests/fixtures/mini_corpus.jsonl",
        "dataset_sha": dataset_sha(examples),
        "embedded_on": "2026-07-13",
    })
    print(f"wrote {FIXTURES / 'mini_embeddings'}.* ({cache.matrix.shape})")


if __name__ == "__main__":
    main()
