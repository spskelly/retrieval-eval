"""cross-encoder reranking over a committed score cache.

same shape as the embedding cache: a one-time local scoring step (the only
torch consumer, [rerank] extra) writes content-addressed pair scores; eval
time reads the cache and never touches a model. see docs/reranker-design.md.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from retrieval_eval.dense import text_sha
from retrieval_eval.retriever import Retriever


def pair_key(query: str, doc: str) -> str:
    return f"{text_sha(query)}:{text_sha(doc)}"


def _paths(prefix: Path) -> tuple[Path, Path]:
    return (prefix.parent / (prefix.name + ".json"),
            prefix.parent / (prefix.name + ".manifest.json"))


@dataclass
class RerankCache:
    model: str
    scores: dict[str, float]   # pair_key -> score, rounded to 6 decimals
    revision: str | None = None

    def content_hash(self) -> str:
        return hashlib.sha256(json.dumps(
            {"model": self.model, "revision": self.revision,
             "scores": self.scores}, sort_keys=True).encode()).hexdigest()


def save_rerank_cache(cache: RerankCache, prefix: Path, manifest: dict) -> None:
    body, man = _paths(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    body.write_text(json.dumps(
        {"model": cache.model, "revision": cache.revision,
         "scores": cache.scores}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    man.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8", newline="\n")


def load_rerank_cache(prefix: Path) -> RerankCache:
    body, _ = _paths(prefix)
    meta = json.loads(body.read_text(encoding="utf-8"))
    return RerankCache(model=meta["model"], revision=meta.get("revision"),
                       scores=meta["scores"])


def build_rerank_cache(pairs: list[tuple[str, str]],
                       score_fn: Callable[[list[tuple[str, str]]], list[float]],
                       model: str, revision: str | None = None,
                       batch_size: int = 32,
                       progress: Callable[[int, int], None] | None = None,
                       existing: RerankCache | None = None) -> RerankCache:
    # content-hash dedupe + incremental extension, mirroring embed.build_cache:
    # already-scored pairs are never re-scored (scoring is not bit-stable),
    # so committed caches only ever grow.
    if existing is not None and existing.model != model:
        raise ValueError(
            f"existing cache was scored with model {existing.model!r}, "
            f"refusing to extend with {model!r}; use a different --out")
    scores = dict(existing.scores) if existing else {}
    todo: list[tuple[str, str]] = []
    seen: set[str] = set(scores)
    for q, d in pairs:
        key = pair_key(q, d)
        if key not in seen:
            seen.add(key)
            todo.append((q, d))
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        for (q, d), s in zip(batch, score_fn(batch)):
            scores[pair_key(q, d)] = round(float(s), 6)
        if progress:
            progress(min(start + batch_size, len(todo)), len(todo))
    return RerankCache(model=model, revision=revision, scores=scores)


def _score_with_backoff(predict: Callable[..., list],
                        pairs: list[tuple[str, str]],
                        state: dict,
                        cleanup: Callable[[], None] | None = None) -> list[float]:
    """call predict, halving state["batch_size"] on CUDA OOM until it fits.

    the reduction sticks in state so later calls start at the size that
    worked; cleanup (torch.cuda.empty_cache in production) runs between
    retries to release the fragmented allocator pool. matched by message,
    not torch type, so this stays testable without the [rerank] extra.
    batch-size changes can wiggle float last bits; the cache's 6-decimal
    rounding is the determinism boundary.
    """
    while True:
        try:
            return [float(s)
                    for s in predict(pairs, batch_size=state["batch_size"])]
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or state["batch_size"] <= 1:
                raise
            state["batch_size"] //= 2
            if cleanup is not None:
                cleanup()
            print(f"cuda oom: retrying at batch size {state['batch_size']}",
                  flush=True)


def crossencoder_score_fn(model: str, revision: str | None = None,
                          batch_size: int = 32, fp16: bool = False,
                          ) -> Callable[[list[tuple[str, str]]], list[float]]:
    # lazy: [rerank] extra, never an eval-time import
    from sentence_transformers import CrossEncoder

    model_kwargs = {}
    if fp16:
        import torch
        model_kwargs["torch_dtype"] = torch.float16
    ce = CrossEncoder(model, revision=revision, model_kwargs=model_kwargs)
    state = {"batch_size": batch_size}

    def _empty_cuda_cache() -> None:
        import torch
        torch.cuda.empty_cache()

    def score(pairs: list[tuple[str, str]]) -> list[float]:
        return _score_with_backoff(ce.predict, pairs, state,
                                   cleanup=_empty_cuda_cache)

    return score


class RerankedRetriever:
    """rerank the base retriever's top_n by cached cross-encoder score.
    ids beyond top_n keep their base order. cache-miss is a hard error:
    eval time never scores.

    alpha blends the two orderings rank-wise (rrf over base rank and
    cross-encoder rank, constant 60): 1.0 = pure rerank (replace), 0.0 = pure
    base order. rank-based rather than score-based so cross-encoder logits
    never have to share a scale with cosine similarities."""

    def __init__(self, base: Retriever, corpus: dict[str, str],
                 cache: RerankCache, top_n: int = 50, alpha: float = 1.0):
        short = cache.model.rsplit("/", 1)[-1]
        a = "" if alpha == 1.0 else f",a{alpha:g}"
        self.name = f"rerank@{short}({base.name},top{top_n}{a})"
        self._base = base
        self._corpus = corpus
        self._cache = cache
        self._top_n = top_n
        self._alpha = alpha

    def _score(self, query_sha: str, doc_id: str) -> float:
        key = f"{query_sha}:{text_sha(self._corpus[doc_id])}"
        if key not in self._cache.scores:
            raise KeyError(
                f"no cached rerank score for pair (query sha {query_sha[:12]}, "
                f"doc {doc_id}); run `retrieval-eval rerank-score` with the same "
                "base retriever and top-n to extend the cache")
        return self._cache.scores[key]

    def retrieve(self, query: str, k: int) -> list[str]:
        ids = self._base.retrieve(query, max(k, self._top_n))
        head, tail = ids[:self._top_n], ids[self._top_n:]
        qsha = text_sha(query)
        # stable sorts throughout: ties keep base order, already deterministic
        by_ce = sorted(head, key=lambda d: -self._score(qsha, d))
        ce_rank = {d: r for r, d in enumerate(by_ce, start=1)}
        base_rank = {d: r for r, d in enumerate(head, start=1)}
        a = self._alpha
        head = sorted(head, key=lambda d: -(a / (60 + ce_rank[d])
                                            + (1 - a) / (60 + base_rank[d])))
        return (head + tail)[:k]

    def fingerprint(self) -> str:
        cfg = {
            "class": "RerankedRetriever", "base": self._base.fingerprint(),
            "model": self._cache.model, "revision": self._cache.revision,
            "cache": self._cache.content_hash(), "top_n": self._top_n,
        }
        if self._alpha != 1.0:  # absent at 1.0 so pre-blend runs stay reproducible
            cfg["alpha"] = self._alpha
        return hashlib.sha256(json.dumps(
            cfg, sort_keys=True).encode()).hexdigest()
