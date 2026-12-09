from retrieval_eval.retriever import BM25Retriever, HybridRetriever, tokenize

CORPUS = {
    "d1": "the moon orbits the earth every 27 days",
    "d2": "the earth orbits the sun once a year",
    "d3": "octopuses have three hearts and blue blood",
}


def test_tokenize_lowercases_and_splits():
    assert tokenize("The Moon, 27 days!") == ["the", "moon", "27", "days"]


def test_retrieve_returns_relevant_doc_first():
    r = BM25Retriever(CORPUS)
    ranking = r.retrieve("how many hearts does an octopus have", k=3)
    assert ranking[0] == "d3"
    assert len(ranking) == 3


def test_retrieve_is_deterministic_across_instances():
    a, b = BM25Retriever(CORPUS), BM25Retriever(CORPUS)
    for query in ["moon orbit", "sun", "blue blood"]:
        assert a.retrieve(query, k=3) == b.retrieve(query, k=3)


def test_fingerprint_changes_with_corpus():
    a = BM25Retriever(CORPUS)
    b = BM25Retriever({**CORPUS, "d4": "mars is the fourth planet"})
    assert a.fingerprint() == BM25Retriever(CORPUS).fingerprint()
    assert a.fingerprint() != b.fingerprint()


def test_k_larger_than_corpus_is_safe():
    r = BM25Retriever(CORPUS)
    assert len(r.retrieve("moon", k=50)) == 3


class StubRetriever:
    def __init__(self, name, ranking):
        self.name = name
        self._ranking = ranking

    def retrieve(self, query, k):
        return self._ranking[:k]

    def fingerprint(self):
        return "stub-" + self.name


def test_hybrid_rrf_math_by_hand():
    # rrf_k=60, 1-based ranks:
    #   a: 1/61                          = 0.016393...
    #   b: 1/62 + 1/61                   = 0.032524...
    #   c: 1/63 + 1/62                   = 0.032002...
    #   d: 1/63                          = 0.015873...
    h = HybridRetriever(StubRetriever("x", ["a", "b", "c"]),
                        StubRetriever("y", ["b", "c", "d"]))
    assert h.name == "hybrid"
    assert h.retrieve("q", k=4) == ["b", "c", "a", "d"]


def test_hybrid_tie_breaks_by_doc_id():
    # each doc appears once at rank 1 -> equal fused scores -> id order
    h = HybridRetriever(StubRetriever("x", ["z"]), StubRetriever("y", ["a"]))
    assert h.retrieve("q", k=2) == ["a", "z"]


def test_bm25_params_change_name_and_fingerprint():
    default = BM25Retriever(CORPUS)
    tuned = BM25Retriever(CORPUS, k1=1.2, b=0.6)
    assert default.name == "bm25"
    assert tuned.name == "bm25@k1=1.2,b=0.6"
    assert tuned.fingerprint() != default.fingerprint()
    assert BM25Retriever(CORPUS, k1=1.2, b=0.6).fingerprint() == tuned.fingerprint()


def test_hybrid_dense_weight_shifts_the_fusion():
    # w=0.75 on the dense arm: b gets 0.75/61, a gets 0.25/61 -> b first
    h = HybridRetriever(StubRetriever("x", ["a"]), StubRetriever("y", ["b"]),
                        dense_weight=0.75)
    assert h.retrieve("q", k=2) == ["b", "a"]
    assert h.name == "hybrid@w0.75"
    # default weight keeps today's behavior and name
    default = HybridRetriever(StubRetriever("x", ["a"]), StubRetriever("y", ["b"]))
    assert default.name == "hybrid"
    assert default.retrieve("q", k=2) == ["a", "b"]  # equal weights, id tie-break


def test_hybrid_weight_folds_into_fingerprint():
    x, y = StubRetriever("x", ["a"]), StubRetriever("y", ["a"])
    assert (HybridRetriever(x, y, dense_weight=0.7).fingerprint()
            != HybridRetriever(x, y).fingerprint())


def test_hybrid_fingerprint_folds_children_and_params():
    x, y = StubRetriever("x", ["a"]), StubRetriever("y", ["a"])
    base = HybridRetriever(x, y).fingerprint()
    assert HybridRetriever(x, y).fingerprint() == base
    assert HybridRetriever(x, y, rrf_k=10).fingerprint() != base
    assert HybridRetriever(x, y, fusion_depth=5).fingerprint() != base
    assert HybridRetriever(y, x).fingerprint() != base
