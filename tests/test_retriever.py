from evalharness.retriever import BM25Retriever, tokenize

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
