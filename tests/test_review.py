from pathlib import Path

from retrieval_eval.dataset import load_golden_set
from retrieval_eval.review import label_candidates, review_candidates

FIXTURES = Path(__file__).parent / "fixtures"


def examples():
    return load_golden_set(FIXTURES / "mini_golden.jsonl")


CONFUSER = {"kind": "confuser", "query_id": "q3", "query": "what causes tides on earth",
            "doc_id": "d1", "snippet": "the moon orbits the earth"}
QUESTION = {"kind": "question", "query_id": "llm-d3", "query": "which planet is fourth from the sun",
            "query_type": "factoid", "gold_doc_id": "d3", "created_by": "claude-sonnet-5"}


def scripted(answers):
    it = iter(answers)
    return lambda prompt: next(it)


def test_approved_confuser_is_added_with_review_stamp():
    result = review_candidates([CONFUSER], examples(), reviewer="shawn",
                               today="2026-07-12", ask=scripted(["y"]),
                               say=lambda *a: None)
    q3 = next(e for e in result if e.query_id == "q3")
    assert "d1" in q3.confusers
    assert q3.provenance.reviewed_by == "shawn"
    assert q3.provenance.reviewed_at == "2026-07-12"


def test_rejected_candidate_changes_nothing():
    before = examples()
    result = review_candidates([CONFUSER], before, reviewer="shawn",
                               today="2026-07-12", ask=scripted(["n"]),
                               say=lambda *a: None)
    assert sorted(result, key=lambda e: e.query_id) == before


def test_approved_question_becomes_new_example():
    result = review_candidates([QUESTION], examples(), reviewer="shawn",
                               today="2026-07-12", ask=scripted(["y"]),
                               say=lambda *a: None)
    new = next(e for e in result if e.query_id == "llm-d3")
    assert new.gold == {"d3": 1}
    assert new.provenance.source == "llm"
    assert new.provenance.created_by == "claude-sonnet-5"
    assert new.provenance.reviewed_by == "shawn"


def test_quit_stops_early():
    result = review_candidates([CONFUSER, QUESTION], examples(), reviewer="shawn",
                               today="2026-07-12", ask=scripted(["q"]),
                               say=lambda *a: None)
    assert sorted(result, key=lambda e: e.query_id) == examples()


LABEL = {"kind": "label", "query_id": "q1",
         "note": "gold doc is about orbits, query asks about octopus hearts"}


def test_approved_label_candidate_drops_the_example():
    result = review_candidates([LABEL], examples(), reviewer="shawn",
                               today="2026-07-13", ask=scripted(["y"]),
                               say=lambda *a: None)
    assert "q1" not in {e.query_id for e in result}


def test_rejected_label_candidate_keeps_the_example():
    before = examples()
    result = review_candidates([LABEL], before, reviewer="shawn",
                               today="2026-07-13", ask=scripted(["n"]),
                               say=lambda *a: None)
    assert sorted(result, key=lambda e: e.query_id) == before


def test_label_review_shows_query_and_note(capsys):
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        return "n"

    review_candidates([LABEL], examples(), reviewer="shawn",
                      today="2026-07-13", ask=ask, say=print)
    out = capsys.readouterr().out
    assert "octopus hearts" in out          # the audit note is shown
    assert "drop" in prompts[0].lower()     # the question names the action


def test_label_candidates_filters_suspect_verdicts():
    verdicts = [
        {"query_id": "q1", "gold_label_suspect": True, "retrieval_defensible": False,
         "note": "gold looks unrelated", "auditor": "m", "gold_rank": None},
        {"query_id": "q2", "gold_label_suspect": False, "retrieval_defensible": True,
         "note": "clean", "auditor": "m", "gold_rank": 7.0},
    ]
    cands = label_candidates(verdicts)
    assert cands == [{"kind": "label", "query_id": "q1",
                      "note": "gold looks unrelated"}]
