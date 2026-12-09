"""human review queue. nothing enters the golden set without a person
approving it; provenance records who and when."""
from __future__ import annotations

from dataclasses import replace

from retrieval_eval.dataset import GoldenExample, Provenance, validate_example


def label_candidates(verdicts: list[dict]) -> list[dict]:
    """audit verdicts -> review candidates for the suspect gold labels only.
    approving one DROPS the example; gold is never re-pointed at what the
    retriever returned, because that would let the system under test define
    truth."""
    return [{"kind": "label", "query_id": v["query_id"], "note": v["note"]}
            for v in verdicts if v.get("gold_label_suspect")]


def review_candidates(candidates: list[dict], examples: list[GoldenExample],
                      reviewer: str, today: str,
                      ask=input, say=print) -> list[GoldenExample]:
    by_id = {e.query_id: e for e in examples}
    for i, c in enumerate(candidates, 1):
        if c["kind"] == "confuser":
            say(f"[{i}/{len(candidates)}] confuser for {c['query_id']}: {c['query']}")
            say(f"  candidate doc {c['doc_id']}: {c['snippet']}")
        elif c["kind"] == "label":
            ex = by_id[c["query_id"]]
            say(f"[{i}/{len(candidates)}] suspect gold label on {c['query_id']}: {ex.query}")
            say(f"  gold: {sorted(ex.gold)}  audit note: {c['note']}")
        else:
            say(f"[{i}/{len(candidates)}] generated question for doc {c['gold_doc_id']}:")
            say(f"  {c['query']}  (type: {c['query_type']})")
        prompt = ("drop this example? [y/n/q] " if c["kind"] == "label"
                  else "approve? [y/n/q] ")
        answer = ask(prompt).strip().lower()
        if answer == "q":
            break
        if answer != "y":
            continue
        if c["kind"] == "label":
            del by_id[c["query_id"]]
        elif c["kind"] == "confuser":
            ex = by_id[c["query_id"]]
            by_id[c["query_id"]] = replace(
                ex,
                confusers=ex.confusers + (c["doc_id"],),
                provenance=replace(ex.provenance, reviewed_by=reviewer,
                                   reviewed_at=today),
            )
        else:
            new = GoldenExample(
                query_id=c["query_id"],
                query=c["query"],
                gold={c["gold_doc_id"]: 1},
                provenance=Provenance(source="llm", created_by=c["created_by"],
                                      reviewed_by=reviewer, reviewed_at=today),
                query_type=c["query_type"],
            )
            validate_example(new)
            by_id[new.query_id] = new
    return list(by_id.values())
