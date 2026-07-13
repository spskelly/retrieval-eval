"""human review queue. nothing enters the golden set without a person
approving it; provenance records who and when."""
from __future__ import annotations

from dataclasses import replace

from evalharness.dataset import GoldenExample, Provenance, validate_example


def review_candidates(candidates: list[dict], examples: list[GoldenExample],
                      reviewer: str, today: str,
                      ask=input, say=print) -> list[GoldenExample]:
    by_id = {e.query_id: e for e in examples}
    for i, c in enumerate(candidates, 1):
        if c["kind"] == "confuser":
            say(f"[{i}/{len(candidates)}] confuser for {c['query_id']}: {c['query']}")
            say(f"  candidate doc {c['doc_id']}: {c['snippet']}")
        else:
            say(f"[{i}/{len(candidates)}] generated question for doc {c['gold_doc_id']}:")
            say(f"  {c['query']}  (type: {c['query_type']})")
        answer = ask("approve? [y/n/q] ").strip().lower()
        if answer == "q":
            break
        if answer != "y":
            continue
        if c["kind"] == "confuser":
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
