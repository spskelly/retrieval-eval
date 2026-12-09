"""llm-assisted question generation. output is candidates only; nothing
enters the golden set until the review queue approves it."""
from __future__ import annotations

import json
import random
from typing import Callable

from retrieval_eval.llm import extract_json

GENQ_PROMPT = """you are helping build a retrieval evaluation golden set.
read the document below and write one natural question that this document
answers directly. the question must be answerable from this document alone.

reply with json only:
{{"query": "the question", "query_type": "factoid" or "synthesis" or "ambiguous"}}

document ({doc_id}):
{text}
"""


def generate_questions(corpus: dict[str, str], n: int, seed: int,
                       complete: Callable[[str], str], model: str) -> list[dict]:
    rng = random.Random(seed)
    doc_ids = sorted(corpus)
    picked = sorted(rng.sample(doc_ids, min(n, len(doc_ids))))
    candidates = []
    for doc_id in picked:
        raw = complete(GENQ_PROMPT.format(doc_id=doc_id,
                                          text=corpus[doc_id][:2000]))
        parsed = json.loads(extract_json(raw))
        candidates.append({
            "kind": "question",
            "query_id": f"llm-{doc_id}",
            "query": parsed["query"],
            "query_type": parsed["query_type"],
            "gold_doc_id": doc_id,
            "created_by": model,
        })
    return candidates
