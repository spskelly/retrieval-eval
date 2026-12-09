"""llm audit pass. reads a completed run and flags things a human should
re-check: suspect gold labels and misses that are actually defensible.
it never modifies scores, runs, or golden sets."""
from __future__ import annotations

import json
from typing import Callable

from retrieval_eval.dataset import GoldenExample
from retrieval_eval.llm import extract_json

AUDIT_PROMPT = """you are auditing one result from a retrieval evaluation.
you do not score anything; you flag issues for a human to re-check.

query: {query}

gold document ({gold_id}), which the eval says should have ranked first:
{gold_text}

top retrieved document ({top_id}), which actually ranked first:
{top_text}

reply with json only:
{{"gold_label_suspect": true or false, "retrieval_defensible": true or false, "note": "one short sentence"}}
"""


def find_suspects(run: dict, rank_threshold: int = 5) -> list[dict]:
    suspects = []
    for row in run["per_query"]:
        rank = row["metrics"]["gold_rank"]
        if rank is None or rank > rank_threshold:
            suspects.append(row)
    return suspects


def audit_run(run: dict, examples: list[GoldenExample], corpus: dict[str, str],
              complete: Callable[[str], str], model: str,
              rank_threshold: int = 5) -> list[dict]:
    by_id = {e.query_id: e for e in examples}
    verdicts = []
    for row in find_suspects(run, rank_threshold):
        ex = by_id[row["query_id"]]
        # highest-graded gold doc, tie-broken by id for determinism
        gold_id = max(ex.gold, key=lambda d: (ex.gold[d], d))
        top_id = row["ranking"][0]
        raw = complete(AUDIT_PROMPT.format(
            query=ex.query,
            gold_id=gold_id, gold_text=corpus[gold_id][:1500],
            top_id=top_id, top_text=corpus[top_id][:1500]))
        parsed = json.loads(extract_json(raw))
        verdicts.append({
            "query_id": row["query_id"],
            "gold_rank": row["metrics"]["gold_rank"],
            "gold_label_suspect": parsed.get("gold_label_suspect"),
            "retrieval_defensible": parsed.get("retrieval_defensible"),
            "note": parsed.get("note", ""),
            "auditor": model,
        })
    return verdicts
