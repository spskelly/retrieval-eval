"""golden-set schema, jsonl io, corpus io, hashing."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

VALID_SOURCES = {"benchmark", "llm", "human"}


@dataclass(frozen=True)
class Provenance:
    source: str                     # one of VALID_SOURCES
    created_by: str                 # e.g. "beir:scifact", a model id, or a username
    reviewed_by: str | None = None
    reviewed_at: str | None = None  # iso 8601 date


@dataclass(frozen=True)
class GoldenExample:
    query_id: str
    query: str
    gold: dict[str, int]            # doc_id -> relevance grade, every grade >= 1
    provenance: Provenance
    confusers: tuple[str, ...] = ()
    query_type: str = "untyped"


def validate_example(ex: GoldenExample) -> None:
    if not ex.query_id or not ex.query:
        raise ValueError(f"{ex.query_id!r}: query_id and query are required")
    if not ex.gold:
        raise ValueError(f"{ex.query_id}: at least one gold doc required")
    if any(grade < 1 for grade in ex.gold.values()):
        raise ValueError(f"{ex.query_id}: relevance grades must be >= 1")
    overlap = set(ex.confusers) & set(ex.gold)
    if overlap:
        raise ValueError(f"{ex.query_id}: confusers overlap gold: {sorted(overlap)}")
    if ex.provenance.source not in VALID_SOURCES:
        raise ValueError(f"{ex.query_id}: unknown provenance source {ex.provenance.source!r}")


def load_golden_set(path: Path) -> list[GoldenExample]:
    examples: list[GoldenExample] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            ex = GoldenExample(
                query_id=raw["query_id"],
                query=raw["query"],
                gold=raw["gold"],
                provenance=Provenance(**raw["provenance"]),
                confusers=tuple(raw.get("confusers", [])),
                query_type=raw.get("query_type", "untyped"),
            )
            validate_example(ex)
            if ex.query_id in seen:
                raise ValueError(f"duplicate query_id {ex.query_id}")
            seen.add(ex.query_id)
            examples.append(ex)
    return examples


def save_golden_set(examples: list[GoldenExample], path: Path) -> None:
    # sorted by query_id so the file diffs cleanly in git
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for ex in sorted(examples, key=lambda e: e.query_id):
            f.write(json.dumps(asdict(ex), sort_keys=True) + "\n")


def dataset_sha(examples: list[GoldenExample]) -> str:
    canonical = json.dumps(
        [asdict(ex) for ex in sorted(examples, key=lambda e: e.query_id)],
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_corpus(path: Path) -> dict[str, str]:
    corpus: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            corpus[raw["doc_id"]] = raw["text"]
    return corpus


def save_corpus(corpus: dict[str, str], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for doc_id in sorted(corpus):
            f.write(json.dumps({"doc_id": doc_id, "text": corpus[doc_id]}) + "\n")
