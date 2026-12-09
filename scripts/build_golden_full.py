"""Build golden-full.jsonl: BEIR SciFact test (300) + train (809) queries.

Both splits carry the same expert qrels; test stays separately reportable in
golden.jsonl for comparability with published BEIR numbers.

Usage: python scripts/build_golden_full.py
"""
from pathlib import Path

from retrieval_eval.beir import convert_beir
from retrieval_eval.dataset import load_golden_set, save_golden_set

RAW = Path("data/scifact/raw/scifact")
TEST = Path("data/scifact/golden.jsonl")
OUT = Path("data/scifact/golden-full.jsonl")


def main():
    test = load_golden_set(TEST)
    _, train = convert_beir(RAW, split="train")
    test_ids = {ex.query_id for ex in test}
    overlap = test_ids & {ex.query_id for ex in train}
    assert not overlap, f"query_id overlap between splits: {sorted(overlap)[:5]}"
    merged = sorted(test + train, key=lambda ex: ex.query_id)
    assert len(merged) == len(test) + len(train)
    save_golden_set(merged, OUT)
    print(f"wrote {OUT}: {len(test)} test + {len(train)} train = {len(merged)}")


if __name__ == "__main__":
    main()
