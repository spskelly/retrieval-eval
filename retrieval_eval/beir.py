"""download and convert beir-format benchmarks (scifact for v1)."""
from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path

from retrieval_eval.dataset import GoldenExample, Provenance

SCIFACT_URL = ("https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/"
               "datasets/scifact.zip")


def fetch(url: str, dest_dir: Path) -> Path:
    # download and extract once; reuse the cached extraction afterwards
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = url.rsplit("/", 1)[-1].removesuffix(".zip")
    extracted = dest_dir / name
    if extracted.exists():
        return extracted
    zip_path = dest_dir / f"{name}.zip"
    if not zip_path.exists():
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest_dir)
    return extracted


def convert_beir(beir_dir: Path, split: str = "test") -> tuple[dict[str, str], list[GoldenExample]]:
    corpus: dict[str, str] = {}
    with open(beir_dir / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            corpus[raw["_id"]] = (raw.get("title", "") + " " + raw["text"]).strip()

    queries: dict[str, str] = {}
    with open(beir_dir / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            queries[raw["_id"]] = raw["text"]

    gold: dict[str, dict[str, int]] = {}
    with open(beir_dir / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        next(f)  # header row
        for line in f:
            qid, did, score = line.strip().split("\t")
            if int(score) >= 1:
                gold.setdefault(qid, {})[did] = int(score)

    prov = Provenance(source="benchmark", created_by=f"beir:{beir_dir.name}")
    examples = [
        GoldenExample(query_id=qid, query=queries[qid], gold=g,
                      provenance=prov, query_type="benchmark")
        for qid, g in sorted(gold.items())
    ]
    return corpus, examples
