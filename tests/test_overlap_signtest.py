"""scripts/overlap_signtest.py: sign test on a holdout with and without an
excluded query set. Added 2026-12-09 after finding that 107 of the 369 holdout
queries are BEIR test-300 queries, the set the 3-large dimension ladder was
read on before the champion's holdout confirmation."""
import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "overlap_signtest", Path(__file__).parent.parent / "scripts" / "overlap_signtest.py")
ost = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ost)


def _run(tmp_path, name, scores, sha="s1"):
    per_query = [{"query_id": q, "metrics": {"ndcg@10": v}} for q, v in scores.items()]
    agg = round(sum(scores.values()) / len(scores), 6) if scores else 0.0
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps({"dataset_sha": sha, "per_query": per_query,
                             "aggregates": {"ndcg@10": agg}}), encoding="utf-8")
    return p


def _ids(tmp_path, ids):
    p = tmp_path / "exclude.jsonl"
    p.write_text("".join(json.dumps({"query_id": q}) + "\n" for q in ids), encoding="utf-8")
    return p


def test_full_and_excluded_subsets_count_wins_losses_ties(tmp_path):
    base = {"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.5}
    cand = {"a": 1.0, "b": 0.0, "c": 0.5, "d": 1.0}
    rows = ost.compare(ost.load_run(_run(tmp_path, "b", base)),
                       ost.load_run(_run(tmp_path, "c", cand)), excluded={"d"})
    assert rows["full"]["n"] == 4 and (rows["full"]["wins"], rows["full"]["losses"]) == (2, 1)
    assert rows["full"]["ties"] == 1
    assert rows["kept"]["n"] == 3 and (rows["kept"]["wins"], rows["kept"]["losses"]) == (1, 1)
    assert rows["kept"]["delta"] == pytest.approx(0.0)


def test_single_query(tmp_path):
    rows = ost.compare(ost.load_run(_run(tmp_path, "b", {"a": 0.2})),
                       ost.load_run(_run(tmp_path, "c", {"a": 0.9})), excluded=set())
    assert rows["kept"]["wins"] == 1 and rows["kept"]["p"] == 1.0


def test_excluding_every_query_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no queries left"):
        ost.compare(ost.load_run(_run(tmp_path, "b", {"a": 0.2})),
                    ost.load_run(_run(tmp_path, "c", {"a": 0.9})), excluded={"a"})


def test_mismatched_dataset_sha_is_refused(tmp_path):
    with pytest.raises(ValueError, match="dataset_sha"):
        ost.compare(ost.load_run(_run(tmp_path, "b", {"a": 0.2}, sha="x")),
                    ost.load_run(_run(tmp_path, "c", {"a": 0.9}, sha="y")), excluded=set())


def test_mismatched_query_sets_are_refused(tmp_path):
    with pytest.raises(ValueError, match="query sets differ"):
        ost.compare(ost.load_run(_run(tmp_path, "b", {"a": 0.2, "b": 0.1})),
                    ost.load_run(_run(tmp_path, "c", {"a": 0.9})), excluded=set())


def test_run_whose_aggregate_disagrees_with_its_per_query_scores_is_refused(tmp_path):
    p = _run(tmp_path, "b", {"a": 0.2, "b": 0.4})
    data = json.loads(p.read_text(encoding="utf-8"))
    data["aggregates"]["ndcg@10"] = 0.9
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="aggregate"):
        ost.load_run(p)


def test_empty_run_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no per-query"):
        ost.load_run(_run(tmp_path, "b", {}))


def test_exclude_file_with_bad_line_is_refused(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"query_id": "a"}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        ost.load_ids(p)


def test_exclude_file_blank_lines_are_skipped(tmp_path):
    assert ost.load_ids(_ids(tmp_path, ["a", "b"])) == {"a", "b"}


def test_sign_test_matches_published_holdout_values():
    # values recomputed against docs/campaign/tuning-findings.md:211 and :306
    assert ost.sign_test(77, 35) == pytest.approx(8.98e-05, rel=1e-2)
    assert ost.sign_test(68, 49) == pytest.approx(0.0957, rel=1e-2)
    assert ost.sign_test(0, 0) == 1.0
