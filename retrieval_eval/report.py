"""self-contained html report derived from the run json. stdlib only."""
from __future__ import annotations

from html import escape

from retrieval_eval.metrics import LOWER_IS_BETTER

CSS = """
body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 70rem;
       padding: 0 1rem; color: #1a1a1a; }
table { border-collapse: collapse; margin: 1rem 0; width: 100%; }
th, td { border: 1px solid #ccc; padding: 0.35rem 0.6rem; text-align: left;
         font-variant-numeric: tabular-nums; }
th { background: #f2f2f2; }
.regression { background: #fde8e8; font-weight: 600; }
.improvement { background: #e8f5e9; }
.best { background: #e8f5e9; font-weight: 600; }
caption { text-align: left; font-weight: 600; padding: 0.3rem 0; }
.meta { color: #555; font-size: 0.9rem; }
"""


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.4f}"


def _delta_class(name: str, delta) -> str:
    if delta is None or delta == 0:
        return ""
    worse = (delta > 0) if name in LOWER_IS_BETTER else (delta < 0)
    return "regression" if worse else "improvement"


def _agg_table(caption: str, aggregates: dict, diff: dict | None) -> str:
    rows = []
    for name in sorted(aggregates):
        cells = f"<td>{escape(name)}</td><td>{_fmt(aggregates[name])}</td>"
        if diff is not None:
            m = diff["metrics"].get(name, {})
            delta = m.get("delta")
            cls = _delta_class(name, delta)
            cells += (f"<td>{_fmt(m.get('baseline'))}</td>"
                      f"<td class=\"{cls}\">{_fmt(delta)}</td>")
        rows.append(f"<tr>{cells}</tr>")
    head = "<th>metric</th><th>value</th>"
    if diff is not None:
        head += "<th>baseline</th><th>delta</th>"
    return (f"<table><caption>{escape(caption)}</caption>"
            f"<tr>{head}</tr>{''.join(rows)}</table>")


def render_report(run: dict, diff: dict | None = None) -> str:
    parts = [
        "<!doctype html><html><head><meta charset=\"utf-8\">",
        f"<title>eval report: {escape(run['retriever'])}</title>",
        f"<style>{CSS}</style></head><body>",
        f"<h1>retrieval eval report</h1>",
        f"<p class=\"meta\">retriever: {escape(run['retriever'])} | "
        f"k: {escape(str(run['k']))} | queries: {escape(str(run['n_queries']))} | "
        f"fingerprint: {escape(run['fingerprint'][:12])} | "
        f"dataset: {escape(run['dataset_sha'][:12])}</p>",
        _agg_table("overall", run["aggregates"], diff),
        "<h2>by query type</h2>",
    ]
    for qtype in sorted(run["by_query_type"]):
        parts.append(_agg_table(qtype, run["by_query_type"][qtype], None))

    parts.append("<h2>per query</h2><table>"
                 "<tr><th>query id</th><th>type</th><th>gold rank</th>"
                 "<th>mrr</th><th>confusers above gold</th></tr>")
    # worst first so problems are at the top
    def sort_key(row):
        gr = row["metrics"]["gold_rank"]
        return (gr is not None, -(gr or 0))
    for row in sorted(run["per_query"], key=sort_key):
        m = row["metrics"]
        missed = m["gold_rank"] is None
        cls = " class=\"regression\"" if missed else ""
        parts.append(
            f"<tr{cls}><td>{escape(row['query_id'])}</td>"
            f"<td>{escape(row['query_type'])}</td>"
            f"<td>{'missing' if missed else _fmt(m['gold_rank'])}</td>"
            f"<td>{_fmt(m['mrr'])}</td>"
            f"<td>{_fmt(m['confusers_above_gold'])}</td></tr>")
    parts.append("</table></body></html>")
    return "".join(parts)


def _compare_table(caption: str, aggs: list[dict], labels: list[str]) -> str:
    names = sorted({n for a in aggs for n in a})
    rows = []
    for name in names:
        values = [a.get(name) for a in aggs]
        present = [v for v in values if v is not None]
        best = None
        if present:
            best = min(present) if name in LOWER_IS_BETTER else max(present)
        cells = "".join(
            f"<td class=\"best\">{_fmt(v)}</td>"
            if v is not None and v == best else f"<td>{_fmt(v)}</td>"
            for v in values)
        rows.append(f"<tr><td>{escape(name)}</td>{cells}</tr>")
    head = ("<th>metric</th>"
            + "".join(f"<th>{escape(label)}</th>" for label in labels))
    return (f"<table><caption>{escape(caption)}</caption>"
            f"<tr>{head}</tr>{''.join(rows)}</table>")


def render_comparison(runs: list[dict]) -> str:
    labels = [r["retriever"] for r in runs]
    parts = [
        "<!doctype html><html><head><meta charset=\"utf-8\">",
        "<title>retriever comparison</title>",
        f"<style>{CSS}</style></head><body>",
        "<h1>retriever comparison</h1>",
        f"<p class=\"meta\">dataset: {escape(runs[0]['dataset_sha'][:12])} | "
        f"queries: {escape(str(runs[0]['n_queries']))} | "
        "best value per row highlighted</p>",
        _compare_table("overall", [r["aggregates"] for r in runs], labels),
        "<h2>by query type</h2>",
    ]
    for qtype in sorted({t for r in runs for t in r["by_query_type"]}):
        parts.append(_compare_table(
            qtype, [r["by_query_type"].get(qtype, {}) for r in runs], labels))
    parts.append("</body></html>")
    return "".join(parts)
