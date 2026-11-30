"""Write a Markdown report and an HTML report from a bench-ask answer file."""

from __future__ import annotations

import html
import json
import re
import string
from collections import Counter
from pathlib import Path

_MEASURES = (
    "model_turns",
    "toolcall_queries",
    "toolcall_expand_entity",
    "toolcall_expand_edge",
    "toolcall_expand_episode",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cached_tokens",
    "context_tokens",
    "search_graphiti_seconds",
    "total_seconds",
)

_TOOLS = (
    ("toolcall_queries", "search", "search"),
    ("toolcall_expand_entity", "expand_entity", "entity"),
    ("toolcall_expand_edge", "expand_edge", "edge"),
    ("toolcall_expand_episode", "expand_episode", "episode"),
)

_LOCOMO_CATEGORY = {
    "1": "multi-hop",
    "2": "temporal",
    "3": "open-domain",
    "4": "single-hop",
    "5": "adversarial",
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def last_run(rows: list[dict]) -> tuple[list[dict], dict | None]:
    """Question rows and the total line of the last complete or open run."""
    segments: list[tuple[list[dict], dict | None]] = []
    current: list[dict] = []
    for row in rows:
        if row.get("record") == "total":
            segments.append((current, row))
            current = []
        else:
            current.append(row)
    if current:
        segments.append((current, None))
    if not segments:
        return [], None
    return segments[-1]


def token_f1(prediction: str, gold: str) -> float:
    """SQuAD token F1. Lower case, drop punctuation and a/an/the."""
    pred = _normalize(prediction).split()
    truth = _normalize(gold).split()
    if not pred and not truth:
        return 1.0
    if not pred or not truth:
        return 0.0
    same = sum((Counter(pred) & Counter(truth)).values())
    if same == 0:
        return 0.0
    precision = same / len(pred)
    recall = same / len(truth)
    return 2 * precision * recall / (precision + recall)


def build_report(
    hypothesis_rows: list[dict],
    metric_rows: list[dict],
    dataset_questions: dict[str, dict] | None = None,
    judge_rows: list[dict] | None = None,
) -> dict:
    """One row per question in the answer file. Gold can come from the dataset."""
    latest: dict[str, dict] = {}
    order: dict[str, int] = {}
    for index, row in enumerate(hypothesis_rows):
        question_id = row.get("question_id")
        if question_id:
            latest[question_id] = row
            order[question_id] = index
    counted, _total = last_run(metric_rows)
    metrics = {
        row["question_id"]: row
        for row in counted
        if row.get("question_id")
    }
    known = dataset_questions or {}
    items = []
    for question_id in sorted(latest, key=lambda key: order[key]):
        answer = latest[question_id]
        source = known.get(question_id, {})
        gold = str(answer.get("gold") or source.get("gold") or "")
        category = str(answer.get("category") or source.get("category") or "")
        measure = metrics.get(question_id) if _written_with_metrics(answer) else None
        item = {
            "question_id": question_id,
            "dataset": answer.get("dataset") or (measure or {}).get("dataset") or source.get("dataset") or "",
            "group_id": answer.get("group_id") or (measure or {}).get("group_id") or source.get("group_id") or "",
            "mode": answer.get("mode") or (measure or {}).get("mode") or "",
            "category": category,
            "category_label": _LOCOMO_CATEGORY.get(category, ""),
            "question": source.get("question") or "",
            "gold": gold,
            "hypothesis": str(answer.get("hypothesis") or ""),
            "token_f1": None if not gold else token_f1(str(answer.get("hypothesis") or ""), gold),
            "has_metrics": measure is not None,
        }
        for key in _MEASURES:
            item[key] = None if measure is None else measure.get(key)
        item["judge_label"] = ""
        item["judge_reason"] = ""
        items.append(item)
    _attach_judge(items, judge_rows or [])
    scored = [item["token_f1"] for item in items if item["token_f1"] is not None and item["category"] != "5"]
    judged = [item for item in items if item["judge_label"] in ("CORRECT", "WRONG")]
    correct = sum(1 for item in judged if item["judge_label"] == "CORRECT")
    return {
        "questions": items,
        "mean_f1": sum(scored) / len(scored) if scored else None,
        "scored_questions": len(scored),
        "by_category": _by_category(items),
        "metrics_questions": sum(1 for item in items if item["has_metrics"]),
        "metrics_in_file": len(metrics),
        "judge_correct": correct,
        "judge_questions": len(judged),
        "judge_j": (100 * correct / len(judged)) if judged else None,
    }


def locomo_question_index(question_ids: list[str]) -> dict[str, dict]:
    from membase.benchmark import LOCOMO_PATH, load_json, locomo_questions, select_locomo

    sample_ids = []
    for question_id in question_ids:
        sample_id, _, index = question_id.rpartition("-")
        if sample_id and index.isdigit():
            sample_ids.append(sample_id)
    if not sample_ids or not LOCOMO_PATH.is_file():
        return {}
    data = load_json(LOCOMO_PATH)
    found = {}
    for sample_id in dict.fromkeys(sample_ids):
        item = select_locomo(data, sample_id)
        for question in locomo_questions(item):
            found[question.question_id] = {
                "question": question.question,
                "gold": question.gold,
                "category": question.question_type,
                "dataset": "locomo",
                "group_id": question.group_id,
            }
    return found


def write_reports(
    log_path: Path,
    metrics_path: Path,
    out_dir: Path | None = None,
    *,
    judge: bool = False,
    judge_log: Path | None = None,
) -> tuple[Path, Path]:
    hypotheses = load_jsonl(log_path)
    metrics = load_jsonl(metrics_path) if metrics_path.is_file() else []
    question_ids = [row["question_id"] for row in hypotheses if row.get("question_id")]
    known = locomo_question_index(question_ids)
    directory = out_dir or metrics_path.parent
    directory.mkdir(parents=True, exist_ok=True)
    judge_rows: list[dict] = []
    if judge:
        from membase.locomo_judge import judge_items

        preview = build_report(hypotheses, metrics, known)
        judge_path = judge_log or (directory / "bench-judge.jsonl")
        judge_rows = judge_items(preview["questions"], judge_path)
        print(f"judge {judge_path}")
    elif judge_log is not None and judge_log.is_file():
        judge_rows = load_jsonl(judge_log)
    report = build_report(hypotheses, metrics, known, judge_rows)
    stem = metrics_path.stem
    if stem.endswith("-metrics"):
        stem = stem[: -len("-metrics")] + "-report"
    else:
        stem = stem + "-report"
    md_path = directory / f"{stem}.md"
    html_path = directory / f"{stem}.html"
    md_path.write_text(render_markdown(report, log_path, metrics_path), encoding="utf-8")
    html_path.write_text(render_html(report, log_path, metrics_path), encoding="utf-8")
    return md_path, html_path


def render_markdown(report: dict, log_path: Path, metrics_path: Path) -> str:
    items = report["questions"]
    head = items[0] if items else {}
    lines = [
        f"# {head.get('group_id') or 'bench'} {head.get('mode') or ''}".rstrip(),
        "",
        f"Dataset `{head.get('dataset', '')}`. Answers `{log_path}`. Counts `{metrics_path}`.",
        "",
        f"Scored questions: {report['scored_questions']}. Mean token F1: {_fmt_f1(report['mean_f1'])}.",
        _judge_line(report),
        f"Counts are filled for {report['metrics_questions']} of {len(items)} questions.",
        _metrics_note(report),
        "",
        "Token F1 lowercases both strings, drops punctuation, and drops a/an/the. "
        "Category 5 is left out of the mean and out of J.",
        "",
        "| category | questions | mean token F1 | J |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in report["by_category"]:
        lines.append(
            f"| {row['label']} | {row['questions']} | {_fmt_f1(row['mean_f1'])} | {_fmt_j(row.get('judge_j'))} |"
        )
    lines.append("")
    for item in items:
        lines.extend(
            [
                f"## {item['question_id']}",
                "",
                item["question"] or "(question text not loaded)",
                "",
                f"Category {_category(item)}. Token F1 {_fmt_f1(item['token_f1'])}. Judge {_judge_text(item)}.",
                "",
                f"Gold: {item['gold'] or '(none)'}",
                "",
                f"Hypothesis: {_one_line(item['hypothesis']) or '(none)'}",
                "",
                _item_table(item),
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def render_html(report: dict, log_path: Path, metrics_path: Path) -> str:
    items = report["questions"]
    head = items[0] if items else {}
    title = f"{head.get('group_id') or 'bench'} {head.get('mode') or ''}".strip()
    counted = [item for item in items if item["has_metrics"]]
    max_seconds = max(((item["total_seconds"] or 0) for item in counted), default=0) or 1
    max_tokens = max(((item["total_tokens"] or 0) for item in counted), default=0) or 1
    max_calls = max((_call_total(item) for item in counted), default=1) or 1
    f1_scale = 1
    time_rows = "\n".join(
        _bar_row(item["question_id"], item["total_seconds"], max_seconds, "s") for item in counted
    )
    token_rows = "\n".join(
        _bar_row(item["question_id"], item["total_tokens"], max_tokens, "") for item in counted
    )
    tool_rows = "\n".join(_tool_row(item, max_calls) for item in counted)
    f1_rows = "\n".join(
        _bar_row(item["question_id"], item["token_f1"] or 0, f1_scale, "") for item in items
    )
    category_rows = "\n".join(
        f"<tr><td>{html.escape(row['label'])}</td><td class=\"n\">{row['questions']}</td>"
        f"<td class=\"n\">{html.escape(_fmt_f1(row['mean_f1']))}</td>"
        f"<td class=\"n\">{html.escape(_fmt_j(row.get('judge_j')))}</td></tr>"
        for row in report["by_category"]
    )
    charts = ""
    if counted:
        charts = f"""<section>
<h2>Wall time</h2>
<p class="note">Questions with a row in the metrics file.</p>
{time_rows}
</section>
<section>
<h2>Tokens</h2>
{token_rows}
</section>
<section>
<h2>Tool calls</h2>
<p class="legend"><b class="search"></b>search <b class="entity"></b>expand_entity <b class="edge"></b>expand_edge <b class="episode"></b>expand_episode</p>
{tool_rows}
</section>
"""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{
  --ink: #1c1917;
  --muted: #57534e;
  --line: #e7e5e4;
  --paper: #fafaf9;
  --card: #ffffff;
  --search: #1d4e89;
  --entity: #3f6212;
  --edge: #9a3412;
  --episode: #78716c;
  --bar: #1d4e89;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font: 16px/1.45 "Segoe UI", sans-serif;
}}
main {{ max-width: 980px; margin: 0 auto; padding: 32px 20px 64px; }}
header {{ border-bottom: 1px solid var(--line); padding-bottom: 16px; margin-bottom: 24px; }}
.kicker {{ margin: 0; color: var(--muted); font-size: 13px; letter-spacing: 0.04em; text-transform: uppercase; }}
h1 {{ margin: 4px 0 8px; font-size: 32px; font-weight: 650; }}
.sources {{ margin: 0; color: var(--muted); font-size: 14px; }}
.cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin: 20px 0 28px; }}
.card {{ background: var(--card); border: 1px solid var(--line); padding: 14px 16px; }}
.card span {{ display: block; color: var(--muted); font-size: 13px; }}
.card strong {{ display: block; margin-top: 4px; font-size: 26px; font-weight: 650; }}
section {{ margin-top: 28px; }}
h2 {{ margin: 0 0 12px; font-size: 18px; }}
.note {{ color: var(--muted); font-size: 14px; }}
.row {{ display: grid; grid-template-columns: 140px 1fr 72px; gap: 10px; align-items: center; margin: 8px 0; }}
.track {{ height: 14px; background: var(--line); }}
.fill {{ height: 14px; background: var(--bar); }}
.stack {{ height: 14px; display: flex; background: var(--line); }}
.stack i {{ display: block; height: 14px; }}
.search {{ background: var(--search); }}
.entity {{ background: var(--entity); }}
.edge {{ background: var(--edge); }}
.episode {{ background: var(--episode); }}
.legend {{ display: flex; gap: 16px; color: var(--muted); font-size: 13px; margin-bottom: 8px; }}
.legend b {{ display: inline-block; width: 10px; height: 10px; margin-right: 6px; }}
.detail {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
.q {{ background: var(--card); border: 1px solid var(--line); padding: 16px 18px; margin: 12px 0; }}
.q h3 {{ margin: 0 0 6px; font-size: 18px; }}
.meta {{ color: var(--muted); font-size: 14px; margin: 0 0 12px; }}
.split {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
.gold, .hyp {{ border-top: 1px solid var(--line); padding-top: 8px; }}
.gold span, .hyp span {{ display: block; color: var(--muted); font-size: 13px; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 14px; }}
td {{ padding: 4px 8px 4px 0; border-bottom: 1px solid var(--line); }}
td.n {{ text-align: right; font-variant-numeric: tabular-nums; }}
@media (max-width: 720px) {{
  .cards, .split, .row {{ grid-template-columns: 1fr; }}
}}
</style>
</head>
<body>
<main>
<header>
<p class="kicker">membase · {html.escape(str(head.get("dataset") or ""))}</p>
<h1>{html.escape(title)}</h1>
<p class="sources">Answers {html.escape(str(log_path))}. Counts {html.escape(str(metrics_path))}.</p>
</header>
<section class="cards">{_cards(report)}</section>
<section>
<h2>Token F1</h2>
<p class="note">Category 5 is left out of the mean and out of J. J is one Mem0-style CORRECT/WRONG pass.</p>
{f1_rows}
<table>
<tr><td>category</td><td class="n">questions</td><td class="n">mean token F1</td><td class="n">J</td></tr>
{category_rows}
</table>
</section>
{charts}
<section>
<h2>Questions</h2>
<p class="note">Counts are filled for {report["metrics_questions"]} of {len(items)} questions. {html.escape(_metrics_note(report))}</p>
{"".join(_question_card(item) for item in items)}
</section>
</main>
</body>
</html>
"""


def _written_with_metrics(answer: dict) -> bool:
    """Old answer lines store only question_id and hypothesis, so they are a different run."""
    return any(key in answer for key in ("dataset", "mode", "gold"))


def _metrics_note(report: dict) -> str:
    if report["metrics_in_file"] and not report["metrics_questions"]:
        return (
            f"The metrics file has {report['metrics_in_file']} question rows. "
            "None were joined, because these answer lines have no dataset, mode, or gold field."
        )
    return ""


def _attach_judge(items: list[dict], judge_rows: list[dict]) -> None:
    latest: dict[str, dict] = {}
    for row in judge_rows:
        question_id = row.get("question_id")
        if question_id:
            latest[question_id] = row
    for item in items:
        if item["category"] == "5":
            item["judge_label"] = "excluded"
            item["judge_reason"] = "Category 5 is left out of J."
            continue
        row = latest.get(item["question_id"])
        if not row:
            continue
        item["judge_label"] = str(row.get("label") or "")
        item["judge_reason"] = str(row.get("reasoning") or "")


def _by_category(items: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    labels: dict[str, str] = {}
    for item in items:
        if item["category"] == "5":
            continue
        if item["token_f1"] is None and item["judge_label"] not in ("CORRECT", "WRONG"):
            continue
        grouped.setdefault(item["category"], []).append(item)
        labels[item["category"]] = _category(item)
    rows = []
    for category in sorted(grouped):
        group = grouped[category]
        scores = [item["token_f1"] for item in group if item["token_f1"] is not None]
        judged = [item for item in group if item["judge_label"] in ("CORRECT", "WRONG")]
        correct = sum(1 for item in judged if item["judge_label"] == "CORRECT")
        rows.append(
            {
                "category": category,
                "label": labels[category],
                "questions": len(group),
                "mean_f1": sum(scores) / len(scores) if scores else None,
                "judge_j": (100 * correct / len(judged)) if judged else None,
            }
        )
    return rows


def _cards(report: dict) -> str:
    items = report["questions"]
    pairs = [
        ("Questions", str(len(items))),
        ("Scored", str(report["scored_questions"])),
        ("Mean token F1", _fmt_f1(report["mean_f1"])),
    ]
    if report.get("judge_j") is not None:
        pairs.append(("J", _fmt_j(report.get("judge_j"))))
    pairs.append(("With counts", f"{report['metrics_questions']}/{len(items)}"))
    return "".join(
        f'<div class="card"><span>{html.escape(label)}</span><strong>{html.escape(value)}</strong></div>'
        for label, value in pairs
    )


def _bar_row(label: str, value, scale, suffix: str) -> str:
    width = 0 if not scale else max(0, min(100, 100 * float(value or 0) / float(scale)))
    shown = _fmt_num(value) + suffix
    return (
        f'<div class="row"><span>{html.escape(str(label))}</span>'
        f'<div class="track"><div class="fill" style="width:{width:.1f}%"></div></div>'
        f'<span>{html.escape(shown)}</span></div>'
    )


def _tool_row(item: dict, scale: float) -> str:
    counts = [(name, css, item[key] or 0) for key, name, css in _TOOLS]
    total = sum(count for _name, _css, count in counts)
    outer = 0 if not scale else 100 * total / scale
    parts = []
    for _name, css, count in counts:
        if total and count:
            parts.append(f'<i class="{css}" style="width:{100 * count / total:.1f}%"></i>')
    detail = "  ".join(f"{name} {count}" for name, _css, count in counts)
    return (
        f'<div class="row"><span>{html.escape(item["question_id"])}</span>'
        f'<div><div class="stack" style="width:{max(outer, 8):.1f}%">{"".join(parts)}</div>'
        f'<div class="detail">{html.escape(detail)}</div></div><span>{total}</span></div>'
    )


def _question_card(item: dict) -> str:
    rows = ""
    if item["has_metrics"]:
        rows = "<table>" + "".join(
            f"<tr><td>{html.escape(_label(key))}</td><td class=\"n\">{html.escape(_fmt_num(item[key]))}</td></tr>"
            for key in _MEASURES
        ) + "</table>"
    else:
        rows = '<p class="note">No counts in the metrics file.</p>'
    return f"""<article class="q">
<h3>{html.escape(item["question_id"])}</h3>
<p>{html.escape(item["question"] or "")}</p>
<p class="meta">Category {html.escape(_category(item))} · token F1 {html.escape(_fmt_f1(item["token_f1"]))} · judge {html.escape(_judge_text(item))}</p>
<div class="split">
<div class="gold"><span>Gold</span>{html.escape(item["gold"] or "(none)")}</div>
<div class="hyp"><span>Hypothesis</span>{html.escape(item["hypothesis"] or "(none)")}</div>
</div>
{rows}
</article>"""


def _item_table(item: dict) -> str:
    if not item["has_metrics"]:
        return "No counts in the metrics file."
    lines = ["| | |", "| --- | ---: |"]
    for key in _MEASURES:
        lines.append(f"| {_label(key)} | {_fmt_num(item.get(key))} |")
    return "\n".join(lines)


def _call_total(item: dict) -> int:
    return sum(item[key] or 0 for key, _name, _css in _TOOLS)


def _category(item: dict) -> str:
    if item["category_label"]:
        return f"{item['category']} {item['category_label']}"
    return item["category"] or "(none)"


def _label(key: str) -> str:
    return key.replace("_", " ")


def _fmt_num(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{int(value):,}"


def _fmt_f1(value) -> str:
    if value is None:
        return ""
    return f"{value:.3f}"


def _fmt_j(value) -> str:
    if value is None:
        return ""
    return f"{value:.2f}"


def _judge_line(report: dict) -> str:
    if report.get("judge_questions"):
        return (
            f"J: {_fmt_j(report.get('judge_j'))} "
            f"({report['judge_correct']}/{report['judge_questions']} CORRECT). One judge pass."
        )
    return "J: no judge file. Pass --judge to call the model, or --judge-log to read a saved file."


def _judge_text(item: dict) -> str:
    label = item.get("judge_label") or ""
    reason = item.get("judge_reason") or ""
    if label and reason:
        return f"{label}. {reason}"
    return label or "(none)"


def _one_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _normalize(text: str) -> str:
    lowered = text.lower()
    stripped = "".join(ch for ch in lowered if ch not in set(string.punctuation))
    without_articles = re.sub(r"\b(a|an|the)\b", " ", stripped)
    return " ".join(without_articles.split())


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Write the Markdown and HTML bench reports.")
    parser.add_argument("--log", type=Path, default=Path("data/runs/ask/hypotheses.jsonl"))
    parser.add_argument("--metrics", type=Path, default=Path("data/runs/ask/bench-metrics.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--judge", action="store_true", help="call the Mem0 LoCoMo judge and save bench-judge.jsonl")
    parser.add_argument("--judge-log", type=Path, default=None, help="read a saved judge file instead of calling the model")
    args = parser.parse_args()
    md_path, html_path = write_reports(
        args.log,
        args.metrics,
        args.out_dir,
        judge=args.judge,
        judge_log=args.judge_log,
    )
    print(md_path)
    print(html_path)


if __name__ == "__main__":
    main()
