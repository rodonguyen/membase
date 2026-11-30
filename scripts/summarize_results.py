"""Recompute the headline LoCoMo numbers from results/locomo/. No API calls."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, median

RESULTS = Path(__file__).resolve().parents[1] / "results" / "locomo"
CATEGORIES = {"1": "multi-hop", "2": "temporal", "3": "open-domain", "4": "single-hop"}


def load(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as lines:
        return {row["question_id"]: row for row in map(json.loads, lines)}


def main() -> None:
    correct: dict[str, set[str]] = {}
    for mode in ("oneshot", "react"):
        answers = load(RESULTS / mode / "hypotheses.jsonl")
        judged = load(RESULTS / mode / "bench-judge.jsonl")
        metrics = load(RESULTS / mode / "metrics.jsonl").values()
        scored = {q: str(a["category"]) for q, a in answers.items() if str(a["category"]) in CATEGORIES}
        hits = correct[mode] = {q for q in scored if judged[q]["label"] == "CORRECT"}

        print(f"{mode}: J {100 * len(hits) / len(scored):.2f} ({len(hits)}/{len(scored)})")
        for key, name in CATEGORIES.items():
            ids = {q for q, category in scored.items() if category == key}
            print(f"  {name:<12} {100 * len(ids & hits) / len(ids):.2f}  (n={len(ids)})")
        print(f"  mean rounds  {mean(m['model_turns'] for m in metrics):.2f}")
        print(f"  mean tokens  {mean(m['total_tokens'] for m in metrics):,.0f}")
        # One-shot rows reuse the first ReAct search, so their time covers the answer call only.
        print(f"  median sec   {median(m['total_seconds'] for m in metrics):.1f}")

    react, oneshot = correct["react"], correct["oneshot"]
    print(f"ReAct fixed {len(react - oneshot)} and broke {len(oneshot - react)} one-shot answers")


if __name__ == "__main__":
    main()
