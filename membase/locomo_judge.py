"""Mem0 LoCoMo judge: one CORRECT/WRONG label per question.

The user prompt is the judge in Mem0's Appendix A, as copied by later LoCoMo
evaluations. Category 5 is left out of J. One call is one run. The paper
averages ten runs. The model is this repo's chat model, temperature 0.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

JUDGE_SYSTEM = "Return JSON only."

JUDGE_USER = """Your task is to label an answer to a question as 'CORRECT' or 'WRONG'. You will be given the following data:
(1) a question (posed by one user to another user),
(2) a 'gold' (ground truth) answer,
(3) a generated answer
which you will score as CORRECT/WRONG.

The point of the question is to ask about something one user should know about the other user based on their prior conversations.
The gold answer will usually be a concise and short answer that includes the referenced topic, for example:
Question: Do you remember what I got the last time I went to Hawaii?
Gold answer: A shell necklace
The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT.

For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it's the same date.

Now it's time for the real question:
Question: {question}
Gold answer: {gold}
Generated answer: {hypothesis}

First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG.
Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.

Just return the label CORRECT or WRONG in a json format with the key as "label".
"""


def parse_label(text: str) -> tuple[str, str]:
    """Return (CORRECT|WRONG|"", reasoning). Both words without a JSON label do not count."""
    raw = text or ""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            label = str(payload.get("label") or "").strip().upper()
            reason = str(payload.get("reasoning") or payload.get("reason") or "").strip()
            if label in ("CORRECT", "WRONG"):
                return label, reason
    upper = raw.upper()
    has_correct = "CORRECT" in upper
    has_wrong = "WRONG" in upper
    if has_correct and not has_wrong:
        return "CORRECT", ""
    if has_wrong and not has_correct:
        return "WRONG", ""
    return "", ""


def judge_prompt(question: str, gold: str, hypothesis: str) -> str:
    return JUDGE_USER.format(question=question, gold=gold, hypothesis=hypothesis)


def judge_items(items: list[dict], path: Path) -> list[dict]:
    """Call the judge for categories 1–4 and append one JSON line per question."""
    from membase.graphiti_memory import LLM_MODEL
    from membase.live import _client

    path.parent.mkdir(parents=True, exist_ok=True)
    model = os.environ.get("JUDGE_MODEL") or os.environ.get("LLM_MODEL", LLM_MODEL)
    written: list[dict] = []
    with path.open("a", encoding="utf-8") as handle:
        for item in items:
            if str(item.get("category") or "") == "5":
                row = {
                    "question_id": item["question_id"],
                    "label": "excluded",
                    "reasoning": "Category 5 is left out of J.",
                }
            else:
                row = _call_judge(_client(), model, item)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            written.append(row)
            print(f"{row['question_id']}\t{row.get('label') or 'unparsed'}", flush=True)
    return written


def _call_judge(client, model: str, item: dict) -> dict:
    prompt = judge_prompt(
        str(item.get("question") or ""),
        str(item.get("gold") or ""),
        str(item.get("hypothesis") or ""),
    )
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
        )
        text = response.choices[0].message.content or ""
        label, reasoning = parse_label(text)
        return {
            "question_id": item["question_id"],
            "label": label,
            "reasoning": reasoning,
            "raw": text,
        }
    except Exception as exc:
        return {
            "question_id": item["question_id"],
            "label": "",
            "reasoning": "",
            "error": f"{type(exc).__name__}: {exc}",
        }
