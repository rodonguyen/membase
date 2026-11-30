"""Derive oneshot answers from ReAct metrics final_request first-search facts.

No Graphiti search. Reuses the first user Facts block from each ReAct decision
trace, calls the same answer step as answer_live (without console show_llm),
then judges. Concurrency via a thread pool. 429s get exponential backoff retries.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from membase.bench_report import write_reports
from membase.graphiti_memory import LLM_MODEL
from membase.live import AnswerCall, TokenUse, _client, _fact_block
from membase.locomo_judge import JUDGE_SYSTEM, judge_prompt, parse_label
from membase.react import Fact

FACT_START = re.compile(r"^- \[(\w+) ([0-9a-fA-F-]+)\] (.*)$")


def _now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def write_status(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def latest_by_qid(rows: list[dict]) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for row in rows:
        qid = row.get("question_id")
        if qid and row.get("record") != "total":
            latest[qid] = row
    return latest


def parse_first_user(content: str) -> tuple[str, list[Fact]]:
    if not content.startswith("Question:"):
        raise ValueError("first user message missing Question:")
    rest = content[len("Question:") :]
    if "\nQuery:" in rest:
        question, after = rest.split("\nQuery:", 1)
    elif "\nFacts:" in rest:
        question, after = rest.split("\nFacts:", 1)
        after = "Facts:" + after
    else:
        raise ValueError("first user message missing Query/Facts")
    question = question.strip()
    if "\nFacts:" not in after:
        raise ValueError("first user message missing Facts:")
    _, facts_block = after.split("\nFacts:", 1)
    facts_block = facts_block.strip("\n")
    if facts_block.strip() == "(no facts)":
        return question, []
    facts: list[Fact] = []
    current: Fact | None = None
    for line in facts_block.splitlines():
        match = FACT_START.match(line)
        if match:
            if current is not None:
                facts.append(current)
            kind, edge_id, text = match.group(1), match.group(2), match.group(3)
            current = Fact(edge_id=edge_id, text=text, kind=kind)
        elif current is not None and (line.startswith("  ") or line.startswith("\t")):
            current.text = current.text + "\n" + line.strip()
        elif line.strip() == "":
            continue
        else:
            break
    if current is not None:
        facts.append(current)
    return question, facts


def first_search_from_metrics(row: dict) -> tuple[str, list[Fact]]:
    request = row.get("final_request") or []
    for message in request:
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            content = message["content"]
            if content.startswith("Question:"):
                return parse_first_user(content)
    raise ValueError(f"{row.get('question_id')}: no first user Question message")


def is_rate_limit(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status == 429:
        return True
    body = str(exc).lower()
    return "429" in body or "rate limit" in body or "rate_limit" in body


def with_backoff(fn, *, label: str, max_retries: int = 8):
    delay = 2.0
    last: BaseException | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last = exc
            if not is_rate_limit(exc) or attempt >= max_retries:
                raise
            print(
                f"{_now()} 429 backoff {label} attempt={attempt + 1} sleep={delay:.1f}s "
                f"err={type(exc).__name__}: {exc}",
                flush=True,
            )
            time.sleep(delay)
            delay = min(delay * 2, 120.0)
    assert last is not None
    raise last


def answer_api(question: str, facts: list[Fact], call: AnswerCall) -> str:
    """Same request as answer_live, without show_llm (cp1252-safe for Windows logs)."""
    messages = [
        {
            "role": "system",
            "content": (
                "Answer concisely from the facts. "
                "Give only the core information that answers the question."
            ),
        },
        {
            "role": "user",
            "content": f"Question: {question}\nFacts:\n{_fact_block(facts)}",
        },
    ]
    response = _client().chat.completions.create(
        model=os.environ.get("LLM_MODEL", LLM_MODEL),
        temperature=0,
        messages=messages,
    )
    answer = (response.choices[0].message.content or "").strip()
    call.usage.add_response(response)
    call.request = messages
    call.response = {"role": "assistant", "content": answer}
    return answer


def answer_one(item: dict) -> dict:
    call = AnswerCall()

    def _call() -> str:
        return answer_api(item["question"], item["facts"], call)

    started = time.perf_counter()
    try:
        hypothesis = with_backoff(_call, label=f"answer {item['question_id']}")
        error = None
    except Exception as exc:  # noqa: BLE001
        hypothesis = ""
        error = f"{type(exc).__name__}: {exc}"
        print(f"ANSWER_FAIL {item['question_id']}: {error}", flush=True)
    elapsed = time.perf_counter() - started
    return {
        "question_id": item["question_id"],
        "dataset": item["dataset"],
        "group_id": item["group_id"],
        "category": item["category"],
        "mode": "oneshot",
        "hypothesis": hypothesis,
        "gold": item["gold"],
        "question": item["question"],
        "fact_count": len(item["facts"]),
        "prompt_tokens": call.usage.prompt_tokens,
        "completion_tokens": call.usage.completion_tokens,
        "total_tokens": call.usage.total_tokens,
        "cached_tokens": call.usage.cached_tokens,
        "total_seconds": round(elapsed, 3),
        "final_request": call.request,
        "final_response": call.response,
        "error": error,
        "derived_from": "react_final_request_first_search",
    }


def judge_one(item: dict, model: str) -> dict:
    if str(item.get("category") or "") == "5":
        return {
            "question_id": item["question_id"],
            "label": "excluded",
            "reasoning": "Category 5 is left out of J.",
        }
    client = _client()

    def _call():
        prompt = judge_prompt(
            str(item.get("question") or ""),
            str(item.get("gold") or ""),
            str(item.get("hypothesis") or ""),
        )
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content or ""

    try:
        text = with_backoff(_call, label=f"judge {item['question_id']}")
        label, reasoning = parse_label(text)
        return {
            "question_id": item["question_id"],
            "label": label,
            "reasoning": reasoning,
            "raw": text,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "question_id": item["question_id"],
            "label": "",
            "reasoning": "",
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_pool(fn, items: list, workers: int, kind: str):
    results = []
    failures = []
    done = 0
    total = len(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, item): item for item in items}
        for future in as_completed(futures):
            item = futures[future]
            try:
                row = future.result()
            except Exception as exc:  # noqa: BLE001
                row = {
                    "question_id": item.get("question_id"),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"{kind.upper()}_FAIL {item.get('question_id')}: {row['error']}", flush=True)
            results.append(row)
            done += 1
            err = row.get("error")
            bad_judge = (
                kind == "judge"
                and not row.get("label")
                and str(item.get("category")) != "5"
            )
            if err or bad_judge:
                failures.append(row)
            if done % 25 == 0 or done == total:
                print(f"{_now()} {kind} progress {done}/{total} failures={len(failures)}", flush=True)
    order = {item["question_id"]: index for index, item in enumerate(items)}
    results.sort(key=lambda row: order.get(row.get("question_id"), 10**9))
    return results, failures


def run_job(*, react_dir: Path, out_dir: Path, workers: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.txt"
    write_status(status_path, "RUNNING")
    print(f"{_now()} job start react={react_dir} out={out_dir} workers={workers}", flush=True)

    hyp_react = latest_by_qid(load_jsonl(react_dir / "hypotheses.jsonl"))
    metrics_react = latest_by_qid(load_jsonl(react_dir / "metrics.jsonl"))
    if not metrics_react:
        write_status(status_path, "FAILED no react metrics")
        raise SystemExit(f"no metrics in {react_dir}")

    items = []
    parse_failures = []
    for qid, metrics in metrics_react.items():
        hyp = hyp_react.get(qid) or {}
        try:
            question, facts = first_search_from_metrics(metrics)
        except Exception as exc:  # noqa: BLE001
            parse_failures.append({"question_id": qid, "error": f"{type(exc).__name__}: {exc}"})
            continue
        items.append(
            {
                "question_id": qid,
                "dataset": metrics.get("dataset") or hyp.get("dataset") or "locomo",
                "group_id": metrics.get("group_id") or hyp.get("group_id") or "",
                "category": str(hyp.get("category") or metrics.get("category") or ""),
                "gold": hyp.get("gold") or "",
                "question": question,
                "facts": facts,
            }
        )

    print(
        f"{_now()} parsed items={len(items)} parse_failures={len(parse_failures)} "
        f"react_unique={len(metrics_react)}",
        flush=True,
    )
    for row in parse_failures:
        print(f"PARSE_FAIL {row['question_id']}: {row['error']}", flush=True)

    answer_rows, answer_failures = run_pool(answer_one, items, workers, "answer")

    hyp_path = out_dir / "hypotheses.jsonl"
    metrics_path = out_dir / "metrics.jsonl"
    hyp_tmp = out_dir / "hypotheses.jsonl.tmp"
    metrics_tmp = out_dir / "metrics.jsonl.tmp"
    with hyp_tmp.open("w", encoding="utf-8") as hyp_handle, metrics_tmp.open(
        "w", encoding="utf-8"
    ) as metrics_handle:
        for row in answer_rows:
            hyp_handle.write(
                json.dumps(
                    {
                        "question_id": row["question_id"],
                        "dataset": row.get("dataset"),
                        "group_id": row.get("group_id"),
                        "category": row.get("category"),
                        "mode": "oneshot",
                        "hypothesis": row.get("hypothesis") or "",
                        "gold": row.get("gold") or "",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            metrics_handle.write(
                json.dumps(
                    {
                        "question_id": row["question_id"],
                        "dataset": row.get("dataset"),
                        "group_id": row.get("group_id"),
                        "mode": "oneshot",
                        "model_turns": 0 if row.get("error") else 1,
                        "toolcall_queries": 0,
                        "toolcall_expand_entity": 0,
                        "toolcall_expand_edge": 0,
                        "toolcall_expand_episode": 0,
                        "prompt_tokens": row.get("prompt_tokens") or 0,
                        "completion_tokens": row.get("completion_tokens") or 0,
                        "total_tokens": row.get("total_tokens") or 0,
                        "cached_tokens": row.get("cached_tokens") or 0,
                        "search_graphiti_seconds": 0,
                        "total_seconds": row.get("total_seconds"),
                        "fact_count": row.get("fact_count"),
                        "final_request": row.get("final_request"),
                        "final_response": row.get("final_response"),
                        "derived_from": row.get("derived_from"),
                        "error": row.get("error"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    hyp_tmp.replace(hyp_path)
    metrics_tmp.replace(metrics_path)

    judge_items = [
        {
            "question_id": row["question_id"],
            "category": row.get("category"),
            "question": row.get("question") or "",
            "gold": row.get("gold") or "",
            "hypothesis": row.get("hypothesis") or "",
        }
        for row in answer_rows
    ]
    model = os.environ.get("JUDGE_MODEL") or os.environ.get("LLM_MODEL", LLM_MODEL)

    def _judge(item: dict) -> dict:
        return judge_one(item, model)

    judge_rows, judge_failures = run_pool(_judge, judge_items, workers, "judge")
    judge_path = out_dir / "bench-judge.jsonl"
    judge_tmp = out_dir / "bench-judge.jsonl.tmp"
    with judge_tmp.open("w", encoding="utf-8") as handle:
        for row in judge_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    judge_tmp.replace(judge_path)

    md_path, html_path = write_reports(
        hyp_path, metrics_path, out_dir, judge=False, judge_log=judge_path
    )
    print(f"{_now()} report {md_path}", flush=True)
    print(f"{_now()} report {html_path}", flush=True)

    summary = {
        "react_dir": str(react_dir),
        "out_dir": str(out_dir),
        "answers": len(answer_rows),
        "answer_failures": [
            {"question_id": r.get("question_id"), "error": r.get("error")}
            for r in answer_failures
        ],
        "parse_failures": parse_failures,
        "judge_failures": [
            {
                "question_id": r.get("question_id"),
                "error": r.get("error"),
                "label": r.get("label"),
            }
            for r in judge_failures
        ],
        "judge_labels": {
            "CORRECT": sum(1 for r in judge_rows if r.get("label") == "CORRECT"),
            "WRONG": sum(1 for r in judge_rows if r.get("label") == "WRONG"),
            "excluded": sum(1 for r in judge_rows if r.get("label") == "excluded"),
            "empty": sum(1 for r in judge_rows if not r.get("label")),
        },
    }
    (out_dir / "derive-summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    if answer_failures or parse_failures or judge_failures:
        write_status(
            status_path,
            "DONE_WITH_FAILURES "
            f"answer={len(answer_failures)} parse={len(parse_failures)} "
            f"judge={len(judge_failures)}",
        )
    else:
        write_status(status_path, "DONE")
    print(f"{_now()} job summary {json.dumps(summary)}", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=50)
    parser.add_argument(
        "--job",
        action="append",
        nargs=2,
        metavar=("REACT_DIR", "OUT_DIR"),
        required=True,
    )
    args = parser.parse_args()
    print(f"{_now()} derive_oneshot workers={args.workers} jobs={len(args.job)}", flush=True)
    all_summaries = []
    hard_fail = False
    for react_dir_s, out_dir_s in args.job:
        react_dir = Path(react_dir_s)
        out_dir = Path(out_dir_s)
        if not react_dir.is_absolute():
            react_dir = ROOT / react_dir
        if not out_dir.is_absolute():
            out_dir = ROOT / out_dir
        try:
            all_summaries.append(
                run_job(react_dir=react_dir, out_dir=out_dir, workers=args.workers)
            )
        except Exception:
            hard_fail = True
            traceback.print_exc()
            write_status(out_dir / "status.txt", "FAILED")
    (ROOT / "data" / "runs" / "derive-oneshot-all-summary.json").write_text(
        json.dumps(all_summaries, indent=2), encoding="utf-8"
    )
    return 1 if hard_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
