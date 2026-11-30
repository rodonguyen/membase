"""Ask many benchmark questions at once on the normal bench-ask path.

Each worker thread keeps its own Graphiti client. A question already in both
JSONL files is skipped. The files are appended. This module does not delete them.
The chat model is LLM_MODEL, which defaults to openai/gpt-4o-mini.
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from membase.benchmark import (
    _ask_with_retry,
    _fatal_ask_error,
    append_jsonl,
    cap_per_category,
    dataset_path,
    hypothesis_record,
    load_json,
    questions_for,
    select_item,
    total_record,
)
from membase.bench_report import write_reports
from membase.graphiti_memory import build_graphiti
from membase.live import _client
from membase.locomo_judge import _call_judge

ROOT = Path(__file__).resolve().parents[1]
DERIVE = ROOT / "scripts" / "derive_oneshot_from_react.py"
_RETRYABLE = (
    "429",
    "rate limit",
    "rate_limit",
    "timeout",
    "timed out",
    "connection reset",
    "connection aborted",
    "temporarily",
    "503",
    "502",
    "504",
    "overloaded",
    "defunct",
    "serviceunavailable",
    "server closed",
)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _say(text: str) -> None:
    print(f"{_now()} {text}", flush=True)


def silence_logs() -> None:
    """The normal ask path prints every prompt. Fifty of those fill the disk."""
    import membase.live as live
    import membase.llm_log as llm_log
    import membase.react as react

    def quiet(*_args, **_kwargs) -> None:
        return None

    llm_log.show_llm = quiet
    llm_log.show_round = quiet
    llm_log.show_stop = quiet
    live.show_llm = quiet
    react.show_round = quiet
    react.show_stop = quiet


def retryable(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(marker in text for marker in _RETRYABLE)


def load_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def latest_by_id(rows: list[dict]) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for row in rows:
        question_id = row.get("question_id")
        if question_id and row.get("record") != "total":
            latest[question_id] = row
    return latest


class _Worker(threading.Thread):
    def __init__(self, pending: queue.Queue, state: "_RunState", *, mode: str, max_rounds: int):
        super().__init__(daemon=False)
        self.pending = pending
        self.state = state
        self.mode = mode
        self.max_rounds = max_rounds

    def run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        graphiti = build_graphiti()
        try:
            while True:
                question = self.pending.get()
                if question is None:
                    return
                if self.state.stop.is_set():
                    continue
                started = time.perf_counter()
                try:
                    hypothesis, measured = self._ask(loop, graphiti, question)
                except Exception as exc:  # noqa: BLE001
                    self.state.fail(question.question_id, exc)
                    continue
                self.state.ok(question, hypothesis, measured, time.perf_counter() - started)
        finally:
            try:
                loop.run_until_complete(graphiti.close())
            except Exception:  # noqa: BLE001
                pass
            loop.close()

    def _ask(self, loop, graphiti, question):
        delay = 2.0
        last: BaseException | None = None
        for attempt in range(1, 7):
            try:
                return loop.run_until_complete(
                    _ask_with_retry(
                        graphiti,
                        question,
                        mode=self.mode,
                        max_rounds=self.max_rounds,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                last = exc
                if _fatal_ask_error(exc):
                    raise
                if not retryable(exc) or attempt == 6:
                    raise
                _say(
                    f"retry {attempt} {question.question_id} "
                    f"{type(exc).__name__} sleep={delay:.0f}s"
                )
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
        assert last is not None
        raise last


class _RunState:
    def __init__(
        self,
        *,
        dataset: str,
        mode: str,
        log_path: Path,
        metrics_path: Path,
        failures_path: Path,
        total: int,
        already: int,
    ):
        self.dataset = dataset
        self.mode = mode
        self.log_path = log_path
        self.metrics_path = metrics_path
        self.failures_path = failures_path
        self.total = total
        self.done = already
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.failures: list[dict] = []
        self.fatal: BaseException | None = None

    def ok(self, question, hypothesis: str, measured: dict, seconds: float) -> None:
        row = {
            "question_id": question.question_id,
            "dataset": self.dataset,
            "group_id": question.group_id,
            "mode": self.mode,
            **measured,
        }
        with self.lock:
            append_jsonl(
                self.log_path,
                hypothesis_record(
                    question,
                    dataset=self.dataset,
                    mode=self.mode,
                    hypothesis=hypothesis,
                ),
            )
            append_jsonl(self.metrics_path, row)
            self.done += 1
            done = self.done
        _say(f"PROGRESS {question.group_id} {done}/{self.total} {question.question_id} {seconds:.1f}s")

    def fail(self, question_id: str, exc: BaseException) -> None:
        if _fatal_ask_error(exc):
            self.fatal = exc
            self.stop.set()
            _say(f"FAILED credit {question_id} {type(exc).__name__}: {exc}")
            return
        record = {"question_id": question_id, "error": f"{type(exc).__name__}: {exc}"}
        with self.lock:
            self.failures.append(record)
            append_jsonl(self.failures_path, record)
        _say(f"FAILED ask {question_id} {type(exc).__name__}: {exc}")


def questions_for_id(dataset: str, item_id: str, group_id: str | None = None):
    path = dataset_path(dataset)
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    questions = questions_for(dataset, select_item(dataset, load_json(path), item_id), group_id)
    return questions


def ask_files(
    dataset: str,
    item_id: str,
    *,
    group_id: str | None,
    mode: str,
    max_rounds: int,
    log_path: Path,
    metrics_path: Path,
    limit: int | None,
    per_category: int | None,
    workers: int,
) -> tuple[str, int]:
    """Ask with `workers` questions in flight. Returns the group id and the question count."""
    questions = questions_for_id(dataset, item_id, group_id)
    if per_category is not None:
        questions = cap_per_category(questions, per_category)
    if limit is not None:
        questions = questions[:limit]
    if not questions:
        raise ValueError(f"no questions for {item_id}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    answered = set(latest_by_id(load_rows(log_path)))
    measured = set(latest_by_id(load_rows(metrics_path)))
    done = answered & measured
    pending = [question for question in questions if question.question_id not in done]
    _say(
        f"ASK {item_id} selected={len(questions)} stored={len(questions) - len(pending)} "
        f"pending={len(pending)} model={os.environ.get('LLM_MODEL', 'openai/gpt-4o-mini')}"
    )
    if pending:
        state = _RunState(
            dataset=dataset,
            mode=mode,
            log_path=log_path,
            metrics_path=metrics_path,
            failures_path=log_path.parent / "failures.jsonl",
            total=len(questions),
            already=len(questions) - len(pending),
        )
        work: queue.Queue = queue.Queue()
        for question in pending:
            work.put(question)
        count = min(workers, len(pending))
        for _ in range(count):
            work.put(None)
        threads = [
            _Worker(work, state, mode=mode, max_rounds=max_rounds) for _ in range(count)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if state.fatal is not None:
            raise state.fatal
        if state.failures:
            raise RuntimeError(
                f"{item_id} ask failures={len(state.failures)} "
                + ", ".join(row["question_id"] for row in state.failures[:8])
            )
    rows = list(latest_by_id(load_rows(metrics_path)).values())
    append_jsonl(metrics_path, total_record(len(questions), rows))
    md_path, html_path = write_reports(log_path, metrics_path, log_path.parent)
    _say(f"ASK_DONE {item_id} report={md_path} html={html_path}")
    return questions[0].group_id, len(questions)


def judge_files(
    dataset: str,
    item_id: str,
    *,
    group_id: str | None,
    log_path: Path,
    metrics_path: Path,
    judge_path: Path,
    workers: int,
) -> None:
    questions = questions_for_id(dataset, item_id, group_id)
    by_id = {question.question_id: question for question in questions}
    answers = latest_by_id(load_rows(log_path))
    labeled = {
        row["question_id"]
        for row in load_rows(judge_path)
        if row.get("question_id") and row.get("label")
    }
    pending = [row for qid, row in answers.items() if qid not in labeled]
    _say(f"JUDGE {item_id} pending={len(pending)} stored={len(labeled)}")
    if not pending:
        write_reports(log_path, metrics_path, log_path.parent, judge_log=judge_path)
        _say(f"JUDGE_DONE {item_id} already complete")
        return

    model = os.environ.get("JUDGE_MODEL") or os.environ.get("LLM_MODEL", "openai/gpt-4o-mini")
    client = _client()
    lock = threading.Lock()
    failures: list[str] = []

    def judge_one(row: dict) -> None:
        question = by_id[row["question_id"]]
        item = {
            "question_id": question.question_id,
            "category": question.question_type,
            "question": question.question,
            "gold": question.gold,
            "hypothesis": row.get("hypothesis") or "",
        }
        if str(question.question_type or "") == "5":
            judged = {
                "question_id": question.question_id,
                "label": "excluded",
                "reasoning": "Category 5 is left out of J.",
            }
        else:
            judged = _judge_with_retry(client, model, item)
        with lock:
            append_jsonl(judge_path, judged)
            if str(question.question_type or "") != "5" and judged.get("label") not in {
                "CORRECT",
                "WRONG",
            }:
                failures.append(question.question_id)
        _say(f"JUDGE {item_id} {question.question_id} {judged.get('label') or 'empty'}")

    count = min(workers, len(pending))
    with_threads(judge_one, pending, count)
    if failures:
        raise RuntimeError(f"{item_id} judge failures={len(failures)} " + ", ".join(failures[:8]))
    write_reports(log_path, metrics_path, log_path.parent, judge_log=judge_path)
    labels = latest_by_id(load_rows(judge_path))
    correct = sum(1 for row in labels.values() if row.get("label") == "CORRECT")
    wrong = sum(1 for row in labels.values() if row.get("label") == "WRONG")
    excluded = sum(1 for row in labels.values() if row.get("label") == "excluded")
    _say(f"JUDGE_DONE {item_id} correct={correct} wrong={wrong} excluded={excluded}")


def _judge_with_retry(client, model: str, item: dict) -> dict:
    delay = 2.0
    last: dict = {"question_id": item["question_id"], "label": "", "error": "not run"}
    for attempt in range(1, 7):
        judged = _call_judge(client, model, item)
        if judged.get("label") in {"CORRECT", "WRONG"}:
            return judged
        last = judged
        error = str(judged.get("error") or "")
        if _fatal_ask_error(RuntimeError(error)):
            return judged
        if error and not retryable(RuntimeError(error)) and attempt >= 3:
            return judged
        _say(f"retry judge {attempt} {item['question_id']} sleep={delay:.0f}s")
        time.sleep(delay)
        delay = min(delay * 2, 60.0)
    return last


def with_threads(fn, items: list, workers: int) -> None:
    pending: queue.Queue = queue.Queue()
    for item in items:
        pending.put(item)
    for _ in range(workers):
        pending.put(None)

    def run() -> None:
        while True:
            item = pending.get()
            if item is None:
                return
            fn(item)

    threads = [threading.Thread(target=run, daemon=False) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def derive_oneshot(
    item_id: str,
    *,
    workers: int,
    react_dir: Path,
    oneshot_dir: Path | None = None,
) -> None:
    if not DERIVE.is_file():
        raise FileNotFoundError(f"missing {DERIVE}")
    oneshot = oneshot_dir or (ROOT / "data" / "runs" / "locomo" / f"{item_id}-oneshot")
    react_ids = set(latest_by_id(load_rows(react_dir / "metrics.jsonl")))
    kept = [
        set(latest_by_id(load_rows(oneshot / name)))
        for name in ("hypotheses.jsonl", "metrics.jsonl", "bench-judge.jsonl")
    ]
    if react_ids and all(react_ids <= found for found in kept):
        _say(f"ONESHOT_DONE {item_id} already complete")
        return
    _say(f"ONESHOT {item_id} out={oneshot}")
    completed = subprocess.run(
        [
            sys.executable,
            "-u",
            str(DERIVE),
            "--workers",
            str(workers),
            "--job",
            str(react_dir),
            str(oneshot),
        ],
        cwd=ROOT,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"{item_id} oneshot exit={completed.returncode}")
    _say(f"ONESHOT_DONE {item_id}")


