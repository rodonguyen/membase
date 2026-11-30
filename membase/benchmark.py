"""Benchmark histories. Each line is stored raw, in its own group, with its session date.

The chat turn decides whether to store a paraphrase. A score cannot use that gate:
LongMemEval and LoCoMo grade the full history, and the other lines are the distractors.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from membase.graphiti_memory import add_text, parse_reference_time

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LOCOMO_PATH = DATA_DIR / "locomo" / "locomo10.json"
LONGMEMEVAL_PATH = DATA_DIR / "longmemeval" / "longmemeval_s_cleaned.json"


@dataclass(frozen=True)
class BenchmarkMessage:
    group_id: str
    name: str
    body: str
    reference_time: datetime


def load_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def select_locomo(data: list[dict], sample_id: str) -> dict:
    for item in data:
        if item.get("sample_id") == sample_id:
            return item
    raise ValueError(f"no LoCoMo conversation {sample_id!r}")


def select_longmemeval(data: list[dict], question_id: str) -> dict:
    for item in data:
        if item.get("question_id") == question_id:
            return item
    raise ValueError(f"no LongMemEval question {question_id!r}")


def locomo_messages(item: dict, group_id: str | None = None) -> list[BenchmarkMessage]:
    """Every turn of one conversation. One group, shared by later questions on that conversation."""
    group = group_id or item["sample_id"]
    conversation = item["conversation"]
    messages: list[BenchmarkMessage] = []
    session = 1
    while f"session_{session}" in conversation:
        when = parse_reference_time(conversation[f"session_{session}_date_time"])
        for turn in conversation[f"session_{session}"]:
            speaker = turn["speaker"]
            messages.append(
                BenchmarkMessage(
                    group_id=group,
                    name=turn["dia_id"],
                    body=f"{speaker}: {turn['text']}",
                    reference_time=when,
                )
            )
        session += 1
    if not messages:
        raise ValueError(f"LoCoMo conversation {item.get('sample_id')!r} has no turns")
    return messages


def longmemeval_messages(item: dict, group_id: str | None = None) -> list[BenchmarkMessage]:
    """Every line of one question's haystack. The next question id is a different group."""
    group = group_id or item["question_id"]
    messages: list[BenchmarkMessage] = []
    sessions = zip(
        item["haystack_session_ids"],
        item["haystack_sessions"],
        item["haystack_dates"],
    )
    for session_id, session, date in sessions:
        when = parse_reference_time(date)
        for index, turn in enumerate(session):
            messages.append(
                BenchmarkMessage(
                    group_id=group,
                    name=f"{session_id}:{index}",
                    body=f"{turn['role']}: {turn['content']}",
                    reference_time=when,
                )
            )
    if not messages:
        raise ValueError(f"LongMemEval question {item.get('question_id')!r} has no turns")
    return messages


async def ingest_messages(graphiti, messages: list[BenchmarkMessage]) -> int:
    """Write each line as its own episode. No plan, search, or reply."""
    total = len(messages)
    for index, message in enumerate(messages, start=1):
        await add_text(
            graphiti,
            message.body,
            message.group_id,
            name=message.name,
            reference_time=message.reference_time,
            index=index,
            total=total,
        )
    return len(messages)


def messages_for(dataset: str, item: dict, group_id: str | None) -> list[BenchmarkMessage]:
    if dataset == "locomo":
        return locomo_messages(item, group_id)
    if dataset == "longmemeval":
        return longmemeval_messages(item, group_id)
    raise ValueError(f"unknown dataset {dataset!r}")


def dataset_path(dataset: str) -> Path:
    if dataset == "locomo":
        return LOCOMO_PATH
    if dataset == "longmemeval":
        return LONGMEMEVAL_PATH
    raise ValueError(f"unknown dataset {dataset!r}")


def select_item(dataset: str, data: list[dict], item_id: str) -> dict:
    if dataset == "locomo":
        return select_locomo(data, item_id)
    if dataset == "longmemeval":
        return select_longmemeval(data, item_id)
    raise ValueError(f"unknown dataset {dataset!r}")


@dataclass(frozen=True)
class BenchmarkQuestion:
    question_id: str
    question: str
    group_id: str
    question_type: str | None = None
    question_date: datetime | None = None
    gold: str = ""


def locomo_questions(item: dict, group_id: str | None = None) -> list[BenchmarkQuestion]:
    """Questions are asked against the conversation group, not a new graph per question."""
    group = group_id or item["sample_id"]
    sample_id = item["sample_id"]
    return [
        BenchmarkQuestion(
            question_id=f"{sample_id}-{index}",
            question=qa["question"],
            group_id=group,
            question_type=str(qa["category"]),
            gold=str(qa.get("answer") or ""),
        )
        for index, qa in enumerate(item["qa"])
    ]


def longmemeval_questions(item: dict, group_id: str | None = None) -> list[BenchmarkQuestion]:
    """One question, searched only inside that question's haystack group."""
    return [
        BenchmarkQuestion(
            question_id=item["question_id"],
            question=item["question"],
            group_id=group_id or item["question_id"],
            question_type=item["question_type"],
            question_date=parse_reference_time(item["question_date"]),
            gold=str(item.get("answer") or ""),
        )
    ]


def questions_for(dataset: str, item: dict, group_id: str | None) -> list[BenchmarkQuestion]:
    if dataset == "locomo":
        return locomo_questions(item, group_id)
    if dataset == "longmemeval":
        return longmemeval_questions(item, group_id)
    raise ValueError(f"unknown dataset {dataset!r}")


def cap_per_category(
    questions: list[BenchmarkQuestion], cap: int
) -> list[BenchmarkQuestion]:
    """Keep the first `cap` questions of each category, in file order."""
    counts: dict[str, int] = {}
    kept: list[BenchmarkQuestion] = []
    for question in questions:
        key = question.question_type or ""
        seen = counts.get(key, 0)
        if seen >= cap:
            continue
        counts[key] = seen + 1
        kept.append(question)
    return kept


def logged_question_ids(path: Path) -> set[str]:
    """Question ids already written to an answer file. A rerun skips these."""
    if not path.is_file():
        return set()
    found: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        question_id = row.get("question_id")
        if question_id:
            found.add(question_id)
    return found


def _fatal_ask_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    markers = (
        "402",
        "payment required",
        "insufficient credits",
        "requires more credits",
        "credit balance",
        "key limit exceeded",
    )
    return any(marker in text for marker in markers)


def posed_question(question: BenchmarkQuestion) -> str:
    """The dataset question. LongMemEval also needs the question date for temporal items."""
    if question.question_date is None:
        return question.question
    stamp = question.question_date.strftime("%Y-%m-%d %H:%M UTC")
    return f"{question.question}\nQuestion date: {stamp}"


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def hypothesis_record(
    question: BenchmarkQuestion,
    *,
    dataset: str,
    mode: str,
    hypothesis: str,
) -> dict:
    """The answer next to the gold, so a run can be read without opening the dataset."""
    return {
        "question_id": question.question_id,
        "dataset": dataset,
        "group_id": question.group_id,
        "category": question.question_type,
        "mode": mode,
        "hypothesis": hypothesis,
        "gold": question.gold,
    }


_MEASURE_SUMS = (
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

_TOOL_ACTIONS = {
    "search": "toolcall_queries",
    "expand_entity": "toolcall_expand_entity",
    "expand_edge": "toolcall_expand_edge",
    "expand_episode": "toolcall_expand_episode",
}


def toolcall_counts(rounds) -> dict[str, int]:
    """Executed tool calls. A call that returns no new facts still counts."""
    counts = {key: 0 for key in _TOOL_ACTIONS.values()}
    for round_log in rounds:
        key = _TOOL_ACTIONS.get(round_log.action)
        if key is not None:
            counts[key] += 1
    return counts


def measure_record(
    result,
    *,
    usage,
    model_turns: int,
    total_seconds: float,
    final_request,
    final_response,
) -> dict:
    from membase.live import context_tokens

    counts = toolcall_counts(result.rounds)
    context = context_tokens(result.fact_texts())
    return {
        "model_turns": model_turns,
        **counts,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cached_tokens": usage.cached_tokens,
        "context_tokens": context if context is not None else 0,
        "search_graphiti_seconds": round(
            sum(round_log.search_seconds for round_log in result.rounds), 3
        ),
        "total_seconds": round(total_seconds, 3),
        "final_request": final_request,
        "final_response": final_response,
    }


def total_record(questions: int, rows: list[dict]) -> dict:
    """Sums only. Averages and percentiles are a later pass over the question lines."""
    total = {"record": "total", "questions": questions}
    for key in _MEASURE_SUMS:
        total[key] = round(sum(row[key] for row in rows), 3)
    return total


async def ask_benchmark_question(
    graphiti,
    question: BenchmarkQuestion,
    *,
    mode: str,
    max_rounds: int,
) -> tuple[str, dict]:
    import time

    from membase.graphiti_memory import expand_edge, expand_entity, expand_episode, search_facts
    from membase.live import AnswerCall, TokenUse, answer_live, decision_session
    from membase.react import ask_once_async, ask_react_async

    text = posed_question(question)
    call = AnswerCall()

    def answer(question_text: str, facts):
        return answer_live(question_text, facts, call)

    async def search(query: str):
        return await search_facts(graphiti, query, question.group_id)

    async def expand(kind: str, uuid: str):
        started = time.perf_counter()
        if kind == "expand_entity":
            found = await expand_entity(graphiti, question.group_id, uuid)
        elif kind == "expand_episode":
            found = await expand_episode(graphiti, question.group_id, uuid)
        else:
            found = await expand_edge(graphiti, question.group_id, uuid)
        return found, time.perf_counter() - started

    started = time.perf_counter()
    if mode == "oneshot":
        result = await ask_once_async(text, search, answer)
        usage = call.usage
        model_turns = 0
        final_request, final_response = call.request, call.response
    elif mode == "react":
        session = decision_session()
        result = await ask_react_async(
            text,
            search,
            session,
            answer,
            max_rounds=max_rounds,
            expand=expand,
        )
        usage = TokenUse()
        usage.add(session.usage)
        usage.add(call.usage)
        model_turns = session.turns
        final_request, final_response = session.final_request, session.final_response
    else:
        raise ValueError(f"unknown mode {mode!r}")
    measured = measure_record(
        result,
        usage=usage,
        model_turns=model_turns,
        total_seconds=time.perf_counter() - started,
        final_request=final_request,
        final_response=final_response,
    )
    return result.answer, measured


async def ask_dataset(
    graphiti,
    dataset: str,
    item_id: str,
    *,
    group_id: str | None,
    mode: str,
    max_rounds: int,
    log_path: Path,
    metrics_path: Path,
    limit: int | None,
    per_category: int | None = None,
) -> tuple[str, int]:
    path = dataset_path(dataset)
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    questions = questions_for(dataset, select_item(dataset, load_json(path), item_id), group_id)
    if per_category is not None:
        questions = cap_per_category(questions, per_category)
    if limit is not None:
        questions = questions[:limit]
    if not questions:
        raise ValueError(f"no questions for {item_id}")
    done = logged_question_ids(log_path) & _metric_question_ids(metrics_path)
    pending = [question for question in questions if question.question_id not in done]
    print(
        f"ask {dataset} {item_id} selected={len(questions)} "
        f"stored={len(questions) - len(pending)} pending={len(pending)}",
        flush=True,
    )
    measured_rows = _stored_metric_rows(
        metrics_path, {question.question_id for question in questions if question.question_id in done}
    )
    for question in pending:
        hypothesis, measured = await _ask_with_retry(
            graphiti, question, mode=mode, max_rounds=max_rounds
        )
        append_jsonl(
            log_path,
            hypothesis_record(question, dataset=dataset, mode=mode, hypothesis=hypothesis),
        )
        row = {
            "question_id": question.question_id,
            "dataset": dataset,
            "group_id": question.group_id,
            "mode": mode,
            **measured,
        }
        append_jsonl(metrics_path, row)
        measured_rows.append(row)
        print(f"{question.question_id}\t{hypothesis}", flush=True)
    append_jsonl(metrics_path, total_record(len(questions), measured_rows))
    return questions[0].group_id, len(questions)


def _metric_question_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    found: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        question_id = row.get("question_id")
        if question_id and row.get("record") != "total":
            found.add(question_id)
    return found


def _stored_metric_rows(path: Path, question_ids: set[str]) -> list[dict]:
    """Latest metric line for each question already answered. Keeps one report segment."""
    if not path.is_file() or not question_ids:
        return []
    latest: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        question_id = row.get("question_id")
        if question_id in question_ids and row.get("record") != "total":
            latest[question_id] = row
    rows = list(latest.values())
    for row in rows:
        append_jsonl(path, row)
    return rows


async def _ask_with_retry(graphiti, question: BenchmarkQuestion, *, mode: str, max_rounds: int):
    import asyncio

    attempts = 3
    for attempt in range(1, attempts + 1):
        try:
            return await ask_benchmark_question(
                graphiti, question, mode=mode, max_rounds=max_rounds
            )
        except Exception as exc:
            if _fatal_ask_error(exc) or attempt == attempts:
                raise
            wait = 15 * attempt
            print(
                f"retry {attempt} {question.question_id} {type(exc).__name__}: {exc} sleep={wait}s",
                flush=True,
            )
            await asyncio.sleep(wait)


async def ingest_dataset(
    graphiti,
    dataset: str,
    item_id: str,
    group_id: str | None = None,
) -> tuple[str, int]:
    path = dataset_path(dataset)
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    item = select_item(dataset, load_json(path), item_id)
    messages = messages_for(dataset, item, group_id)
    count = await ingest_messages(graphiti, messages)
    return messages[0].group_id, count
