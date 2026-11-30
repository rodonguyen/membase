"""ReAct loop over a memory search tool.

The model does not receive a fixed retrieval. Each round it sees the facts so far
and returns whether they are enough and, if not, a next query. The scored answer
is written afterwards by the same answer function one-shot uses.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable

from membase.llm_log import show_round, show_stop

MAX_ROUNDS = 30
NEW_FACTS_CAP = 50


@dataclass
class Fact:
    edge_id: str
    text: str
    kind: str = "edge"


@dataclass
class Decision:
    enough: bool
    next_query: str | None = None
    answer: str | None = None
    action: str | None = None
    uuid: str | None = None


@dataclass
class RoundLog:
    round: int
    query: str
    facts: list[Fact]
    search_seconds: float
    enough: bool | None = None
    next_query: str | None = None
    action: str = "search"


@dataclass
class AskResult:
    question: str
    mode: str
    answer: str
    rounds: list[RoundLog] = field(default_factory=list)
    stopped_because: str = ""

    def fact_texts(self) -> list[str]:
        seen: list[str] = []
        for round_log in self.rounds:
            for fact in round_log.facts:
                if fact.text not in seen:
                    seen.append(fact.text)
        return seen


SearchFn = Callable[[str], tuple[list[Fact], float]]
DecideFn = Callable[..., Decision]
AnswerFn = Callable[[str, list[Fact]], str]


def _json_object(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        text = text.rsplit("```", 1)[0]
    return json.loads(text)


def parse_decision(raw: str) -> Decision:
    data = _json_object(raw)
    nxt = data.get("next_query")
    answer = data.get("answer")
    return Decision(
        enough=bool(data.get("enough")),
        next_query=nxt if isinstance(nxt, str) and nxt.strip() else None,
        answer=answer if isinstance(answer, str) and answer.strip() else None,
    )


def _merge(existing: list[Fact], new: list[Fact]) -> list[Fact]:
    seen = {fact.edge_id for fact in existing}
    out = list(existing)
    for fact in new:
        if fact.edge_id in seen:
            continue
        seen.add(fact.edge_id)
        out.append(fact)
    return out


@dataclass
class _Step:
    """One beat of the search loop. decision is None until that search has returned."""

    round: int
    query: str
    found: list[Fact] | None = None
    seconds: float = 0.0
    decision: Decision | None = None
    facts: list[Fact] | None = None
    final: str | None = None
    reason: str | None = None
    action: str = "search"


def _cap_new(existing: list[Fact], found: list[Fact]) -> tuple[list[Fact], int]:
    seen = {fact.edge_id for fact in existing}
    fresh = [fact for fact in found if fact.edge_id not in seen]
    omitted = max(0, len(fresh) - NEW_FACTS_CAP)
    return fresh[:NEW_FACTS_CAP], omitted


async def _search_rounds(
    question: str,
    search,
    decide: DecideFn,
    answer: AnswerFn,
    *,
    max_rounds: int,
    query: str,
    expand=None,
) -> AsyncIterator[_Step]:
    """Yield before each round, then the round. The first round searches the question."""
    facts: list[Fact] = []
    sent: list[str] = []
    pending = ("search", query)
    for n in range(1, max_rounds + 1):
        kind, arg = pending
        label = arg if kind == "search" else f"{kind} {arg}"
        yield _Step(round=n, query=label, action=kind)
        if kind == "search":
            found, seconds = await search(arg)
            sent.append(arg)
        elif expand is None:
            found, seconds = [Fact(arg, "expand is not available on this path", kind)], 0.0
        else:
            found, seconds = await expand(kind, arg)
        fresh, omitted = _cap_new(facts, found)
        facts = _merge(facts, fresh)
        show_round(n, label, seconds, len(found), len(fresh), len(facts), omitted)
        decision = decide(question, fresh, sent, omitted)
        if decision.enough or n == max_rounds:
            reason = "enough" if decision.enough else "cap"
            final = answer(question, facts)
        elif decision.action == "search":
            nxt = (decision.next_query or "").strip()
            if not nxt or nxt in sent:
                final, reason = answer(question, facts), "no_new_query"
            else:
                final, reason = None, None
                pending = ("search", nxt)
        elif decision.action in ("expand_entity", "expand_episode", "expand_edge") and decision.uuid:
            final, reason = None, None
            pending = (decision.action, decision.uuid)
        else:
            final, reason = answer(question, facts), "bad_tool"
        yield _Step(
            round=n,
            query=label,
            found=fresh,
            seconds=seconds,
            decision=decision,
            facts=facts,
            final=final,
            reason=reason,
            action=kind,
        )
        if reason:
            show_stop(n, reason)
            return


def ask_react(
    question: str,
    search: SearchFn,
    decide: DecideFn,
    answer: AnswerFn,
    *,
    max_rounds: int = MAX_ROUNDS,
    expand=None,
) -> AskResult:
    """Search, then let the model stop or query again. Cap is max_rounds."""

    async def search_async(query: str):
        return search(query)

    return asyncio.run(
        ask_react_async(
            question,
            search_async,
            decide,
            answer,
            max_rounds=max_rounds,
            expand=None if expand is None else _sync_expand(expand),
        )
    )


def _sync_expand(expand):
    async def run(kind: str, uuid: str):
        return expand(kind, uuid)

    return run


async def ask_react_async(
    question: str,
    search,
    decide: DecideFn,
    answer: AnswerFn,
    *,
    max_rounds: int = MAX_ROUNDS,
    expand=None,
) -> AskResult:
    """Same stop rules as ask_react. search is async and returns (facts, seconds)."""
    result = AskResult(question=question, mode="react", answer="")
    facts: list[Fact] = []
    async for step in _search_rounds(
        question,
        search,
        decide,
        answer,
        max_rounds=max_rounds,
        query=question,
        expand=expand,
    ):
        decision = step.decision
        if decision is None:
            continue
        facts = step.facts or []
        result.rounds.append(
            RoundLog(
                round=step.round,
                query=step.query,
                facts=list(step.found or []),
                search_seconds=step.seconds,
                enough=decision.enough,
                next_query=decision.next_query,
                action=step.action,
            )
        )
        if step.reason:
            result.answer = step.final or ""
            result.stopped_because = step.reason
            return result
    result.answer = answer(question, facts)
    result.stopped_because = "cap"
    return result


def ask_once(
    question: str,
    search: SearchFn,
    answer: AnswerFn,
) -> AskResult:
    """One search, then an answer. No second call to the graph."""

    async def search_async(query: str):
        return search(query)

    return asyncio.run(ask_once_async(question, search_async, answer))


async def ask_once_async(
    question: str,
    search,
    answer: AnswerFn,
) -> AskResult:
    """Same one-search path as ask_once. search is async and returns (facts, seconds)."""
    found, seconds = await search(question)
    return AskResult(
        question=question,
        mode="oneshot",
        answer=answer(question, found),
        rounds=[
            RoundLog(round=1, query=question, facts=list(found), search_seconds=seconds)
        ],
        stopped_because="oneshot",
    )
