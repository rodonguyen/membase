"""Live OpenRouter calls for the ReAct decision and the final answer."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from openai import OpenAI

from membase.chat_turn import PLAN_SYSTEM, REPLY_SYSTEM, parse_plan
from membase.graphiti_memory import LLM_MODEL, OPENROUTER_BASE_URL, require_key
from membase.llm_log import show_llm
from membase.prompts import SYSTEM_PROMPT
from membase.react import Decision, Fact

load_dotenv()


@dataclass
class TokenUse:
    """Token counts from the provider, summed across calls."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0

    def add_response(self, response) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", 0) or 0)
        total = getattr(usage, "total_tokens", None)
        details = getattr(usage, "prompt_tokens_details", None)
        cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += int(total) if total is not None else prompt + completion
        self.cached_tokens += cached

    def add(self, other: TokenUse) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.cached_tokens += other.cached_tokens


@dataclass
class AnswerCall:
    """The separate answer request. Its tokens count. Its body is the hypothesis."""

    usage: TokenUse = field(default_factory=TokenUse)
    request: list[dict] | None = None
    response: dict | None = None

_openai: OpenAI | None = None


def _client() -> OpenAI:
    global _openai
    if _openai is None:
        _openai = OpenAI(api_key=require_key(), base_url=OPENROUTER_BASE_URL)
    return _openai


def _fact_block(facts: list[Fact]) -> str:
    if not facts:
        return "(no facts)"
    lines = []
    for fact in facts:
        text = fact.text.replace("\n", "\n  ")
        lines.append(f"- [{fact.kind} {fact.edge_id}] {text}")
    return "\n".join(lines)


_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search the knowledge graph with a new query.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "expand_entity",
            "description": "Load the edges and episodes directly connected to one entity uuid.",
            "parameters": {
                "type": "object",
                "properties": {"uuid": {"type": "string"}},
                "required": ["uuid"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "expand_episode",
            "description": "Load the entities and edges directly connected to one episode uuid.",
            "parameters": {
                "type": "object",
                "properties": {"uuid": {"type": "string"}},
                "required": ["uuid"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "expand_edge",
            "description": "Load one edge and the two entities it connects.",
            "parameters": {
                "type": "object",
                "properties": {"uuid": {"type": "string"}},
                "required": ["uuid"],
                "additionalProperties": False,
            },
        },
    },
]


def _tool_args(raw: str) -> dict:
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _decision_from_tool(name: str, args: dict) -> Decision:
    if name == "search":
        query = args.get("query")
        if isinstance(query, str) and query.strip():
            return Decision(enough=False, action="search", next_query=query.strip())
    elif name in ("expand_entity", "expand_episode", "expand_edge"):
        uuid = args.get("uuid")
        if isinstance(uuid, str) and uuid.strip():
            return Decision(enough=False, action=name, uuid=uuid.strip())
    return Decision(enough=False, action="bad_tool")


class DecisionSession:
    """One conversation per question. The model calls one tool, or none to stop.

    The first user message carries the question and the first search. Later results
    come back as tool messages. Earlier turns stay unchanged so a prefix cache can hit.
    The last request and response are kept. Earlier requests are not.
    """

    def __init__(self) -> None:
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.pending: list[dict] = []
        self.usage = TokenUse()
        self.turns = 0
        self.final_request: list[dict] | None = None
        self.final_response: dict | None = None

    def __call__(
        self,
        question: str,
        facts: list[Fact],
        sent: list[str],
        omitted: int = 0,
    ) -> Decision:
        block = _fact_block(facts)
        if omitted:
            block += f"\n\nomitted {omitted}"
        if not self.pending:
            query = sent[-1] if sent else question
            self.messages.append(
                {
                    "role": "user",
                    "content": f"Question: {question}\nQuery: {query}\nFacts:\n{block}",
                }
            )
        else:
            for index, call in enumerate(self.pending):
                content = block if index == 0 else "not run: only one tool call is executed per turn"
                self.messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": content}
                )
            self.pending.clear()
        sent_messages = list(self.messages)
        response = _client().chat.completions.create(
            model=os.environ.get("LLM_MODEL", LLM_MODEL),
            temperature=0,
            messages=sent_messages,
            tools=_TOOLS,
            parallel_tool_calls=False,
        )
        message = response.choices[0].message
        tool_calls = list(message.tool_calls or [])
        assistant: dict = {"role": "assistant", "content": message.content or None}
        if tool_calls:
            assistant["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in tool_calls
            ]
        self.messages.append(assistant)
        self.final_request = sent_messages
        self.final_response = assistant
        self.turns += 1
        turn_use = TokenUse()
        turn_use.add_response(response)
        self.usage.add(turn_use)
        if not tool_calls:
            decision = Decision(enough=True)
        else:
            first = tool_calls[0]
            self.pending.extend(assistant["tool_calls"])
            decision = _decision_from_tool(first.function.name, _tool_args(first.function.arguments))
        action = "enough" if decision.enough else (decision.action or "bad_tool")
        detail = decision.next_query or decision.uuid or "(none)"
        show_llm(
            f"decide {self.turns}",
            sent_messages,
            f"action: {action}\n"
            f"detail: {detail}\n"
            f"prompt_tokens: {turn_use.prompt_tokens}  "
            f"completion_tokens: {turn_use.completion_tokens}  "
            f"cached_tokens: {turn_use.cached_tokens}",
        )
        return decision


def decision_session() -> DecisionSession:
    return DecisionSession()


_PLAN_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "memory_plan",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "search": {"type": "boolean"},
                "query": {"type": ["string", "null"]},
                "store": {"type": "boolean"},
                "memory": {"type": ["string", "null"]},
            },
            "required": ["search", "query", "store", "memory"],
            "additionalProperties": False,
        },
    },
}


def _history_block(history: list[dict]) -> str:
    if not history:
        return "(none)"
    lines = []
    for turn in history[-8:]:
        role = turn.get("role") or "user"
        content = turn.get("content") or ""
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def plan_live(text: str, history: list[dict]):
    response = _client().chat.completions.create(
        model=os.environ.get("LLM_MODEL", LLM_MODEL),
        temperature=0,
        messages=[
            {"role": "system", "content": PLAN_SYSTEM},
            {
                "role": "user",
                "content": f"Recent talk:\n{_history_block(history)}\n\nLatest message:\n{text}",
            },
        ],
        response_format=_PLAN_SCHEMA,
    )
    return parse_plan(response.choices[0].message.content or "")


def reply_live(
    text: str,
    facts: list[Fact],
    history: list[dict],
    just_stored: str | None,
) -> str:
    stored = just_stored or "(nothing new)"
    response = _client().chat.completions.create(
        model=os.environ.get("LLM_MODEL", LLM_MODEL),
        temperature=0,
        messages=[
            {"role": "system", "content": REPLY_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Recent talk:\n{_history_block(history)}\n"
                    f"Latest message:\n{text}\n"
                    f"Facts from memory:\n{_fact_block(facts)}\n"
                    f"Fact just stored:\n{stored}"
                ),
            },
        ],
    )
    return (response.choices[0].message.content or "").strip()


def answer_live(question: str, facts: list[Fact], call: AnswerCall | None = None) -> str:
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
    show_llm("answer", messages, answer)
    if call is not None:
        call.usage.add_response(response)
        call.request = messages
        call.response = {"role": "assistant", "content": answer}
    return answer


def context_tokens(texts: list[str]) -> int | None:
    """Mem0 counted retrieved context with tiktoken cl100k_base. None if tiktoken is absent."""
    try:
        import tiktoken
    except ImportError:
        return None
    enc = tiktoken.get_encoding("cl100k_base")
    return sum(len(enc.encode(text)) for text in texts)


def result_record(result, *, group_id: str, question_type: str | None) -> dict:
    facts = result.fact_texts()
    search_s = sum(r.search_seconds for r in result.rounds)
    return {
        "question": result.question,
        "question_type": question_type,
        "group_id": group_id,
        "mode": result.mode,
        "stopped_because": result.stopped_because,
        "rounds_used": len(result.rounds),
        "answer": result.answer,
        "search_seconds": search_s,
        "context_tokens": context_tokens(facts),
        "rounds": [
            {
                "round": r.round,
                "query": r.query,
                "enough": r.enough,
                "next_query": r.next_query,
                "search_seconds": r.search_seconds,
                "facts": [{"edge_id": f.edge_id, "text": f.text} for f in r.facts],
            }
            for r in result.rounds
        ],
    }


def append_log(path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
