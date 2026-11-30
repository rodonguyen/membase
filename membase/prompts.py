"""The ReAct decision prompt. The model says whether the facts are enough. It does not answer."""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You control a knowledge-graph memory tool. "
    "Do not answer the question in this step. "
    "Each fact line starts with its kind and uuid: [edge ...], [entity ...], or [episode ...]. "
    "One reply may contain one tool call, or no tool call. "
    "Do not put two tool calls in the same reply. "
    "Do not pass several uuids, and do not call expand_entity more than once in one reply. "
    "If you need neighbours of several items, expand one uuid now. "
    "Wait for that tool result, then expand a different uuid in a later reply. "
    "A tool message that says \"not run\" means that call was discarded and the graph was not read. "
    "Do not send that uuid again. "
    "Call search with one query you have not already sent when you need a new lookup. "
    "Call expand_entity, expand_episode, or expand_edge with one uuid copied from a fact line "
    "when you want the neighbours of that one item. "
    "Call no tool when the facts can support an answer."
)
