"""Print a language-model call, one ReAct round, or one ingest turn as readable text."""

from pathlib import Path


def _one_line(text: str, limit: int = 160) -> str:
    flat = " ".join((text or "").split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 3] + "..."


def format_ingest(record: dict) -> str:
    """One stored turn: the episode, the entities, the fact edges, and the mentions."""
    progress = ""
    if record.get("index") and record.get("of"):
        progress = f" {record['index']}/{record['of']}"
    episode = record["episode"]
    lines = [
        (
            f"[ingest{progress}] group={record['group_id']} name={record['name']} "
            f"{record['seconds']:.3f}s entities={len(record['entities'])} "
            f"edges={len(record['edges'])} mentions={len(record['mentions'])}"
        ),
        f"  episode {episode['uuid']} valid={episode['valid_at']}",
    ]
    for node in record["entities"]:
        lines.append(f"  entity {node['name']} {node['uuid']} {_one_line(node['summary'])}")
    for edge in record["edges"]:
        invalid = edge["invalid_at"] or "present"
        marker = " invalidated" if edge["invalid_at"] else ""
        lines.append(
            f"  edge {edge['name']}{marker} {edge['uuid']} "
            f"{edge['source']} -> {edge['target']} | {_one_line(edge['fact'])} "
            f"valid={edge['valid_at']} invalid={invalid}"
        )
    for mention in record["mentions"]:
        lines.append(f"  mention {mention['uuid']} -> {mention['entity']}")
    for warning in record.get("warnings") or []:
        lines.append(f"  warn {warning}")
    return "\n".join(lines)


def show_ingest(record: dict) -> None:
    print(format_ingest(record))


def format_ingest_error(record: dict) -> str:
    """The turn that failed, the text that was sent, and the traceback."""
    rule = "=" * 12
    progress = ""
    if record.get("index") and record.get("of"):
        progress = f" {record['index']}/{record['of']}"
    lines = [
        f"{rule} ingest error {rule}",
        (
            f"[ingest{progress}] group={record['group_id']} name={record['name']} "
            f"at={record['reference_time']}"
        ),
        record["body"],
        "",
        f"[{record['error_type']}] {record['error']}",
    ]
    traceback = (record.get("traceback") or "").rstrip()
    if traceback:
        lines.append(traceback)
    for warning in record.get("warnings") or []:
        lines.append(f"warn {warning}")
    lines.append(rule)
    return "\n".join(lines)


def show_ingest_error(record: dict) -> None:
    print()
    print(format_ingest_error(record))


def append_ingest_log(path: Path, text: str) -> None:
    """Append one readable block. Concurrent runs use different files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text.rstrip() + "\n\n")


def show_round(
    round_n: int,
    query: str,
    seconds: float,
    returned: int,
    new: int,
    total: int,
    omitted: int = 0,
) -> None:
    print(
        f'[round {round_n}] query="{query}" search={seconds:.3f}s '
        f"returned={returned} new={new} total={total} omitted={omitted}"
    )


def show_stop(round_n: int, reason: str) -> None:
    print(f"[round {round_n}] stop={reason}")


def _message_text(message: dict) -> str:
    parts = []
    content = message.get("content")
    if content:
        parts.append(content)
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        parts.append(f"tool {function.get('name')} {function.get('arguments')}")
    return "\n".join(parts)


def show_llm(title: str, messages: list[dict], result: str) -> None:
    rule = "=" * 12
    print(f"\n{rule} {title} {rule}")
    for message in messages:
        print(f"\n[{message['role']}]")
        print(_message_text(message))
    print("\n[result]")
    print(result)
    print(rule)
