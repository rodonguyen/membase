"""Ingest one LoCoMo conversation, or LongMemEval questions one after another.

Episode names already stored in the group are skipped, so a rerun continues.
A failed turn is retried. A credit error stops the process.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from membase.benchmark import (  # noqa: E402
    LOCOMO_PATH,
    LONGMEMEVAL_PATH,
    locomo_messages,
    longmemeval_messages,
    select_locomo,
)
from membase.graphiti_memory import (  # noqa: E402
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    add_text,
    build_graphiti,
    ensure_indices,
)

STATUS_DIR = ROOT / "data" / "runs" / "ingest" / "overnight"
ATTEMPTS = 4


def _title(text: str) -> None:
    try:
        ctypes.windll.kernel32.SetConsoleTitleW(text)
    except Exception:
        pass


def _status_path(dataset: str, item_id: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in item_id)
    return STATUS_DIR / f"{dataset}-{safe}.json"


def write_status(payload: dict) -> None:
    payload["updated"] = datetime.now(timezone.utc).isoformat()
    path = _status_path(payload["dataset"], payload["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.25 * (attempt + 1))


def stored_names(group_id: str) -> set[str]:
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        with driver.session() as session:
            rows = session.run(
                "MATCH (e:Episodic) WHERE e.group_id = $g RETURN e.name AS name",
                g=group_id,
            )
            return {row["name"] for row in rows if row["name"]}
    finally:
        driver.close()


def _fatal(exc: BaseException) -> bool:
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


def load_longmemeval_item(path: Path, question_id: str) -> dict:
    """One question object. The file is about 277 MB, so it is not loaded whole."""
    needle = f'"{question_id}"'.encode()
    found = _find(path, needle)
    if found is None:
        raise ValueError(f"no LongMemEval question {question_id!r}")
    with path.open("rb") as handle:
        start = _object_start(handle, found)
        handle.seek(start)
        raw = _read_object(handle)
    return json.loads(raw)


def _find(path: Path, needle: bytes) -> int | None:
    overlap = b""
    offset = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                return None
            buf = overlap + chunk
            base = offset - len(overlap)
            idx = buf.find(needle)
            if idx != -1:
                return base + idx
            overlap = buf[-len(needle) :]
            offset += len(chunk)


def _object_start(handle, found: int) -> int:
    start_window = max(0, found - 400)
    handle.seek(start_window)
    window = handle.read(found - start_window)
    rel = window.rfind(b"{")
    if rel < 0:
        raise ValueError(f"no object start near offset {found}")
    return start_window + rel


def _read_object(handle) -> bytes:
    raw = bytearray()
    depth = 0
    in_string = False
    escape = False
    started = False
    while True:
        chunk = handle.read(1024 * 1024)
        if not chunk:
            raise ValueError("unterminated LongMemEval object")
        for index, byte in enumerate(chunk):
            raw.append(byte)
            char = chr(byte)
            if escape:
                escape = False
                continue
            if in_string:
                if char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
                started = True
            elif char == "}":
                depth -= 1
                if started and depth == 0:
                    handle.seek(handle.tell() - (len(chunk) - index - 1))
                    return bytes(raw)
        # keep reading


def messages_for(dataset: str, item_id: str):
    if dataset == "locomo":
        data = json.loads(LOCOMO_PATH.read_text(encoding="utf-8"))
        return locomo_messages(select_locomo(data, item_id))
    if dataset == "longmemeval":
        item = load_longmemeval_item(LONGMEMEVAL_PATH, item_id)
        return longmemeval_messages(item)
    raise ValueError(f"unknown dataset {dataset!r}")


async def ingest_item(dataset: str, item_id: str, graphiti) -> None:
    messages = messages_for(dataset, item_id)
    group_id = messages[0].group_id
    present = stored_names(group_id)
    pending = sum(1 for message in messages if message.name not in present)
    print(
        f"[ingest] resume {dataset} {item_id} group={group_id} "
        f"stored={len(present)} pending={pending} of {len(messages)}",
        flush=True,
    )
    _title(f"ingest {dataset} {item_id}")
    done = len(messages) - pending
    write_status(
        {
            "dataset": dataset,
            "id": item_id,
            "group_id": group_id,
            "pid": os.getpid(),
            "total": len(messages),
            "done": done,
            "status": "running" if pending else "done",
        }
    )
    if pending == 0:
        return
    for index, message in enumerate(messages, start=1):
        if message.name in present:
            continue
        for attempt in range(1, ATTEMPTS + 1):
            try:
                await add_text(
                    graphiti,
                    message.body,
                    message.group_id,
                    name=message.name,
                    reference_time=message.reference_time,
                    index=index,
                    total=len(messages),
                )
                break
            except Exception as exc:
                if _fatal(exc) or attempt == ATTEMPTS:
                    write_status(
                        {
                            "dataset": dataset,
                            "id": item_id,
                            "group_id": group_id,
                            "pid": os.getpid(),
                            "total": len(messages),
                            "done": done,
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    raise
                if message.name in stored_names(group_id):
                    break
                wait = 15 * attempt
                print(
                    f"[ingest] retry {attempt} {item_id} {message.name} "
                    f"{type(exc).__name__}: {exc} sleep={wait}s",
                    flush=True,
                )
                await asyncio.sleep(wait)
        done += 1
        present.add(message.name)
        write_status(
            {
                "dataset": dataset,
                "id": item_id,
                "group_id": group_id,
                "pid": os.getpid(),
                "total": len(messages),
                "done": done,
                "status": "running",
            }
        )
    write_status(
        {
            "dataset": dataset,
            "id": item_id,
            "group_id": group_id,
            "pid": os.getpid(),
            "total": len(messages),
            "done": done,
            "status": "done",
        }
    )


async def run(dataset: str, item_ids: list[str]) -> int:
    graphiti = build_graphiti()
    try:
        await ensure_indices(graphiti)
        for item_id in item_ids:
            await ingest_item(dataset, item_id, graphiti)
    except Exception as exc:
        print(f"[ingest] stop {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        close = getattr(graphiti, "close", None)
        if close is not None:
            await close()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("locomo", "longmemeval"))
    parser.add_argument("--id", action="append", required=True)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run(args.dataset, args.id)))


if __name__ == "__main__":
    main()
