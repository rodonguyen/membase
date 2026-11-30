"""Graphiti calls. The library owns the graph. This module only adds and searches."""

from __future__ import annotations

import logging
import os
import re
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from graphiti_core import Graphiti
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.edges import EntityEdge
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.search.search_config import (
    EdgeReranker,
    EdgeSearchConfig,
    EdgeSearchMethod,
    EpisodeReranker,
    EpisodeSearchConfig,
    EpisodeSearchMethod,
    NodeReranker,
    NodeSearchConfig,
    NodeSearchMethod,
    SearchConfig,
)

from membase.llm_log import (
    append_ingest_log,
    format_ingest,
    format_ingest_error,
    show_ingest,
    show_ingest_error,
)
from membase.react import Fact

load_dotenv()

LLM_MODEL = os.environ.get("LLM_MODEL", "openai/gpt-4o-mini")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "qwen/qwen3-embedding-8b")
EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM", "4096"))
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "password")
INGEST_DIR = Path("data/runs/ingest")
_ingest_logs: dict[tuple[str, str], Path] = {}


def require_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is missing from the environment or .env")
    return key


def build_graphiti():
    key = require_key()
    llm_config = LLMConfig(
        api_key=key,
        model=LLM_MODEL,
        small_model=LLM_MODEL,
        base_url=OPENROUTER_BASE_URL,
    )
    llm_client = OpenAIGenericClient(config=llm_config)
    embedder = OpenAIEmbedder(
        config=OpenAIEmbedderConfig(
            api_key=key,
            embedding_model=EMBEDDING_MODEL,
            embedding_dim=EMBEDDING_DIM,
            base_url=OPENROUTER_BASE_URL,
        )
    )
    return Graphiti(
        NEO4J_URI,
        NEO4J_USER,
        NEO4J_PASSWORD,
        llm_client=llm_client,
        embedder=embedder,
        cross_encoder=OpenAIRerankerClient(client=llm_client, config=llm_config),
    )


async def ensure_indices(graphiti) -> None:
    """One index build. Neo4jDriver already schedules it when the loop is running."""
    task = getattr(graphiti.driver, "_init_task", None)
    if task is not None:
        await task
        return
    await graphiti.build_indices_and_constraints()


_LONGMEMEVAL_DATE = "%Y/%m/%d (%a) %H:%M"
_LOCOMO_DATE = "%I:%M %p on %d %B, %Y"


def parse_reference_time(value: datetime | str) -> datetime:
    """Session dates from LongMemEval and LoCoMo, or an ISO timestamp.

    Graphiti dates a fact from this value. A missing zone is treated as UTC.
    """
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value
    text = value.strip()
    if text.endswith(" UTC"):
        text = text[: -len(" UTC")].strip()
    for fmt in (_LONGMEMEVAL_DATE, _LOCOMO_DATE):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"unrecognised session date: {value!r}") from exc
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


class _WarningCapture(logging.Handler):
    """Graphiti warnings for this one add_episode, such as a missing edge endpoint."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def _iso(value) -> str | None:
    if value is None:
        return None
    iso = getattr(value, "isoformat", None)
    return iso() if iso else str(value)


def _endpoint(names: dict[str, str], uuid: str) -> str:
    return names.get(uuid) or uuid


def ingest_record(
    result,
    *,
    group_id: str,
    name: str,
    seconds: float,
    index: int | None,
    total: int | None,
    warnings: list[str],
) -> dict:
    """The episode Graphiti stored, plus the entities, fact edges, and mentions it returned."""
    nodes = list(result.nodes or [])
    edges = list(result.edges or [])
    mentions = list(result.episodic_edges or [])
    episode = result.episode
    names = {node.uuid: node.name for node in nodes}
    return {
        "ok": True,
        "group_id": group_id,
        "name": name,
        "index": index,
        "of": total,
        "seconds": round(seconds, 3),
        "warnings": warnings,
        "episode": {
            "uuid": episode.uuid,
            "name": episode.name,
            "valid_at": _iso(getattr(episode, "valid_at", None)),
            "content": episode.content,
        },
        "entities": [
            {"uuid": node.uuid, "name": node.name, "summary": node.summary or ""}
            for node in nodes
        ],
        "edges": [
            {
                "uuid": edge.uuid,
                "name": edge.name,
                "fact": edge.fact,
                "source": _endpoint(names, edge.source_node_uuid),
                "source_uuid": edge.source_node_uuid,
                "target": _endpoint(names, edge.target_node_uuid),
                "target_uuid": edge.target_node_uuid,
                "valid_at": _iso(getattr(edge, "valid_at", None)),
                "invalid_at": _iso(getattr(edge, "invalid_at", None)),
            }
            for edge in edges
        ],
        "mentions": [
            {
                "uuid": mention.uuid,
                "entity": _endpoint(names, mention.target_node_uuid),
                "entity_uuid": mention.target_node_uuid,
            }
            for mention in mentions
        ],
    }


def ingest_log_path(
    group_id: str,
    directory: Path = INGEST_DIR,
    *,
    stamp: str | None = None,
    pid: int | None = None,
) -> Path:
    """One file per process and group. A second ingest of the same group gets its own file."""
    key = (str(directory), group_id)
    cached = _ingest_logs.get(key)
    if cached is not None:
        return cached
    stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    pid = os.getpid() if pid is None else pid
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", group_id).strip("._") or "group"
    path = directory / f"ingest-{safe}-{stamp}-{pid}.log"
    _ingest_logs[key] = path
    return path


def _write_ingest_log(path: Path, text: str, *, group_id: str) -> None:
    try:
        new = not path.exists()
        if new:
            started = datetime.now(timezone.utc).isoformat(timespec="seconds")
            print(f"[ingest] log {path}")
            append_ingest_log(path, f"group={group_id} pid={os.getpid()} started={started}")
        append_ingest_log(path, text)
    except OSError as exc:
        print(f"[ingest] log write failed {path}: {exc}")


async def add_text(
    graphiti,
    text: str,
    group_id: str,
    name: str | None = None,
    reference_time: datetime | str | None = None,
    *,
    index: int | None = None,
    total: int | None = None,
    log_path: Path | None = None,
):
    """Write one episode. reference_time is the session date, not the clock time of the run."""
    when = (
        datetime.now(timezone.utc)
        if reference_time is None
        else parse_reference_time(reference_time)
    )
    episode_name = name or text[:80]
    handler = _WarningCapture()
    library_log = logging.getLogger("graphiti_core")
    library_log.addHandler(handler)
    started = time.perf_counter()
    try:
        try:
            result = await graphiti.add_episode(
                name=episode_name,
                episode_body=text,
                source_description="membase",
                reference_time=when,
                source=EpisodeType.message,
                group_id=group_id,
            )
        except Exception as exc:
            record = {
                "ok": False,
                "group_id": group_id,
                "name": episode_name,
                "index": index,
                "of": total,
                "reference_time": when.isoformat(),
                "body": text,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "warnings": list(handler.lines),
            }
            show_ingest_error(record)
            _write_ingest_log(
                log_path or ingest_log_path(group_id),
                format_ingest_error(record),
                group_id=group_id,
            )
            raise
        if result is None:
            return None
        record = ingest_record(
            result,
            group_id=group_id,
            name=episode_name,
            seconds=time.perf_counter() - started,
            index=index,
            total=total,
            warnings=list(handler.lines),
        )
        show_ingest(record)
        _write_ingest_log(
            log_path or ingest_log_path(group_id),
            format_ingest(record),
            group_id=group_id,
        )
        return result
    finally:
        library_log.removeHandler(handler)


def _date_stamp(valid_at, invalid_at) -> str:
    start = valid_at.isoformat() if valid_at else "date unknown"
    end = invalid_at.isoformat() if invalid_at else "present"
    return f"(valid {start}; invalid {end})"


def memory_search_config(limit: int) -> SearchConfig:
    """Edges, entity summaries, and episodes. Same RRF hybrid the one-shot path already used."""
    return SearchConfig(
        edge_config=EdgeSearchConfig(
            search_methods=[EdgeSearchMethod.bm25, EdgeSearchMethod.cosine_similarity],
            reranker=EdgeReranker.rrf,
        ),
        node_config=NodeSearchConfig(
            search_methods=[NodeSearchMethod.bm25, NodeSearchMethod.cosine_similarity],
            reranker=NodeReranker.rrf,
        ),
        episode_config=EpisodeSearchConfig(
            search_methods=[EpisodeSearchMethod.bm25],
            reranker=EpisodeReranker.rrf,
        ),
        limit=limit,
    )


def facts_from_search(edges, nodes, episodes) -> list[Fact]:
    """Dated fact edges, then entity summaries, then the raw episode when it is not already listed."""
    facts: list[Fact] = []
    seen: set[str] = set()

    def add(item_id: str, text: str, kind: str) -> None:
        if not text or text in seen:
            return
        seen.add(text)
        facts.append(Fact(edge_id=item_id, text=text, kind=kind))

    for edge in edges:
        fact = getattr(edge, "fact", None)
        if not fact:
            continue
        stamp = _date_stamp(getattr(edge, "valid_at", None), getattr(edge, "invalid_at", None))
        add(str(edge.uuid), f"{fact} {stamp}", "edge")
    for node in nodes:
        name = (getattr(node, "name", None) or "").strip()
        summary = (getattr(node, "summary", None) or "").strip()
        if not name or not summary:
            continue
        add(str(node.uuid), f"{name}: {summary}", "entity")
    for episode in episodes:
        content = getattr(episode, "content", None)
        if not content:
            continue
        valid_at = getattr(episode, "valid_at", None)
        text = content if valid_at is None else f"{content} (valid {valid_at.isoformat()})"
        add(str(episode.uuid), text, "episode")
    return facts


def _same_group(item, group_id: str) -> bool:
    return getattr(item, "group_id", None) == group_id


def _missing(uuid: str, kind: str) -> list[Fact]:
    return [Fact(uuid, "not found", kind)]


async def expand_entity(graphiti, group_id: str, uuid: str) -> list[Fact]:
    edges = await EntityEdge.get_by_node_uuid(graphiti.driver, uuid)
    episodes = await EpisodicNode.get_by_entity_node_uuid(graphiti.driver, uuid)
    edges = [edge for edge in edges if _same_group(edge, group_id)]
    episodes = [episode for episode in episodes if _same_group(episode, group_id)]
    if not edges and not episodes:
        return _missing(uuid, "entity")
    return facts_from_search(edges, [], episodes)


async def expand_episode(graphiti, group_id: str, uuid: str) -> list[Fact]:
    try:
        episode = await EpisodicNode.get_by_uuid(graphiti.driver, uuid)
    except NodeNotFoundError:
        return _missing(uuid, "episode")
    if not _same_group(episode, group_id):
        return _missing(uuid, "episode")
    results = await graphiti.get_nodes_and_edges_by_episode([uuid])
    edges = [edge for edge in results.edges if _same_group(edge, group_id)]
    nodes = [node for node in results.nodes if _same_group(node, group_id)]
    facts = facts_from_search(edges, nodes, [])
    return facts or _missing(uuid, "episode")


async def expand_edge(graphiti, group_id: str, uuid: str) -> list[Fact]:
    try:
        edge = await EntityEdge.get_by_uuid(graphiti.driver, uuid)
    except (EdgeNotFoundError, NodeNotFoundError):
        return _missing(uuid, "edge")
    if not _same_group(edge, group_id):
        return _missing(uuid, "edge")
    nodes = []
    for node_uuid in (edge.source_node_uuid, edge.target_node_uuid):
        try:
            node = await EntityNode.get_by_uuid(graphiti.driver, node_uuid)
        except NodeNotFoundError:
            continue
        if _same_group(node, group_id):
            nodes.append(node)
    facts = facts_from_search([edge], nodes, [])
    seen = {fact.edge_id for fact in facts}
    for node in nodes:
        if str(node.uuid) in seen:
            continue
        name = (node.name or "").strip() or node.uuid
        facts.append(Fact(str(node.uuid), f"{name}: (no summary)", "entity"))
    return facts


async def search_facts(
    graphiti, query: str, group_id: str, limit: int = 10
) -> tuple[list[Fact], float]:
    started = time.perf_counter()
    results = await graphiti.search_(
        query,
        config=memory_search_config(limit),
        group_ids=[group_id],
    )
    elapsed = time.perf_counter() - started
    return facts_from_search(results.edges, results.nodes, results.episodes), elapsed
