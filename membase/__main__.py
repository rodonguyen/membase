"""Graphiti memory CLI.

Typical use:
  python -m membase store "I live in Brisbane" --group demo
  python -m membase search "Where do I live?" --group demo
  python -m membase ask "Where do I live?" --group demo --mode react
"""

from __future__ import annotations

import argparse
from pathlib import Path

_EPILOG = """
Typical use:
  python -m membase store "I live in Brisbane" --group demo
  python -m membase search "Where do I live?" --group demo
  python -m membase ask "Where do I live?" --group demo --mode react
  python -m membase ask "Where do I live?" --group demo --mode oneshot
""".strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Graphiti memory on local Neo4j, with a ReAct search loop.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True, metavar="command")

    store_p = sub.add_parser(
        "store",
        help="write one utterance into the Graphiti knowledge graph",
    )
    store_p.add_argument("text")
    store_p.add_argument("--group", default="kgr", help="conversation partition")
    store_p.add_argument(
        "--at",
        default=None,
        help="session date for the episode (LongMemEval, LoCoMo, or ISO). Default is now",
    )

    search_p = sub.add_parser(
        "search",
        help="one Graphiti search; prints fact edges",
    )
    search_p.add_argument("text")
    search_p.add_argument("--group", default="kgr")

    ask_p = sub.add_parser(
        "ask",
        help="answer from the graph; oneshot or a ReAct loop",
    )
    ask_p.add_argument("text")
    ask_p.add_argument("--group", default="kgr")
    ask_p.add_argument(
        "--mode",
        choices=("oneshot", "react"),
        default="react",
    )
    ask_p.add_argument("--max-rounds", type=int, default=30)
    ask_p.add_argument(
        "--question-type",
        default=None,
        help="LongMemEval type, stored on the log row",
    )
    ask_p.add_argument(
        "--log",
        type=Path,
        default=Path("data/runs/ask/asks.jsonl"),
        help="JSONL trace (gitignored under data/)",
    )

    bench_p = sub.add_parser(
        "bench-ingest",
        help="write every raw line of one conversation or one question",
        description=(
            "Benchmark ingest. Separate from chat.\n"
            "One LoCoMo sample_id, or one LongMemEval question_id, becomes one group. "
            "Every line is stored as speaker: text with that session's date. "
            "Nothing is paraphrased, and nothing is searched.\n\n"
            "Examples:\n"
            "  python -m membase bench-ingest locomo --id conv-26\n"
            "  python -m membase bench-ingest longmemeval --id e47becba\n"
            "  python -m membase bench-ingest longmemeval --id e47becba --group e47becba-v2"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    bench_p.add_argument("dataset", choices=("locomo", "longmemeval"))
    bench_p.add_argument(
        "--id",
        required=True,
        help="LoCoMo sample_id or LongMemEval question_id",
    )
    bench_p.add_argument(
        "--group",
        default=None,
        help="graph partition; default is the id, so a new id keeps the previous ingest",
    )

    ask_bench_p = sub.add_parser(
        "bench-ask",
        help="ask the dataset question and append a judge hypothesis line",
        description=(
            "The history must already be in the group (bench-ingest).\n"
            "Writes JSONL the LongMemEval judge reads: "
            '{"question_id": "...", "hypothesis": "..."}.\n'
            "LoCoMo uses one group per conversation and writes one line per question. "
            "LongMemEval uses one group per question id.\n\n"
            "Examples:\n"
            "  python -m membase bench-ask longmemeval --id e47becba --mode react\n"
            "  python -m membase bench-ask locomo --id conv-26 --mode oneshot --limit 1\n"
            "  python -m membase bench-ask locomo --id conv-49 --workers 20 --judge "
            "--derive-oneshot data/runs/locomo/conv-49-oneshot "
            "--log data/runs/locomo/conv-49/hypotheses.jsonl "
            "--metrics data/runs/locomo/conv-49/metrics.jsonl"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ask_bench_p.add_argument("dataset", choices=("locomo", "longmemeval"))
    ask_bench_p.add_argument("--id", required=True)
    ask_bench_p.add_argument("--group", default=None)
    ask_bench_p.add_argument("--mode", choices=("oneshot", "react"), default="react")
    ask_bench_p.add_argument("--max-rounds", type=int, default=30)
    ask_bench_p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="ask only the first N questions; default is every question for that id",
    )
    ask_bench_p.add_argument(
        "--per-category",
        type=int,
        default=None,
        help="ask the first N questions of each category, in file order",
    )
    ask_bench_p.add_argument(
        "--log",
        type=Path,
        default=Path("data/runs/ask/hypotheses.jsonl"),
        help="appended answer file: question, hypothesis, and gold",
    )
    ask_bench_p.add_argument(
        "--metrics",
        type=Path,
        default=Path("data/runs/ask/bench-metrics.jsonl"),
        help="appended counts, tokens, and the last model request",
    )
    ask_bench_p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="questions in flight; 1 asks one at a time",
    )
    ask_bench_p.add_argument(
        "--judge",
        action="store_true",
        help="judge categories 1-4 after the asks, with the same worker count",
    )
    ask_bench_p.add_argument(
        "--derive-oneshot",
        type=Path,
        default=None,
        help="write one-shot answers from the first search block into this directory",
    )

    args = parser.parse_args()
    _graphiti_command(args)


def _graphiti_command(args) -> None:
    import asyncio
    import time

    from membase.graphiti_memory import (
        add_text,
        build_graphiti,
        ensure_indices,
        expand_edge,
        expand_entity,
        expand_episode,
        search_facts,
    )
    from membase.live import answer_live, append_log, decision_session, result_record
    from membase.react import Fact, ask_once_async, ask_react_async

    async def run():
        graphiti = build_graphiti()
        try:
            await ensure_indices(graphiti)

            if args.cmd == "store":
                await add_text(graphiti, args.text, args.group, reference_time=args.at)
                print(f"stored in group {args.group}")
                return
            if args.cmd == "bench-ingest":
                from membase.benchmark import ingest_dataset

                group, count = await ingest_dataset(
                    graphiti, args.dataset, args.id, args.group
                )
                print(f"ingested {count} lines into group {group}")
                return
            if args.cmd == "bench-ask":
                from membase.bench_report import write_reports

                if args.workers < 1:
                    raise SystemExit("--workers must be at least 1")
                if args.workers == 1:
                    from membase.benchmark import ask_dataset

                    group, count = await ask_dataset(
                        graphiti,
                        args.dataset,
                        args.id,
                        group_id=args.group,
                        mode=args.mode,
                        max_rounds=args.max_rounds,
                        log_path=args.log,
                        metrics_path=args.metrics,
                        limit=args.limit,
                        per_category=args.per_category,
                    )
                else:
                    from membase.parallel_ask import ask_files, silence_logs

                    silence_logs()
                    group, count = ask_files(
                        args.dataset,
                        args.id,
                        group_id=args.group,
                        mode=args.mode,
                        max_rounds=args.max_rounds,
                        log_path=args.log,
                        metrics_path=args.metrics,
                        limit=args.limit,
                        per_category=args.per_category,
                        workers=args.workers,
                    )
                print(f"asked {count} questions in group {group}")
                print(f"log {args.log}")
                print(f"metrics {args.metrics}")
                judge_log = args.log.parent / "bench-judge.jsonl"
                if args.judge:
                    from membase.parallel_ask import judge_files

                    judge_files(
                        args.dataset,
                        args.id,
                        group_id=args.group,
                        log_path=args.log,
                        metrics_path=args.metrics,
                        judge_path=judge_log,
                        workers=args.workers,
                    )
                md_path, html_path = write_reports(
                    args.log,
                    args.metrics,
                    judge_log=judge_log if args.judge and judge_log.is_file() else None,
                )
                print(f"report {md_path}")
                print(f"report {html_path}")
                if args.derive_oneshot is not None:
                    from membase.parallel_ask import derive_oneshot

                    derive_oneshot(
                        args.id,
                        workers=args.workers,
                        react_dir=args.metrics.parent,
                        oneshot_dir=args.derive_oneshot,
                    )
                return
            if args.cmd == "search":
                facts, seconds = await search_facts(graphiti, args.text, args.group)
                print(f"{seconds:.3f}s  {len(facts)} facts")
                for fact in facts:
                    print(f"[{fact.edge_id}] {fact.text}")
                return

            async def search(query: str):
                return await search_facts(graphiti, query, args.group)

            async def expand(kind: str, uuid: str):
                started = time.perf_counter()
                if kind == "expand_entity":
                    found = await expand_entity(graphiti, args.group, uuid)
                elif kind == "expand_episode":
                    found = await expand_episode(graphiti, args.group, uuid)
                elif kind == "expand_edge":
                    found = await expand_edge(graphiti, args.group, uuid)
                else:
                    found = [Fact(uuid, "not found", "edge")]
                return found, time.perf_counter() - started

            if args.mode == "oneshot":
                result = await ask_once_async(
                    args.text,
                    search,
                    answer_live,
                )
            else:
                result = await ask_react_async(
                    args.text,
                    search,
                    decision_session(),
                    answer_live,
                    max_rounds=args.max_rounds,
                    expand=expand,
                )
            print("\n============ ask ============")
            print(result.answer)
            print(
                f"mode={result.mode} "
                f"rounds={len(result.rounds)} stop={result.stopped_because}"
            )
            print("=" * 12)
            append_log(
                args.log,
                result_record(
                    result,
                    group_id=args.group,
                    question_type=args.question_type,
                ),
            )
            print(f"log {args.log}")
        finally:
            await graphiti.close()

    asyncio.run(run())


if __name__ == "__main__":
    main()
