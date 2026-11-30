import asyncio
import json
from datetime import datetime, timezone

from membase.benchmark import (
    BenchmarkQuestion,
    append_jsonl,
    cap_per_category,
    hypothesis_record,
    ingest_messages,
    locomo_messages,
    locomo_questions,
    longmemeval_messages,
    longmemeval_questions,
    measure_record,
    posed_question,
    toolcall_counts,
    select_locomo,
    select_longmemeval,
    total_record,
)
from membase.live import TokenUse
from membase.react import Fact, RoundLog


LOCOMO = {
    "sample_id": "conv-26",
    "conversation": {
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_1": [
            {"speaker": "Caroline", "dia_id": "D1:1", "text": "I went to a support group."},
            {"speaker": "Melanie", "dia_id": "D1:2", "text": "That is good."},
        ],
        "session_2_date_time": "2:00 pm on 9 May, 2023",
        "session_2": [
            {"speaker": "Caroline", "dia_id": "D2:1", "text": "I painted yesterday."},
        ],
    },
}

LONGMEMEVAL = {
    "question_id": "e47becba",
    "haystack_session_ids": ["s1", "answer_280352e9"],
    "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/29 (Mon) 18:04"],
    "haystack_sessions": [
        [{"role": "user", "content": "A river puzzle."}, {"role": "assistant", "content": "Try the chicken first."}],
        [{"role": "user", "content": "I graduated with a degree in Business Administration."}],
    ],
}


def test_locomo_keeps_every_turn_in_one_group():
    messages = locomo_messages(LOCOMO)
    assert [m.group_id for m in messages] == ["conv-26", "conv-26", "conv-26"]
    assert messages[0].body == "Caroline: I went to a support group."
    assert messages[0].name == "D1:1"
    assert messages[0].reference_time == datetime(2023, 5, 8, 13, 56, tzinfo=timezone.utc)
    assert messages[2].reference_time == datetime(2023, 5, 9, 14, 0, tzinfo=timezone.utc)


def test_longmemeval_keeps_the_haystack_in_the_question_group():
    messages = longmemeval_messages(LONGMEMEVAL)
    assert len(messages) == 3
    assert {m.group_id for m in messages} == {"e47becba"}
    assert messages[-1].body == "user: I graduated with a degree in Business Administration."
    assert messages[-1].name == "answer_280352e9:0"
    assert messages[-1].reference_time == datetime(2023, 5, 29, 18, 4, tzinfo=timezone.utc)


def test_group_override_does_not_mix_histories():
    messages = longmemeval_messages(LONGMEMEVAL, group_id="e47becba-v2")
    assert {m.group_id for m in messages} == {"e47becba-v2"}


def test_select_rejects_an_unknown_id():
    import pytest

    with pytest.raises(ValueError):
        select_locomo([LOCOMO], "conv-99")
    with pytest.raises(ValueError):
        select_longmemeval([LONGMEMEVAL], "missing")


LOCOMO_QA = {
    **LOCOMO,
    "qa": [
        {"question": "What did Caroline attend?", "answer": "a support group", "category": 1},
        {"question": "What did she paint?", "answer": "a sunrise", "category": 2},
    ],
}

LONGMEMEVAL_QA = {
    **LONGMEMEVAL,
    "question": "What degree did I graduate with?",
    "question_type": "single-session-user",
    "question_date": "2023/05/30 (Tue) 23:40",
    "answer": "Business Administration",
}


def test_cap_per_category_keeps_the_first_n_of_each_category():
    questions = [
        BenchmarkQuestion("a", "q", "g", "1"),
        BenchmarkQuestion("b", "q", "g", "1"),
        BenchmarkQuestion("c", "q", "g", "2"),
        BenchmarkQuestion("d", "q", "g", "1"),
    ]
    kept = cap_per_category(questions, 2)
    assert [question.question_id for question in kept] == ["a", "b", "c"]


def test_locomo_questions_share_the_conversation_group():
    questions = locomo_questions(LOCOMO_QA)
    assert [q.question_id for q in questions] == ["conv-26-0", "conv-26-1"]
    assert {q.group_id for q in questions} == {"conv-26"}
    assert questions[0].question == "What did Caroline attend?"
    assert questions[0].gold == "a support group"
    assert questions[0].question_type == "1"


def test_longmemeval_question_carries_its_date():
    question = longmemeval_questions(LONGMEMEVAL_QA)[0]
    assert question.question_id == "e47becba"
    assert question.group_id == "e47becba"
    posed = posed_question(question)
    assert posed.startswith("What degree did I graduate with?")
    assert "Question date: 2023-05-30 23:40 UTC" in posed


def test_hypothesis_line_keeps_the_answer_beside_the_gold(tmp_path):
    path = tmp_path / "hypotheses.jsonl"
    question = locomo_questions(LOCOMO_QA)[0]
    append_jsonl(
        path,
        hypothesis_record(question, dataset="locomo", mode="react", hypothesis="a support group"),
    )
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row == {
        "question_id": "conv-26-0",
        "dataset": "locomo",
        "group_id": "conv-26",
        "category": "1",
        "mode": "react",
        "hypothesis": "a support group",
        "gold": "a support group",
    }


def test_toolcall_counts_count_each_executed_call():
    rounds = [
        RoundLog(
            1,
            "support group",
            [Fact("e1", "attended", "edge"), Fact("e1", "attended again", "edge")],
            0.2,
            action="search",
        ),
        RoundLog(
            2,
            "expand_entity n1",
            [Fact("n1", "Caroline", "entity"), Fact("p1", "session", "episode")],
            0.1,
            action="expand_entity",
        ),
        RoundLog(3, "expand_edge e1", [], 0.1, action="expand_edge"),
        RoundLog(4, "expand_edge e2", [], 0.1, action="expand_edge"),
    ]
    assert toolcall_counts(rounds) == {
        "toolcall_queries": 1,
        "toolcall_expand_entity": 1,
        "toolcall_expand_edge": 2,
        "toolcall_expand_episode": 0,
    }


def test_measure_and_total_keep_the_last_exchange_and_the_sums():
    result = type(
        "Result",
        (),
        {
            "rounds": [
                RoundLog(1, "q", [Fact("e1", "a fact", "edge")], 1.5, action="search")
            ],
            "fact_texts": lambda self: ["a fact"],
        },
    )()
    usage = TokenUse()
    usage.prompt_tokens = 10
    usage.completion_tokens = 2
    usage.total_tokens = 12
    usage.cached_tokens = 4
    row = measure_record(
        result,
        usage=usage,
        model_turns=1,
        total_seconds=3.25,
        final_request=[{"role": "user", "content": "q"}],
        final_response={"role": "assistant", "content": "enough"},
    )
    assert row["toolcall_queries"] == 1
    assert row["toolcall_expand_edge"] == 0
    assert row["search_graphiti_seconds"] == 1.5
    assert row["total_seconds"] == 3.25
    assert row["cached_tokens"] == 4
    assert row["final_response"]["content"] == "enough"
    total = total_record(2, [row, row])
    assert total["record"] == "total"
    assert total["questions"] == 2
    assert total["toolcall_queries"] == 2
    assert total["prompt_tokens"] == 20
    assert "final_request" not in total


def test_posed_question_without_a_date_is_the_dataset_text():
    question = BenchmarkQuestion("conv-26-0", "What did Caroline attend?", "conv-26")
    assert posed_question(question) == "What did Caroline attend?"


def test_ingest_writes_the_raw_line_and_the_session_date():
    seen = []

    class Graph:
        async def add_episode(self, **kwargs):
            seen.append(kwargs)

    count = asyncio.run(ingest_messages(Graph(), locomo_messages(LOCOMO)))
    assert count == 3
    assert seen[0]["episode_body"] == "Caroline: I went to a support group."
    assert seen[0]["reference_time"] == datetime(2023, 5, 8, 13, 56, tzinfo=timezone.utc)
    assert seen[0]["group_id"] == "conv-26"
    assert "The user" not in seen[0]["episode_body"]
