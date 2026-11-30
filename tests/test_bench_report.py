import json
from pathlib import Path

from membase.bench_report import build_report, last_run, render_html, token_f1, write_reports
from membase.locomo_judge import parse_label


def test_parse_label_reads_json_and_ignores_both_words():
    label, reason = parse_label('{"reasoning": "same topic", "label": "correct"}')
    assert label == "CORRECT"
    assert reason == "same topic"
    assert parse_label("The answer is CORRECT and also WRONG.") == ("", "")


def test_judge_rows_make_j_and_leave_out_category_5():
    report = build_report(
        [
            {"question_id": "q1", "hypothesis": "2022", "gold": "2022", "category": "2"},
            {"question_id": "q2", "hypothesis": "no", "gold": "yes", "category": "1"},
            {"question_id": "q5", "hypothesis": "maybe", "gold": "", "category": "5"},
        ],
        [],
        judge_rows=[
            {"question_id": "q1", "label": "CORRECT", "reasoning": "year matches"},
            {"question_id": "q2", "label": "WRONG", "reasoning": "different fact"},
            {"question_id": "q5", "label": "CORRECT", "reasoning": "should not count"},
        ],
    )
    assert report["judge_j"] == 50
    assert report["judge_correct"] == 1
    assert report["judge_questions"] == 2
    assert report["questions"][2]["judge_label"] == "excluded"


def test_token_f1_is_partial_when_the_year_is_inside_a_longer_answer():
    assert token_f1("2022", "2022") == 1
    assert token_f1("Melanie painted a sunrise on May 8, 2022.", "2022") == 0.25
    assert token_f1("no shared date here", "7 May 2023") == 0


def test_last_run_keeps_the_rows_after_the_previous_total():
    questions, total = last_run(
        [
            {"question_id": "old"},
            {"record": "total", "questions": 1},
            {"question_id": "new"},
            {"record": "total", "questions": 1, "model_turns": 4},
        ]
    )
    assert [row["question_id"] for row in questions] == ["new"]
    assert total["model_turns"] == 4


def test_report_scores_every_answer_and_joins_gold_from_the_dataset():
    report = build_report(
        [
            {"question_id": "conv-26-0", "hypothesis": "yesterday", "mode": "react"},
            {"question_id": "conv-26-1", "hypothesis": "May 8, 2022"},
        ],
        [
            {
                "question_id": "conv-26-0",
                "mode": "react",
                "model_turns": 4,
                "toolcall_queries": 1,
                "toolcall_expand_entity": 0,
                "toolcall_expand_edge": 2,
                "toolcall_expand_episode": 1,
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
                "cached_tokens": 0,
                "context_tokens": 3,
                "search_graphiti_seconds": 1.5,
                "total_seconds": 4,
            }
        ],
        {
            "conv-26-0": {"question": "When?", "gold": "7 May 2023", "category": "2", "dataset": "locomo", "group_id": "conv-26"},
            "conv-26-1": {"question": "When paint?", "gold": "2022", "category": "2", "dataset": "locomo", "group_id": "conv-26"},
        },
    )
    assert [item["question_id"] for item in report["questions"]] == ["conv-26-0", "conv-26-1"]
    assert report["questions"][0]["gold"] == "7 May 2023"
    assert report["questions"][0]["has_metrics"] is True
    assert report["questions"][1]["has_metrics"] is False
    assert report["questions"][1]["token_f1"] == 0.5
    assert report["scored_questions"] == 2
    page = render_html(report, Path("answers.jsonl"), Path("counts.jsonl"))
    assert "No counts in the metrics file." in page
    assert "<script" not in page
    assert "7 May 2023" in page


def test_write_reports_reads_both_files(tmp_path: Path):
    log_path = tmp_path / "hypotheses.jsonl"
    metrics_path = tmp_path / "bench-metrics.jsonl"
    log_path.write_text(
        json.dumps({"question_id": "conv-26-1", "hypothesis": "2022", "gold": "2022", "category": "2", "dataset": "locomo", "group_id": "conv-26", "mode": "react"})
        + "\n",
        encoding="utf-8",
    )
    metrics_path.write_text(
        json.dumps({"record": "total", "questions": 0}) + "\n",
        encoding="utf-8",
    )
    md_path, html_path = write_reports(log_path, metrics_path)
    assert md_path.name == "bench-report.md"
    assert html_path.name == "bench-report.html"
    text = md_path.read_text(encoding="utf-8")
    assert "Token F1 1.000" in text
    assert "conv-26-1" in text
