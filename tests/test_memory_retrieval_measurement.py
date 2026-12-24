"""The memory-retrieval question set is fixed, and the comparison counts what it says it counts."""

from __future__ import annotations

import json

import pytest

from experiments.memory_retrieval import __main__ as cli
from experiments.memory_retrieval.dataset import FILLER, load
from experiments.memory_retrieval.runner import _history, apply_overrides, label_rows, quoted_rows, run_retrieval
from experiments.memory_retrieval.scoring import NEUTRAL, Outcome, percentile, record, summarize

DATASET = load()


def test_question_set_is_fixed_and_split_by_topic() -> None:
    # Pinned: the criteria were set against exactly this file (CRITERIA.md).
    assert DATASET.digest == "1484aaecc434870cb970d7a85a5dfe57f6c3542aa9e66c131edac0cd951bdd32"
    assert len(DATASET.questions) == 132 and len(DATASET.episodes) == 96
    held = [q for q in DATASET.questions if q.split == "held_out"]
    assert len(held) == 88 and sum(q.topic is None for q in held) == 24
    tune_topics = {q.topic for q in DATASET.questions if q.split == "tune" and q.topic}
    assert not tune_topics & {q.topic for q in held}
    known = {e.topic for e in DATASET.episodes}
    assert {q.topic for q in DATASET.questions if q.topic} == known - {FILLER}


def _outcome(kind: str, topic: str | None, *labels: str, duplicates: int = 0) -> Outcome:
    return Outcome(f"{kind}/{topic}", "held_out", kind, topic, labels, 0.01, duplicates)


def test_summary_counts() -> None:
    summary = summarize(
        [
            _outcome("shared", "cat", "tax", "cat", duplicates=1),
            _outcome("paraphrase", "cat", "tax", "tax", "tax", "cat"),
            _outcome("paraphrase", "cat"),
            _outcome("unrelated", None),
            _outcome("unrelated", None, NEUTRAL),
            _outcome("unrelated", None, "cat", FILLER),
        ]
    )["held_out"]
    assert summary["related"]["hit_at_3"] == 0.3333 and summary["related"]["hit_at_5"] == 0.6667
    assert summary["related"]["precision_at_3"] == 0.2  # 1 of the 5 first-three results
    assert summary["unrelated"]["returned_nothing"] == 0.3333
    assert summary["unrelated"]["no_experience"] == 0.6667
    assert summary["unrelated"]["experiences_per_question"] == 0.6667
    assert summary["history_duplicate_rows"] == 1
    assert percentile([1, 2, 3, 4], 0.95) == 4


def test_quoted_rows_and_history_are_read_from_the_model_input() -> None:
    row = json.dumps({"source_kind": "episodic", "text": "User: 猫\nAssistant: はい"})
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": f"data:\n{row}\n\nUser message:\n今日は曇っている"},
        {"role": "assistant", "content": "はい。"},
        {"role": "user", "content": "質問"},
    ]
    history = _history(messages)
    assert history == {"今日は曇っている"}
    assert label_rows(quoted_rows(messages), {"猫": "cat"}, history) == (("cat",), 0)
    assert label_rows(["User: 今日は曇っている\nAssistant: x"], {}, history) == (("other",), 1)


def test_baseline_run_changes_no_setting_and_stores_no_text(tmp_path) -> None:
    outcomes = run_retrieval(DATASET, tmp_path)
    assert len(outcomes) == 132 and all(len(o.labels) == 5 for o in outcomes)
    stored = json.dumps(record(outcomes), ensure_ascii=False)
    assert not any(q.text in stored for q in DATASET.questions)
    assert not any(e.user in stored for e in DATASET.episodes)


def test_overrides_and_compare_refuse_a_mismatch() -> None:
    raw: dict = {"memory": {"db1_top_k": 5}}
    apply_overrides(raw, {"memory.db1_top_k": 3, "new.key": True})
    assert raw == {"memory": {"db1_top_k": 3}, "new": {"key": True}}
    one = {"dataset": "a", "level": "chat", "summary": {"held_out": {"rows": 1}}}
    assert "| rows | 1 | 2 |" in cli.compare(one, {**one, "summary": {"held_out": {"rows": 2}}}, "held_out")
    with pytest.raises(ValueError):
        cli.compare(one, {**one, "dataset": "b"}, "held_out")
