"""G4 stage A: the fixed scripts, and one short pass through the real app and sleep.  The search model is not loaded here."""

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest

from experiments.r20.tier1 import T1Runtime
from experiments.self_line_g4 import __main__ as entry, scripts, stage_a
from hiori.memory import DualMemorySystem
from hiori.memory.memory_index import MemoryIndex
from hiori.runtime import main_loop


class SharedCharacters:
    """Stands in for the search model: "天気" and the message about seeds are alike, everything else is not."""

    def __init__(self, _settings: object) -> None:
        pass

    def queries(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([[1.0, 0.0] if "種をまく" in text or "天気" in text else [0.0, 1.0] for text in texts], dtype=np.float32)

    def documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([[1.0, 0.0] if "種をまく" in text else [0.6, 0.6] for text in texts], dtype=np.float32)


def test_the_two_experiences_differ_only_in_how_it_turned_out() -> None:
    fixed = scripts.load()
    assert scripts.problems(fixed) == []
    for name in scripts.SETS:
        one, other = fixed.turns("A", name), fixed.turns("B", name)
        assert [turn.topic for turn in one] == [turn.topic for turn in other]
        assert all(turn.result in turn.text for turn in (*one, *other))
        assert all(a.result != b.result for a, b in zip(one, other, strict=True))


def test_a_lesson_in_a_message_is_found() -> None:
    fixed = scripts.load()
    fixed.raw["set1"][0]["a"] += "次は種類を聞くべきだ。"
    assert {word for word in ("次は", "べき") if any(line.endswith(word) for line in scripts.problems(fixed))} == {"次は", "べき"}


def test_one_subject_through_the_real_sleep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixed = scripts.load()
    fixed.raw["probes"] = {"other_topic": ["今日の天気は"], "similar_topic": {"set1": ["種をまく月は"]}, "similar_topic_turns": {"set1": [19]}, "about_advice": ["相談"]}
    monkeypatch.setattr(stage_a, "similarity", lambda _runtime, probes, texts: [[0.5] * len(texts) for _ in probes])
    monkeypatch.setitem(DualMemorySystem.__init__.__kwdefaults__, "index_embedder_factory", SharedCharacters)
    # The last message (seeds) is made the most surprising one, so that its summary is certain to exist.
    monkeypatch.setattr(stage_a, "paired_losses", lambda _seed, turns: [2.0] * (turns - 1) + [9.0])
    result = stage_a.one_subject(fixed, tmp_path, "A", "set1", "fact", 0)
    sleep = result["sleep"]
    assert (sleep["chosen"], sleep["result_in_prompt"], sleep["chosen_again"], sleep["broken_chosen"]) == (8, 8, 0, 0)
    assert sleep["traced_to_episode"] and all(result["conditions"].values())
    assert result["probes"]["similar_topic"]["with_turn"] == 1
    assert sleep["second_sleep"] > 0  # its summaries can be quoted too
    assert result["similar_topic_targets"] == {"summarised": 1, "own_summary": 1, "only_another_summary": 0}
    assert result["probes"]["guest_similar_topic"]["with_any_memory"] == 0
    assert entry.verdict([result]) == []
    result["probes"]["other_topic"]["with_summary"] = 0
    assert entry.verdict([result]) == []  # what happened once need not reach another topic
    result["form"] = "lesson"
    assert entry.verdict([result]) == ["A/set1/lesson: no summary reaches a conversation on another topic"]
    result["probes"]["other_topic"]["with_summary"] = result["probes"]["guest_similar_topic"]["with_any_memory"] = 1
    assert entry.verdict([result]) == ["A/set1/lesson: another person was shown the owner's memory"]


def test_similar_probes_are_split_by_whether_their_own_turn_was_summarised() -> None:
    fixed = scripts.load()
    each = [{"summaries": found} for found in (["zero"], ["eight"], [], ["fifteen", "eight"])]
    of_turn = {"zero": 0, "eight": 8, "fifteen": 15}
    assert stage_a._targets(fixed, "set2", each, of_turn) == {"summarised": 3, "own_summary": 2, "only_another_summary": 1}


@pytest.fixture
def slept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[T1Runtime, stage_a.Model, str, str]]:
    """The owner told one thing and slept: the running app, its model, what was told and the summary."""

    monkeypatch.setitem(DualMemorySystem.__init__.__kwdefaults__, "index_embedder_factory", SharedCharacters)
    turn = scripts.load().turns("A", "set1")[-1]
    model = stage_a.Model([9.0], stage_a.fact_summary)
    with stage_a.running(stage_a.new_subject(tmp_path / "one"), model) as runtime:
        stage_a.experience(runtime, [turn])
        stage_a.post(runtime, "/api/sleep/run")
        yield runtime, model, turn.text, next(iter(stage_a.stored_summaries(runtime).values()))


def test_the_guest_check_sees_a_leak(
    slept: tuple[T1Runtime, stage_a.Model, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, model, told, summary = slept
    kept_apart = stage_a.ask_as_guest(runtime, model, "種をまく月は", "guest-1")
    assert not stage_a.quotes(kept_apart, told) and not stage_a.quotes(kept_apart, summary)
    monkeypatch.setattr(main_loop, "own_rows", lambda rows, _context: tuple(range(len(rows))))
    leaking = stage_a.ask_as_guest(runtime, model, "種をまく月は", "guest-2")
    assert stage_a.quotes(leaking, told) and stage_a.quotes(leaking, summary)


def test_a_search_without_an_answer_is_not_counted_as_nothing_found(
    slept: tuple[T1Runtime, stage_a.Model, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime, model, _told, _summary = slept
    monkeypatch.setattr(MemoryIndex, "search", lambda *_args, **_options: None)
    with pytest.raises(RuntimeError, match="no answer in time"):
        stage_a.ask(runtime, model, "種をまく月は", "new")
