"""G4 stage A: the fixed scripts, and one short pass through the real app and sleep.  The search model is not loaded here."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from experiments.self_line_g4 import __main__ as entry, scripts, stage_a
from hiori.memory import DualMemorySystem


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
    fixed.raw["probes"] = {"other_topic": ["今日の天気は"], "similar_topic": {"set1": ["種をまく月は"]}, "about_advice": ["相談"]}
    monkeypatch.setattr(stage_a, "similarity", lambda _runtime, probes, texts: [[0.5] * len(texts) for _ in probes])
    monkeypatch.setitem(DualMemorySystem.__init__.__kwdefaults__, "index_embedder_factory", SharedCharacters)
    # The last message (seeds) is made the most surprising one, so that its summary is certain to exist.
    monkeypatch.setattr(stage_a, "paired_losses", lambda _seed, turns: [2.0] * (turns - 1) + [9.0])
    result = stage_a.one_subject(fixed, tmp_path, "A", "set1", "fact", 0)
    sleep = result["sleep"]
    assert (sleep["chosen"], sleep["result_in_prompt"], sleep["chosen_again"], sleep["broken_chosen"]) == (8, 8, 0, 0)
    assert sleep["traced_to_episode"] and all(result["conditions"].values())
    assert result["probes"]["guest_similar_topic"]["with_summary"] == 0
    assert entry.verdict([result]) == []
    result["probes"]["other_topic"]["with_summary"] = 0
    assert entry.verdict([result]) == ["A/set1/fact: no summary reaches a conversation on another topic"]
