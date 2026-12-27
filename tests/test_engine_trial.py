"""The comparison of llama.cpp's replies with today's: no model."""

from __future__ import annotations

from typing import Any

import pytest

from experiments.response_mode import engine_trial, run
from hiori.cognition.response_mode import ResponseMode


def test_a_reply_ends_before_the_first_end_token() -> None:
    assert engine_trial.finished([7, 8, 106, 9]) == ([7, 8], False)
    assert engine_trial.finished([7, 8]) == ([7, 8], True)


def test_repeats() -> None:
    assert engine_trial.repeats("今日はとても寒いですね。" * 3)
    assert not engine_trial.repeats("今日はとても寒いですね。" * 2 + "うん。" * 5)


def test_the_judges_cannot_see_which_engine_wrote_a_reply() -> None:
    given = [{"id": n, "group": run.BASIC, "split": run.SCORED, "when": "", "context": [], "history": [["相手", "あ"], ["灯織", "い"]], "memory": ["覚え"],
              "utterance": f"話{n}", "kind": "種類の印", "label": "答える"} for n in range(20)]
    replies = {side: {n: f"返事{n}" for n in range(20)} for side in engine_trial.SIDES}
    one, two = (engine_trial.mixed(given, replies, judge) for judge in (1, 2))
    assert len(one) == 40 and [r[:2] for r in one] != [r[:2] for r in two]
    text = "".join(engine_trial.as_text(n, row) for n, (_, _, row) in enumerate(one))
    assert "llama" not in text and "now" not in text and "種類の印" not in text and "答える" not in text


@pytest.mark.parametrize(("wrong", "off", "invented", "empty", "passed"), [
    (6, 0, 0, 0, True), (7, 0, 0, 0, False), (0, 6, 6, 0, True), (0, 7, 0, 0, False), (0, 0, 7, 0, False), (0, 0, 0, 1, False)])
def test_every_line_is_needed(wrong: int, off: int, invented: int, empty: int, passed: bool) -> None:
    def label(n: int, side: str) -> dict[str, Any]:
        bad = side == "llama"
        return {"mode": "ask_back" if bad and n < wrong else "answer", "off": bad and n < off, "invented": bad and n < invented}

    labels = {(n, side): label(n, side) for n in range(50) for side in engine_trial.SIDES}
    replies = {"now": {n: "返事" for n in range(50)}, "llama": {n: "" if n < empty else "返事" for n in range(50)}}
    found = engine_trial.compare({n: ResponseMode.ANSWER for n in range(50)}, [labels, labels], replies, {"now": 0, "llama": 0})
    assert found["passed"] is passed
