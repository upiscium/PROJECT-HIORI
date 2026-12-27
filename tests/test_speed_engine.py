"""The compile trial: made-up numbers, no model."""

from __future__ import annotations

from typing import Any

import pytest

from experiments.speed import engine

torch = pytest.importorskip("torch")


def test_forced_writes_the_reference_and_keeps_the_own_choice() -> None:
    first: list[int] = []
    gap: list[float] = []
    process = engine.forced([2, 0], first, gap)
    scores = torch.tensor([[0.0, 5.0, 1.0]])
    assert int(process(None, scores).argmax()) == 2
    assert int(process(None, scores).argmax()) == 0
    assert first == [1, 1] and gap == [4.0, 4.0]


def test_the_practice_texts_are_not_scenes_and_differ() -> None:
    short, crossing = engine.practice()
    assert len(short[0]["content"]) < len(crossing[0]["content"])


def run(per_second: float, first: list[int], lora: list[int], peak: float, builds: int = 0) -> dict[str, Any]:
    return {
        "mode": "default", "build_seconds": 60.0, "peak_reserved_gib": peak,
        "replies": [{"per_second": per_second, "seconds": 3.0, "first_seconds": 0.5, "slowest_step": 0.03, "builds": builds}],
        "forced": [[{"first": first}], [{"first": first}]], "forced_lora": [[{"first": lora}], [{"first": lora}]],
    }


def test_all_lines_must_hold() -> None:
    same, lora = list(range(200)), list(range(1, 201))
    now = run(23.0, same, lora, 9.0)
    assert engine.judge(now, run(41.0, same, lora, 9.9))["passed"]
    assert not engine.judge(now, run(39.0, same, lora, 9.9))["passed"]
    assert not engine.judge(now, run(41.0, same, lora, 10.1))["passed"]
    assert not engine.judge(now, run(41.0, same, lora, 9.9, builds=1))["passed"]
    other = [*same[:-3], 0, 0, 0]
    assert not engine.judge(now, run(41.0, other, lora, 9.9))["lines"]["same"]
    assert not engine.judge(now, run(41.0, same, [*lora[:-3], 0, 0, 0], 9.9))["lines"]["same"]
