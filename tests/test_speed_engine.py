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


def test_the_loss_items_come_in_pairs_of_one_conversation() -> None:
    items = engine.loss_items()
    assert len(items) == len(set(items)) == 24
    assert all(a[0] == b[0] and a[1] != b[1] for a, b in zip(items[::2], items[1::2], strict=True))


def test_llama_needs_speed_the_same_order_and_the_same_direction() -> None:
    today = {"loss": [1.0, 2.0, 3.0, 4.0], "loss_lora": [1.5, 1.8, 3.4, 3.7]}
    fast = [{"per_second": 60.0, "seconds": 1.0, "tokens": 40, "first_seconds": 0.2}]
    shifted, lora = [1.3, 2.3, 3.3, 4.3], [1.8, 2.1, 3.7, 4.0]
    assert engine.judge_llama(today, fast, shifted, lora)["passed"]
    assert not engine.judge_llama(today, [{**fast[0], "per_second": 39.0}], shifted, lora)["passed"]
    assert not engine.judge_llama(today, fast, [2.3, 1.3, 3.3, 4.3], lora)["lines"]["loss"]
    assert not engine.judge_llama(today, fast, shifted, [1.0, 2.5, 3.0, 4.6])["lines"]["lora"]
