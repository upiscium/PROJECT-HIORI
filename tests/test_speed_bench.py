"""The speed bench: its counting, the shorter loss, and part A through the real app.  No real model."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from experiments.speed import bench


def rows(faster: float = 1.5, same: int = 12, broken: int = 0, gib: float = 9.0) -> list[dict[str, Any]]:
    found = []
    for number in range(12):
        def row(kind: str, method: str, seed: int | None, ids: list[int], number: int = number) -> dict[str, Any]:
            quick = method == "assistant"
            return {"input": number, "kind": kind, "method": method, "seed": seed, "ids": ids, "tokens": 50, "first_seconds": 0.5,
                    "per_second": 20.0 * (faster if quick else 1), "peak_gib": gib if quick else 8.5,
                    "text": "" if quick and number < broken else "はい、そうですね。"}

        found += [row("greedy", "now", None, [1]), row("greedy_again", "now", None, [1]),
                  row("greedy", "assistant", None, [1] if number < same else [2])]
        found += [row("sampled", m, s, [s]) for m in ("now", "assistant") for s in (1, 2)]
    return found


def test_a_faster_way_needs_every_line() -> None:
    good = bench.judge_b(rows())["assistant"]
    assert good["usable"] and good["ratio"] == pytest.approx(1.5) and bench.judge_b(rows(same=10))["assistant"]["usable"]
    for bad in ({"faster": 1.2}, {"same": 9}, {"broken": 1}, {"gib": 10.1}):
        assert not bench.judge_b(rows(**bad))["assistant"]["usable"]  # type: ignore[arg-type]


def test_the_loss_may_change_only_when_the_value_stays() -> None:
    def row(now: float | None, end: float | None) -> dict[str, Any]:
        return {"now": {"value": now}, "end_only": {"value": end}}

    assert bench.judge_c([row(2.0, 2.005), row(None, 3.0)])
    assert not bench.judge_c([row(2.0, 2.02)]) and not bench.judge_c([row(None, 3.0)])


@pytest.mark.parametrize("context", ["", "abcdef"])
def test_the_shorter_loss_is_the_same_number(context: str) -> None:
    torch = pytest.importorskip("torch")
    table = torch.randn(200, 200)

    def model(input_ids: Any, labels: Any = None, logits_to_keep: int = 0, **_: Any) -> Any:
        logits = table[input_ids]
        loss = None if labels is None else torch.nn.functional.cross_entropy(logits[0, :-1], labels[0, 1:])
        return SimpleNamespace(logits=logits[:, -logits_to_keep:] if logits_to_keep else logits, loss=loss)

    provider = SimpleNamespace(
        model=model, _move_inputs_to_model_device=lambda x: x,
        _tokenize=lambda text: {"input_ids": torch.tensor([[1, *(ord(c) for c in text)]])})
    ids = provider._tokenize(context + "xyz")["input_ids"]
    labels = ids.clone()
    labels[:, : provider._tokenize(context)["input_ids"].shape[1] if context else 0] = -100
    assert bench.loss_of_the_end(provider, context, "xyz") == pytest.approx(float(model(ids, labels).loss), abs=1e-5)


def test_the_common_start() -> None:
    assert [bench.common_prefix(a, b) for a, b in (([1, 2, 3], [1, 2, 4]), ([1], [1, 2]), ([], [1]))] == [2, 1, 0]


class Scripted:
    """Stands for ``Bench``: the same surface towards the app, no model."""

    last_generation_truncated = False

    def __init__(self) -> None:
        self.turn: dict[str, Any] = {}
        self.seen: list[Any] = []

    def uses_chat_roles(self) -> bool:
        return True

    def generate_messages(self, messages: list[dict[str, str]]) -> str:
        self.seen.append(messages)
        self.turn["generation"] = {"seconds": 0.0}
        return "はい。"

    def calculate_loss(self, context_text: str, target_text: str) -> float:
        self.turn["loss"] = {"seconds": 0.0, "context_chars": len(context_text)}
        return 3.0


def test_the_app_part_sees_the_text_of_the_loss_grow_without_an_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = Scripted()
    for name in ("memory_index.enabled", "prompt_composition.evidence_selection"):  # the index needs its own model
        monkeypatch.delitem(bench.PRODUCTION, name)
    found = bench.part_a(model, tmp_path / "app", [f"話題{i}のこと" for i in range(25)])
    grown = [row["loss"]["context_chars"] for row in found]
    assert len(found) == 25 and all(a < b for a, b in zip(grown, grown[1:], strict=False))  # past the window of 20
    assert max(len(messages) for messages in model.seen) == 1 + 2 * 20 + 1
