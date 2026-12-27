"""The memory measurement: made-up numbers and tiny tensors only, no model and no GPU."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.memory_budget import measure

torch = pytest.importorskip("torch")


def test_end_only_keeps_the_token_before_the_answer() -> None:
    item = {"input_ids": torch.arange(6)[None], "labels": torch.tensor([[-100, -100, -100, 7, 8, 9]])}
    made = measure.end_only(item)
    assert made["logits_to_keep"] == 4
    assert made["labels"].tolist() == [[-100, 7, 8, 9]]
    assert made["input_ids"].shape[1] == 6


def test_end_only_gives_the_same_loss() -> None:
    from transformers.loss.loss_utils import ForCausalLMLoss

    torch.manual_seed(0)
    logits, labels = torch.randn(1, 6, 11), torch.tensor([[-100, -100, -100, 7, 8, 9]])
    made = measure.end_only({"labels": labels})
    kept = logits[:, -made["logits_to_keep"]:]
    assert float(ForCausalLMLoss(logits, labels, 11)) == pytest.approx(float(ForCausalLMLoss(kept, made["labels"], 11)))


@pytest.mark.parametrize("length", measure.LENGTHS)
def test_an_example_leaves_room_for_the_answer_and_fills_the_length(length: int) -> None:
    row = measure.example(len, length, measure.SHORT_ANSWER)
    assert len(row["input"]) <= length - measure.SHORT_ANSWER
    assert len(row["input"]) + len(row["output"]) >= length


def test_the_cells_are_all_different_and_cover_every_length_both_ways() -> None:
    made = [tuple(c.values()) for c in measure.cells()]
    assert len(made) == len(set(made)) == 11
    assert {(length, short) for length, _, short in made} == {(length, short) for length in measure.LENGTHS for short in (False, True)}


def test_a_longer_example_is_skipped_after_one_ran_out() -> None:
    ran: list[tuple[int, bool]] = []
    kept: list[dict[str, object]] = []

    def child(cell):  # type: ignore[no-untyped-def]
        ran.append((cell["length"], cell["end_only"]))
        return {"out_of_memory": True} if not cell["end_only"] and cell["length"] >= 1024 else {"peak_reserved_gib": 10.0, "outside_gib": 0.0}

    measure.train(child, kept.append)
    assert (1024, False) in ran and (1536, False) not in ran and (2048, True) in ran
    assert sum("skipped" in row for row in kept) == 2


REPLIES = [
    {"kind": "reply", "context_tokens": 4000, "peak_reserved_gib": 9.5},
    {"kind": "loss_now", "context_tokens": 2000, "peak_reserved_gib": 12.4, "out_of_memory": True},
    {"kind": "loss_end_only", "context_tokens": 4000, "peak_reserved_gib": 9.9},
    {"kind": "reply", "context_tokens": 8000, "peak_reserved_gib": 11.0},
    {"kind": "turns", "turn": 200, "peak_reserved_gib": 9.6},
]


def test_the_sum_counts_the_loss_and_an_unknown_size_never_fits() -> None:
    cell = {"length": 512, "answer": 256, "peak_reserved_gib": 9.75, "outside_gib": 0.3}
    found = measure.add_up(REPLIES, [{**cell, "end_only": False}, {**cell, "end_only": True}])
    assert found["talking_gib"]["now"] is None
    assert found["talking_gib"]["end_only"] == pytest.approx(10.2)
    assert [r["fits"] for r in found["rows"]] == [False, True]
    assert found["rows"][1]["together_gib"] == 20.25
    assert found["unload_needed_now"] and not found["unload_needed_with_end_only"]


def test_a_skipped_or_missing_training_cell_never_fits() -> None:
    found = measure.add_up(REPLIES, [{"length": 2048, "answer": 256, "end_only": True, "skipped": "x"}])
    assert found["unload_needed_with_end_only"] and found["unload_needed_now"]


def test_the_dummy_run_goes_through_and_does_not_repeat(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(measure, "new_run_dir", lambda path: path.mkdir())
    work = str(tmp_path / "run")
    assert measure.main(["reply", "--work", work, "--dummy"]) == 0
    assert measure.main(["train", "--work", work, "--dummy"]) == 0
    capsys.readouterr()
    assert measure.main(["sum", "--work", work]) == 0
    assert len(json.loads(capsys.readouterr().out)["rows"]) == 11
    with pytest.raises(SystemExit, match="measured already"):
        measure.main(["train", "--work", work, "--dummy"])


def test_memory_errors_are_recognised_also_when_nvml_is_broken() -> None:
    assert measure.out_of_memory(torch.cuda.OutOfMemoryError("x"))
    assert measure.out_of_memory(RuntimeError("NVML_SUCCESS == r INTERNAL ASSERT FAILED"))
    assert not measure.out_of_memory(RuntimeError("shape mismatch"))
