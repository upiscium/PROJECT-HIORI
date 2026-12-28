"""Remembered R13 table validation is exact.

One AgentState commit validates the same Motivation, Goal and Commitment
tables tens of times.  Only a table whose exact content already passed is
served from the memo; every other table is validated in full.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from datetime import timedelta
from typing import Any

from pydantic import ValidationError
import pytest

from hiori.runtime import r13_codec as codec
from hiori.runtime.agent_state import _validate_r13_events_before_root
from hiori.runtime.r13_codec import R13GraphSnapshot, R13StateSnapshot
from r14_attention_fixtures import coherent_r13_systems


@pytest.fixture(autouse=True)
def _fresh_memo():
    codec._validated_memo.clear()
    yield
    codec._validated_memo.clear()


@pytest.fixture
def state() -> R13StateSnapshot:
    motivation, goals, commitments = coherent_r13_systems(2)
    result = R13StateSnapshot(
        schema_version=1,
        motivation=R13GraphSnapshot.capture(motivation.snapshot()),
        goal=R13GraphSnapshot.capture(goals.snapshot()),
        commitment=R13GraphSnapshot.capture(commitments.snapshot()),
    )
    codec._validated_memo.clear()
    return result


def _count_full(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls = [0]
    original = codec._decode_nodes

    def counted(*args: Any) -> object:
        calls[0] += 1
        return original(*args)

    monkeypatch.setattr(codec, "_decode_nodes", counted)
    return calls


def test_the_same_content_is_validated_once(
    state: R13StateSnapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_full(monkeypatch)
    raw = state.model_dump(mode="python")
    first = R13StateSnapshot.model_validate(raw)
    assert calls[0] == 3
    again = R13StateSnapshot.model_validate(deepcopy(raw))
    from_json = R13StateSnapshot.model_validate_json(state.model_dump_json())
    assert calls[0] == 3
    assert first == again == from_json == state


def test_restore_always_decodes_and_shares_nothing(
    state: R13StateSnapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_full(monkeypatch)
    one, two = state.motivation.restore(), state.motivation.restore()
    assert calls[0] == 2
    assert one == two and one is not two
    # A value broken by force does not reach a later reader or a later check.
    object.__setattr__(one, "event_receipts", ())
    assert state.motivation.restore() == two
    assert state.motivation.event_bounds().last_sequence is not None


def _each_scalar(rows: list[Any]) -> list[tuple[list[Any], int]]:
    places: list[tuple[list[Any], int]] = []
    stack: list[Any] = [rows]
    while stack:
        items = stack.pop()
        for index, item in enumerate(items):
            if type(item) is list:
                stack.append(item)
            else:
                places.append((items, index))
    return places


def _outcome(call: Callable[[], object]) -> str:
    try:
        call()
    except (ValidationError, ValueError, TypeError):
        return "refused"
    return "accepted"


@pytest.mark.parametrize("domain", ("motivation", "goal", "commitment"))
def test_every_single_change_gets_the_verdict_of_a_full_check(
    state: R13StateSnapshot, domain: str
) -> None:
    """Change each stored value in turn, with the good table remembered: the
    verdict is the one a process that remembers nothing gives."""
    graph = getattr(state, domain)
    R13GraphSnapshot.model_validate(graph.model_dump(mode="python"))
    good = dict(codec._validated_memo)
    assert good
    refused = 0
    raw = graph.model_dump(mode="python")
    raw["nodes"] = deepcopy(list(raw["nodes"]))
    raw["strings"] = list(raw["strings"])
    for items, index in [*_each_scalar(raw["nodes"]), *_each_scalar(raw["strings"])]:
        kept = items[index]
        for changed in (
            None,
            (not kept) if type(kept) is bool else kept + 1 if type(kept) is int else f"{kept}x",
            True if kept == 1 and type(kept) is int else 1 if kept is True else 0.5,
        ):
            if type(changed) is type(kept) and changed == kept:
                continue
            items[index] = changed
            codec._validated_memo.clear()
            full = _outcome(lambda: R13GraphSnapshot.model_validate(deepcopy(raw)))
            codec._validated_memo.clear()
            codec._validated_memo.update(good)
            assert _outcome(lambda: R13GraphSnapshot.model_validate(deepcopy(raw))) == full
            refused += full == "refused"
        items[index] = kept
    assert refused > 100


def test_rows_changed_in_place_after_validation_are_checked_in_full(
    state: R13StateSnapshot,
) -> None:
    """The model is frozen but its rows are plain lists."""
    graph = R13GraphSnapshot.model_validate(state.goal.model_dump(mode="python"))
    graph.nodes[-1][2][0] = 0  # type: ignore[index,call-overload]
    with pytest.raises(ValueError):
        graph.event_bounds()
    with pytest.raises(ValidationError):
        R13GraphSnapshot.model_validate(graph.model_dump(mode="python"))


def test_a_failure_is_never_remembered(state: R13StateSnapshot) -> None:
    raw = state.goal.model_dump(mode="python")
    raw["strings"] = (*raw["strings"], "never referenced")
    for _ in range(2):
        with pytest.raises(ValidationError):
            R13GraphSnapshot.model_validate(raw)
    assert not codec._validated_memo


def test_the_same_table_under_another_domain_is_refused(state: R13StateSnapshot) -> None:
    raw = state.goal.model_dump(mode="python")
    R13GraphSnapshot.model_validate(raw)
    with pytest.raises(ValidationError):
        R13GraphSnapshot.model_validate({**raw, "domain": "commitment"})


def test_values_without_an_exact_text_are_not_remembered(state: R13StateSnapshot) -> None:
    class Text(str):
        pass

    raw = state.motivation.model_dump(mode="python")
    shared = raw["nodes"][0]
    for nodes, strings in (
        (list(raw["nodes"]), raw["strings"]),
        (raw["nodes"], list(raw["strings"])),
        (raw["nodes"], (Text(raw["strings"][0]), *raw["strings"][1:])),
        ((tuple(raw["nodes"][0]), *raw["nodes"][1:]), raw["strings"]),
        ((shared, shared), raw["strings"]),
    ):
        graph = R13GraphSnapshot.model_construct(
            schema_version=1, domain="motivation", nodes=nodes, strings=strings
        )
        assert codec._memo_key(graph) is None


def test_future_events_are_refused_also_for_a_remembered_table(
    state: R13StateSnapshot,
) -> None:
    receipts = [
        item
        for graph in (state.motivation, state.goal, state.commitment)
        for item in graph.restore().event_receipts  # type: ignore[attr-defined]
    ]
    last = max(item.event_sequence for item in receipts)
    latest = max(item.recorded_at for item in receipts)
    for _ in range(2):
        _validate_r13_events_before_root(
            state, last_processed_event_sequence=last, saved_at=latest
        )
        for sequence, saved_at in (
            (last - 1, latest),
            (last, latest - timedelta(microseconds=1)),
        ):
            with pytest.raises(ValueError, match="in the future"):
                _validate_r13_events_before_root(
                    state, last_processed_event_sequence=sequence, saved_at=saved_at
                )


def test_empty_tables_have_no_event_bounds() -> None:
    empty = R13StateSnapshot.empty()
    assert empty.motivation.event_bounds() == codec.R13EventBounds(None, None)


def test_the_memo_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(codec, "_VALIDATED_MEMO_SIZE", 2)
    for count in (1, 2, 3):
        R13GraphSnapshot.capture(coherent_r13_systems(count)[0].snapshot())
    assert len(codec._validated_memo) == 2
