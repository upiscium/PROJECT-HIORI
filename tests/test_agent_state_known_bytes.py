"""Skipping the validation of byte-identical AgentState bytes is exact.

One commit hashes the prior and the candidate snapshot several times, in the
store and in the state WAL.  The bytes are made from the snapshot each time;
only the validation of bytes that already passed is skipped.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import hiori.runtime.agent_state as module
import hiori.runtime.state_wal as wal_module
from hiori.identity.value_system import ValueSeedDeclaration
from hiori.runtime.agent_state import AgentStateSaveError, AgentStateSnapshotV9, AgentStateStore
from hiori.runtime.state_wal import StateWAL, StateWALFormatError
from test_agent_state_v9 import _captured_v9, _store


@pytest.fixture
def captured(tmp_path: Path) -> tuple[AgentStateStore, AgentStateSnapshotV9]:
    store, snapshot, *_rest = _captured_v9(tmp_path, source_memory=True)
    return store, snapshot


def _count_full(monkeypatch: pytest.MonkeyPatch, target: Any) -> list[int]:
    calls = [0]
    original = target.validate_compatible_agent_state_snapshot

    def counted(value: object) -> object:
        calls[0] += 1
        return original(value)

    monkeypatch.setattr(target, "validate_compatible_agent_state_snapshot", counted)
    return calls


def _outcome(call: Callable[[], object]) -> object:
    try:
        return call()
    except Exception as error:
        return type(error)


def test_the_same_bytes_are_validated_once(
    captured: tuple[AgentStateStore, AgentStateSnapshotV9],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, snapshot = captured
    calls = _count_full(monkeypatch, module)
    first = store.canonical_bytes(snapshot)
    assert calls[0] == 1
    assert store.canonical_bytes(snapshot) == first
    assert store.canonical_bytes(snapshot.model_copy(deep=True)) == first
    store.save(snapshot)
    assert calls[0] == 1
    assert store.path.read_bytes() == first
    # A store that remembers nothing makes the same bytes.
    assert _store(tmp_path / "fresh.json").canonical_bytes(snapshot) == first


def test_the_wal_hash_is_the_same_with_and_without_the_memory(
    captured: tuple[AgentStateStore, AgentStateSnapshotV9],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, snapshot = captured
    calls = _count_full(monkeypatch, wal_module)
    wal = StateWAL(tmp_path / "wal")
    first = wal._snapshot_hash_value(snapshot)
    assert wal._snapshot_hash_value(snapshot) == first == store.snapshot_hash(snapshot)
    assert calls[0] == 1
    assert StateWAL(tmp_path / "other")._snapshot_hash_value(snapshot) == first
    # An injected canonicalizer or hash is always asked.
    asked = StateWAL(tmp_path / "asked", snapshot_hash=lambda _snapshot: "a" * 64)
    assert asked._snapshot_hash_value(snapshot) == "a" * 64
    assert not asked._validated_payloads._known


def test_a_snapshot_changed_between_hash_and_save_is_not_saved(
    captured: tuple[AgentStateStore, AgentStateSnapshotV9], tmp_path: Path
) -> None:
    """The model is frozen, but the rows of its R13 tables are plain lists."""
    store, snapshot = captured
    wal = StateWAL(tmp_path / "wal")
    store.save(snapshot)
    wal._snapshot_hash_value(snapshot)
    before = store.path.read_bytes()
    rows = snapshot.r13_state.goal.nodes
    assert isinstance(rows[-1], list)
    rows[-1][2][0] = 0  # type: ignore[index,call-overload]
    with pytest.raises(AgentStateSaveError):
        store.save(snapshot)
    with pytest.raises(StateWALFormatError):
        wal._snapshot_hash_value(snapshot)
    assert store.path.read_bytes() == before


@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings")
@pytest.mark.parametrize("junk", (None, True, 1, 1.5, "x", [], {}, ()))
def test_every_replaced_field_gets_the_verdict_of_a_full_check(
    captured: tuple[AgentStateStore, AgentStateSnapshotV9], tmp_path: Path, junk: object
) -> None:
    store, snapshot = captured
    wal = StateWAL(tmp_path / "wal")
    store.canonical_bytes(snapshot)
    wal._snapshot_hash_value(snapshot)
    known = dict(store._validated_payloads._known)
    assert known
    for name in type(snapshot).model_fields:
        changed = snapshot.model_copy(update={name: junk})
        fresh_store = _store(tmp_path / "fresh.json")
        assert not fresh_store._validated_payloads._known
        expected = _outcome(lambda: fresh_store.canonical_bytes(changed))
        assert _outcome(lambda: store.canonical_bytes(changed)) == expected, name
        fresh_wal = StateWAL(tmp_path / "fresh-wal")
        expected = _outcome(lambda: fresh_wal._snapshot_hash_value(changed))
        assert _outcome(lambda: wal._snapshot_hash_value(changed)) == expected, name


def test_a_failure_is_never_remembered(
    captured: tuple[AgentStateStore, AgentStateSnapshotV9], tmp_path: Path
) -> None:
    _store_used, snapshot = captured
    store = _store(tmp_path / "other.json")
    broken = snapshot.model_copy(update={"last_processed_event_sequence": 0})
    for _ in range(2):
        with pytest.raises(AgentStateSaveError):
            store.canonical_bytes(broken)
    assert not store._validated_payloads._known


def test_new_configured_values_forget_every_verdict(
    captured: tuple[AgentStateStore, AgentStateSnapshotV9],
) -> None:
    store, snapshot = captured
    store.canonical_bytes(snapshot)
    assert store._validated_payloads._known
    seeds: tuple[ValueSeedDeclaration, ...] = store._value_seeds
    store.configure_value_contract(seeds, store._value_conflicts)
    assert not store._validated_payloads._known


def test_the_memory_is_bounded(
    captured: tuple[AgentStateStore, AgentStateSnapshotV9],
) -> None:
    store, snapshot = captured
    for sequence in range(20, 40):
        store.canonical_bytes(
            snapshot.model_copy(update={"last_processed_event_sequence": sequence})
        )
    assert len(store._validated_payloads._known) == store._validated_payloads._SIZE
