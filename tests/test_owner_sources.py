"""An owner's reply is not made from what guests said, and their talk takes no place in it."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hiori.memory import DualMemorySystem
from hiori.memory.other_speakers import LeftOut, SpeakerLedger
from hiori.runtime.context import ContextRegistry, ContextType
from hiori.runtime.owner_sources import OwnerResolver, make_room, owner_conversations
from hiori.runtime.working_memory import WorkingMemory, WorkingMemorySourceKind

from test_conversation_trace_chat import _chat
from test_fastapi_backend import _client
from test_memory_index import FakeEmbedder
from test_participant_evidence import GUEST_1, GUEST_2, OWNER_WORD, WORD_1, WORD_2, Recorder, _said, _settings

EPISODIC, SEMANTIC = WorkingMemorySourceKind.EPISODIC, WorkingMemorySourceKind.SEMANTIC


def _planned(tmp_path: Path):  # type: ignore[no-untyped-def]
    """The settings planned for production."""

    base = _settings(tmp_path, projection=4096)
    return base.model_copy(update={
        "memory_index": base.memory_index.model_copy(update={
            "enabled": True, "path": tmp_path / "index.sqlite3", "min_similarity": 0.5, "query_timeout_ms": 10_000}),
        "prompt_composition": base.prompt_composition.model_copy(update={
            "evidence_selection": "turn_hits", "quoted_text": "plain_json"}),
    })


@pytest.mark.parametrize("planned", [False, True])
def test_the_owner_is_not_told_what_guests_said_even_after_many_guest_turns(tmp_path: Path, planned: bool) -> None:
    settings = _planned(tmp_path) if planned else _settings(tmp_path)
    provider = Recorder()
    app_client = _client(tmp_path, settings=settings, provider=provider)
    app_client.app.state.memory_system = memory = DualMemorySystem(settings, index_embedder_factory=FakeEmbedder)
    with app_client as client:

        def turn(message: str, **who: str) -> str:
            assert memory.wait_until_indexed(10)
            _chat(client, message, **who)
            return _said(provider, message)

        # The owner's own memory is in another of their conversations, so only a quote can bring it back.
        turn(f"猫の話 {OWNER_WORD}", client_session_id="earlier")
        for number in range(12):  # more than every top-k
            turn(f"猫の話 {number} {WORD_1}", **GUEST_1)
            turn(f"猫の話 {number} {WORD_2}", **GUEST_2)
        said = turn("猫の話")
        assert OWNER_WORD in said and WORD_1 not in said and WORD_2 not in said
        # Nothing was deleted: the guest still gets their own.
        assert len(memory.db1.get(include=[])["ids"]) == 26
        assert WORD_1 in turn("猫の話", **GUEST_1)


def test_a_summary_of_a_guests_talk_is_left_out_and_an_old_memory_is_kept(tmp_path: Path) -> None:
    provider = Recorder()
    settings = _settings(tmp_path)
    app_client = _client(tmp_path, settings=settings, provider=provider)
    app_client.app.state.memory_system = memory = DualMemorySystem(settings)
    with app_client as client:
        memory.save_episodic("topic", "OLDWORD")  # no conversation recorded: older than the first guest
        _chat(client, "topic", **GUEST_1)
        guest = next(k for k, m in zip(*[memory.db1.get()[f] for f in ("ids", "metadatas")], strict=True) if "context_id" in m)
        memory.save_legacy_semantic(f"topic {WORD_1}", source_episode_ids=[guest])
        memory.save_legacy_semantic("topic OWNSUMMARY")
        _chat(client, "topic")
    said = _said(provider, "topic")
    assert "OLDWORD" in said and "OWNSUMMARY" in said and WORD_1 not in said


def test_without_guests_the_retrieval_and_the_resolver_are_the_ones_used_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    original = DualMemorySystem.retrieve_context

    def spy(self: DualMemorySystem, query: str, **options: Any) -> Any:
        calls.append(options)
        return original(self, query, **options)

    monkeypatch.setattr(DualMemorySystem, "retrieve_context", spy)
    monkeypatch.setattr("hiori.runtime.main_loop.OwnerResolver", lambda *_: pytest.fail("nothing is left out"))
    with _client(tmp_path, settings=_settings(tmp_path), provider=Recorder()) as client:
        _chat(client, "one")
        _chat(client, "two", client_session_id="another")
    assert calls == [{}, {}]


def test_only_registered_conversations_without_a_participant_are_the_owners() -> None:
    registry = ContextRegistry()
    registry.create("mine", ContextType.CONVERSATION, "chat", source_session_id="s")
    registry.create("guest", ContextType.CONVERSATION, "chat", source_session_id="g", participant_refs=("discord-1",))
    allowed = owner_conversations(registry)
    assert allowed("mine") and allowed("conversation.default")
    assert not allowed("guest") and not allowed("not-registered")


class _Rows:
    def __init__(self, rows: dict[str, dict[str, Any]]) -> None:
        self.rows = rows
        self.read: list[str] = []

    def get(self, ids: list[str] | None = None, include: list[str] | None = None) -> dict[str, Any]:
        keys = list(self.rows) if ids is None else ids
        if include:
            self.read += keys
        return {"ids": keys, "metadatas": [self.rows[k] for k in keys] if include else None}


def _summary(*sources: str, context: str | None = None, new: bool = True) -> dict[str, Any]:
    row: dict[str, Any] = {"source_episode_ids": json.dumps(sources)}
    return row | ({"context_id": context} if context else {}) | ({"semantic_projection_schema": 1} if new else {})


def test_the_rule_for_each_kind_of_record() -> None:
    db1 = _Rows({"old": {}, "own": {"context_id": "mine"}, "guest": {"context_id": "g"}, "lost": {"context_id": "?"}})
    db2 = _Rows({
        "s-own": _summary("own", context="mine"), "s-old": _summary("old"), "s-legacy": _summary(new=False),
        "s-guest": _summary("guest", context="g"), "s-mixed": _summary("own", "guest"), "s-lost": _summary("lost", context="?"),
        "s-gone": _summary("deleted"), "s-no-source": _summary(), "s-bad": {"source_episode_ids": "{"},
    })
    ledger = SpeakerLedger(db1, db2)
    found = ledger.left_out(lambda context: context == "mine")
    assert found.contexts == {"g", "?"} and found.episodic == {"guest", "lost"}
    assert found.semantic == {"s-guest", "s-mixed", "s-lost", "s-gone", "s-no-source", "s-bad"}
    # The next turn reads only the metadata of new turns.
    db1.read.clear()
    db1.rows["new"] = {"context_id": "g"}
    assert "new" in ledger.left_out(lambda context: context == "mine").episodic
    assert db1.read == ["new"]
    assert not SpeakerLedger(_Rows({"old": {}}), _Rows({})).left_out(lambda _context: False)


def test_guests_rows_give_way_only_when_the_owners_need_the_place() -> None:
    memory = WorkingMemory(4, 2048)
    for number in range(3):
        memory.admit(EPISODIC, f"guest-{number}", 1.0, 1.0)
    memory.admit(EPISODIC, "own", 0.2, 0.1)
    left_out = LeftOut(frozenset({"g"}), frozenset(f"guest-{n}" for n in range(3)), frozenset())
    make_room(memory, [(EPISODIC, "own")], left_out)
    assert len(memory.items) == 4  # already there: nobody has to go
    make_room(memory, [(EPISODIC, "hit"), (SEMANTIC, "hit")], left_out)
    assert len(memory.items) == 2 and "own" in {item.source_id for item in memory.items}


def test_a_left_out_row_uses_none_of_the_byte_budget() -> None:
    memory = WorkingMemory(4, 10)
    memory.admit(EPISODIC, "guest", 1.0, 1.0)
    memory.admit(EPISODIC, "own", 0.5, 0.5)
    registry = ContextRegistry()
    registry.create("mine", ContextType.CONVERSATION, "chat")
    resolver = OwnerResolver(lambda _item: "0123456789", LeftOut(frozenset(), frozenset({"guest"}), frozenset()))
    view = memory.select_contextual(resolver, registry, "mine")
    assert [row.source_id for row in view.selected] == ["own"] and len(view.decisions) == 2
    contextual = SimpleNamespace(resolve_contextual=lambda *_: "x")
    assert OwnerResolver(contextual, LeftOut()).resolve_contextual(memory.items[0], registry, "mine") == "x"  # type: ignore[arg-type]
