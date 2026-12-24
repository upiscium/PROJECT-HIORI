"""A guest's turn is answered from that guest's own conversation only; the owner's turns stay as they were."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hiori.context_contracts import ContextRelation
from hiori.memory import DualMemorySystem
from hiori.persona.participant_evidence import (
    EMPTY_ATTENTION_TEXT,
    PARTICIPANT_EVIDENCE_MAX_BYTES,
    is_own_row,
    own_rows,
    participant_attention_text,
)
from hiori.working_memory_contracts import WorkingMemoryDecisionReason, WorkingMemorySelection, WorkingMemorySourceKind

from chat_composition_scenarios import MessagesProvider
from test_attention_prompt import _capture, _payload
from test_conversation_trace_chat import _chat, _settings_with
from test_fastapi_backend import _client
from test_memory_index import FakeEmbedder

GUEST_1, GUEST_2 = {"interlocutor_key": "discord-1"}, {"interlocutor_key": "discord-2"}
OWNER_WORD, WORD_1, WORD_2 = "OWNERWORD", "GUESTONEWORD", "GUESTTWOWORD"


class Recorder(MessagesProvider):
    """The model input of each turn, whichever call it came through."""

    def __init__(self) -> None:
        super().__init__()
        self.inputs: list[str] = []

    def generate_messages(self, messages):  # type: ignore[no-untyped-def]
        self.inputs.append("\n".join(m["content"] for m in messages))
        return super().generate_messages(messages)

    def generate_chat(self, system_text: str, user_text: str) -> str:
        self.inputs.append(f"{system_text}\n{user_text}")
        return super().generate_chat(system_text, user_text)


def _settings(tmp_path: Path, *, projection: int = 2048):  # type: ignore[no-untyped-def]
    settings = _settings_with(tmp_path, enabled=True)
    return settings.model_copy(update={
        "prompt_composition": settings.prompt_composition.model_copy(update={"mode": "chat_roles_split"}),
        "working_memory": settings.working_memory.model_copy(update={"projection_max_bytes": projection}),
    })


def _said(provider: Recorder, message: str) -> str:
    """The last model input without the message itself."""

    before, found, _after = provider.inputs[-1].rpartition(message)
    assert found
    return before


@pytest.mark.parametrize("separate_session", [False, True])
def test_no_conversation_reaches_another_guest_or_leaves_the_owner(tmp_path: Path, separate_session: bool) -> None:
    provider = Recorder()
    one = {**GUEST_1, **({"client_session_id": "session-1"} if separate_session else {})}
    two = {**GUEST_2, **({"client_session_id": "session-2"} if separate_session else {})}
    with _client(tmp_path, settings=_settings(tmp_path), provider=provider) as client:
        _chat(client, f"my secret is {OWNER_WORD}")
        _chat(client, f"my secret is {WORD_1}", **one)
        assert OWNER_WORD not in provider.inputs[-1]
        _chat(client, f"my secret is {WORD_2}", **two)
        assert OWNER_WORD not in provider.inputs[-1] and WORD_1 not in provider.inputs[-1]

        _chat(client, "what is my secret", **one)
        first = _said(provider, "what is my secret")
        assert WORD_1 in first and OWNER_WORD not in first and WORD_2 not in first
        _chat(client, "what is my secret", **two)
        second = _said(provider, "what is my secret")
        assert WORD_2 in second and OWNER_WORD not in second and WORD_1 not in second

        # The owner still has a chat-mode prompt with history: a guest never joined the owner's conversation.
        calls = len(provider.message_calls)
        _chat(client, "and mine")
        assert len(provider.message_calls) == calls + 1
        assert OWNER_WORD in _said(provider, "and mine")


def test_a_guest_stays_separate_after_a_restart(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with _client(tmp_path, settings=settings, provider=Recorder()) as client:
        _chat(client, f"my secret is {OWNER_WORD}")
        _chat(client, f"my secret is {WORD_1}", **GUEST_1)
    provider = Recorder()
    with _client(tmp_path, settings=settings, provider=provider) as client:
        _chat(client, "what is my secret", **GUEST_1)
    said = _said(provider, "what is my secret")
    assert WORD_1 in said and OWNER_WORD not in said


def test_raising_the_owners_projection_does_not_lengthen_a_guests_prompt(tmp_path: Path) -> None:
    lengths = {}
    for projection in (2048, 4096, 16384):
        provider = Recorder()
        where = tmp_path / str(projection)
        with _client(where, settings=_settings(where, projection=projection), provider=provider) as client:
            for number in range(8):
                _chat(client, f"note {number} " + "x" * 700, **GUEST_1)
            _chat(client, "which notes", **GUEST_1)
        lengths[projection] = _said(provider, "which notes").count("x" * 700)
    assert 1 <= lengths[2048] and max(lengths.values()) <= PARTICIPANT_EVIDENCE_MAX_BYTES // 700


def test_the_separate_index_and_readable_rows_do_not_open_a_way_around(tmp_path: Path) -> None:
    """The settings planned for production: the index searches everybody's memories, the guest still sees only their own."""

    base = _settings(tmp_path, projection=4096)
    settings = base.model_copy(update={
        "memory_index": base.memory_index.model_copy(update={
            "enabled": True, "path": tmp_path / "index.sqlite3", "min_similarity": 0.5, "query_timeout_ms": 10_000}),
        "prompt_composition": base.prompt_composition.model_copy(update={
            "evidence_selection": "turn_hits", "quoted_text": "plain_json"}),
    })
    provider = Recorder()
    app_client = _client(tmp_path, settings=settings, provider=provider)
    app_client.app.state.memory_system = memory = DualMemorySystem(settings, index_embedder_factory=FakeEmbedder)
    with app_client as client:

        def turn(message: str, **who: str) -> str:
            assert memory.wait_until_indexed(10)
            _chat(client, message, **who)
            return provider.inputs[-1]

        turn(f"猫の話 {OWNER_WORD}")
        turn(f"猫の話 {WORD_1}", **GUEST_1)
        turn(f"猫の話 {WORD_2}", **GUEST_2)
        assert memory.wait_until_indexed(10)
        assert len(memory.retrieve_context("猫").db1_results) == 3  # the search itself finds all three
        seen = turn("猫", **GUEST_1)
    assert WORD_1 in seen and OWNER_WORD not in seen and WORD_2 not in seen


def _row(text: str = "text", *, context: str | None = "here", semantic: object = None) -> WorkingMemorySelection:
    kind = WorkingMemorySourceKind.EPISODIC if semantic is None else WorkingMemorySourceKind.SEMANTIC
    return WorkingMemorySelection(
        "item", kind, "source", text, 1.0, WorkingMemoryDecisionReason.SELECTED,
        source_context_id=context, context_projection=semantic,  # type: ignore[arg-type]
    )


def _semantic(*contexts: str | None, unknown: bool = False, incomplete: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        source_evidence=tuple(
            SimpleNamespace(
                captured_context_id=context,
                relation=ContextRelation.SAME_CONTEXT if context == "here" else ContextRelation.UNRELATED,
            )
            for context in contexts
        ),
        unknown=unknown, incomplete=incomplete, cross_context=len(set(contexts)) > 1,
    )


@pytest.mark.parametrize(("row", "own"), [
    (_row(), True),
    (_row(context="elsewhere"), False),
    (_row(context=None), False),  # saved before Contexts existed
    (_row(semantic=_semantic("here", "here")), True),
    (_row(semantic=_semantic("here", "elsewhere")), False),  # a summary of two people's conversations
    (_row(semantic=_semantic("elsewhere")), False),
    (_row(semantic=_semantic("here", unknown=True)), False),
    (_row(semantic=_semantic("here", incomplete=True)), False),
    (_row(semantic=_semantic()), False),
    (_row(semantic=SimpleNamespace()), False),
])
def test_only_rows_whose_every_source_is_this_conversation_are_own(row: WorkingMemorySelection, own: bool) -> None:
    assert is_own_row(row, "here") is own


def test_the_cap_counts_utf8_bytes_and_skips_a_row_that_does_not_fit() -> None:
    size = PARTICIPANT_EVIDENCE_MAX_BYTES
    rows = [_row("あ" * (size // 3 + 1)), _row("b" * (size - 10)), _row("c" * 11), _row("d" * 10), _row("e", context="other")]
    assert own_rows(rows, "here") == (1, 3)


def test_goals_motivations_and_commitments_are_never_shown_to_a_guest() -> None:
    text = _payload(*_capture(content="my own turn")).rendered_text
    assert "goal description 000" in text and "my own turn" in text
    kept = participant_attention_text(text, 1, (0,))
    assert "my own turn" in kept and "goal description 000" not in kept
    assert [line for line in kept.split("\n") if line.startswith("{")] == [
        line for line in text.split("\n") if line.startswith('{"source_kind"')
    ]
    assert kept.startswith(EMPTY_ATTENTION_TEXT.split("WorkingMemory evidence:")[0])


@pytest.mark.parametrize(("change", "count", "kept"), [
    (lambda text: text, 1, ()),
    (lambda text: text, 2, (0,)),  # another row count than the choice was made for
    (lambda text: text.replace("Adopted Goals:\n", ""), 1, (0,)),
    (lambda text: "unexpected" + text, 1, (0,)),
])
def test_in_doubt_nothing_is_quoted(change, count: int, kept: tuple[int, ...]) -> None:  # type: ignore[no-untyped-def]
    text = _payload(*_capture()).rendered_text
    assert participant_attention_text(change(text), count, kept) == EMPTY_ATTENTION_TEXT
