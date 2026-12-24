"""``prompt_composition.evidence_selection: turn_hits``: what is quoted, what is not, and that the default is unchanged."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hiori.attention.common import canonical_json
from hiori.attention.policy import ATTENTION_PROMPT_AUTHORITY_INTRO, ATTENTION_PROMPT_SECTION_HEADERS
from hiori.config import Settings, load_settings
from hiori.config.schema import PromptCompositionSettings
from hiori.memory import DualMemorySystem
from hiori.persona.chat_composition import CompositionCaps, HistoryExchange, sent_exchange_count
from hiori.persona.evidence_limit import limit_attention_text
from hiori.persona.evidence_selection import select_evidence_rows

from chat_composition_scenarios import MessagesProvider
from test_conversation_trace_chat import _chat, _settings_with
from test_fastapi_backend import _client
from test_memory_index import FakeEmbedder

ROOT = Path(__file__).resolve().parents[1]


def _keys(*names: str) -> list[tuple[str, str]]:
    return [("episodic", name) for name in names]


@pytest.mark.parametrize(
    ("hits", "history", "top_k", "carryover", "kept"),
    [
        ("", "", 3, 1, ()),  # nothing similar: nothing quoted, whatever Attention holds
        ("d", "", 3, 1, (0, 3)),  # one hit, and one earlier row in a free place
        ("d", "", 3, 0, (3,)),
        ("dc", "", 3, 5, (0, 2, 3)),
        ("dcba", "", 3, 1, (1, 2, 3)),  # best three hits, shown in the rendered order
        ("d", "d", 3, 1, ()),  # the only hit is already sent as history
        ("dc", "da", 3, 1, (1, 2)),
        ("x", "", 3, 1, ()),  # a hit Attention did not render is never added
        ("dcba", "", None, 1, (0, 1, 2, 3)),
    ],
)
def test_select_evidence_rows(hits, history, top_k, carryover, kept) -> None:
    rows = _keys("a", "b", "c", "d")
    assert select_evidence_rows(rows, _keys(*hits), set(_keys(*history)), top_k, carryover) == kept


def test_same_id_of_another_kind_is_another_row() -> None:
    rows = [("episodic", "a"), ("semantic", "a")]
    assert select_evidence_rows(rows, [("semantic", "a")], set(_keys("a")), 3, 0) == (1,)


def test_limit_keeps_exactly_the_chosen_rows() -> None:
    headings = [heading.rstrip("\n") for _, heading in ATTENTION_PROMPT_SECTION_HEADERS]
    rows = [canonical_json({"source_kind": "episodic", "text": name}).decode() for name in ("a", "b", "c")]
    text = ATTENTION_PROMPT_AUTHORITY_INTRO + "\n".join([headings[0], *rows, *headings[1:]]) + "\n"
    limited, numbers = limit_attention_text(text, 1, None, (3, (0, 2)))
    assert rows[0] in limited and rows[1] not in limited and rows[2] in limited
    assert numbers["rows_after"] == 2 and all(heading in limited for heading in headings)
    assert limit_attention_text(text, None, None, (2, (0,)))[1]["rows_after"] == 0  # a choice for another text
    assert limit_attention_text(text, 1, None) == limit_attention_text(text, 1, None, (3, (0,)))


def test_settings_default_and_dependency() -> None:
    settings = load_settings(ROOT / "config.yaml")
    assert settings.prompt_composition.evidence_selection == "attention_order"
    raw = settings.model_dump()
    raw["conversation_trace"]["enabled"] = True
    raw["prompt_composition"].update(mode="chat_roles_split", evidence_selection="turn_hits")
    with pytest.raises(ValueError, match="memory_index.enabled"):
        Settings.model_validate(raw)
    raw["memory_index"]["enabled"] = True
    assert Settings.model_validate(raw).prompt_composition.evidence_selection == "turn_hits"


def test_sent_exchange_count_follows_the_byte_cap() -> None:
    history = tuple(HistoryExchange("u" * 10, "a" * 10) for _ in range(3))
    assert sent_exchange_count(history, CompositionCaps(max_exchanges=5, max_history_bytes=45)) == 2


# ---- through the real chat


def _run(tmp_path: Path, selection: str, turns, *, factory=FakeEmbedder, **limits):
    base = _settings_with(tmp_path, enabled=True)
    settings = base.model_copy(
        update={
            "memory_index": base.memory_index.model_copy(
                update={"enabled": True, "path": tmp_path / "index.sqlite3", "min_similarity": 0.6}
            ),
            "prompt_composition": PromptCompositionSettings(
                mode="chat_roles_split", evidence_selection=selection, **limits
            ),
        }
    )
    provider = MessagesProvider()
    seen = []
    app_client = _client(tmp_path, settings=settings, provider=provider)
    app_client.app.state.memory_system = DualMemorySystem(settings, index_embedder_factory=factory)
    with app_client as client:
        for text, session in turns:
            if factory is FakeEmbedder:
                assert client.app.state.memory_system.wait_until_indexed(10)
            _chat(client, text, client_session_id=session)
            messages = provider.message_calls[-1]
            lines = "\n".join(m["content"] for m in messages).splitlines()
            quoted = [json.loads(line)["text"] for line in lines if line.startswith('{"source_kind"')]
            seen.append(([q.split("\n")[0].removeprefix("User: ") for q in quoted], messages))
    return seen


TURNS = [("猫の話", "a"), ("税の話", "a"), ("天気の話", "b"), ("猫はどう", "b"), ("釣りはどう", "b"), ("猫はどうだった", "a")]


def test_turn_hits_quotes_only_what_this_turn_found(tmp_path) -> None:
    seen = [rows for rows, _messages in _run(tmp_path, "turn_hits", TURNS, evidence_max_carryover=0)]
    assert seen[3] == ["猫の話"]  # another session's turn on this topic
    assert seen[4] == []  # nothing similar: nothing quoted
    assert seen[5] == ["猫はどう"]  # "猫の話" is on the topic too, but it is already in this session's history


def test_default_order_still_carries_rows_over(tmp_path) -> None:
    seen = _run(tmp_path, "attention_order", TURNS)
    assert "猫の話" in seen[4][0]  # kept by Attention although unrelated to the question


def test_chat_goes_on_without_a_model(tmp_path) -> None:
    def missing(_settings):
        raise OSError

    seen = _run(tmp_path, "turn_hits", TURNS, factory=missing)
    assert [rows for rows, _messages in seen] == [[]] * len(TURNS)
    assert seen[3][1][-1]["content"] == "猫はどう" and len(seen[3][1]) == 4  # history is still sent
