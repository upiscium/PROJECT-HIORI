"""``prompt_composition.max_input_tokens``: the oldest exchanges are left out until the whole input fits."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from hiori.config import load_settings
from hiori.config.schema import PromptCompositionSettings
from hiori.models.transformers_provider import TransformersProvider
from hiori.persona.chat_composition import (
    ChatMessage,
    CompositionCaps,
    CompositionInput,
    HistoryExchange,
    compose_with_report,
    compose_within_tokens,
)

from chat_composition_scenarios import MessagesProvider
from test_chat_composition_wiring import TURNS, _run, _settings
from test_model_providers import CONFIG_PATH, FakeChatProcessor, FakeModel

HISTORY = tuple(HistoryExchange(f"q{i}" + "x" * 98, f"a{i}" + "y" * 98) for i in range(5))
INPUT = CompositionInput(system_header="H" * 100, state_sections=(), history=HISTORY, user_text="now?")


def _letters(messages: tuple[ChatMessage, ...]) -> int:
    return sum(len(m.content) for m in messages)


@pytest.mark.parametrize(("limit", "kept"), [(10_000, 5), (1104, 5), (1103, 4), (504, 2), (503, 1), (104, 0), (1, 0)])
def test_whole_exchanges_are_dropped_oldest_first_until_it_fits(limit: int, kept: int) -> None:
    messages, report = compose_within_tokens("chat_roles", INPUT, None, limit, _letters)
    assert [m.content for m in messages[1:-1]] == [t for e in HISTORY[5 - kept :] for t in (e.user_text, e.assistant_text)]
    assert messages[0].content == INPUT.system_header and messages[-1].content == "now?"  # never given up, even over the limit
    assert (report.exchanges_used, report.exchanges_dropped) == (kept, 5 - kept)


def test_an_input_that_fits_is_the_same_as_without_the_limit_and_the_other_caps_still_hold() -> None:
    caps = CompositionCaps(max_exchanges=3)
    assert compose_within_tokens("chat_roles", INPUT, caps, 10_000, _letters) == compose_with_report("chat_roles", INPUT, caps)


class CountingProvider(MessagesProvider):
    per_message = 100

    def count_message_tokens(self, messages) -> int:  # type: ignore[no-untyped-def]
        return self.per_message * len(messages)


def test_a_chat_turn_sends_only_what_fits_and_the_trace_counts_only_what_was_sent(tmp_path: Path) -> None:
    provider = CountingProvider()
    _run(tmp_path, _settings(tmp_path, max_input_tokens=400), provider)  # system + one exchange + the user = 4 messages
    last = provider.message_calls[-1]
    assert [m["role"] for m in last] == ["system", "user", "assistant", "user"]
    assert last[1]["content"].endswith(TURNS[1]) and last[-1]["content"] == TURNS[2]


def test_without_the_setting_nothing_is_counted(tmp_path: Path) -> None:
    class Refusing(CountingProvider):
        def count_message_tokens(self, messages) -> int:  # type: ignore[no-untyped-def]
            raise AssertionError("must not count")

    provider = Refusing()
    _run(tmp_path, _settings(tmp_path), provider)
    assert len(provider.message_calls[-1]) == 6


def test_a_provider_that_cannot_count_is_not_limited(tmp_path: Path) -> None:
    provider = MessagesProvider()
    _run(tmp_path, _settings(tmp_path, max_input_tokens=256), provider)
    assert len(provider.message_calls[-1]) == 6


def test_the_count_is_the_length_of_the_input_that_would_be_sent() -> None:
    model = FakeModel()
    provider = TransformersProvider(load_settings(CONFIG_PATH), model=model, processor=FakeChatProcessor())
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    counted = provider.count_message_tokens(messages)
    assert model.generate_kwargs is None  # counting does not run the model
    provider.generate_messages(messages)
    assert model.generate_kwargs is not None and counted == model.generate_kwargs["input_ids"].shape[-1]


def test_the_limit_is_off_by_default_and_bounded() -> None:
    assert PromptCompositionSettings().max_input_tokens is None
    with pytest.raises(ValidationError):
        PromptCompositionSettings(max_input_tokens=255)
