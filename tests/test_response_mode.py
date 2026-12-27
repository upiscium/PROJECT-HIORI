"""How to respond: the rule, the reading of the probabilities, and that a reply never changes."""

import json
from pathlib import Path
from typing import Any

import pytest

from hiori.cognition.response_mode import MODES, NUMBERS, ORDERS, Reason, ResponseMode, choose, question
from hiori.config import load_settings
from hiori.config.schema import ResponseModeSettings
from hiori.models.transformers_provider import TransformersProvider, fork_cache
from tests.test_chat_composition_wiring import _run, _settings
from tests.test_model_providers import FakeChatProcessor

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def readings(liked: ResponseMode, much: float = 0.9) -> list[list[float]]:
    return [[much if mode is liked else (1 - much) / 3 for mode in order] for order in ORDERS]


def test_each_mode_stands_once_in_each_place() -> None:
    assert all({order[place] for order in ORDERS} == set(MODES) for place in range(4))
    assert "1. 聞き返す" in question(ORDERS[1]) and "4. 答える" in question(ORDERS[1])


@pytest.mark.parametrize("mode", MODES)
def test_a_clear_mode_is_chosen_wherever_it_stands(mode: ResponseMode) -> None:
    found = choose(readings(mode))
    assert found.mode is mode and found.reason is Reason.CLEAR and found.probabilities[MODES.index(mode)] == pytest.approx(0.9)


@pytest.mark.parametrize(
    ("given", "reason"),
    [
        ([[p * 0.4 for p in found] for found in readings(ResponseMode.ASK_BACK)], Reason.NOT_A_NUMBER),
        (readings(ResponseMode.ASK_BACK, 0.45), Reason.TOO_CLOSE),
        ([[0.97, 0.01, 0.01, 0.01]] * 4, Reason.TOO_CLOSE),  # likes the first place, whatever stands there
        ([*readings(ResponseMode.ASK_BACK, 0.99)[:2], *readings(ResponseMode.LEAVE_OPEN, 0.7)[2:]], Reason.TOO_CLOSE),
        ([[0.0] * 4] * 4, Reason.NOT_A_NUMBER),
    ],
)
def test_whatever_is_not_clear_is_answered(given: list[list[float]], reason: Reason) -> None:
    found = choose(given)
    assert (found.mode, found.reason) == (ResponseMode.ANSWER, reason)


def test_two_orders_against_two_are_not_clear_even_when_the_mean_is() -> None:
    sure, weak = readings(ResponseMode.ASK_BACK, 1.0), [[0.36 if m is ResponseMode.ASK_BACK else 0.40 if m is ResponseMode.ANSWER
                                                        else 0.12 for m in order] for order in ORDERS]
    assert choose([*sure[:2], *weak[2:]]).reason is Reason.ORDER_MATTERS


def tiny_model(window: int = 8) -> Any:
    torch = pytest.importorskip("torch")
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    torch.manual_seed(0)
    return Gemma3ForCausalLM(Gemma3TextConfig(
        vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        sliding_window=window, layer_types=["sliding_attention", "full_attention"])).float().eval()


class Letters(FakeChatProcessor):
    """One token per character; the last user text is followed by a mark, as in a chat template."""

    def tokenizer(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) % 128 for c in text]}

    def apply_chat_template(self, messages: Any, **_: Any) -> dict[str, Any]:
        import torch

        text = "".join(f"<{m['role']}>{m['content'][0]['text']}" for m in messages) + "|>"
        return {"input_ids": torch.tensor([self.tokenizer(text)["input_ids"]])}


def test_the_shared_reading_gives_the_same_numbers_past_the_window() -> None:
    torch = pytest.importorskip("torch")
    model, letters = tiny_model(), Letters()
    provider = TransformersProvider(load_settings(CONFIG), model=model, processor=letters)
    said = [{"role": "system", "content": "s"}, {"role": "user", "content": "a long message, longer than the window"}]
    endings = ["\nfirst 1234", "\nother 4321, and longer", "\nother 9"]
    state = torch.random.get_rng_state()
    found = provider.answer_probabilities(said, endings, NUMBERS)
    assert torch.equal(state, torch.random.get_rng_state())  # a sampled reply afterwards stays the same
    for ending, row in zip(endings, found, strict=True):
        parts = [{"role": m["role"], "content": [{"type": "text", "text": m["content"] + (ending if m is said[-1] else "")}]} for m in said]
        with torch.no_grad():
            whole = torch.softmax(model(**letters.apply_chat_template(parts)).logits[0, -1].float(), dim=-1)
        assert row == pytest.approx([float(whole[ord(n)]) for n in NUMBERS], abs=1e-6)
    with pytest.raises(ValueError, match="not one token"):
        provider.answer_probabilities(said, endings, ["10"])


def test_a_fork_leaves_the_first_cache_alone() -> None:
    torch = pytest.importorskip("torch")
    model = tiny_model()
    with torch.no_grad():
        cache = model(input_ids=torch.arange(1, 21)[None], use_cache=True).past_key_values
        before = [(layer.keys.clone(), layer.get_seq_length()) for layer in cache.layers]
        model(input_ids=torch.arange(30, 40)[None], past_key_values=fork_cache(cache), use_cache=True)
    assert all(torch.equal(keys, layer.keys) and size == layer.get_seq_length() for (keys, size), layer in zip(before, cache.layers, strict=True))


class Asked:
    """A chat provider that also gives probabilities."""

    def __init__(self, fails: bool = False) -> None:
        self.fails, self.got, self.asked = fails, [], 0  # type: ignore[var-annotated]

    def uses_chat_roles(self) -> bool:
        return True

    def generate(self, prompt: str) -> str:
        return "はい。"

    def generate_messages(self, messages: Any) -> str:
        self.got.append(messages)
        return "はい。"

    def calculate_loss(self, context_text: str, target_text: str) -> float:
        return 1.0

    def answer_probabilities(self, messages: Any, endings: Any, answers: Any) -> list[list[float]]:
        self.asked += 1
        if self.fails:
            raise RuntimeError("秘密の文")
        return readings(ResponseMode.ASK_BACK)


def talk(tmp_path: Path, *, enabled: bool, fails: bool = False, **more: Any) -> tuple[Asked, Path]:
    path = tmp_path / "private" / "choices.jsonl"
    settings = _settings(tmp_path, "chat_roles_split").model_copy(update={
        "response_mode": ResponseModeSettings(enabled=enabled, path=path, **more)})
    provider = Asked(fails)
    _run(tmp_path, settings, provider, ["卵がない", "どうしよう"])
    return provider, path


def test_off_by_default_and_the_reply_gets_the_same_input_when_on(tmp_path: Path) -> None:
    assert load_settings(CONFIG).response_mode == ResponseModeSettings() and not ResponseModeSettings().enabled
    off, nothing = talk(tmp_path / "off", enabled=False)
    on, path = talk(tmp_path / "on", enabled=True)
    assert off.asked == 0 and not nothing.exists() and on.asked == 2

    def last(provider: Asked) -> list[Any]:
        return [messages[-1]["role"] for messages in provider.got] + [messages[-1]["content"][-5:] for messages in provider.got]

    assert last(off) == last(on) and not any("番号だけ" in json.dumps(m, ensure_ascii=False) for m in on.got)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["mode"] for row in rows] == ["ask_back"] * 2 and path.stat().st_mode & 0o777 == 0o600
    assert "卵" not in path.read_text(encoding="utf-8") and all(ord(c) < 128 for c in path.read_text(encoding="utf-8"))


def test_a_failure_or_a_full_record_never_stops_a_reply(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    provider, path = talk(tmp_path / "a", enabled=True, fails=True)
    assert len(provider.got) == 2 and not path.exists() and "秘密" not in caplog.text and "RuntimeError" in caplog.text
    from hiori.runtime.response_mode_log import append_choice

    full = tmp_path / "full.jsonl"
    given = {"event_id": "e", "choice": choose(readings(ResponseMode.ANSWER)), "readings": readings(ResponseMode.ANSWER), "seconds": 0.1}
    assert append_choice(full, max_bytes=2000, **given) and not append_choice(full, max_bytes=full.stat().st_size + 1, **given)  # type: ignore[arg-type]
    assert len(full.read_text().splitlines()) == 1
