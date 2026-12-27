"""``model.engine: llama_server``: against a fake server on a real Unix socket (no llama.cpp, no model)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import http.server
import json
from pathlib import Path
import socketserver
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

from hiori.config import load_settings
from hiori.config.schema import Settings
from hiori.learning.adapter_serving import attach_active_adapter
from hiori.models import load_model_provider
from hiori.models import model_loader
from hiori.models.llama_server_provider import LlamaServerProvider, ModelEngineError, repeated_tail
from hiori.persona.response_postprocessor import ResponsePostprocessor

from test_fastapi_backend import _client
from test_fastapi_backend import _settings as _api_settings
from test_model_providers import CONFIG_PATH

REVISION = "a" * 40
END, OPEN, CLOSE = 1, 100, 101
CONFIG = SimpleNamespace(top_k=64, eos_token_id=[1, 106, 50], suppress_tokens=[258883, 258882])


class LetterProcessor:
    """One token per character (id = code point + 1000); knows the thought marks and the end tokens."""

    chat_template = "yes"

    def __init__(self) -> None:
        self.tokenizer = SimpleNamespace(
            all_special_tokens=["<|channel>", "<channel|>"],
            convert_tokens_to_ids={"<|channel>": OPEN, "<channel|>": CLOSE}.get,
        )

    def apply_chat_template(self, messages: list[dict[str, Any]], **_: Any) -> dict[str, torch.Tensor]:
        text = "".join(f"<{m['role']}>{m['content'][0]['text']}" for m in messages)
        return {"input_ids": torch.tensor([[2, *_letters(text)]])}

    def decode(self, ids: torch.Tensor, skip_special_tokens: bool) -> str:
        return "".join(chr(i - 1000) for i in ids.tolist() if i >= 1000)


def _letters(text: str) -> list[int]:
    return [ord(c) + 1000 for c in text]


class FakeServer:
    """What ``llama-server`` b13729 does with the requests used here, for a reply that is decided beforehand."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.alias = REVISION
        self.n_ctx = 8192
        self.reply: list[int] = [*_letters("やあ"), END]
        self.override: Callable[[dict[str, Any]], tuple[int, Any]] | None = None
        self.props_status = 200
        self.requests: list[dict[str, Any]] = []
        self._server: Any = None

    def start(self) -> None:
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def address_string(self) -> str:
                return "unix"

            def log_message(self, *_: Any) -> None:
                pass

            def _send(self, status: int, value: Any) -> None:
                raw = value if isinstance(value, bytes) else json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path != "/props":
                    return self._send(404, {})
                self._send(outer.props_status, {"model_alias": outer.alias, "default_generation_settings": {"n_ctx": outer.n_ctx}})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                try:
                    self._send(*(outer.override or outer.complete)(body))
                except BrokenPipeError:
                    pass

        class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True

        Path(self.path).unlink(missing_ok=True)
        self._server = Server(self.path, Handler)
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def complete(self, body: dict[str, Any]) -> tuple[int, Any]:
        done = len(body["prompt"]) - len(self.requests[0]["prompt"]) if body["cache_prompt"] else 0
        tokens = self.reply[done : done + body["n_predict"]]
        ended = tokens[-1:] == [END]
        return 200, {"tokens": tokens, "tokens_evaluated": len(body["prompt"]), "stop_type": "eos" if ended else "limit"}


@pytest.fixture
def server() -> Iterator[FakeServer]:
    with tempfile.TemporaryDirectory(prefix="llama-") as directory:  # short: a socket path has at most 107 bytes
        fake = FakeServer(f"{directory}/llama.sock")
        fake.start()
        yield fake
        fake.stop()


def _with_engine(settings: Settings, path: str, *, timeout: float = 5.0, **generation: Any) -> Settings:
    value = settings.model_dump()
    value["model"].update(provider="transformers", revision=REVISION, engine="llama_server",
                          llama_server={"socket_path": path, "timeout_seconds": timeout})
    value["emotion"]["surprise_enabled"] = False
    value["generation"].update(generation)
    return Settings.model_validate(value)


def _provider(server: FakeServer, **options: Any) -> LlamaServerProvider:
    settings = _with_engine(load_settings(CONFIG_PATH), server.path, **options)
    return LlamaServerProvider(settings, processor=LetterProcessor(), generation_config=CONFIG)


def _ask(provider: LlamaServerProvider) -> str:
    return provider.generate_messages([{"role": "system", "content": "S"}, {"role": "user", "content": "U"}])


# ------------------------------------------------------------------------------------------------ what is sent


def test_the_request_carries_the_token_ids_and_every_sampling_setting(server: FakeServer) -> None:
    provider = _provider(server, max_new_tokens=100)
    assert _ask(provider) == "やあ" and provider.last_generation_truncated is False
    assert server.requests == [{
        "prompt": [2, *_letters("<system>S<user>U")],
        "samplers": ["temperature", "top_k", "top_p"],  # the order transformers uses
        "temperature": 0.7,
        "top_k": 64,
        "top_p": 0.95,
        "n_predict": 100,
        "logit_bias": [[258883, False], [258882, False]],
        "cache_prompt": False,
        "stream": False,
        "return_tokens": True,
        "response_fields": ["tokens", "tokens_evaluated", "stop_type"],
    }]


def test_without_sampling_the_most_likely_token_is_asked_for(server: FakeServer) -> None:
    _ask(_provider(server, do_sample=False))
    sent = server.requests[0]
    assert sent["samplers"] == ["top_k"] and sent["top_k"] == 1 and "temperature" not in sent


def test_all_three_ways_to_ask_reach_the_server_and_thoughts_stay_marked(server: FakeServer) -> None:
    provider = _provider(server)
    server.reply = [OPEN, *_letters("thought\nひみつ"), CLOSE, *_letters("はい"), END]
    for made in (provider.generate("hi\nAssistant:"), provider.generate_chat("S", "U"), _ask(provider)):
        assert made == "<think>ひみつ</think>はい"
        assert ResponsePostprocessor().process(made).visible_response == "はい"


# ------------------------------------------------------------------------------------- long and endless replies


def test_a_long_reply_is_continued_from_where_it_was_and_is_complete(server: FakeServer) -> None:
    text = "".join(chr(0x4E00 + i) for i in range(600))
    server.reply = [*_letters(text), END]
    provider = _provider(server, max_new_tokens=1024)
    assert _ask(provider) == text and provider.last_generation_truncated is False
    first = server.requests[0]["prompt"]
    assert [(r["cache_prompt"], r["n_predict"], len(r["prompt"]) - len(first)) for r in server.requests] == [
        (False, 256, 0), (True, 256, 256), (True, 256, 512)]
    assert server.requests[2]["prompt"] == first + server.reply[:512]
    server.requests.clear()
    _ask(provider)
    assert server.requests[0]["cache_prompt"] is False  # the next reply starts afresh


def test_a_reply_at_the_limit_is_marked_as_cut(server: FakeServer) -> None:
    text = "".join(chr(0x4E00 + i) for i in range(400))
    server.reply = [*_letters(text), END]
    provider = _provider(server, max_new_tokens=300)
    assert _ask(provider) == text[:300] and provider.last_generation_truncated is True
    assert [r["n_predict"] for r in server.requests] == [256, 44]
    server.reply = [*_letters("短い"), END]
    server.requests.clear()
    _ask(provider)
    assert provider.last_generation_truncated is False


def test_an_endless_repetition_is_stopped_early_and_one_copy_is_kept(server: FakeServer) -> None:
    server.reply = _letters("答えは、" + "これではなく、" * 200)
    provider = _provider(server, max_new_tokens=1024)
    assert _ask(provider) == "答えは、これではなく" and provider.last_generation_truncated is True
    assert len(server.requests) == 1  # 256 tokens instead of 1,024


def test_a_repetition_that_ends_by_itself_is_left_alone(server: FakeServer) -> None:
    server.reply = [*_letters("ha" * 60), END]
    provider = _provider(server)
    assert _ask(provider) == "ha" * 60 and provider.last_generation_truncated is False


@pytest.mark.parametrize(("ids", "cut"), [
    ([9, 8, *[1, 2, 3] * 32], 5),  # 96 tokens
    ([9, 8, *[1, 2, 3] * 31], None),  # 93 tokens
    ([9, *[7] * 96], 2),
    ([5, *range(100, 124), *range(100, 124), *range(100, 124), *range(100, 124)], 25),  # four copies
    ([5, *range(100, 132), *range(100, 132), *range(100, 132)], None),  # three copies
    ([*[7] * 200, 1, 2], None),  # not at the end
    (list(range(300)), None),
    ([], None),
])
def test_what_counts_as_repetition(ids: list[int], cut: int | None) -> None:
    assert repeated_tail(ids) == cut


def test_an_end_token_the_server_does_not_know_still_ends_the_reply(server: FakeServer) -> None:
    server.reply = [*_letters("はい"), 50, *_letters("つづき"), END]
    provider = _provider(server)
    assert _ask(provider) == "はい" and provider.last_generation_truncated is False


# ----------------------------------------------------------------------------------------------------- failures


def _code(provider: LlamaServerProvider) -> str:
    with pytest.raises(ModelEngineError) as caught:
        _ask(provider)
    assert "<user>" not in str(caught.value)
    return caught.value.code


def test_the_provider_can_be_made_before_the_server_is_up_and_works_once_it_is(server: FakeServer) -> None:
    server.stop()
    provider = _provider(server)
    assert _code(provider) == "unreachable"
    server.start()
    assert _ask(provider) == "やあ"


def test_a_server_with_another_model_or_size_or_still_loading_is_refused(server: FakeServer) -> None:
    provider = _provider(server)
    server.alias = "b" * 40
    assert _code(provider) == "wrong_model"
    server.alias, server.n_ctx = REVISION, 4096
    assert _code(provider) == "wrong_context_size"
    server.n_ctx, server.props_status = 8192, 503
    assert _code(provider) == "not_ready"
    assert server.requests == []  # nothing was sent


def test_an_input_that_is_too_long_is_not_sent(server: FakeServer) -> None:
    provider = _provider(server, max_new_tokens=1024)
    with pytest.raises(ModelEngineError) as caught:
        provider.generate_messages([{"role": "user", "content": "x" * 7200}])
    assert caught.value.code == "input_too_long" and server.requests == []


def test_a_slow_server_is_a_timeout(server: FakeServer) -> None:
    provider = _provider(server, timeout=0.2)
    server.override = lambda body: (time.sleep(0.6), (200, {}))[1]
    assert _code(provider) == "timeout"


@pytest.mark.parametrize(("answer", "code"), [
    ((500, {"error": {"message": "secret prompt"}}), "refused"),
    ((400, {"error": {"type": "exceed_context_size_error"}}), "refused"),
    ((200, b"not json"), "bad_reply"),
    ((200, []), "bad_reply"),
    ((200, {"tokens": [], "tokens_evaluated": 17, "stop_type": "eos"}), "bad_reply"),
    ((200, {"tokens": ["a"], "tokens_evaluated": 17, "stop_type": "eos"}), "bad_reply"),
    ((200, {"tokens": [1500, 1], "tokens_evaluated": 18, "stop_type": "eos"}), "bad_reply"),  # e.g. a second BOS
    ((200, {"tokens": [1500], "tokens_evaluated": 17, "stop_type": "limit"}), "bad_reply"),
    ((200, {"tokens": [1500], "tokens_evaluated": 17, "stop_type": "none"}), "bad_reply"),
])
def test_an_answer_that_cannot_be_trusted_is_a_failure(server: FakeServer, answer: tuple[int, Any], code: str) -> None:
    provider = _provider(server)
    server.override = lambda body: answer
    assert _code(provider) == code


def test_a_failure_in_the_middle_of_a_long_reply_gives_no_half_reply(server: FakeServer) -> None:
    server.reply = _letters("".join(chr(0x4E00 + i) for i in range(600)))
    provider = _provider(server, max_new_tokens=1024)
    server.override = lambda body: server.complete(body) if len(server.requests) == 1 else (500, {})
    assert _code(provider) == "refused" and len(server.requests) == 2


def test_losses_the_model_and_adapters_are_not_available(server: FakeServer) -> None:
    provider = _provider(server)
    for call in (lambda: provider.calculate_loss("a", "b"), provider.get_model):
        with pytest.raises(ModelEngineError):
            call()
    assert attach_active_adapter(provider, provider.settings) == "unsupported" and provider.adapter_state == "unsupported"


# --------------------------------------------------------------------------------------- settings and selection


def test_the_default_engine_is_unchanged_and_the_loader_follows_the_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load_settings(CONFIG_PATH)
    assert settings.model.engine == "transformers"
    monkeypatch.setattr(model_loader, "TransformersProvider", lambda s: "transformers")
    monkeypatch.setattr(model_loader, "LlamaServerProvider", lambda s: "llama")
    chosen = _with_engine(settings, "/run/x.sock")
    assert load_model_provider(chosen) == "llama"
    assert load_model_provider(chosen.model_copy(update={"model": chosen.model.model_copy(update={"engine": "transformers"})})) == "transformers"


@pytest.mark.parametrize(("section", "change", "message"), [
    ("emotion", {"surprise_enabled": True}, "surprise_enabled"),
    ("model", {"revision": None}, "model.revision"),
    ("model", {"provider": "dummy"}, "model.provider"),
    ("generation", {"max_new_tokens": 8192}, "max_new_tokens"),
    ("prompt_composition", {"mode": "chat_roles", "max_input_tokens": None}, "max_input_tokens"),
    ("prompt_composition", {"mode": "chat_roles", "max_input_tokens": 7681}, "at most 7680"),
    ("model", {"llama_server": {"socket_path": "relative.sock"}}, "socket_path"),
])
def test_settings_that_cannot_work_with_the_server_do_not_start(section: str, change: dict[str, Any], message: str) -> None:
    value = _with_engine(load_settings(CONFIG_PATH), "/run/x.sock").model_dump()
    value["conversation_trace"]["enabled"] = True
    value["prompt_composition"].update(mode="chat_roles", max_input_tokens=7680)
    Settings.model_validate(value)
    value[section].update(change)
    with pytest.raises(ValidationError, match=message):
        Settings.model_validate(value)


# --------------------------------------------------------------------------------------------- one whole chat turn


def test_a_chat_turn_fails_while_the_server_is_down_stores_nothing_and_works_again_after(
    tmp_path: Path, server: FakeServer
) -> None:
    settings = _with_engine(_api_settings(tmp_path), server.path)
    provider = LlamaServerProvider(settings, processor=LetterProcessor(), generation_config=CONFIG)
    with _client(tmp_path, settings=settings, provider=provider) as client:  # type: ignore[arg-type]
        quiet = TestClient(client.app, raise_server_exceptions=False)

        def chat() -> Any:
            return quiet.post("/api/chat", json={"message": "こんにちは", "attachments": []})

        def stored() -> int:
            return len(client.app.state.memory_system._get_unarchived_episodic_records())  # type: ignore[attr-defined]

        assert chat().json()["response"] == "やあ" and stored() == 1
        server.stop()
        failed = chat()
        assert failed.status_code == 503 and failed.json() == {"detail": "The model engine gave no reply (unreachable)"}
        assert stored() == 1
        server.start()
        assert chat().json()["response"] == "やあ" and stored() == 2
