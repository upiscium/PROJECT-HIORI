"""Model provider that sends token ids to a llama.cpp server (``llama-server``) on this machine.

The model runs in its own process, reached through a Unix socket.  The input is built and the reply read with the same
code as the transformers provider: the server gets token ids and returns token ids, and its own templates are not used.

Nothing here falls back to another engine.  Whatever goes wrong is a ``ModelEngineError``, and the turn fails.
"""

from __future__ import annotations

from collections.abc import Sequence
import http.client
import json
import logging
import socket
from typing import Any

import torch
from transformers import AutoProcessor, GenerationConfig

from hiori.config import Settings
from hiori.models.chat_format import ChatFormatProvider

LOGGER = logging.getLogger(__name__)

# A reply is asked for in pieces of this many tokens, so one that only repeats itself is noticed before the limit.
PIECE_TOKENS = 256
# A reply "only repeats itself" when its end is one block of tokens, exactly repeated: this often and at least this long.
REPEAT_COPIES = 4
REPEAT_TOKENS = 96
# What transformers uses when neither the settings nor the checkpoint name a top_k.
DEFAULT_TOP_K = 50


class ModelEngineError(RuntimeError):
    """The engine gave no usable reply.  ``code`` says why; no prompt or reply text is ever in the message."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


class LlamaServerProvider(ChatFormatProvider):
    """Provider backed by a running ``llama-server``.  It cannot calculate losses or attach an adapter."""

    adapter_state = "unsupported"

    def __init__(self, settings: Settings, processor: Any | None = None, generation_config: Any | None = None) -> None:
        self.settings = settings
        self.model_id = settings.model.primary_id
        self.last_generation_truncated = False
        revision = settings.model.revision or "main"
        self.processor = processor or AutoProcessor.from_pretrained(self.model_id, revision=revision)
        # The checkpoint's own generation settings, which transformers applies by itself: top_k, the end tokens and the
        # tokens that must never be written.
        config = generation_config or GenerationConfig.from_pretrained(self.model_id, revision=revision)
        self._top_k = DEFAULT_TOP_K if config.top_k is None else int(config.top_k)
        self._ends = frozenset(_ids(config.eos_token_id))
        self._never = _ids(getattr(config, "suppress_tokens", None))
        try:
            self.check_engine()
        except ModelEngineError as error:  # it may still be loading; every reply checks again
            LOGGER.warning("the llama.cpp server is not ready: %s", error)

    def check_engine(self) -> None:
        """Raise unless the server is up with the expected model and context size."""

        props = self._request("GET", "/props", None)
        expected = self.settings.model.revision
        if props.get("model_alias") != expected:
            raise ModelEngineError("wrong_model", f"the server does not serve revision {expected}")
        size = (props.get("default_generation_settings") or {}).get("n_ctx")
        if size != self.settings.model.llama_server.context_tokens:
            raise ModelEngineError("wrong_context_size", f"the server has {size} tokens")

    def _generate_from(self, inputs: dict[str, torch.Tensor]) -> str:
        self.last_generation_truncated = False
        prompt = [int(token) for token in inputs["input_ids"][0].tolist()]
        limit = self.settings.generation.max_new_tokens
        if len(prompt) + limit > self.settings.model.llama_server.context_tokens:
            raise ModelEngineError("input_too_long", f"{len(prompt)} tokens")
        self.check_engine()
        made: list[int] = []
        cut = False
        while True:
            piece, ended = self._piece(prompt + made, min(PIECE_TOKENS, limit - len(made)), first=not made)
            made += piece
            if ended:
                break
            loop = repeated_tail(made)
            if loop is not None:
                made = made[:loop]
                LOGGER.warning("a reply that only repeated itself was stopped")
            if loop is not None or len(made) >= limit:
                cut = True
                break
        self.last_generation_truncated = cut
        return self._decode_generated(torch.tensor(made, dtype=torch.long), chat=self._uses_chat_template())

    def _piece(self, tokens: list[int], count: int, *, first: bool) -> tuple[list[int], bool]:
        """Up to ``count`` further tokens, and whether the reply ended."""

        generation = self.settings.generation
        sampling: dict[str, Any] = (
            {"samplers": ["temperature", "top_k", "top_p"], "temperature": generation.temperature,
             "top_k": self._top_k, "top_p": generation.top_p}
            if generation.do_sample
            else {"samplers": ["top_k"], "top_k": 1}
        )
        reply = self._request("POST", "/completion", {
            **sampling,
            "prompt": tokens,
            "n_predict": count,
            "logit_bias": [[token, False] for token in self._never],
            # Only the later pieces of one reply continue from what the server still holds; a new reply starts afresh.
            "cache_prompt": not first,
            # Not streamed: the server's stream leaves out the ids of tokens that end inside a character.
            "stream": False,
            "return_tokens": True,
            "response_fields": ["tokens", "tokens_evaluated", "stop_type"],
        })
        made, stop = reply.get("tokens"), reply.get("stop_type")
        if not isinstance(made, list) or not made or len(made) > count or any(type(token) is not int for token in made):
            raise ModelEngineError("bad_reply", "no usable tokens")
        if reply.get("tokens_evaluated") != len(tokens):
            raise ModelEngineError("bad_reply", "the server did not read the input as it was sent")
        for index, token in enumerate(made):
            if token in self._ends:
                return made[: index + 1], True
        if stop not in ("eos", "limit") or (stop == "limit" and len(made) != count):
            raise ModelEngineError("bad_reply", "the reply stopped for an unexpected reason")
        return made, stop == "eos"

    def _request(self, method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        engine = self.settings.model.llama_server
        connection = _UnixConnection(engine.socket_path, engine.timeout_seconds)
        try:
            payload = None if body is None else json.dumps(body)
            connection.request(method, path, payload, {"Content-Type": "application/json"})
            response = connection.getresponse()
            status, raw = response.status, response.read()
        except TimeoutError:
            raise ModelEngineError("timeout", f"no answer in {engine.timeout_seconds:g} seconds") from None
        except (OSError, http.client.HTTPException) as error:
            raise ModelEngineError("unreachable", type(error).__name__) from None
        finally:
            connection.close()  # also stops the generation when the wait was given up
        if status == 503:
            raise ModelEngineError("not_ready", "the server is still loading")
        if status != 200:
            raise ModelEngineError("refused", f"status {status}")
        try:
            value = json.loads(raw)
        except ValueError:
            raise ModelEngineError("bad_reply", "not JSON") from None
        if not isinstance(value, dict):
            raise ModelEngineError("bad_reply", "not an object")
        return value

    def calculate_loss(self, context_text: str, target_text: str) -> float:
        raise ModelEngineError("unsupported", "the llama.cpp server cannot calculate the loss of a given text")

    def get_model(self) -> Any:
        raise ModelEngineError("unsupported", "the model is in another process")

    def get_processor(self) -> Any:
        return self.processor

    def release(self) -> None:
        """Nothing to free here: the model belongs to the server."""

        self.processor = None


def repeated_tail(ids: Sequence[int]) -> int | None:
    """Where to cut a reply whose end only repeats one block of tokens (after the first copy); None when it does not."""

    size = len(ids)
    for period in range(1, size // REPEAT_COPIES + 1):
        length = period
        while length < size and ids[size - 1 - length] == ids[size - 1 - length + period]:
            length += 1
        if length >= max(REPEAT_COPIES * period, REPEAT_TOKENS):
            return size - length + period
    return None


def _ids(value: Any) -> list[int]:
    if value is None:
        return []
    return [int(item) for item in value] if isinstance(value, (list, tuple)) else [int(value)]
