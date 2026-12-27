"""The parts of a model provider that do not depend on what runs the model.

Building the model input (chat template, tokens) and reading a reply back (thought marks) are the same whichever engine
produces the tokens, so every engine must share this one copy.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import torch


# Completion cue that ends PromptBuilder output; the chat template supplies its own turn start.
PLAIN_ASSISTANT_CUE = "\nAssistant:"
# Gemma 4 thought channel markers: <|channel>thought\n ... <channel|>answer
THOUGHT_CHANNEL_OPEN = "<|channel>"
THOUGHT_CHANNEL_CLOSE = "<channel|>"
PLAIN_THOUGHT_ECHO = "thought\n"


class ChatFormatProvider:
    """Text and messages in, tokens to the engine, tokens back, text out.  A subclass implements ``_generate_from``."""

    processor: Any

    def generate(self, prompt: str) -> str:
        return self._generate_from(self._generation_inputs(prompt))

    def uses_chat_roles(self) -> bool:
        """Whether ``generate_chat`` can be used: only with a chat template."""

        return self._uses_chat_template()

    def generate_chat(self, system_text: str, user_text: str) -> str:
        """Generate with fixed instructions as the system message and the rest as the user message.

        Plain checkpoints have no roles; callers check ``uses_chat_roles``
        and send them the built completion prompt through ``generate``.
        """

        return self._generate_chat_parts(
            [
                {"role": "system", "content": [{"type": "text", "text": system_text}]},
                {"role": "user", "content": [{"type": "text", "text": user_text}]},
            ]
        )

    def generate_messages(self, messages: Sequence[Mapping[str, str]]) -> str:
        """Generate a reply to a multi-message conversation.

        ``messages`` are plain ``{"role", "content"}`` mappings: an optional
        single ``system`` message first, then strictly alternating ``user`` /
        ``assistant`` messages, the last one ``user``. Each mapping must have
        exactly the keys ``role`` and ``content`` (unknown keys are rejected).
        Contents must be non-empty ``str``; user and assistant contents must
        also not be whitespace-only. Raises ``ValueError`` for any other shape
        or when the checkpoint has no chat template (callers check
        ``uses_chat_roles``). The input is validated once and only a
        normalised copy is used afterwards.

        Callers must only put code-generated text in a system message (#414:
        no user, model or stored text in the system role); the API cannot
        enforce this.
        """

        if not self._uses_chat_template():
            raise ValueError("this checkpoint has no chat template; use generate()")
        return self._generate_chat_parts(_message_parts(messages))

    def count_message_tokens(self, messages: Sequence[Mapping[str, str]]) -> int:
        """Length in tokens of the input ``generate_messages`` would send for ``messages`` (same rules for the shape)."""

        if not self._uses_chat_template():
            raise ValueError("this checkpoint has no chat template")
        return int(self._chat_inputs(_message_parts(messages))["input_ids"].shape[-1])

    def _generate_chat_parts(self, parts: list[dict[str, Any]]) -> str:
        # Shared by generate_chat (which never validated content) and generate_messages.
        if not self._uses_chat_template():
            raise ValueError("this checkpoint has no chat template; use generate()")
        return self._generate_from(self._chat_inputs(parts))

    def _generate_from(self, inputs: dict[str, torch.Tensor]) -> str:
        """Run the engine on one tokenized input and return the decoded reply."""

        raise NotImplementedError

    def _generation_inputs(self, prompt: str) -> dict[str, torch.Tensor]:
        """Tokenize a generation prompt, using the chat template when available.

        Instruction-tuned checkpoints ship a chat template and expect their
        turn markup; feeding them the plain completion prompt makes them echo
        prompt sections. Plain checkpoints keep the completion prompt as-is.
        """

        if not self._uses_chat_template():
            return self._tokenize(prompt)
        user_text = prompt.removesuffix(PLAIN_ASSISTANT_CUE).rstrip()
        return self._chat_inputs([{"role": "user", "content": [{"type": "text", "text": user_text}]}])

    def _chat_inputs(self, messages: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        encoded = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        return {key: value for key, value in encoded.items() if isinstance(value, torch.Tensor)}

    def _decode_generated(self, generated_ids: torch.Tensor, *, chat: bool = False) -> str:
        """Decode new tokens, mapping a model thought channel onto <think> tags.

        Gemma 4 can emit ``<|channel>thought\\n...<channel|>`` before the answer,
        even with thinking disabled. Skipping special tokens alone would leak
        the channel name and thought text, so the channel is rewritten into the
        <think> contract that ResponsePostprocessor keeps private. With the chat
        template the generation prompt already closes an empty thought channel,
        yet the model sometimes still writes the channel name as plain text;
        that leading "thought" line is dropped. Every channel is mapped, not only
        the first one.
        """

        open_id = self._special_token_id(THOUGHT_CHANNEL_OPEN)
        close_id = self._special_token_id(THOUGHT_CHANNEL_CLOSE)
        ids = generated_ids.tolist()
        marks = [] if open_id is None or close_id is None else [i for i, token in enumerate(ids) if token in (open_id, close_id)]
        text = ""
        inside = False
        start = 0
        for mark in marks:
            part = self.processor.decode(generated_ids[start:mark], skip_special_tokens=True)
            start = mark + 1
            text += _strip_channel_name(part) if inside else part
            if ids[mark] == open_id:
                text += "" if inside else "<think>"
                inside = True
            elif inside:
                text += "</think>"
                inside = False
            elif text.startswith(PLAIN_THOUGHT_ECHO) or self._has_text(generated_ids[start:]):
                # A close without an open: what came before it may be a thought.  Not when it only ends the reply.
                text += "</think>"
        tail = self.processor.decode(generated_ids[start:], skip_special_tokens=True)
        text += _strip_channel_name(tail) if inside else tail
        if chat and text.startswith(PLAIN_THOUGHT_ECHO):
            return text.removeprefix(PLAIN_THOUGHT_ECHO).lstrip()
        return text

    def _has_text(self, ids: torch.Tensor) -> bool:
        return bool(self.processor.decode(ids, skip_special_tokens=True).strip())

    def _uses_chat_template(self) -> bool:
        return bool(getattr(self.processor, "chat_template", None))

    def _special_token_id(self, token: str) -> int | None:
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is None or token not in getattr(tokenizer, "all_special_tokens", ()):
            return None
        token_id = tokenizer.convert_tokens_to_ids(token)
        return token_id if isinstance(token_id, int) else None

    def _tokenize(self, text: str) -> dict[str, torch.Tensor]:
        encoded = self.processor(text=text, return_tensors="pt")
        return {key: value for key, value in encoded.items() if isinstance(value, torch.Tensor)}


def _message_parts(messages: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    return [
        {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in _validate_messages(messages)
    ]


def _validate_messages(messages: Sequence[Mapping[str, str]]) -> tuple[dict[str, str], ...]:
    """Validate once and return a normalised copy; callers use only the copy."""

    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or not messages:
        raise ValueError("messages must be a non-empty sequence")
    copy: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, Mapping):
            raise ValueError("each message must be a mapping with role and content")
        if set(message) != {"role", "content"}:
            raise ValueError("each message must have exactly the keys role and content")
        raw_role = message["role"]
        raw_content = message["content"]
        if not isinstance(raw_role, str) or str(raw_role) not in ("system", "user", "assistant"):
            raise ValueError("message role must be system, user or assistant")
        if not isinstance(raw_content, str) or not raw_content:
            raise ValueError("message content must be a non-empty string")
        role = str(raw_role)
        content = str(raw_content)
        if role != "system" and not content.strip():
            raise ValueError("user and assistant content must not be whitespace-only")
        copy.append({"role": role, "content": content})
    turns = copy[1:] if copy[0]["role"] == "system" else copy
    if not turns:
        raise ValueError("messages need at least one user message")
    for index, message in enumerate(turns):
        if message["role"] != ("user" if index % 2 == 0 else "assistant"):
            raise ValueError("messages must alternate user/assistant after an optional leading system message")
    if turns[-1]["role"] != "user":
        raise ValueError("the last message must be from the user")
    return tuple(copy)


def _strip_channel_name(thought: str) -> str:
    return thought.removeprefix("thought").strip()
