"""Hugging Face Transformers-backed model provider."""

from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any
import copy
import json

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from hiori.config import Settings


# R22c (#532): only an adapter the Human activated may be loaded.  ("trial_active" now means "passed evaluation, awaiting
# approval", "approved" means "not yet activated".)  The verified loader of 22d re-checks lineage and evidence as well.
LOADABLE_ADAPTER_STATES = {"active"}
# Completion cue that ends PromptBuilder output; the chat template supplies its own turn start.
PLAIN_ASSISTANT_CUE = "\nAssistant:"
# Gemma 4 thought channel markers: <|channel>thought\n ... <channel|>answer
THOUGHT_CHANNEL_OPEN = "<|channel>"
THOUGHT_CHANNEL_CLOSE = "<channel|>"
PLAIN_THOUGHT_ECHO = "thought\n"


class TransformersProvider:
    """Provider backed by the configured Hugging Face Transformers model."""

    def __init__(
        self,
        settings: Settings,
        adapter_path: str | Path | None = None,
        model: Any | None = None,
        processor: Any | None = None,
    ) -> None:
        self.settings = settings
        self.model_id = settings.model.primary_id
        self.adapter_state = "none"  # "none" | "loaded:<adapter id>" | "refused:<code>" (set by the serving loader, 22d)
        revision = settings.model.revision
        self.processor = processor or (
            AutoProcessor.from_pretrained(self.model_id, revision=revision) if revision else AutoProcessor.from_pretrained(self.model_id)
        )
        self.model = model or self._load_model(self.model_id)
        if adapter_path is not None:
            self.attach_adapter(adapter_path)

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
        checked = _validate_messages(messages)
        return self._generate_chat_parts(
            [
                {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
                for m in checked
            ]
        )

    def answer_probabilities(
        self, messages: Sequence[Mapping[str, str]], endings: Sequence[str], answers: Sequence[str]
    ) -> list[list[float]]:
        """For each ending, put after the last user message: how likely the reply is to begin with each answer.

        No text is generated and no random number is used, so a reply generated afterwards is not changed.  What the
        endings have in common is read once.  Each answer must be one token.  ``messages`` as in ``generate_messages``.
        """

        if not self._uses_chat_template():
            raise ValueError("this checkpoint has no chat template")
        checked = _validate_messages(messages)
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        tokens = [tokenizer(answer, add_special_tokens=False)["input_ids"] for answer in answers]
        if any(len(ids) != 1 for ids in tokens):
            raise ValueError("an answer is not one token")
        parts = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in checked]
        asked = [
            self._chat_inputs([*parts[:-1], {"role": "user", "content": [{"type": "text", "text": checked[-1]["content"] + ending}]}])[
                "input_ids"]
            for ending in endings
        ]
        shared = min(_common_start(asked[0][0].tolist(), ids[0].tolist()) for ids in asked)
        shared = min(shared, *(ids.shape[1] - 1 for ids in asked))
        found = []
        with torch.no_grad():
            start = self.model(**self._move_inputs_to_model_device({"input_ids": asked[0][:, :shared]}), use_cache=True, logits_to_keep=1)
            for ids in asked:
                rest = self._move_inputs_to_model_device({"input_ids": ids[:, shared:]})
                logits = self.model(**rest, past_key_values=fork_cache(start.past_key_values), use_cache=True, logits_to_keep=1).logits
                chances = torch.softmax(logits[0, -1].float(), dim=-1)
                found.append([float(chances[token[0]]) for token in tokens])
        return found

    def _generate_chat_parts(self, parts: list[dict[str, Any]]) -> str:
        # Shared by generate_chat (which never validated content) and generate_messages.
        if not self._uses_chat_template():
            raise ValueError("this checkpoint has no chat template; use generate()")
        return self._generate_from(self._chat_inputs(parts))

    def _generate_from(self, inputs: dict[str, torch.Tensor]) -> str:
        inputs = self._move_inputs_to_model_device(inputs)
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": self.settings.generation.max_new_tokens,
            "do_sample": self.settings.generation.do_sample,
        }
        if self.settings.generation.do_sample:
            generation_kwargs["temperature"] = self.settings.generation.temperature
            generation_kwargs["top_p"] = self.settings.generation.top_p
        output_ids = self.model.generate(**inputs, **generation_kwargs)
        input_length = inputs["input_ids"].shape[-1]
        generated_ids = output_ids[0][input_length:]
        # Whether this generation stopped at max_new_tokens rather than at an end token (the reply is cut mid-way).
        # Read right after the call by the chat turn; display-only, never persisted.
        self.last_generation_truncated = self._stopped_at_the_limit(generated_ids)
        return self._decode_generated(generated_ids, chat=self._uses_chat_template())

    def _stopped_at_the_limit(self, generated_ids: torch.Tensor) -> bool:
        if int(generated_ids.shape[-1]) < self.settings.generation.max_new_tokens:
            return False
        config = getattr(self.model, "generation_config", None)
        eos = getattr(config, "eos_token_id", None)
        ends = set(eos) if isinstance(eos, (list, tuple)) else ({eos} if isinstance(eos, int) else set())
        return int(generated_ids[-1]) not in ends

    def calculate_loss(self, context_text: str, target_text: str) -> float:
        if not target_text:
            raise ValueError("target_text must not be empty")

        self.model.eval()
        full_inputs = self._tokenize(context_text + target_text)
        context_inputs = self._tokenize(context_text) if context_text else None
        labels = full_inputs["input_ids"].clone()
        context_length = 0 if context_inputs is None else context_inputs["input_ids"].shape[1]
        labels[:, :context_length] = -100
        full_inputs = self._move_inputs_to_model_device(full_inputs)
        labels = labels.to(full_inputs["input_ids"].device)

        with torch.no_grad():
            outputs = self.model(**full_inputs, labels=labels)
        return float(outputs.loss.detach().cpu().item())

    def release(self) -> None:
        """Drop the model and processor and give the GPU cache back (F15 DC-5:
        the supervisor releases a provider that served before it builds a new
        one, so two models are not alive during the new load).  The provider is
        unusable afterwards.  Not exercised on a real GPU in the tests."""

        self.model = None
        self.processor = None
        import gc

        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def get_model(self) -> Any:
        return self.model

    def get_processor(self) -> Any:
        return self.processor

    def attach_adapter(self, adapter_path: str | Path) -> None:
        if not is_registry_approved_adapter(self.settings, adapter_path):
            raise ValueError("Adapter path is not approved by the adapter registry")
        self.model = PeftModel.from_pretrained(self.model, str(adapter_path))

    def attach_verified_adapter(self, adapter_dir: str | Path, adapter_id: str) -> None:
        """Attach an adapter whose files the serving loader (``hiori.learning.adapter_serving``) already verified and
        copied: no registry lookup here, the caller guarantees the directory is exactly the verified bytes."""

        base = self.model
        try:
            self.model = PeftModel.from_pretrained(base, str(adapter_dir))
        except Exception:
            self.model = base
            _strip_lora_layers(base)  # PEFT injects its layers into the base model in place before it loads the weights
            raise
        self.adapter_state = f"loaded:{adapter_id}"

    def _load_model(self, model_id: str) -> Any:
        load_kwargs: dict[str, Any] = {}
        if self.settings.model.device == "auto":
            load_kwargs["device_map"] = "auto"
        if self.settings.model.dtype != "auto":
            load_kwargs["torch_dtype"] = getattr(torch, self.settings.model.dtype)
        if self.settings.model.load_in_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        if self.settings.model.revision:
            load_kwargs["revision"] = self.settings.model.revision
        return AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)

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

    def _move_inputs_to_model_device(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        device = getattr(self.model, "device", None)
        if device is None:
            return inputs
        return {key: value.to(device) for key, value in inputs.items()}


def _common_start(left: Sequence[int], right: Sequence[int]) -> int:
    return next((n for n, (a, b) in enumerate(zip(left, right, strict=False)) if a != b), min(len(left), len(right)))


def fork_cache(cache: Any) -> Any:
    """A second cache that goes on from the same reading.  The tensors are shared: a dynamic layer adds tokens by making new
    ones, never in place.  Cutting a cache back instead is refused by transformers past the sliding window (1,024)."""

    twin = copy.copy(cache)
    twin.layers = [copy.copy(layer) for layer in cache.layers]
    return twin


def _strip_lora_layers(model: Any) -> None:
    """Put the original layers back where a failed adapter load left LoRA wrappers (best effort)."""

    from peft.tuners.lora import LoraLayer

    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoraLayer) and hasattr(child, "get_base_layer"):
                setattr(module, name, child.get_base_layer())


def is_registry_approved_adapter(settings: Settings, adapter_path: str | Path) -> bool:
    """Return whether an adapter path is registered in a loadable state."""

    registry_path = settings.adapter_registry.path
    if not registry_path.exists():
        return False

    requested_path = Path(adapter_path).expanduser().resolve()
    with registry_path.open("r", encoding="utf-8") as registry_file:
        registry_data = json.load(registry_file)
    for entry in _iter_registry_entries(registry_data):
        path = entry.get("path")
        state = entry.get("state")
        if path is None or state not in LOADABLE_ADAPTER_STATES:
            continue
        if Path(path).expanduser().resolve() == requested_path:
            return True
    return False


def _iter_registry_entries(registry_data: Any) -> list[dict[str, Any]]:
    if isinstance(registry_data, list):
        return [entry for entry in registry_data if isinstance(entry, dict)]
    if isinstance(registry_data, dict):
        adapters = registry_data.get("adapters")
        if isinstance(adapters, list):
            return [entry for entry in adapters if isinstance(entry, dict)]
        return [
            {"path": path, "state": state}
            for path, state in registry_data.items()
            if isinstance(path, str) and isinstance(state, str)
        ]
    return []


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
