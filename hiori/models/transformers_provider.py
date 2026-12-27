"""Hugging Face Transformers-backed model provider."""

from pathlib import Path
from typing import Any
import json

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from hiori.config import Settings
from hiori.models.chat_format import ChatFormatProvider


# R22c (#532): only an adapter the Human activated may be loaded.  ("trial_active" now means "passed evaluation, awaiting
# approval", "approved" means "not yet activated".)  The verified loader of 22d re-checks lineage and evidence as well.
LOADABLE_ADAPTER_STATES = {"active"}


class TransformersProvider(ChatFormatProvider):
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

    def _move_inputs_to_model_device(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        device = getattr(self.model, "device", None)
        if device is None:
            return inputs
        return {key: value.to(device) for key, value in inputs.items()}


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
