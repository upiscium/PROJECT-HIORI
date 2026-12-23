"""The lab model behind the ``Model`` protocol of ``experiments.self_line``.  Loads nothing until ``load`` is called."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import os
from pathlib import Path
from typing import Any, Protocol

import yaml  # type: ignore[import-untyped]

from experiments.r20 import gpu
from experiments.r20.model_config import ModelOverride, check_pinned_revision

REPO = Path(__file__).resolve().parents[2]
# Short prompts need less than the r20 runs (14 GiB there).  The cap makes this process fail before it can take memory production needs.
MAX_NEW_TOKENS = 1024  # what production uses; the repository default is 512
MIN_FREE_BYTES = 12 * gpu.GIB
MAX_OWN_BYTES = int(9.5 * gpu.GIB)


class Provider(Protocol):
    last_generation_truncated: bool

    def generate_messages(self, messages: Sequence[Mapping[str, str]]) -> str: ...


class RealModel:
    """One reply per call, no history kept.  The seed is set before every reply."""

    def __init__(self, provider: Provider, name: str, set_seed: Callable[[int], object]) -> None:
        self.name = name
        self.truncated = False  # whether the last reply was cut at max_new_tokens
        self._provider = provider
        self._set_seed = set_seed

    def reply(self, messages: list[dict[str, str]], *, seed: int) -> str:
        self._set_seed(seed)
        text = self._provider.generate_messages(messages)
        self.truncated = bool(self._provider.last_generation_truncated)
        return text


def raw_config(override: ModelOverride) -> dict[str, Any]:
    """The repository's config with the model named explicitly; temperature and top_p stay the repository's own."""

    raw: dict[str, Any] = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    override.apply(raw)
    raw["model"]["revision"] = override.revision
    return raw


def load(override: ModelOverride) -> RealModel:
    check_pinned_revision(override)
    gpu.check_free(MIN_FREE_BYTES)
    os.environ.update(HF_HOME=str(override.hf_home), HF_HUB_OFFLINE="1")  # before the first import of a Hugging Face library
    import torch

    from hiori.config import Settings
    from hiori.models.transformers_provider import TransformersProvider

    torch.cuda.set_per_process_memory_fraction(MAX_OWN_BYTES / torch.cuda.mem_get_info()[1])
    provider: Any = TransformersProvider(Settings.model_validate(raw_config(override)))
    return RealModel(provider, str(override.model_id), torch.manual_seed)
