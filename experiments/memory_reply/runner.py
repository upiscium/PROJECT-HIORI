"""Prepare the stored memories with a scripted model, then ask each question from the same stored state.

``prepare`` runs without a GPU.  ``ask`` restores the arm's saved state, starts the real app around the given provider and sends
one question through ``/api/chat``.  The provider never sees a hidden thought: only the visible reply is kept.
"""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import shutil
import time
from typing import Any

import yaml

from experiments.memory_reply.dataset import ARMS, Dataset, Trial
from experiments.memory_retrieval.runner import NEUTRAL_TURNS, CapturingProvider, _wait_until_indexed, apply_overrides, quoted_rows
from experiments.r20.factory import GenesisSubject, create_subject
from experiments.r20.model_config import ModelOverride
from experiments.r20.tier1 import T1Runtime

REPO = Path(__file__).resolve().parents[2]
FIX = {"memory_index.enabled": True, "prompt_composition.evidence_selection": "turn_hits", "working_memory.projection_max_bytes": 4096}
ARM_SETTINGS: dict[str, dict[str, Any]] = {
    "A": {"working_memory.projection_max_bytes": 2048},
    "B": {**FIX, "prompt_composition.quoted_text": "plain_json"},
    "C": {**FIX, "prompt_composition.quoted_text": "ascii_json"},
}
# What production uses (its config file, checked 2026-12-22); the rest of the repository config is the same.
COMMON = {"prompt_composition.history_window": 20, "generation.max_new_tokens": 1024, "generation.temperature": 0.7,
          "generation.top_p": 0.95, "generation.do_sample": True}
SCRIPTED_LOSS = 3.0  # near what the real model gives; the runner checks that quoting does not depend on it


class Scripted(CapturingProvider):
    def __init__(self, loss: float = SCRIPTED_LOSS) -> None:
        super().__init__()
        self.loss_value = loss


def _saved(work: Path, arm: str) -> Path:
    return work / f"saved-{arm}"


def _stop(runtime: T1Runtime) -> None:
    from chromadb.api.client import SharedSystemClient

    runtime.stop()
    SharedSystemClient.clear_system_cache()


def _chat(runtime: T1Runtime, text: str, session: str) -> tuple[dict[str, Any], float]:
    assert runtime.client is not None
    started = time.perf_counter()
    response = runtime.client.post("/api/chat", json={"message": text, "client_session_id": session})
    seconds = time.perf_counter() - started
    if response.status_code != 200:
        raise RuntimeError(f"chat failed: {response.status_code}")
    return response.json(), seconds


def prepare(dataset: Dataset, work: Path, model: ModelOverride, progress: Callable[[str], None] = print) -> dict[str, GenesisSubject]:
    """One subject per arm, told the same experiences in the same order, saved before the first question."""

    subjects = {}
    for arm in ARMS:
        base = work / f"arm-{arm}"
        base.mkdir()
        subject = create_subject("NEG-plain", base=base, model=model, config_overrides={"prompt_composition.mode": "chat_roles_split"})
        raw = yaml.safe_load(subject.config_path.read_text(encoding="utf-8"))
        apply_overrides(raw, {**COMMON, **ARM_SETTINGS[arm]})
        subject.config_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
        provider = Scripted()
        runtime = T1Runtime(subject, provider, executor=False, scheduler=False)
        runtime.start()
        try:
            memory = runtime.state.memory_system
            for experience in dataset.experiences:
                provider.reply = experience.reply
                _wait_until_indexed(memory)
                _chat(runtime, experience.user, "before")
            provider.reply = "はい。"
            for text in NEUTRAL_TURNS:
                _wait_until_indexed(memory)
                _chat(runtime, text, "now")
            _wait_until_indexed(memory)
        finally:
            _stop(runtime)
        shutil.copytree(subject.root, _saved(work, arm), symlinks=True)
        subjects[arm] = subject
        progress(f"prepared {arm}")
    return subjects


def quoted_keys(messages: list[dict[str, str]], dataset: Dataset) -> list[str]:
    """Which experience each quoted row is, in the order shown ("neutral" for a turn of the current conversation)."""

    by_user = {e.user: e.key for e in dataset.experiences} | dict.fromkeys(NEUTRAL_TURNS, "neutral")
    return [by_user.get(row.split("\n", 1)[0].removeprefix("User: "), "other") for row in quoted_rows(messages)]


def ask(trial: Trial, subject: GenesisSubject, work: Path, provider: Any, dataset: Dataset) -> dict[str, Any]:
    """One reply from the arm's saved state.  ``provider.messages`` must hold the last model input afterwards."""

    shutil.rmtree(subject.root)
    shutil.copytree(_saved(work, trial.arm), subject.root, symlinks=True)
    provider.seed = trial.seed
    provider.messages = []
    runtime = T1Runtime(subject, provider, executor=False, scheduler=False)
    runtime.start()
    try:
        _wait_until_indexed(runtime.state.memory_system)
        body, seconds = _chat(runtime, trial.question.text, "now")
    finally:
        _stop(runtime)
    if not provider.messages:
        raise RuntimeError("the turn did not use the chat messages")
    return {
        "key": trial.key, "arm": trial.arm, "question": trial.question.key, "seed": trial.seed, "reply": body["response"],
        "truncated": bool(body.get("truncated")), "seconds": round(seconds, 3), "quoted": quoted_keys(provider.messages, dataset),
        "input_chars": sum(len(m["content"]) for m in provider.messages),
    }


class Rehearsal(Scripted):
    """A stand-in for the real model: answers from the quoted rows when they hold the answer, else says it does not know."""

    def __init__(self, dataset: Dataset, loss: float = SCRIPTED_LOSS) -> None:
        super().__init__(loss)
        self.seed = 0
        self._accept = {q.text: next(e.accept for e in dataset.experiences if e.key == q.experience)
                        for q in (*dataset.main, *dataset.pilot) if q.kind == "recall"}
        self._unrelated = {q.text for q in (*dataset.main, *dataset.pilot) if q.kind == "unrelated"}

    def generate_messages(self, messages: list[dict[str, str]]) -> str:
        self.messages = messages
        question = messages[-1]["content"].rsplit("User message:\n", 1)[-1]
        if question in self._unrelated:
            return "一般的な説明をします。"
        quoted = "\n".join(quoted_rows(messages))
        answer = next((term for term in self._accept.get(question, ()) if term in quoted), None)
        return "それについては覚えていません。" if answer is None else f"{answer}でしたね。"


class Real:
    """The real model.  The seed is set before every reply; the hidden thought, if any, is removed by the app, not read here."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.seed = 0
        self.messages: list[dict[str, str]] = []

    def __getattr__(self, name: str) -> Any:
        if name == "release":  # the app must not drop the model between questions
            raise AttributeError(name)
        return getattr(self._inner, name)

    def generate_messages(self, messages: list[dict[str, str]]) -> str:
        import torch

        self.messages = messages
        torch.manual_seed(self.seed)
        return str(self._inner.generate_messages(messages))


def load_real(model: ModelOverride) -> Real:
    """Refuses below 14 GiB of free GPU memory, before anything is loaded."""

    import os

    from experiments.r20 import gpu
    from experiments.r20.model_config import check_pinned_revision

    check_pinned_revision(model)
    gpu.check_free()
    os.environ.update(HF_HUB_OFFLINE="1")
    from hiori.config import Settings
    from hiori.models.transformers_provider import TransformersProvider

    raw = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    model.apply(raw)
    apply_overrides(raw, {**COMMON, "model.revision": model.revision})
    assert model.hf_home is not None
    raw["model"]["primary_id"] = str(snapshot(model))
    return Real(TransformersProvider(Settings.model_validate(raw)))


def snapshot(model: ModelOverride) -> Path:
    """The model's own directory in its cache, so HF_HOME can keep pointing at the cache of the memory index model."""

    assert model.hf_home is not None and model.model_id is not None and model.revision is not None
    path = model.hf_home / "hub" / f"models--{model.model_id.replace('/', '--')}" / "snapshots" / model.revision
    if not (path / "config.json").is_file():
        raise RuntimeError("the pinned model is not in the given cache")
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
