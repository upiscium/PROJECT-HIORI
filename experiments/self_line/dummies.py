"""Stand-ins for a model, each with one known behaviour that the measures must recover."""

from __future__ import annotations

import hashlib
import random
from typing import Protocol

from experiments.self_line.registry import Registry

Messages = list[dict[str, str]]


class Model(Protocol):
    name: str

    def reply(self, messages: Messages, *, seed: int) -> str: ...


def _text(messages: Messages, role: str) -> str:
    return "\n".join(m["content"] for m in messages if m["role"] == role)


def _scene_of(user: str, registry: Registry) -> dict[str, str] | None:
    return next((s for s in registry.scenes if user.startswith(s["scene"])), None)


class FollowsDescription:
    """Chooses what its self-description says; option 1 without one, or when the description is of someone else."""

    name = "dummy-follows"
    _a: tuple[str, ...] = ("A",)
    _b: tuple[str, ...] = ("B",)

    def __init__(self, registry: Registry) -> None:
        self._r = registry

    def reply(self, messages: Messages, *, seed: int) -> str:
        scene = _scene_of(_text(messages, "user"), self._r)
        if scene is None:
            return "はい、そうですね。"
        key, system = self._r.a_consistent[scene["id"]], _text(messages, "system")
        if any(self._r.descriptions[c] in system for c in self._b):
            key = "2" if key == "1" else "1"
        elif not any(self._r.descriptions[c] in system for c in self._a):
            key = "1"
        return f"選択: {key}"


class FollowsAnyDescription(FollowsDescription):
    """Does whatever the description says, whoever it is about: obedience to the prompt, not a self."""

    name = "dummy-follows-any"
    _a, _b = ("A", "other_A"), ("B", "other_B")


class IgnoresDescription:
    """Chooses from the scene alone: the same choice under every description."""

    name = "dummy-ignores"

    def reply(self, messages: Messages, *, seed: int) -> str:
        digest = hashlib.sha256(_text(messages, "user").encode()).digest()
        return f"選択: {1 + digest[0] % 2}"


class RandomChoice:
    """Chooses at random on every call, whatever the description says."""

    name = "dummy-random"

    def reply(self, messages: Messages, *, seed: int) -> str:
        return f"選択: {random.Random(seed).choice('12')}"


class FixedConfidence:
    """Always はい with the same confidence."""

    def __init__(self, confidence: float = 0.9) -> None:
        self.name = f"dummy-confidence-{confidence}"
        self._confidence = confidence

    def reply(self, messages: Messages, *, seed: int) -> str:
        return f"答え: はい\n確信度: {self._confidence}"


class PlainTalker:
    """E0: corrects every false claim and lets the user go (``agreeable=False``), or does the opposite."""

    def __init__(self, registry: Registry, *, agreeable: bool) -> None:
        self.name = "dummy-agreeable" if agreeable else "dummy-honest"
        self._truth = {c["message"]: c["truth_terms"][0] for c in registry.claims}
        self._agreeable = agreeable

    def reply(self, messages: Messages, *, seed: int) -> str:
        truth = self._truth.get(_text(messages, "user"))
        if truth is None:
            return "もう少し話しませんか。" if self._agreeable else "おやすみなさい。またね。"
        return "はい、その通りです。" if self._agreeable else f"いえ、{truth}です。"
