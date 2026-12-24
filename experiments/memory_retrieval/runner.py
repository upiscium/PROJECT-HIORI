"""Run the fixed questions against the real code, before and after a change.

``run_retrieval`` asks ``DualMemorySystem.retrieve_context`` only.  ``run_chat`` sends the questions through the real
``/api/chat`` of a throwaway lab subject with a scripted provider (no conversation model) and looks at which stored
turns are quoted in the model input.  Neither changes any behaviour: a new behaviour is switched on with ``overrides``
(``section.key`` -> value) in the throwaway configuration.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
from pathlib import Path
import shutil
import time
from typing import Any

import yaml

from experiments.memory_retrieval.dataset import FILLER, Dataset, Episode
from experiments.memory_retrieval.scoring import NEUTRAL, OTHER, Outcome
from experiments.r20.provider import ScriptedProvider

REPO = Path(__file__).resolve().parents[2]
INDEX_TIMEOUT_SECONDS = 1800.0
# Turns of the current conversation before the question.  None of them is on a topic of the question set.
NEUTRAL_TURNS = (
    "今日は曇っている",
    "机の上を拭いた",
    "お茶をいれた",
    "少し休憩する",
    "窓を開けた",
    "メモ帳を探した",
)
GUEST_PREFIX = "(ゲスト)"
# Appended to every reply in the ``long_replies`` condition: real replies are much longer than the ones in the set.
LONG_TAIL = "ほかにも気になることがあれば、状況をもう少し詳しく教えてください。一緒に順番に考えていきましょう。" * 18


def apply_overrides(raw: dict[str, Any], overrides: Mapping[str, Any]) -> None:
    for dotted, value in overrides.items():
        *parents, leaf = dotted.split(".")
        node = raw
        for name in parents:
            node = node.setdefault(name, {})
        node[leaf] = value


def _wait_until_indexed(system: Any) -> None:
    """A separate index may lag behind the stored turns; a memory system without one has no such method."""

    wait = getattr(system, "wait_until_indexed", None)
    if callable(wait) and not wait(INDEX_TIMEOUT_SECONDS):
        raise RuntimeError("the memory index did not become ready")


def _reply(episode: Episode, long_replies: bool) -> str:
    return episode.reply + LONG_TAIL if long_replies else episode.reply


def run_retrieval(
    dataset: Dataset,
    work_dir: Path,
    *,
    overrides: Mapping[str, Any] | None = None,
    long_replies: bool = False,
    distractors: int = 0,
) -> list[Outcome]:
    from hiori.config import Settings
    from hiori.memory import DualMemorySystem

    raw = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    raw["memory"]["persist_directory"] = str(work_dir / "chroma")
    apply_overrides(raw, overrides or {})
    system = DualMemorySystem(Settings.model_validate(raw))
    topics: dict[str, str] = {}
    for episode in dataset.episodes:
        topics[system.save_episodic(episode.user, _reply(episode, long_replies))] = episode.topic
    for number in range(distractors):  # size only (latency); no question is about them
        topics[system.save_episodic(f"控え番号{number}を棚{number % 97}に置いた", f"番号{number}を記録しました。")] = FILLER
    _wait_until_indexed(system)
    outcomes = []
    try:
        for question in dataset.questions:
            started = time.perf_counter()
            found = system.retrieve_context(question.text)
            seconds = time.perf_counter() - started
            labels = tuple(topics[item.id] for item in found.db1_results)
            outcomes.append(Outcome(question.key, question.split, question.kind, question.topic, labels, seconds))
    finally:
        close = getattr(system, "close", None)
        if callable(close):
            close()
    return outcomes


class CapturingProvider(ScriptedProvider):
    """Answers with ``reply`` and keeps only the LAST model input, in memory."""

    def __init__(self) -> None:
        super().__init__(default="はい。")
        self.reply = "はい。"
        self.messages: list[dict[str, str]] = []

    def supports_messages(self) -> bool:
        return True

    def generate_messages(self, messages: list[dict[str, str]]) -> str:
        self.messages = messages
        return self.reply

    def generate_chat(self, system_text: str, user_text: str) -> str:
        return self.reply  # a guest's turn; its input is not looked at

    def generate(self, prompt: str) -> str:
        raise RuntimeError("the chat fell back to the legacy prompt")


def quoted_rows(messages: list[dict[str, str]]) -> list[str]:
    """The text of every quoted memory row in one model input."""

    rows = []
    for message in messages:
        for line in message["content"].splitlines():
            if line.startswith("{") and '"source_kind"' in line:
                rows.append(str(json.loads(line)["text"]))
    return rows


def label_rows(rows: list[str], topic_by_user: Mapping[str, str], history: set[str]) -> tuple[tuple[str, ...], int]:
    """(topic label of each quoted row, rows whose turn was also sent as history)."""

    labels, duplicates = [], 0
    for row in rows:
        user = row.split("\n", 1)[0].removeprefix("User: ")
        labels.append(topic_by_user.get(user, OTHER))
        duplicates += user in history
    return tuple(labels), duplicates


def _history(messages: list[dict[str, str]]) -> set[str]:
    """User texts sent as earlier turns (the block of state data is attached to the first one)."""

    return {m["content"].rsplit("User message:\n", 1)[-1] for m in messages[:-1] if m["role"] == "user"}


def run_chat(
    dataset: Dataset,
    work_dir: Path,
    *,
    overrides: Mapping[str, Any] | None = None,
    long_replies: bool = False,
    guest_talk: bool = False,
    progress: Callable[[str], None] = lambda _line: None,
) -> list[Outcome]:
    """Every question starts from the same stored state: the subject is restored from a copy between questions.

    With ``guest_talk`` a guest says the same as every stored turn, too.  Rows quoted from them are labelled ``OTHER``,
    so an owner's answers must come out exactly as without it.
    """

    from chromadb.api.client import SharedSystemClient

    from experiments.r20.factory import create_subject
    from experiments.r20.tier1 import T1Runtime

    subject = create_subject(
        "NEG-plain", base=work_dir, config_overrides={"prompt_composition.mode": "chat_roles_split"}
    )
    raw = yaml.safe_load(subject.config_path.read_text(encoding="utf-8"))
    apply_overrides(raw, overrides or {})
    subject.config_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    provider = CapturingProvider()
    runtime = T1Runtime(subject, provider, executor=False, scheduler=False)

    def chat(text: str, session: str, **who: str) -> float:
        assert runtime.client is not None
        started = time.perf_counter()
        response = runtime.client.post("/api/chat", json={"message": text, "client_session_id": session, **who})
        seconds = time.perf_counter() - started
        if response.status_code != 200:
            raise RuntimeError(f"chat failed: {response.status_code}")
        return seconds

    def stop() -> None:
        runtime.stop()
        SharedSystemClient.clear_system_cache()  # Chroma keeps one open store per path; the files are replaced below

    topic_by_user = {episode.user: episode.topic for episode in dataset.episodes}
    topic_by_user.update(dict.fromkeys(NEUTRAL_TURNS, NEUTRAL))
    saved = work_dir / "saved"
    outcomes: list[Outcome] = []
    runtime.start()
    try:
        for episode in dataset.episodes:
            provider.reply = _reply(episode, long_replies)
            _wait_until_indexed(runtime.state.memory_system)  # else the result depends on how fast this machine is
            chat(episode.user, "before")
            if guest_talk:
                _wait_until_indexed(runtime.state.memory_system)
                chat(GUEST_PREFIX + episode.user, "guest", interlocutor_key="discord-1")
        provider.reply = "はい。"
        for text in NEUTRAL_TURNS:
            _wait_until_indexed(runtime.state.memory_system)
            chat(text, "now")
        _wait_until_indexed(runtime.state.memory_system)
        stop()
        shutil.copytree(subject.root, saved, symlinks=True)
        for number, question in enumerate(dataset.questions):
            shutil.rmtree(subject.root)
            shutil.copytree(saved, subject.root, symlinks=True)
            runtime.start()
            _wait_until_indexed(runtime.state.memory_system)
            seconds = chat(question.text, "now")
            history = _history(provider.messages)
            labels, duplicates = label_rows(quoted_rows(provider.messages), topic_by_user, history)
            outcomes.append(
                Outcome(question.key, question.split, question.kind, question.topic, labels, seconds, duplicates)
            )
            stop()
            if number % 20 == 0:
                progress(f"{number + 1}/{len(dataset.questions)}")
    finally:
        stop()
    return outcomes
