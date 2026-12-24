"""The separate memory index: off by default, only names ids, and never stops or delays a turn past its limit."""

from __future__ import annotations

import logging
from pathlib import Path
import sqlite3
import threading
import time

import numpy as np
import pytest

from hiori.config import Settings, load_settings
from hiori.memory import DualMemorySystem
from hiori.memory.memory_index import IndexSource, MemoryIndex, SentenceTransformerEmbedder, episodic_index_text

ROOT = Path(__file__).resolve().parents[1]
TOPICS = ("猫", "税", "釣")


class FakeEmbedder:
    """One axis per topic word; a text with none of them is on an axis of its own."""

    documents_made = 0

    def __init__(self, _settings: object = None) -> None:
        pass

    def _vector(self, text: str) -> list[float]:
        values = [float(word in text) for word in TOPICS]
        values.append(float(not any(values)))
        norm = sum(v * v for v in values) ** 0.5
        return [v / norm for v in values]

    def queries(self, texts):
        return np.array([self._vector(t) for t in texts], dtype=np.float32)

    def documents(self, texts):
        type(self).documents_made += len(texts)
        return self.queries(texts)


def _settings(tmp_path: Path, **index: object) -> Settings:
    settings = load_settings(ROOT / "config.yaml")
    return settings.model_copy(
        update={
            "memory": settings.memory.model_copy(update={"persist_directory": tmp_path / "chroma"}),
            "memory_index": settings.memory_index.model_copy(
                update={"enabled": True, "path": tmp_path / "index" / "i.sqlite3", "min_similarity": 0.6, **index}
            ),
        }
    )


@pytest.fixture
def systems():
    made: list[DualMemorySystem] = []

    def make(settings: Settings, factory=FakeEmbedder) -> DualMemorySystem:
        made.append(DualMemorySystem(settings, index_embedder_factory=factory))
        return made[-1]

    yield make
    for system in made:
        system.close()


def _users(system: DualMemorySystem, query: str) -> list[str]:
    return [record.user_input for record in system.retrieve_context(query).db1_results]


def test_off_by_default_creates_nothing(tmp_path, systems) -> None:
    settings = _settings(tmp_path, enabled=False)
    assert load_settings(ROOT / "config.yaml").memory_index.enabled is False
    assert Settings.model_fields["memory_index"].default_factory().enabled is False

    def refuse(_settings):
        raise AssertionError("no model may be loaded")

    system = systems(settings, refuse)
    system.save_episodic("猫の話", "はい")
    system.start_index()
    assert system.memory_index is None and system.wait_until_indexed(0)
    assert _users(system, "無関係") == ["猫の話"]  # the built-in ranking, unchanged
    assert not (tmp_path / "index").exists()


def test_retrieves_similar_only_and_nothing_when_nothing_is_similar(tmp_path, systems) -> None:
    system = systems(_settings(tmp_path))
    for text in ("猫の話", "税の話", "釣りの話", "天気の話"):
        system.save_episodic(text, "はい")
    system.save_legacy_semantic("猫が好きらしい")
    assert system.wait_until_indexed(10)
    found = system.retrieve_context("猫はどう")
    assert [r.user_input for r in found.db1_results] == ["猫の話"]
    assert [r.text for r in found.db2_results] == ["猫が好きらしい"]
    system.db1.delete(where={"archived": False})
    assert _users(system, "猫はどう") == []  # the index may lag; DB1 decides


def test_archived_and_new_turns(tmp_path, systems) -> None:
    system = systems(_settings(tmp_path))
    first = system.save_episodic("猫の一", "はい")
    assert system.wait_until_indexed(10)
    system._archive_episodic(first)
    assert _users(system, "猫") == []  # left out at once, before the index hears of it
    system.save_episodic("猫の二", "はい")
    assert system.wait_until_indexed(10)
    assert _users(system, "猫") == ["猫の二"]


def test_file_is_reused_private_and_holds_no_text(tmp_path, systems) -> None:
    settings = _settings(tmp_path)
    system = systems(settings)
    system.save_episodic("猫の話", "はい")
    assert system.wait_until_indexed(10)
    system.close()
    path = settings.memory_index.path
    assert path.stat().st_mode & 0o777 == 0o600 and path.parent.stat().st_mode & 0o777 == 0o700
    assert "猫の話".encode() not in path.read_bytes()
    before = FakeEmbedder.documents_made
    again = systems(settings)
    assert again.wait_until_indexed(10) and _users(again, "猫") == ["猫の話"]
    assert FakeEmbedder.documents_made == before
    again.close()
    other = systems(settings.model_copy(update={"memory_index": settings.memory_index.model_copy(update={"revision": "0" * 40})}))
    assert other.wait_until_indexed(10) and FakeEmbedder.documents_made == before + 1  # another model: made again


@pytest.mark.parametrize("damage", ["garbage", "missing", "unusable"])
def test_damaged_or_missing_file(tmp_path, systems, damage) -> None:
    settings = _settings(tmp_path)
    system = systems(settings)
    system.save_episodic("猫の話", "はい")
    assert system.wait_until_indexed(10)
    system.close()
    path = settings.memory_index.path
    if damage == "garbage":
        path.write_bytes(b"not a database" * 500)
    else:
        path.unlink()
    if damage == "unusable":
        path.mkdir()  # cannot be opened as a file: the index lives in memory only
    again = systems(settings)
    assert again.wait_until_indexed(10) and _users(again, "猫") == ["猫の話"]


def test_write_failure_keeps_answering(tmp_path, systems, monkeypatch) -> None:
    system = systems(_settings(tmp_path))
    assert system.wait_until_indexed(10)

    def full(*_args):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr("hiori.memory.memory_index._VectorFile.put", full)
    system.save_episodic("猫の話", "はい")
    assert system.wait_until_indexed(10) and _users(system, "猫") == ["猫の話"]


def test_missing_model_retrieves_nothing_and_does_not_raise(tmp_path, systems, caplog) -> None:
    def missing(_settings):
        raise OSError("not in the cache: 猫")

    system = systems(_settings(tmp_path), missing)
    system.save_episodic("猫の話", "はい")
    with caplog.at_level(logging.WARNING):
        started = time.monotonic()
        assert _users(system, "猫") == []
        assert time.monotonic() - started < 1
        assert not system.wait_until_indexed(0.3)
    assert "OSError" in caplog.text and "猫" not in caplog.text


def test_slow_or_failing_model_is_bounded(tmp_path, systems) -> None:
    release = threading.Event()

    class Slow(FakeEmbedder):
        def queries(self, texts):
            if texts == ["遅い"]:
                release.wait(5)
            if texts == ["失敗"]:
                raise RuntimeError
            return super().queries(texts)

    system = systems(_settings(tmp_path, query_timeout_ms=100), Slow)
    system.save_episodic("猫の話", "はい")
    assert system.wait_until_indexed(10)
    started = time.monotonic()
    assert _users(system, "遅い") == []
    assert time.monotonic() - started < 1
    release.set()
    assert _users(system, "失敗") == []


def test_questions_are_answered_during_a_long_first_build() -> None:
    gate, entered = threading.Event(), threading.Event()

    class Gated(FakeEmbedder):
        def documents(self, texts):
            entered.set()
            gate.wait(5)
            return super().documents(texts)

    settings = load_settings(ROOT / "config.yaml").memory_index.model_copy(
        update={"path": Path("/dev/null/no"), "min_similarity": 0.6, "query_timeout_ms": 5000}
    )
    names = {f"猫{i}": "" for i in range(20)}
    index = MemoryIndex(settings, {"e": IndexSource(lambda: names, lambda ids: {i: i for i in ids})}, Gated)
    index.start()
    assert entered.wait(5)
    answers: list[object] = []
    asking = threading.Thread(target=lambda: answers.append(index.search("猫")))
    asking.start()
    time.sleep(0.05)
    gate.set()
    asking.join(5)
    assert answers and answers[0] is not None  # served between two batches
    assert index.wait_until_indexed(10) and len(index.search("猫")["e"]) == 20
    index.close()


def test_index_text_is_the_beginning_of_both_sides() -> None:
    assert episodic_index_text("あ" * 300, "い" * 300) == "あ" * 200 + "\n" + "い" * 200


def test_real_embedder_loads_the_pinned_local_copy_only(monkeypatch) -> None:
    calls = {}

    class Model:
        def __init__(self, model_id, **options):
            calls.update(options, model_id=model_id)

        def encode(self, texts, **_options):
            calls["texts"] = texts
            return [[1.0, 0.0] for _ in texts]

    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", Model)
    settings = load_settings(ROOT / "config.yaml").memory_index
    embedder = SentenceTransformerEmbedder(settings)
    assert embedder.queries(["猫"]).dtype == np.float32 and calls["texts"] == ["検索クエリ: 猫"]
    embedder.documents(["猫"])
    assert calls["texts"] == ["検索文書: 猫"]
    assert calls["local_files_only"] is True and calls["device"] == "cpu" and calls["trust_remote_code"] is False
    assert calls["revision"] == settings.revision


def test_model_is_used_once_before_the_first_question(tmp_path, systems) -> None:
    asked: list[list[str]] = []

    class Recording(FakeEmbedder):
        def queries(self, texts):
            asked.append(list(texts))
            return super().queries(texts)

    system = systems(_settings(tmp_path), Recording)
    assert system.wait_until_indexed(10) and len(asked) == 1
    system.retrieve_context("猫")
    assert asked[1:] == [["猫"]]


def test_a_question_alone_does_not_read_the_whole_listing(tmp_path, systems, monkeypatch) -> None:
    system = systems(_settings(tmp_path))
    episode = system.save_episodic("猫の話", "はい")
    assert system.wait_until_indexed(10)
    wanted = system.memory_index._wanted
    assert _users(system, "猫") == ["猫の話"] and system.memory_index._wanted == wanted
    system._archive_episodic(episode)
    assert system.memory_index._wanted == wanted + 1


def test_after_a_failure_the_index_is_complete_again(tmp_path, systems, monkeypatch) -> None:
    monkeypatch.setattr("hiori.memory.memory_index._RETRY_FIRST_SECONDS", 0.05)

    class FailsOnce(FakeEmbedder):
        def queries(self, texts):
            if texts == ["失敗"]:
                raise RuntimeError
            return super().queries(texts)

    system = systems(_settings(tmp_path, path=Path("/dev/null/no")), FailsOnce)  # no file: vectors are lost with the loop
    system.save_episodic("猫の話", "はい")
    assert system.wait_until_indexed(10)
    assert _users(system, "失敗") == []
    assert system.wait_until_indexed(10) and _users(system, "猫") == ["猫の話"]


def test_the_thread_is_listed_while_it_runs_and_gone_after_stop(tmp_path, systems) -> None:
    system = systems(_settings(tmp_path))
    assert system.threads_alive() == ()
    system.start_index()
    assert system.threads_alive() == ("memory-index",)
    system.stop()
    assert system.threads_alive() == ()
