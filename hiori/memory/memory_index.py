"""A separate, rebuildable similarity index over the stored memories (OFF by default).

Owns: the vectors of DB1 / DB2 documents (one SQLite file), the embedding model that makes them, and the similarity
floor.  Nothing else: DB1 and DB2 stay the only copies of what was said, and the file can be deleted at any time; it is
built again from them.
May: read the listing and the documents its ``sources`` give it; delete and rebuild its own file.
Must not: write DB1 / DB2, return text, decide what is quoted, or make a caller fail or wait past the time limit.

One daemon thread does all model work: a question goes first, otherwise a small batch of missing documents.  Every
failure ends in "no answer" (``search`` returns None): a missing model, a broken file, a slow machine or a half-built
index never raises into Chat.  The model is loaded from the local cache only, at the pinned revision; nothing is
downloaded here.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Final, Protocol

import numpy as np

from hiori.config.schema import MemoryIndexSettings

LOGGER = logging.getLogger(__name__)

DOCUMENT_FORM_VERSION: Final[int] = 1
USER_CHARS: Final[int] = 200
REPLY_CHARS: Final[int] = 200
_BATCH: Final[int] = 8
_PUBLISH_EVERY: Final[int] = 32
_MAX_RESULTS: Final[int] = 64
_RETRY_FIRST_SECONDS: Final[float] = 30.0
_RETRY_LAST_SECONDS: Final[float] = 3600.0

Vectors = np.ndarray


class Embedder(Protocol):
    def queries(self, texts: Sequence[str]) -> Vectors: ...

    def documents(self, texts: Sequence[str]) -> Vectors: ...


@dataclass(frozen=True, slots=True)
class IndexSource:
    """Where one kind of memory is read from.  ``versions`` names every current id and changes with its text."""

    versions: Callable[[], Mapping[str, str]]
    texts: Callable[[Sequence[str]], Mapping[str, str]]


def episodic_index_text(user_input: str, response: str) -> str:
    """What stands for one conversation turn: its beginning, both sides (a long reply would drown the topic)."""

    return f"{user_input[:USER_CHARS]}\n{response[:REPLY_CHARS]}"


class SentenceTransformerEmbedder:
    """The real model, on the CPU, from the local cache only."""

    def __init__(self, settings: MemoryIndexSettings) -> None:
        from sentence_transformers import SentenceTransformer

        self._settings = settings
        self._model = SentenceTransformer(
            settings.model_id, revision=settings.revision, device="cpu", local_files_only=True
        )

    def _encode(self, prefix: str, texts: Sequence[str]) -> Vectors:
        return np.asarray(
            self._model.encode([prefix + text for text in texts], normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

    def queries(self, texts: Sequence[str]) -> Vectors:
        return self._encode(self._settings.query_prefix, texts)

    def documents(self, texts: Sequence[str]) -> Vectors:
        return self._encode(self._settings.document_prefix, texts)


class _VectorFile:
    """The SQLite file.  A file that cannot be read, or was made with another model or form, is replaced."""

    def __init__(self, path: Path, fingerprint: str) -> None:
        self._path = path
        self._fingerprint = fingerprint
        try:
            self._connection = self._open()
        except sqlite3.OperationalError:
            raise  # locked, no permission, no disk: the file itself may be fine, so it is never deleted
        except sqlite3.DatabaseError:
            LOGGER.warning("memory index file is damaged; rebuilding it from the stored memories")
            for suffix in ("", "-wal", "-shm", "-journal"):
                Path(f"{path}{suffix}").unlink(missing_ok=True)
            self._connection = self._open()

    def _open(self) -> sqlite3.Connection:
        self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._path.touch(mode=0o600, exist_ok=True)
        connection = sqlite3.connect(self._path, timeout=1.0, check_same_thread=False)
        try:
            with connection:
                connection.execute("CREATE TABLE IF NOT EXISTS meta (fingerprint TEXT NOT NULL)")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS vectors (kind TEXT, id TEXT, version TEXT, vector BLOB,"
                    " PRIMARY KEY (kind, id)) WITHOUT ROWID"
                )
                if connection.execute("SELECT fingerprint FROM meta").fetchall() != [(self._fingerprint,)]:
                    connection.execute("DELETE FROM vectors")
                    connection.execute("DELETE FROM meta")
                    connection.execute("INSERT INTO meta VALUES (?)", (self._fingerprint,))
        except BaseException:
            connection.close()
            raise
        return connection

    def load(self) -> dict[tuple[str, str], tuple[str, Vectors]]:
        rows = self._connection.execute("SELECT kind, id, version, vector FROM vectors").fetchall()
        return {(kind, key): (version, np.frombuffer(blob, dtype=np.float32)) for kind, key, version, blob in rows}

    def put(self, kind: str, rows: Sequence[tuple[str, str, Vectors]]) -> None:
        with self._connection:
            self._connection.executemany(
                "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?)",
                [(kind, key, version, vector.astype(np.float32).tobytes()) for key, version, vector in rows],
            )

    def drop(self, kind: str, keys: Sequence[str]) -> None:
        with self._connection:
            self._connection.executemany("DELETE FROM vectors WHERE kind = ? AND id = ?", [(kind, k) for k in keys])

    def close(self) -> None:
        self._connection.close()


class _Question:
    __slots__ = ("text", "done", "vector")

    def __init__(self, text: str) -> None:
        self.text = text
        self.done = threading.Event()
        self.vector: Vectors | None = None


class MemoryIndex:
    def __init__(
        self,
        settings: MemoryIndexSettings,
        sources: Mapping[str, IndexSource],
        embedder_factory: Callable[[MemoryIndexSettings], Embedder] = SentenceTransformerEmbedder,
    ) -> None:
        from hiori.runtime.thread_liveness import ThreadLedger  # hiori.runtime imports hiori.memory

        self._settings = settings
        self._sources = dict(sources)
        self._embedder_factory = embedder_factory
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._thread_ledger = ThreadLedger()
        self._stopping = False
        self._questions: list[_Question] = []
        self._ready = False  # the model is loaded: questions can be answered from what is indexed so far
        self._wanted = 0  # counts requests to look for new documents
        self._caught_up = 0  # the last request that was fully worked off
        self._dirty: set[str] = set()  # kinds whose published matrix is behind ``_vectors``
        self._vectors: dict[str, dict[str, tuple[str, Vectors]]] = {kind: {} for kind in self._sources}
        self._matrices: dict[str, tuple[tuple[str, ...], Vectors]] = {}
        self._file: _VectorFile | None = None
        self._last_problem: str | None = None

    # ---- called by the memory system

    def start(self) -> None:
        with self._condition:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stopping = False
            self._wanted += 1
            self._thread = threading.Thread(target=self._run, name="memory-index", daemon=True)
            self._thread.start()
            self._thread_ledger.register(self._thread)

    def notify(self) -> None:
        """Something may have been stored or changed.  Never waits."""

        with self._condition:
            self._wanted += 1
            self._condition.notify_all()

    def search(
        self, text: str, left_out: Mapping[str, Collection[str]] | None = None
    ) -> dict[str, list[tuple[str, float]]] | None:
        """For each kind the ids at or above the similarity floor, best first; None when there is no answer in time.

        Ids in ``left_out`` are skipped before the best are taken, so they never use up a place."""

        self.start()
        question = _Question(text)
        with self._condition:
            if not self._ready:
                return None
            self._questions.append(question)
            self._condition.notify_all()
        if not question.done.wait(self._settings.query_timeout_ms / 1000) or question.vector is None:
            self._problem("no answer in time")
            return None
        with self._condition:
            matrices = dict(self._matrices)
        found: dict[str, list[tuple[str, float]]] = {}
        for kind in self._sources:
            keys, matrix = matrices.get(kind, ((), None))
            if matrix is None or not keys:
                found[kind] = []
                continue
            # Not ``@``: its thread pool and the model's fight over the cores and add about 80 ms.
            scores = np.einsum("ij,j->i", matrix, question.vector)
            order = np.argsort(-scores, kind="stable")
            skipped = (left_out or {}).get(kind)
            if skipped:
                order = np.array([i for i in order if keys[i] not in skipped], dtype=order.dtype)
            order = order[:_MAX_RESULTS]
            found[kind] = [
                (keys[i], float(scores[i])) for i in order if float(scores[i]) >= self._settings.min_similarity
            ]
        return found

    def wait_until_indexed(self, timeout: float) -> bool:
        """For tests and lab runs: True once everything stored before this call is indexed."""

        self.start()
        self.notify()
        deadline = time.monotonic() + timeout
        with self._condition:
            target = self._wanted
            while self._caught_up < target:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._stopping:
                    return False
                self._condition.wait(remaining)
        return True

    def close(self, timeout: float = 5.0) -> None:
        """Ask the thread to stop and wait a bounded time.  One that is still busy ends at its next step."""

        with self._condition:
            thread = self._thread
            self._stopping = True
            self._condition.notify_all()
        if thread is not None:
            thread.join(timeout)

    def threads_alive(self) -> tuple[str, ...]:
        return self._thread_ledger.alive()

    # ---- the worker thread

    def _problem(self, label: str | None) -> None:
        """Log a problem once until it changes; labels only, never memory text."""

        if label != self._last_problem:
            self._last_problem = label
            if label is None:
                LOGGER.warning("memory index works again")
            else:
                LOGGER.warning("memory index: %s; Chat goes on without retrieved memories if needed", label)

    def _run(self) -> None:
        delay = _RETRY_FIRST_SECONDS
        while True:
            try:
                embedder = self._embedder_factory(self._settings)
                embedder.queries(["準備"])  # the first use of a model is slow: not at the cost of a Chat turn
                self._open_file()
                with self._condition:
                    self._ready = True
                    self._wanted += 1  # after a restart of this loop, compare with the stored memories again
                self._work(embedder)
                break
            except Exception as error:  # noqa: BLE001 - an index must never stop Chat
                self._problem(type(error).__name__)
            finally:
                with self._condition:
                    self._ready = False
                    for question in self._questions:
                        question.done.set()
                    self._questions.clear()
                if self._file is not None:
                    self._file.close()
                    self._file = None
            with self._condition:
                if self._condition.wait_for(lambda: self._stopping, delay):
                    break
            delay = min(delay * 2, _RETRY_LAST_SECONDS)
        with self._condition:
            self._condition.notify_all()

    def _open_file(self) -> None:
        fingerprint = hashlib.sha256(
            json.dumps(
                [
                    self._settings.model_id, self._settings.revision, self._settings.document_prefix,
                    DOCUMENT_FORM_VERSION, USER_CHARS, REPLY_CHARS,
                ]
            ).encode()
        ).hexdigest()
        self._vectors = {kind: {} for kind in self._sources}
        try:
            self._file = _VectorFile(self._settings.path, fingerprint)
            for (kind, key), entry in self._file.load().items():
                if kind in self._vectors:
                    self._vectors[kind][key] = entry
        except (sqlite3.Error, OSError, ValueError) as error:
            self._memory_only(error)
        for kind in self._sources:
            self._publish(kind)

    def _memory_only(self, error: Exception) -> None:
        """Keep working from memory when the file cannot be used; the next start tries the file again."""

        self._problem(f"file not usable ({type(error).__name__})")
        if self._file is not None:
            self._file.close()
            self._file = None

    def _work(self, embedder: Embedder) -> None:
        missing: list[tuple[str, str, str]] = []  # kind, id, version
        working_on = self._caught_up
        batches = 0
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stopping or bool(self._questions) or bool(missing) or self._wanted > working_on
                )
                if self._stopping:
                    return
                question = self._questions.pop(0) if self._questions else None
                wanted = self._wanted
            if question is not None:
                try:
                    question.vector = embedder.queries([question.text])[0]
                finally:
                    question.done.set()
                continue
            if not missing:
                working_on = wanted
                missing = self._changes()
            batch, missing = missing[:_BATCH], missing[_BATCH:]
            if batch:
                self._embed(embedder, batch)
            batches += 1
            if not missing or batches % _PUBLISH_EVERY == 0:  # a long first build is usable before it is finished
                for kind in sorted(self._dirty):
                    self._publish(kind)
                self._dirty.clear()
            if not missing:
                with self._condition:
                    self._caught_up = working_on
                    self._condition.notify_all()

    def _changes(self) -> list[tuple[str, str, str]]:
        """What is stored but not indexed (newest listing order last); what is gone is dropped from the index."""

        missing = []
        for kind, source in self._sources.items():
            current = source.versions()
            known = self._vectors[kind]
            gone = [key for key in known if key not in current]
            for key in gone:
                del known[key]
                self._dirty.add(kind)
            if gone:
                self._save(lambda file, kind=kind, gone=gone: file.drop(kind, gone))  # type: ignore[misc]
            missing += [(kind, key, version) for key, version in current.items() if key not in known or known[key][0] != version]
        return missing

    def _embed(self, embedder: Embedder, batch: Sequence[tuple[str, str, str]]) -> None:
        for kind, source in self._sources.items():
            wanted = {key: version for item_kind, key, version in batch if item_kind == kind}
            if not wanted:
                continue
            texts = source.texts(list(wanted))
            keys = [key for key in wanted if key in texts]
            if not keys:
                continue
            vectors = embedder.documents([texts[key] for key in keys])
            rows = [(key, wanted[key], vectors[i]) for i, key in enumerate(keys)]
            for key, version, vector in rows:
                self._vectors[kind][key] = (version, vector)
                self._dirty.add(kind)
            self._save(lambda file, kind=kind, rows=rows: file.put(kind, rows))  # type: ignore[misc]

    def _save(self, write: Callable[[_VectorFile], None]) -> None:
        if self._file is None:
            return
        try:
            write(self._file)
        except (sqlite3.Error, OSError) as error:
            self._memory_only(error)

    def _publish(self, kind: str) -> None:
        entries = self._vectors[kind]
        keys = tuple(entries)
        matrix = np.stack([entries[key][1] for key in keys]) if keys else np.empty((0, 0), dtype=np.float32)
        with self._condition:
            self._matrices[kind] = (keys, matrix)


__all__ = ["Embedder", "IndexSource", "MemoryIndex", "SentenceTransformerEmbedder", "episodic_index_text"]
