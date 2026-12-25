"""ChromaDB-backed dual memory implementation."""

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
import hashlib
import json
import math
from typing import Any, cast
from uuid import uuid4

import chromadb
from chromadb.api.types import Metadata, Where

from hiori.config import Settings
from hiori.identifiers import validate_identifier
from hiori.memory.consolidation import build_consolidation_prompt
from hiori.memory.memory_evaluator import MemoryEvaluator
from hiori.memory.memory_index import (
    IndexSource,
    MemoryIndex,
    SentenceTransformerEmbedder,
    episodic_index_text,
)
from hiori.memory.memory_schema import (
    EpisodicMemoryRecord,
    MemoryContext,
    MemoryRecordType,
    SemanticMemoryRecord,
)
from hiori.memory.other_speakers import LeftOut, SpeakerLedger
from hiori.memory.semantic_lifecycle import SemanticLifecycle, SemanticRevision
from hiori.memory.semantic_store import (
    SemanticStore,
    SemanticStoreCorrupt,
    SemanticStoreError,
    SemanticStoreUnavailable,
)
from hiori.models import ModelProvider
from hiori.privacy import PRIVATE_FIELD_KEYS, normalize_private_key, reject_private_fields, scrub_private_fields


class DeterministicEmbeddingFunction:
    """Small deterministic embedding function for local tests and bootstrap use."""

    def __call__(self, input: Sequence[str]) -> list[list[float]]:
        return [_embed_text(text) for text in input]

    def embed_query(self, input: Sequence[str]) -> list[list[float]]:
        return self(input)

    def embed_documents(self, input: Sequence[str]) -> list[list[float]]:
        return self(input)

    @staticmethod
    def name() -> str:
        return "default"

    @staticmethod
    def is_legacy() -> bool:
        return True


def _resolve_embedding_function(embedding_function: Any | None) -> Any:
    """Return the injected embedding function or the deterministic baseline adapter."""

    if embedding_function is None:
        return DeterministicEmbeddingFunction()
    return embedding_function


class EpisodicMemoryReadError(Exception):
    """A bounded failure to read committed episodic Memory."""


class EpisodicMemoryFormatError(Exception):
    """Committed episodic Memory has malformed domain content."""


class SemanticMemoryReadError(Exception):
    """A bounded failure to read committed semantic Memory."""


class SemanticMemoryFormatError(Exception):
    """Committed semantic Memory has malformed domain content."""


class SemanticMemoryWriteError(Exception):
    """Direct Semantic DB2 writes are unavailable outside R07 coordination."""


class SemanticProjectionStatus(StrEnum):
    """Classification of one DB2 row against authoritative Semantic state."""

    MISSING = "MISSING"
    EXACT = "EXACT"
    REPAIRABLE_STALE = "REPAIRABLE_STALE"
    DIVERGENT = "DIVERGENT"


_INDEX_EPISODIC = "episodic"
_INDEX_SEMANTIC = "semantic"

SEMANTIC_PROJECTION_SCHEMA = "r12.semantic.v1"
_R12_PROJECTION_FIELDS = frozenset(
    {
        "semantic_projection_schema",
        "semantic_revision",
        "semantic_revision_digest",
        "semantic_content_digest",
        "semantic_lifecycle",
        "semantic_provenance_digest",
    }
)


@dataclass(frozen=True, slots=True)
class CommittedEpisodicMemory:
    """One committed DB1 document and its parsed metadata projection."""

    document: str
    metadata: dict[str, Any]
    record: EpisodicMemoryRecord


@dataclass(frozen=True, slots=True)
class CommittedSemanticMemory:
    """One committed DB2 document and its parsed metadata projection."""

    document: str
    metadata: dict[str, Any]
    record: SemanticMemoryRecord


@dataclass(frozen=True, slots=True)
class SemanticProjectionInspection:
    """Read-only DB2 projection classification."""

    status: SemanticProjectionStatus
    document: str | None = None
    metadata: dict[str, Any] | None = None


class DualMemorySystem:
    """Dual memory backed by DB1 hippocampus and DB2 cortex Chroma collections."""

    def __init__(
        self,
        settings: Settings,
        embedding_function: Any | None = None,
        evaluator: MemoryEvaluator | None = None,
        *,
        index_embedder_factory: Callable[[Any], Any] = SentenceTransformerEmbedder,
    ) -> None:
        self.settings = settings
        self.embedding_function = _resolve_embedding_function(embedding_function)
        self.evaluator = evaluator or MemoryEvaluator()
        self.client = chromadb.PersistentClient(path=str(settings.memory.persist_directory))
        self.db1 = self.client.get_or_create_collection(
            name=settings.memory.db1_collection,
            embedding_function=self.embedding_function,
        )
        self.db2 = self.client.get_or_create_collection(
            name=settings.memory.db2_collection,
            embedding_function=self.embedding_function,
        )
        self.semantic_store = SemanticStore.from_memory_root(
            settings.memory.persist_directory
        )
        self._scrub_legacy_private_records()
        self._speakers = SpeakerLedger(self.db1, self.db2)
        # Created here, but no thread and no model until ``start_index`` or the first retrieval.
        self.memory_index: MemoryIndex | None = (
            MemoryIndex(
                settings.memory_index,
                {
                    _INDEX_EPISODIC: IndexSource(self._episodic_index_versions, self._episodic_index_texts),
                    _INDEX_SEMANTIC: IndexSource(self._semantic_index_versions, self._semantic_index_texts),
                },
                index_embedder_factory,
            )
            if settings.memory_index.enabled
            else None
        )

    def start_index(self) -> None:
        """Load the index in the background, so the first Chat turns do not have to go without it."""

        if self.memory_index is not None:
            self.memory_index.start()

    def close(self) -> None:
        """Stop the index thread (a later retrieval starts it again).  The collections need no closing."""

        if self.memory_index is not None:
            self.memory_index.close()

    def stop(self) -> None:
        """``close`` under the name the supervisor's teardown looks for."""

        self.close()

    def threads_alive(self) -> tuple[str, ...]:
        """The index thread while it runs; the termination proof reads this from ``app.state.memory_system``."""

        return () if self.memory_index is None else self.memory_index.threads_alive()

    def _index_changed(self) -> None:
        """Called after every write to DB1 / DB2; the index then looks for the difference in the background."""

        if self.memory_index is not None:
            self.memory_index.notify()

    def wait_until_indexed(self, timeout: float) -> bool:
        """For tests and lab runs; True at once without a separate index."""

        return self.memory_index is None or self.memory_index.wait_until_indexed(timeout)

    def _episodic_index_versions(self) -> dict[str, str]:
        # A stored turn never changes its text, so its id is enough.
        return dict.fromkeys(self.db1.get(where={"archived": False}, include=[])["ids"], "")

    def _episodic_index_texts(self, ids: Sequence[str]) -> dict[str, str]:
        found = self.db1.get(ids=list(ids), include=["metadatas"])
        return {
            key: episodic_index_text(str(metadata.get("user_input", "")), str(metadata.get("response", "")))
            for key, metadata in zip(found["ids"], found["metadatas"] or [], strict=True)
        }

    def _semantic_index_texts(self, ids: Sequence[str] | None = None) -> dict[str, str]:
        found = self.db2.get(ids=None if ids is None else list(ids), include=["documents"])
        return dict(zip(found["ids"], found["documents"] or [], strict=True))

    def _semantic_index_versions(self) -> dict[str, str]:
        # A semantic row can be revised under the same id.
        return {
            key: hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
            for key, text in self._semantic_index_texts().items()
        }

    def save_episodic(
        self,
        user_input: str,
        response: str,
        *,
        loss: float = 0.0,
        emotion_valence: float = 0.0,
        emotion_arousal: float = 0.0,
        record_type: MemoryRecordType = MemoryRecordType.EPISODIC_LOG,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        extra_metadata = metadata or {}
        reject_private_fields(extra_metadata, context="Episodic memory metadata")
        episode_id = f"episode-{uuid4()}"
        self._add_episodic(
            episode_id,
            user_input,
            response,
            loss=loss,
            emotion_valence=emotion_valence,
            emotion_arousal=emotion_arousal,
            record_type=record_type,
            created_at=_now_iso(),
            metadata=extra_metadata,
        )
        return episode_id

    def get_episodic_record(self, episode_id: str) -> EpisodicMemoryRecord | None:
        """Return one committed DB1 record without consulting pending staging."""

        committed = self.get_committed_episodic(episode_id)
        return None if committed is None else committed.record

    def get_committed_episodic(
        self, episode_id: str
    ) -> CommittedEpisodicMemory | None:
        """Read one DB1 document and metadata together without repairing either."""

        try:
            result = self.db1.get(
                ids=[episode_id], include=["documents", "metadatas"]
            )
        except Exception:
            raise EpisodicMemoryReadError(
                "Committed episodic Memory is unavailable"
            ) from None
        try:
            ids, documents, metadatas = _strict_get_parts(result)
            if not ids:
                return None
            if not isinstance(ids[0], str) or ids[0] != episode_id:
                raise ValueError
            metadata = _strict_metadata(metadatas[0])
            record = _committed_episodic_record(episode_id, documents[0], metadata)
        except Exception:
            raise EpisodicMemoryFormatError(
                "Committed episodic Memory is invalid"
            ) from None
        return CommittedEpisodicMemory(
            document=documents[0], metadata=metadata, record=record
        )

    def get_committed_semantic(
        self, semantic_id: str
    ) -> CommittedSemanticMemory | None:
        """Read exactly one DB2 document and metadata without repairing it."""

        try:
            result = self.db2.get(ids=[semantic_id], include=["documents", "metadatas"])
        except Exception:
            raise SemanticMemoryReadError(
                "Committed semantic Memory is unavailable"
            ) from None
        try:
            ids, documents, metadatas = _strict_get_parts(result)
            if not ids:
                return None
            if not isinstance(ids[0], str) or ids[0] != semantic_id:
                raise ValueError
            metadata = _strict_metadata(metadatas[0])
            if _has_r12_projection_fields(metadata) and not _is_r12_semantic_projection(
                metadata
            ):
                raise ValueError
            record = _committed_semantic_record(semantic_id, documents[0], metadata)
        except Exception:
            raise SemanticMemoryFormatError(
                "Committed semantic Memory is invalid"
            ) from None
        if _is_r12_semantic_projection(metadata):
            self._verify_new_semantic_projection(semantic_id, documents[0], metadata)
        return CommittedSemanticMemory(
            document=documents[0], metadata=metadata, record=record
        )

    def inspect_semantic_projection(
        self,
        semantic_id: str,
        revision: SemanticRevision,
        store: SemanticStore | None = None,
    ) -> SemanticProjectionInspection:
        """Classify DB2 without mutating it or consulting a model."""

        if revision.semantic_id != semantic_id:
            raise ValueError("Semantic projection identity is inconsistent")
        current_store = store or self.semantic_store
        raw = self._get_semantic_projection_raw(semantic_id)
        if raw is None:
            return SemanticProjectionInspection(
                SemanticProjectionStatus.MISSING
                if revision.lifecycle is SemanticLifecycle.ACTIVE
                else SemanticProjectionStatus.EXACT
            )
        document, metadata = raw
        if not _is_r12_semantic_projection(metadata):
            return SemanticProjectionInspection(
                SemanticProjectionStatus.DIVERGENT, document, metadata
            )
        row_revision = metadata.get("semantic_revision")
        if type(row_revision) is not int or row_revision < 0:
            return SemanticProjectionInspection(
                SemanticProjectionStatus.DIVERGENT, document, metadata
            )
        try:
            retained = current_store.load_revision(semantic_id, row_revision)
        except SemanticStoreUnavailable as error:
            raise SemanticMemoryReadError(
                "Authoritative Semantic revision is unavailable"
            ) from error
        except SemanticStoreCorrupt as error:
            raise SemanticMemoryFormatError(
                "Authoritative Semantic revision is invalid"
            ) from error
        if retained is None:
            return SemanticProjectionInspection(
                SemanticProjectionStatus.DIVERGENT, document, metadata
            )
        expected_retained = semantic_projection_metadata(retained.revision)
        if document != retained.revision.semantic_content or metadata != expected_retained:
            return SemanticProjectionInspection(
                SemanticProjectionStatus.DIVERGENT, document, metadata
            )
        if row_revision == revision.revision:
            if retained.revision.revision_digest != revision.revision_digest:
                return SemanticProjectionInspection(
                    SemanticProjectionStatus.DIVERGENT, document, metadata
                )
            if revision.lifecycle is not SemanticLifecycle.ACTIVE:
                return SemanticProjectionInspection(
                    SemanticProjectionStatus.REPAIRABLE_STALE, document, metadata
                )
            return SemanticProjectionInspection(
                SemanticProjectionStatus.EXACT, document, metadata
            )
        if row_revision < revision.revision:
            return SemanticProjectionInspection(
                SemanticProjectionStatus.REPAIRABLE_STALE, document, metadata
            )
        return SemanticProjectionInspection(
            SemanticProjectionStatus.DIVERGENT, document, metadata
        )

    def project_semantic_revision(
        self, revision: SemanticRevision, store: SemanticStore | None = None
    ) -> SemanticProjectionStatus:
        """Repair one projection only when its current bytes are safe to replace."""

        inspection = self.inspect_semantic_projection(revision.semantic_id, revision, store)
        if inspection.status is SemanticProjectionStatus.DIVERGENT:
            raise SemanticMemoryFormatError("Semantic DB2 projection diverged")
        if revision.lifecycle is not SemanticLifecycle.ACTIVE:
            if inspection.status is SemanticProjectionStatus.REPAIRABLE_STALE:
                self._delete_semantic_projection(revision.semantic_id)
            return inspection.status
        if inspection.status is SemanticProjectionStatus.EXACT:
            return inspection.status
        if inspection.status is SemanticProjectionStatus.REPAIRABLE_STALE:
            self._delete_semantic_projection(revision.semantic_id)
        try:
            metadata = semantic_projection_metadata(revision)
            self.db2.add(
                ids=[revision.semantic_id],
                documents=[revision.semantic_content],
                metadatas=[metadata],
            )
            self._index_changed()
        except Exception as error:
            raise SemanticMemoryReadError(
                "Semantic DB2 projection is unavailable"
            ) from error
        verified = self.inspect_semantic_projection(revision.semantic_id, revision, store)
        if verified.status is not SemanticProjectionStatus.EXACT:
            if verified.status is SemanticProjectionStatus.DIVERGENT:
                raise SemanticMemoryFormatError("Semantic DB2 projection diverged")
            raise SemanticMemoryReadError("Semantic DB2 projection is unverified")
        return verified.status

    def _get_semantic_projection_raw(
        self, semantic_id: str
    ) -> tuple[str, dict[str, Any]] | None:
        try:
            result = self.db2.get(ids=[semantic_id], include=["documents", "metadatas"])
            ids, documents, metadatas = _strict_get_parts(result)
            if not ids:
                return None
            if not isinstance(ids[0], str) or ids[0] != semantic_id:
                raise ValueError
            if not isinstance(documents[0], str):
                raise ValueError
            return documents[0], _strict_metadata(metadatas[0])
        except SemanticMemoryReadError:
            raise
        except Exception as error:
            raise SemanticMemoryReadError(
                "Committed semantic Memory is unavailable"
            ) from error

    def _delete_semantic_projection(self, semantic_id: str) -> None:
        try:
            self.db2.delete(ids=[semantic_id])
            self._index_changed()
        except Exception as error:
            raise SemanticMemoryReadError(
                "Semantic DB2 projection is unavailable"
            ) from error

    def _verify_new_semantic_projection(
        self, semantic_id: str, document: str, metadata: Mapping[str, Any]
    ) -> None:
        if not _is_r12_semantic_projection(metadata):
            return
        try:
            current = self.semantic_store.load_current(semantic_id)
        except SemanticStoreUnavailable as error:
            raise SemanticMemoryReadError(
                "Authoritative Semantic Memory is unavailable"
            ) from error
        except SemanticStoreError as error:
            raise SemanticMemoryFormatError(
                "Authoritative Semantic Memory is invalid"
            ) from error
        if current is None:
            raise SemanticMemoryReadError(
                "Authoritative Semantic Memory is unavailable"
            )
        if (
            current.revision.lifecycle is not SemanticLifecycle.ACTIVE
            or document != current.revision.semantic_content
            or dict(metadata) != semantic_projection_metadata(current.revision)
        ):
            raise SemanticMemoryFormatError(
                "Committed semantic projection is not authoritative"
            )

    def publish_coordinated_episodic(
        self,
        episode_id: str,
        user_input: str,
        response: str,
        *,
        loss: float | None,
        emotion_valence: float,
        emotion_arousal: float,
        record_type: MemoryRecordType,
        created_at: str,
        coordination_schema: int | None = None,
        context_id: str | None = None,
        source_channel: str | None = None,
        source_session_id: str | None = None,
    ) -> None:
        """Publish one already-validated deterministic coordinated record to DB1."""

        self._add_episodic(
            episode_id,
            user_input,
            response,
            loss=loss,
            emotion_valence=emotion_valence,
            emotion_arousal=emotion_arousal,
            record_type=record_type,
            created_at=created_at,
            metadata={},
            coordinated=True,
            coordination_schema=coordination_schema,
            context_id=context_id,
            source_channel=source_channel,
            source_session_id=source_session_id,
        )

    def _add_episodic(
        self,
        episode_id: str,
        user_input: str,
        response: str,
        *,
        loss: float | None,
        emotion_valence: float,
        emotion_arousal: float,
        record_type: MemoryRecordType,
        created_at: str,
        metadata: Mapping[str, Any],
        coordinated: bool = False,
        coordination_schema: int | None = None,
        context_id: str | None = None,
        source_channel: str | None = None,
        source_session_id: str | None = None,
    ) -> None:
        record_metadata = canonical_episodic_metadata(
            user_input,
            response,
            loss=loss,
            emotion_valence=emotion_valence,
            emotion_arousal=emotion_arousal,
            record_type=record_type,
            created_at=created_at,
            metadata=metadata,
            coordinated=coordinated,
            coordination_schema=coordination_schema,
            context_id=context_id,
            source_channel=source_channel,
            source_session_id=source_session_id,
        )
        self.db1.add(
            ids=[episode_id],
            documents=[canonical_episodic_document(user_input, response)],
            metadatas=[record_metadata],
        )
        self._index_changed()

    def save_semantic(
        self,
        text: str,
        *,
        source_episode_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        raise SemanticMemoryWriteError(
            "Coordinated Semantic publication is required"
        )

    def save_legacy_semantic(
        self,
        text: str,
        *,
        source_episode_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Explicit R09-compatible fixture/import writer; never use in production."""
        source_ids = _copy_source_episode_ids(source_episode_ids)
        context_id = self._derive_semantic_context_id(source_ids)
        extra_metadata = metadata or {}
        reject_private_fields(extra_metadata, context="Semantic memory metadata")
        semantic_id = f"semantic-{uuid4()}"
        record_metadata: dict[str, str | int | float | bool] = {
            "text": text,
            "source_episode_ids": json.dumps(source_ids),
            "record_type": MemoryRecordType.SEMANTIC_MEMORY.value,
            "created_at": _now_iso(),
            "extra": json.dumps(extra_metadata),
        }
        if context_id is not None:
            record_metadata["context_id"] = context_id
        self.db2.add(ids=[semantic_id], documents=[text], metadatas=[record_metadata])
        self._index_changed()
        return semantic_id

    def _derive_semantic_context_id(
        self, source_episode_ids: Sequence[str]
    ) -> str | None:
        """Derive one Context only from every exact committed source record."""

        if not source_episode_ids:
            return None

        source_contexts: list[str | None] = []
        seen: set[str] = set()
        for source_id in source_episode_ids:
            if source_id in seen:
                continue
            seen.add(source_id)
            committed = self.get_committed_episodic(source_id)
            context_id = None if committed is None else committed.record.context_id
            if context_id is not None:
                try:
                    context_id = _validate_semantic_context_id(context_id)
                except (TypeError, ValueError):
                    raise EpisodicMemoryFormatError(
                        "Committed episodic Memory is invalid"
                    ) from None
            source_contexts.append(context_id)

        if any(context_id is None for context_id in source_contexts):
            return None
        first_context_id = source_contexts[0]
        if all(context_id == first_context_id for context_id in source_contexts):
            return first_context_id
        return None

    def left_out(self, allowed_context: Callable[[str], bool]) -> LeftOut:
        """The stored memories a reply may not use when only ``allowed_context`` conversations may be used."""

        return self._speakers.left_out(allowed_context)

    def _retrieve_from_index(
        self, index: MemoryIndex, query: str, known: Collection[str], left_out: LeftOut
    ) -> MemoryContext:
        """The most similar memories from the separate index, read back from DB1 / DB2 (the only authority).

        The index only names ids: a row that is gone or archived by now is left out here, whatever the index says.
        With no answer from the index nothing is retrieved; the old ranking is not a fallback, because it would bring
        back unrelated memories."""

        found = (
            index.search(query, {_INDEX_EPISODIC: left_out.episodic, _INDEX_SEMANTIC: left_out.semantic})
            if left_out
            else index.search(query)
        )
        if found is None:
            return MemoryContext(db1_results=[], db2_results=[])
        episodic_ids = [key for key, _score in found[_INDEX_EPISODIC]]
        semantic_ids = [key for key, _score in found[_INDEX_SEMANTIC]][: self.settings.memory.db2_top_k]
        episodic: list[EpisodicMemoryRecord] = []
        if episodic_ids:
            records = {r.id: r for r in _episodic_records_from_get(self.db1.get(ids=episodic_ids))}
            episodic = [records[key] for key in episodic_ids if key in records and not records[key].archived]
        semantic: list[SemanticMemoryRecord] = []
        if semantic_ids:
            rows = {r.id: r for r in self._semantic_records_from_query(self.db2.get(ids=semantic_ids))}
            semantic = [rows[key] for key in semantic_ids if key in rows]
        top_k = self.settings.memory.db1_top_k
        return MemoryContext(
            db1_results=[record for record in episodic if record.id not in known][:top_k],
            db2_results=semantic,
            already_known_ids=frozenset(r.id for r in episodic[:top_k] if r.id in known),
        )

    def retrieve_context(
        self, query: str, *, known_episode_ids: Collection[str] = (), left_out: LeftOut = LeftOut()
    ) -> MemoryContext:
        """``known_episode_ids`` (separate index only) are episodes the caller shows anyway: they take no place.

        ``left_out`` memories are neither returned nor counted, with either ranking."""

        if self.memory_index is not None:
            return self._retrieve_from_index(self.memory_index, query, known_episode_ids, left_out)
        where: Where = {"archived": False}
        if left_out.contexts:  # ``$nin`` also matches a row that has no ``context_id``
            where = cast(Where, {"$and": [where, {"context_id": {"$nin": sorted(left_out.contexts)}}]})
        db1_results = self.db1.query(
            query_texts=[query],
            n_results=self.settings.memory.db1_top_k,
            where=where,
        )
        db2_results = self.db2.query(
            query_texts=[query],
            n_results=self.settings.memory.db2_top_k + len(left_out.semantic),
        )
        semantic = self._semantic_records_from_query(db2_results)
        return MemoryContext(
            db1_results=_episodic_records_from_query(db1_results),
            db2_results=[r for r in semantic if r.id not in left_out.semantic][: self.settings.memory.db2_top_k],
        )

    def _semantic_records_from_query(
        self, result: Mapping[str, Any]
    ) -> list[SemanticMemoryRecord]:
        ids = _semantic_query_list(result.get("ids"))
        documents = _semantic_query_list(result.get("documents"))
        metadatas = _semantic_query_list(result.get("metadatas"))
        if not (len(ids) == len(documents) == len(metadatas)):
            raise SemanticMemoryFormatError("Committed semantic Memory is invalid")
        records: list[SemanticMemoryRecord] = []
        for record_id, document, metadata in zip(ids, documents, metadatas, strict=True):
            if (
                not isinstance(record_id, str)
                or not isinstance(document, str)
                or not isinstance(metadata, dict)
            ):
                raise SemanticMemoryFormatError("Committed semantic Memory is invalid")
            record = _semantic_record_from_metadata(record_id, document, metadata)
            if _is_r12_semantic_projection(metadata):
                self._verify_new_semantic_projection(record_id, document, metadata)
            records.append(record)
        return records

    def consolidate_to_semantic(self, model_provider: ModelProvider) -> list[str]:
        raise SemanticMemoryWriteError(
            "Coordinated Semantic publication is required"
        )

    def consolidate_to_legacy_semantic(self, model_provider: ModelProvider) -> list[str]:
        """Explicit compatibility helper for pre-R12 consolidation fixtures."""
        records = self._get_unarchived_episodic_records()
        semantic_ids: list[str] = []
        for record in records:
            if not self.evaluator.should_consolidate(record):
                continue
            semantic_text = model_provider.generate(build_consolidation_prompt(record))
            semantic_ids.append(
                self.save_legacy_semantic(semantic_text, source_episode_ids=[record.id])
            )
            self._archive_episodic(record.id)
        return semantic_ids

    def _get_unarchived_episodic_records(self) -> list[EpisodicMemoryRecord]:
        result = self.db1.get(where={"archived": False})
        return _episodic_records_from_get(result)

    def summarised_episode_ids(self) -> frozenset[str]:
        """Episodes named as a source by any stored summary, read from its searchable copy.  Read-only."""

        found: set[str] = set()
        for metadata in self.db2.get(include=["metadatas"]).get("metadatas") or []:
            try:
                sources = json.loads(str((metadata or {}).get("source_episode_ids", "[]")))
            except ValueError:
                continue
            if isinstance(sources, list):
                found.update(source for source in sources if isinstance(source, str))
        return frozenset(found)

    def _archive_episodic(self, episode_id: str) -> None:
        result = self.db1.get(ids=[episode_id], include=["metadatas"])
        metadatas = result.get("metadatas") or []
        if not metadatas:
            return
        metadata = dict(metadatas[0])
        metadata["archived"] = True
        self.db1.update(ids=[episode_id], metadatas=[metadata])
        self._index_changed()

    def _scrub_legacy_private_records(self) -> None:
        """One-way sanitize pre-R02 records before they can be retrieved again."""

        episodic = self.db1.get(include=["documents", "metadatas"])
        episodic_ids = episodic.get("ids") or []
        episodic_documents = episodic.get("documents") or []
        episodic_metadatas = episodic.get("metadatas") or []
        for record_id, document, raw_metadata in zip(
            episodic_ids,
            episodic_documents,
            episodic_metadatas,
            strict=False,
        ):
            metadata: dict[str, Any] = dict(raw_metadata or {})
            sanitized = _sanitize_persisted_metadata(metadata)
            visible_document = canonical_episodic_document(
                str(sanitized.get("user_input", "")),
                str(sanitized.get("response", "")),
            )
            if _is_coordinated_episodic_metadata(metadata):
                try:
                    _committed_episodic_record(str(record_id), document, metadata)
                except ValueError:
                    raise EpisodicMemoryFormatError(
                        "Committed episodic Memory is invalid"
                    ) from None
                if sanitized != metadata or document != visible_document:
                    raise EpisodicMemoryFormatError(
                        "Committed episodic Memory is invalid"
                    )
                continue
            if sanitized == metadata and document == visible_document:
                continue
            self.db1.delete(ids=[str(record_id)])
            self.db1.add(
                ids=[str(record_id)],
                documents=[visible_document],
                metadatas=[sanitized],
            )

        semantic = self.db2.get(include=["documents", "metadatas"])
        semantic_ids = semantic.get("ids") or []
        semantic_documents = semantic.get("documents") or []
        semantic_metadatas = semantic.get("metadatas") or []
        if not all(
            isinstance(value, list)
            for value in (semantic_ids, semantic_documents, semantic_metadatas)
        ):
            raise SemanticMemoryFormatError("Committed semantic Memory is invalid")
        if not (
            len(semantic_ids)
            == len(semantic_documents)
            == len(semantic_metadatas)
        ):
            raise SemanticMemoryFormatError("Committed semantic Memory is invalid")
        for record_id, document, raw_metadata in zip(
            semantic_ids, semantic_documents, semantic_metadatas, strict=True
        ):
            if (
                not isinstance(record_id, str)
                or not isinstance(document, str)
                or not isinstance(raw_metadata, dict)
            ):
                raise SemanticMemoryFormatError(
                    "Committed semantic Memory is invalid"
                )
            semantic_metadata: dict[str, Any] = dict(raw_metadata or {})
            if _is_r12_semantic_projection(semantic_metadata):
                try:
                    _committed_semantic_record(str(record_id), document, semantic_metadata)
                except Exception:
                    raise SemanticMemoryFormatError(
                        "Committed semantic Memory is invalid"
                    ) from None
                # New-format rows are immutable projections.  Startup
                # reconciliation, not this compatibility scrub, owns repair.
                continue
            try:
                _semantic_context_id_from_metadata(semantic_metadata)
            except (TypeError, ValueError):
                raise SemanticMemoryFormatError(
                    "Committed semantic Memory is invalid"
                ) from None
            try:
                _committed_semantic_record(
                    str(record_id), document, semantic_metadata
                )
            except Exception:
                raise SemanticMemoryFormatError(
                    "Committed semantic Memory is invalid"
                ) from None
            # Legacy Semantic bytes are intentionally not rewritten at startup;
            # the explicit import/fixture writer is the only compatibility path.


def _embed_text(text: str) -> list[float]:
    buckets = [0.0] * 16
    for index, char in enumerate(text):
        buckets[index % len(buckets)] += float(ord(char) % 31) / 31.0
    magnitude = sum(value * value for value in buckets) ** 0.5 or 1.0
    return [value / magnitude for value in buckets]


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def canonical_episodic_document(user_input: str, response: str) -> str:
    """Build the authoritative visible DB1 episodic document."""

    return f"User: {user_input}\nAssistant: {response}".strip()


def canonical_episodic_metadata(
    user_input: str,
    response: str,
    *,
    loss: float | None,
    emotion_valence: float,
    emotion_arousal: float,
    record_type: MemoryRecordType,
    created_at: str,
    metadata: Mapping[str, Any],
    coordinated: bool = False,
    coordination_schema: int | None = None,
    context_id: str | None = None,
    source_channel: str | None = None,
    source_session_id: str | None = None,
) -> Metadata:
    """Build the authoritative DB1 metadata map for one episodic record."""

    result: dict[str, str | int | float | bool] = {
        "user_input": user_input,
        "response": response,
        "emotion_valence": float(emotion_valence),
        "emotion_arousal": float(emotion_arousal),
        "record_type": record_type.value,
        "archived": False,
        "created_at": created_at,
        "extra": json.dumps(dict(metadata)),
    }
    if not coordinated:
        if loss is None or isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
            raise ValueError("loss must be finite")
        result["loss"] = float(loss)
        if any(
            value is not None
            for value in (context_id, source_channel, source_session_id)
        ):
            raise ValueError("Uncoordinated episodic records do not support provenance")
        return result
    if coordination_schema is None:
        coordination_schema = (
            2
            if any(
                value is not None
                for value in (context_id, source_channel, source_session_id)
            )
            else 1
        )
    if coordinated:
        if type(coordination_schema) is not int or coordination_schema not in (1, 2, 3):
            raise ValueError("unsupported coordination schema")
        if coordination_schema in (2, 3):
            _validate_provenance(context_id, source_channel, source_session_id)
        elif any(value is not None for value in (context_id, source_channel, source_session_id)):
            raise ValueError("schema 1 does not support provenance")
        result["coordination_schema"] = coordination_schema
        if coordination_schema == 3:
            if loss is None:
                result["loss_valid"] = False
            else:
                if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
                    raise ValueError("loss must be finite")
                result["loss"] = float(loss)
                result["loss_valid"] = True
        else:
            if loss is None or isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
                raise ValueError("loss must be finite")
            result["loss"] = float(loss)
        if coordination_schema in (2, 3):
            for key, value in (
                ("context_id", context_id),
                ("source_channel", source_channel),
                ("source_session_id", source_session_id),
            ):
                if value is not None:
                    result[key] = value
    return result


def _is_coordinated_episodic_metadata(metadata: Mapping[str, Any]) -> bool:
    return "coordination_schema" in metadata or any(
        key in metadata for key in ("context_id", "source_channel", "source_session_id")
    )


def _sanitize_persisted_metadata(metadata: Mapping[str, Any]) -> Metadata:
    sanitized: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if normalize_private_key(key) in PRIVATE_FIELD_KEYS:
            continue
        if key == "extra":
            sanitized[key] = _sanitize_extra_metadata(value)
            continue
        if isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
    return sanitized


def _sanitize_extra_metadata(value: Any) -> str:
    if not isinstance(value, str):
        return "{}"
    try:
        loaded = json.loads(value)
    except json.JSONDecodeError:
        return "{}"
    if not isinstance(loaded, dict):
        return "{}"
    sanitized = scrub_private_fields(loaded)
    return json.dumps(sanitized)


def _validate_opaque_id(value: Any) -> str:
    """Validate one shared opaque identifier."""

    return validate_identifier(value)


def _validate_provenance(
    context_id: Any, source_channel: Any, source_session_id: Any
) -> None:
    values = (context_id, source_channel, source_session_id)
    if all(value is None for value in values):
        return
    if context_id is None or source_channel is None:
        raise ValueError
    for value in values:
        if value is not None:
            _validate_opaque_id(value)


def _provenance_from_metadata(
    metadata: Mapping[str, Any],
) -> tuple[int | None, str | None, str | None, str | None]:
    provenance_keys = ("context_id", "source_channel", "source_session_id")
    if "coordination_schema" not in metadata:
        if any(key in metadata for key in provenance_keys) or "loss_valid" in metadata:
            raise ValueError
        return None, None, None, None
    coordination_schema = metadata["coordination_schema"]
    if type(coordination_schema) is not int or coordination_schema not in (1, 2, 3):
        raise ValueError
    if coordination_schema == 1:
        if any(key in metadata for key in provenance_keys) or "loss_valid" in metadata:
            raise ValueError
        return 1, None, None, None
    if coordination_schema == 3:
        if type(metadata.get("loss_valid")) is not bool:
            raise ValueError
        if metadata["loss_valid"]:
            if "loss" not in metadata or type(metadata["loss"]) not in (int, float) or not math.isfinite(float(metadata["loss"])):
                raise ValueError
        elif "loss" in metadata:
            raise ValueError
    elif "loss_valid" in metadata:
        raise ValueError
    values = tuple(metadata.get(key) for key in provenance_keys)
    if any(key in metadata and type(metadata[key]) is not str for key in provenance_keys):
        raise ValueError
    _validate_provenance(*values)
    return (coordination_schema, values[0], values[1], values[2])


def _episodic_records_from_query(
    result: Mapping[str, Any],
) -> list[EpisodicMemoryRecord]:
    ids = _first_result_list(result.get("ids"))
    metadatas = _first_result_list(result.get("metadatas"))
    return [
        _episodic_record_from_metadata(record_id, metadata or {})
        for record_id, metadata in zip(ids, metadatas, strict=False)
    ]


def _semantic_records_from_query(
    result: Mapping[str, Any],
) -> list[SemanticMemoryRecord]:
    ids = _semantic_query_list(result.get("ids"))
    documents = _semantic_query_list(result.get("documents"))
    metadatas = _semantic_query_list(result.get("metadatas"))
    if not (len(ids) == len(documents) == len(metadatas)):
        raise SemanticMemoryFormatError("Committed semantic Memory is invalid")
    records: list[SemanticMemoryRecord] = []
    for record_id, document, metadata in zip(ids, documents, metadatas, strict=True):
        if (
            not isinstance(record_id, str)
            or not isinstance(document, str)
            or not isinstance(metadata, dict)
        ):
            raise SemanticMemoryFormatError("Committed semantic Memory is invalid")
        records.append(_semantic_record_from_metadata(record_id, document, metadata))
    return records


def _strict_get_parts(
    result: Mapping[str, Any],
) -> tuple[list[Any], list[Any], list[Any]]:
    ids = result.get("ids")
    documents = result.get("documents")
    metadatas = result.get("metadatas")
    if (
        not isinstance(ids, list)
        or not isinstance(documents, list)
        or not isinstance(metadatas, list)
    ):
        raise ValueError
    if not ids and not documents and not metadatas:
        return [], [], []
    if not (len(ids) == len(documents) == len(metadatas) == 1):
        raise ValueError
    return ids, documents, metadatas


def _strict_metadata(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError
    return dict(value)


def _committed_episodic_record(
    record_id: str, document: Any, metadata: dict[str, Any]
) -> EpisodicMemoryRecord:
    if not isinstance(document, str):
        raise ValueError
    required = (
        "user_input",
        "response",
        "emotion_valence",
        "emotion_arousal",
        "record_type",
        "archived",
        "created_at",
        "extra",
    )
    if any(key not in metadata for key in required):
        raise ValueError
    (
        coordination_schema,
        context_id,
        source_channel,
        source_session_id,
    ) = _provenance_from_metadata(metadata)
    if not all(
        isinstance(metadata[key], str)
        for key in ("user_input", "response", "record_type", "created_at", "extra")
    ):
        raise ValueError
    if not all(type(metadata[key]) in (int, float) for key in ("emotion_valence", "emotion_arousal")):
        raise ValueError
    if coordination_schema == 3:
        loss = float(metadata["loss"]) if metadata["loss_valid"] else None
    else:
        if "loss" not in metadata or type(metadata["loss"]) not in (int, float):
            raise ValueError
        loss = float(metadata["loss"])
    if loss is not None and not math.isfinite(loss):
        raise ValueError
    if not all(
        math.isfinite(float(metadata[key]))
        for key in ("emotion_valence", "emotion_arousal")
    ):
        raise ValueError
    if type(metadata["archived"]) is not bool:
        raise ValueError
    if metadata["record_type"] not in (
        MemoryRecordType.EPISODIC_LOG.value,
        MemoryRecordType.THOUGHT_LOG.value,
        MemoryRecordType.EXTRACTED_FACT.value,
        MemoryRecordType.EVALUATION_LOG.value,
    ):
        raise ValueError
    if (
        canonical_episodic_document(metadata["user_input"], metadata["response"])
        != document
    ):
        raise ValueError
    extra = json.loads(metadata["extra"])
    if not isinstance(extra, dict):
        raise ValueError
    reject_private_fields(extra, context="Committed episodic Memory metadata")
    return EpisodicMemoryRecord(
        id=record_id,
        user_input=metadata["user_input"],
        response=metadata["response"],
        loss=loss,
        emotion_valence=float(metadata["emotion_valence"]),
        emotion_arousal=float(metadata["emotion_arousal"]),
        record_type=MemoryRecordType(metadata["record_type"]),
        archived=metadata["archived"],
        created_at=metadata["created_at"],
        metadata=extra,
        context_id=context_id,
        source_channel=source_channel,
        source_session_id=source_session_id,
        coordination_schema=coordination_schema,
    )


def _committed_semantic_record(
    record_id: str, document: Any, metadata: dict[str, Any]
) -> SemanticMemoryRecord:
    required = ("text", "source_episode_ids", "record_type", "created_at", "extra")
    if any(key not in metadata for key in required) or not isinstance(document, str):
        raise ValueError
    if not all(isinstance(metadata[key], str) for key in required):
        raise ValueError
    if metadata["record_type"] != MemoryRecordType.SEMANTIC_MEMORY.value:
        raise ValueError
    if metadata["text"] != document:
        raise ValueError
    context_id = _semantic_context_id_from_metadata(metadata)
    source_episode_ids = json.loads(metadata["source_episode_ids"])
    extra = json.loads(metadata["extra"])
    if (
        not isinstance(source_episode_ids, list)
        or not all(isinstance(item, str) for item in source_episode_ids)
        or not isinstance(extra, dict)
    ):
        raise ValueError
    reject_private_fields(extra, context="Committed semantic Memory metadata")
    return SemanticMemoryRecord(
        id=record_id,
        text=metadata["text"],
        source_episode_ids=source_episode_ids,
        record_type=MemoryRecordType.SEMANTIC_MEMORY,
        created_at=metadata["created_at"],
        metadata=extra,
        context_id=context_id,
    )


def _episodic_records_from_get(
    result: Mapping[str, Any],
) -> list[EpisodicMemoryRecord]:
    ids = result.get("ids") or []
    metadatas = result.get("metadatas") or []
    return [
        _episodic_record_from_metadata(record_id, metadata or {})
        for record_id, metadata in zip(ids, metadatas, strict=False)
    ]


def _episodic_record_from_metadata(
    record_id: str, metadata: dict[str, Any]
) -> EpisodicMemoryRecord:
    try:
        (
            coordination_schema,
            context_id,
            source_channel,
            source_session_id,
        ) = _provenance_from_metadata(metadata)
    except ValueError:
        raise EpisodicMemoryFormatError(
            "Committed episodic Memory is invalid"
        ) from None
    try:
        if coordination_schema == 3:
            loss = float(metadata["loss"]) if metadata["loss_valid"] else None
        else:
            if "loss" not in metadata or type(metadata["loss"]) not in (int, float):
                raise ValueError
            loss = float(metadata["loss"])
        if loss is not None and not math.isfinite(loss):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise EpisodicMemoryFormatError(
            "Committed episodic Memory is invalid"
        ) from None
    return EpisodicMemoryRecord(
        id=record_id,
        user_input=str(metadata.get("user_input", "")),
        response=str(metadata.get("response", "")),
        loss=loss,
        emotion_valence=float(metadata.get("emotion_valence", 0.0)),
        emotion_arousal=float(metadata.get("emotion_arousal", 0.0)),
        record_type=MemoryRecordType(
            str(metadata.get("record_type", MemoryRecordType.EPISODIC_LOG.value))
        ),
        archived=bool(metadata.get("archived", False)),
        created_at=str(metadata.get("created_at", "")),
        metadata=_loads_json_dict(metadata.get("extra")),
        context_id=context_id,
        source_channel=source_channel,
        source_session_id=source_session_id,
        coordination_schema=coordination_schema,
    )


def _semantic_record_from_metadata(
    record_id: str, document: str, metadata: dict[str, Any]
) -> SemanticMemoryRecord:
    try:
        return _committed_semantic_record(record_id, document, metadata)
    except Exception:
        raise SemanticMemoryFormatError(
            "Committed semantic Memory is invalid"
        ) from None


def _first_result_list(value: Any) -> list[Any]:
    if not value:
        return []
    return value[0] if isinstance(value[0], list) else value


def _semantic_query_list(value: Any) -> list[Any]:
    if not isinstance(value, list):
        raise SemanticMemoryFormatError("Committed semantic Memory is invalid")
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise SemanticMemoryFormatError("Committed semantic Memory is invalid")
        return value[0]
    return value


def _is_r12_semantic_projection(metadata: Mapping[str, Any]) -> bool:
    return metadata.get("semantic_projection_schema") == SEMANTIC_PROJECTION_SCHEMA


def _has_r12_projection_fields(metadata: Mapping[str, Any]) -> bool:
    return bool(_R12_PROJECTION_FIELDS.intersection(metadata))


def semantic_projection_metadata(
    revision: SemanticRevision,
) -> dict[str, str | int | float | bool]:
    """Build the strict searchable projection for one authoritative revision."""

    if not isinstance(revision, SemanticRevision):
        raise TypeError("revision must be SemanticRevision")
    source_episode_ids = sorted(
        {
            edge.source_id
            for edge in revision.source_edges
            if edge.source_kind.value == "episodic"
        }
    )
    metadata: dict[str, str | int | float | bool] = {
        "semantic_projection_schema": SEMANTIC_PROJECTION_SCHEMA,
        "semantic_revision": revision.revision,
        "semantic_revision_digest": revision.revision_digest,
        "semantic_content_digest": revision.content_digest,
        "semantic_lifecycle": revision.lifecycle.value,
        "semantic_provenance_digest": revision.provenance.digest,
        "text": revision.semantic_content,
        "source_episode_ids": json.dumps(
            source_episode_ids, ensure_ascii=True, separators=(",", ":")
        ),
        "record_type": MemoryRecordType.SEMANTIC_MEMORY.value,
        "created_at": revision.created_at.astimezone(UTC).isoformat(
            timespec="microseconds"
        ),
        "extra": "{}",
    }
    if (
        revision.provenance.classification.value == "single_context"
        and len(revision.provenance.known_context_ids) == 1
    ):
        metadata["context_id"] = revision.provenance.known_context_ids[0]
    return metadata


def _loads_json_dict(value: Any) -> dict[str, Any]:
    if not isinstance(value, str):
        return {}
    try:
        loaded = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _loads_json_list(value: Any) -> list[str]:
    if not isinstance(value, str):
        return []
    try:
        loaded = json.loads(value)
    except json.JSONDecodeError:
        return []
    return [str(item) for item in loaded] if isinstance(loaded, list) else []


def _copy_source_episode_ids(source_episode_ids: list[str] | None) -> list[str]:
    if source_episode_ids is None:
        return []
    if not isinstance(source_episode_ids, list):
        raise TypeError("source_episode_ids must be a list of strings")
    copied = list(source_episode_ids)
    if any(type(source_id) is not str for source_id in copied):
        raise TypeError("source_episode_ids must contain strings")
    if any(not source_id for source_id in copied):
        raise ValueError("source_episode_ids must contain non-empty strings")
    return copied


def _semantic_context_id_from_metadata(metadata: Mapping[str, Any]) -> str | None:
    if "context_id" not in metadata:
        return None
    return _validate_semantic_context_id(metadata["context_id"])


def _validate_semantic_context_id(value: Any) -> str:
    return validate_identifier(value)
