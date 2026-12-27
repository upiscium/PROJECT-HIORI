"""Sleep-time consolidation and learning cycle."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from threading import RLock

from hiori.config import Settings
from hiori.learning.adapter_registry import AdapterEntry, AdapterRegistry
from hiori.learning.dream_dataset_generator import DreamDatasetGenerator
from hiori.learning.episode_selection import is_broken_text, select_episodes
from hiori.learning.qlora_trainer import QloraTrainer, QloraTrainingResult
from hiori.memory import (
    DualMemorySystem,
    EpisodicMemoryRecord,
    MemorySemanticParticipant,
    SemanticBatchEntry,
    SemanticBatchOperation,
    SemanticCreateIntent,
    SemanticStore,
    semantic_id_for_batch_entry,
)
from hiori.models import ModelProvider
from hiori.persona import ResponsePostprocessor, continues_a_plain_prompt
from hiori.runtime import (
    AgentEvent,
    AgentEventType,
    AgentEventSource,
    AgentRuntime,
    CoordinatedResult,
    TransactionBoundValue,
    TransactionCoordinator,
    TransactionKind,
)
from hiori.memory.semantic_lifecycle import (
    SemanticLifecycle,
    SemanticRevision,
    SemanticRevisionOperation,
    SemanticRevisionReason,
    SemanticSourceEdge,
    SemanticSourceKind,
    SemanticSourceStatus,
    semantic_content_digest,
)


@dataclass(frozen=True)
class SleepCycleResult:
    selected_episode_ids: list[str]
    semantic_memory_ids: list[str]
    dream_dataset_path: str | None
    training_result: QloraTrainingResult | None
    adapter_entry: AdapterEntry | None
    # Set when post-commit learning was not run (IP-4b: Journal soft band).
    learning_skipped_reason: str | None = None
    # Selected, but the model gave no usable summary: nothing was stored, a later sleep may try again.
    skipped_episode_ids: list[str] = field(default_factory=list)
    # What the learning part uses: with the fixed rule every strong episode, summarised before or not.
    learning_episode_ids: list[str] = field(default_factory=list)


class SleepCycleManager:
    """Run sleep-time consolidation and adapter candidate registration."""

    def __init__(
        self,
        settings: Settings,
        memory_system: DualMemorySystem,
        model_provider: ModelProvider,
        adapter_registry: AdapterRegistry,
        *,
        dream_dataset_generator: DreamDatasetGenerator | None = None,
        qlora_trainer: QloraTrainer | None = None,
        postprocessor: ResponsePostprocessor | None = None,
        semantic_store: SemanticStore | None = None,
    ) -> None:
        self.settings = settings
        self.memory_system = memory_system
        self.model_provider = model_provider
        self.adapter_registry = adapter_registry
        self.dream_dataset_generator = dream_dataset_generator or DreamDatasetGenerator()
        self.qlora_trainer = qlora_trainer or QloraTrainer(settings)
        self.postprocessor = postprocessor or ResponsePostprocessor()
        self.semantic_store = semantic_store or SemanticStore.from_memory_root(
            memory_system.settings.memory.persist_directory
        )
        self._runtime: AgentRuntime | None = None
        self._learning_gate: Callable[[], str | None] | None = None
        self._learning_lock = RLock()

    def bind_runtime(self, runtime: AgentRuntime) -> None:
        if self._runtime is not None and self._runtime is not runtime:
            raise RuntimeError("SleepCycleManager is already bound to another runtime")
        self._runtime = runtime

    def bind_learning_gate(self, gate: Callable[[], str | None]) -> None:
        """Bind the check that may veto post-commit learning.

        The gate returns a reason to skip training and candidate
        registration, or None to allow them (#381 D2 P2 SLEEP: in the
        Journal soft band, consolidation continues but weights do not).
        """

        self._learning_gate = gate

    def run(self) -> SleepCycleResult | CoordinatedResult[SleepCycleResult]:
        if not self.settings.sleep.enabled:
            return SleepCycleResult([], [], None, None, None)
        sleep = self.settings.sleep
        episodes = self.select_episodes()
        learning = [] if sleep.selection == "ranked" else [episode.id for episode in self._learning_episodes()]
        if not episodes:
            return SleepCycleResult([], [], None, None, None, learning_episode_ids=learning)
        event = self._validated_sleep_event()
        limit = sleep.ranked_max_episodes if sleep.selection == "ranked" else len(episodes)
        if limit > 128:
            raise ValueError("Semantic batch exceeds its bounded entry limit")
        semantic_plan, summarised, skipped = self._generate_semantic_memories(episodes, event, limit)
        if semantic_plan is None:
            return SleepCycleResult(
                [], [], None, None, None, skipped_episode_ids=skipped, learning_episode_ids=learning
            )
        result = SleepCycleResult(
            selected_episode_ids=summarised,
            semantic_memory_ids=[
                semantic_id_for_batch_entry(
                    semantic_plan.operation.transaction_id, entry.batch_index
                )
                for entry in semantic_plan.operation.entries
            ],
            dream_dataset_path=None,
            training_result=None,
            adapter_entry=None,
            skipped_episode_ids=skipped,
            learning_episode_ids=learning,
        )
        return CoordinatedResult(
            TransactionBoundValue(lambda _transaction_id: result),
            (semantic_plan,),
        )

    def complete_post_commit(self, result: SleepCycleResult) -> SleepCycleResult:
        """Run non-transactional learning only after Semantic commit succeeds.

        Semantic publication is the durable transaction authority.  Dataset
        generation, training, and candidate registration are deliberately a
        serialized follow-up workflow because their files are not rollbackable
        transaction participants.
        """

        if not result.selected_episode_ids and not result.learning_episode_ids:
            return result
        if result.training_result is not None or result.adapter_entry is not None:
            return result
        if self.settings.sleep.selection == "ranked":
            return replace(result, learning_skipped_reason="ranked_selection_summarises_only")
        gate = self._learning_gate
        if gate is not None:
            try:
                skipped = gate()
            except Exception:
                skipped = "learning_gate_unavailable"
            if skipped is not None:
                return replace(result, learning_skipped_reason=skipped)
        with self._learning_lock:
            episodes: list[EpisodicMemoryRecord] = []
            for episode_id in result.learning_episode_ids:
                committed = self.memory_system.get_committed_episodic(episode_id)
                if committed is None:
                    raise RuntimeError("Selected Sleep episode is no longer authoritative")
                episodes.append(committed.record)
            self.dream_dataset_generator.generate(
                episodes, self.settings.sleep.dream_dataset_path
            )
            training_result = self.qlora_trainer.train(
                self.settings.sleep.dream_dataset_path
            )
            adapter_entry = self.adapter_registry.register_candidate(
                adapter_id=training_result.adapter_id,
                adapter_path=training_result.adapter_path,
                dataset_path=training_result.dataset_path,
                dataset_hash=training_result.dataset_hash,
                base_model=self.settings.model.primary_id,
                notes=(
                    "registered by sleep cycle dry-run"
                    if training_result.dry_run
                    else "registered by sleep cycle"
                ),
            )
            return replace(
                result,
                dream_dataset_path=str(self.settings.sleep.dream_dataset_path),
                training_result=training_result,
                adapter_entry=adapter_entry,
            )

    def select_episodes(self) -> list[EpisodicMemoryRecord]:
        """Candidates for a summary, best first.  ``ranked`` gets as many again, to stand in for unusable summaries."""

        sleep = self.settings.sleep
        return select_episodes(
            self.memory_system._get_unarchived_episodic_records(),
            summarised=self._summarised_episode_ids(),
            rule=sleep.selection,
            limit=2 * sleep.ranked_max_episodes if sleep.selection == "ranked" else sleep.max_episodes_per_cycle,
            newest_first=not self.settings.emotion.surprise_enabled,
        )

    def _learning_episodes(self) -> list[EpisodicMemoryRecord]:
        return select_episodes(
            self.memory_system._get_unarchived_episodic_records(),
            summarised=(),
            rule="high_emotion",
            limit=self.settings.sleep.max_episodes_per_cycle,
        )

    def _summarised_episode_ids(self) -> frozenset[str]:
        """Sources of every summary: the authority, plus older ones that exist only in the searchable copy."""

        return self.memory_system.summarised_episode_ids() | {
            edge.source_id
            for entry in self.semantic_store.iter_current()
            for edge in entry.revision.source_edges
            if edge.source_kind is SemanticSourceKind.EPISODIC
        }

    def _generate_semantic_memories(
        self, episodes: list[EpisodicMemoryRecord], event: AgentEvent, limit: int
    ) -> tuple[MemorySemanticParticipant | None, list[str], list[str]]:
        """The summaries to publish (None: no usable one), their episodes, and the episodes without one."""

        if event.processing_sequence is None:
            raise RuntimeError("Sleep event has no processing sequence")
        transaction_id = TransactionCoordinator.derive_transaction_id(
            event, TransactionKind.EVENT_MUTATION
        )
        kind = "high-emotion episode" if self.settings.sleep.selection == "high_emotion" else "episode"
        entries: list[SemanticBatchEntry] = []
        summarised: list[str] = []
        skipped: list[str] = []
        for episode in episodes:
            if len(entries) == limit:
                break
            committed = self.memory_system.get_committed_episodic(episode.id)
            if committed is None or committed.record != episode:
                raise RuntimeError("Selected Sleep episode is no longer authoritative")
            semantic_text = self.model_provider.generate(
                f"Extract one concise semantic memory from this {kind}.\n"
                f"User: {episode.user_input}\nAssistant: {episode.response}"
            )
            processed = self.postprocessor.process(
                semantic_text,
                plain_completion=continues_a_plain_prompt(self.model_provider),
            )
            if is_broken_text(processed.visible_response):
                skipped.append(episode.id)
                continue
            batch_index = len(entries)
            summarised.append(episode.id)
            revision = SemanticRevision(
                semantic_id=semantic_id_for_batch_entry(transaction_id, batch_index),
                revision=0,
                semantic_content=processed.visible_response,
                content_digest=semantic_content_digest(processed.visible_response),
                created_at=event.requested_at,
                lifecycle=SemanticLifecycle.ACTIVE,
                source_edges=(
                    SemanticSourceEdge(
                        source_kind=SemanticSourceKind.EPISODIC,
                        source_id=episode.id,
                        captured_context_id=episode.context_id,
                        source_status=SemanticSourceStatus.AVAILABLE,
                    ),
                ),
                operation=SemanticRevisionOperation.CREATE,
                reason=SemanticRevisionReason.CREATION,
                event_id=event.event_id,
                event_sequence=event.processing_sequence,
            )
            entries.append(
                SemanticBatchEntry(batch_index, SemanticCreateIntent(revision))
            )
        if not entries:
            return None, summarised, skipped
        operation = SemanticBatchOperation(transaction_id, tuple(entries))
        return MemorySemanticParticipant(self.memory_system, self.semantic_store, operation), summarised, skipped

    def _validated_sleep_event(self) -> AgentEvent:
        if self._runtime is None:
            raise RuntimeError("Sleep requires the bound AgentRuntime")
        event = self._runtime.current_event()
        if event is None:
            raise RuntimeError("Sleep requires the active runtime event")
        if (
            event.event_type is not AgentEventType.SLEEP
            or event.source is not AgentEventSource.API_SLEEP_RUN
            or event.processing_sequence is None
            or event.processing_sequence <= 0
        ):
            raise RuntimeError("Sleep method does not match the active runtime event")
        return event
