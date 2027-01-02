"""Integrated runtime main loop."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from datetime import UTC, datetime
import inspect
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, cast

from hiori.attention.adapters import (
    project_attention_candidates,
    project_global_emotion,
)
from hiori.attention.contracts import (
    AttentionContinuity,
    AttentionEvent,
    AttentionTarget,
    AttentionTargetKind,
)
from hiori.attention.system import (
    AttentionRefreshResult,
    AttentionSelectedView,
    AttentionSystem,
)
from hiori.body import EmotionEngineAllostasis, EmotionState, EmotionUpdate
from hiori.belief import BeliefDomainError, BeliefSystem, BeliefSystemSnapshot
from hiori.cognition import (
    AppraisalResult,
    AppraisalSignals,
    CognitiveAppraiser,
    LossCalibration,
    LossMeasurement,
    SurprisalCalculator,
    loss_not_measured,
    model_key,
    model_key_aliases,
)
from hiori.attention.common import canonical_json
from hiori.config import Settings
from hiori.config.schema import PromptCompositionSettings, ReadFileSettings, ReadUrlSettings
from hiori.identity import (
    IdentityOrigin,
    OriginActor,
    OriginInputKind,
    ValueAdmissionStatus,
    ValueConflictDefinition,
    ValueDomainError,
    ValueMutationEvidence,
    ValueMutationResult,
    ValueNotFound,
    ValueOriginReviewDecision,
    ValuePromptView,
    ValueRevisionOperation,
    ValueSystem,
    ValueSystemSnapshot,
)
from hiori.memory import DualMemorySystem, MemoryContext, MemoryRecordType
from hiori.memory.memory_schema import EpisodicMemoryRecord
from hiori.memory.other_speakers import LeftOut
from hiori.experience import (
    ExperienceAppraisalEvidence,
    ExperienceEmotionContributions,
    ExperienceEmotionProjection,
    ExperienceEmotionUpdateReasonCode,
    ExperienceMeasurementEvidence,
    ExperienceRecord,
    ExperienceLifecycle,
    ExperienceRevisionOperation,
    ExperienceRevisionReason,
    ExperienceRevisionRecord,
    calculate_subjective_salience,
)
from hiori.memory.experience_store import ExperienceStore
from hiori.models import ModelProvider
from hiori.motivation.commitment_system import (
    CommitmentSystem,
    CommitmentSystemSnapshot,
)
from hiori.motivation.goal_system import GoalSystem, GoalSystemSnapshot
from hiori.motivation.projection import R13PromptView
from hiori.motivation.system import MotivationSystem, MotivationSystemSnapshot
from hiori.persona import (
    ConsciousAgent,
    ContextPromptView,
    PromptBuilder,
    ResponsePostprocessor,
    continues_a_plain_prompt,
)
from hiori.persona.prompt_builder import PromptSections
from hiori.persona.attention_prompt import (
    AttentionPromptPayload,
    build_attention_prompt_payload,
)
from hiori.persona.chat_composition import (
    ChatMessage,
    CompositionCaps,
    CompositionReport,
    HistoryExchange,
    compose_with_report,
    compose_within_tokens,
    composition_input_from_sections,
    sent_exchange_count,
)
from hiori.persona.dated_rows import dated_sections, newest_gets_a_place, said_at
from hiori.persona.evidence_limit import limit_attention_text, limit_sections
from hiori.persona.evidence_selection import select_evidence_rows
from hiori.persona.participant_evidence import own_rows, participant_attention_text
from hiori.persona.readable_rows import readable_sections
from hiori.attached_file.quote import (
    as_gone,
    has_mark,
    not_shown,
    with_earlier_file,
    with_file,
    with_kept_file,
    words_of,
)
from hiori.attached_file.read import FileText
from hiori.linked_page.fetch import Reason as PageReason
from hiori.linked_page.fetch import Refused as PageRefused
from hiori.linked_page.kept import KeptPage, own_links
from hiori.linked_page.links import only_these_links
from hiori.linked_page.quote import (
    addresses,
    not_read,
    read_address,
    shorter,
    with_earlier_page,
    with_kept_page,
    with_page,
)
from hiori.linked_page.text import Page
from hiori.runtime.chat_context import (
    ChatContextSelectors,
    is_participant_turn,
    resolve_chat_context,
)
from hiori.runtime.agent_runtime import (
    AgentEvent,
    AgentEventSource,
    AgentEventType,
    AgentRuntime,
)
from hiori.runtime.session_participant import (
    SessionTurnOperation,
    SessionTurnParticipant,
)
from hiori.runtime.owner_sources import OwnerResolver, make_room, owner_conversations
from hiori.runtime.recall_ledger import Domain as RecallDomain
from hiori.runtime.recall_ledger import RecallItem, RecallLedger
from hiori.runtime.recall_ledger import SourceKind as RecallSourceKind
from hiori.runtime.session_state import SessionState
from hiori.runtime.conversation_trace import (
    ConversationTrace,
    HistoryEntry,
    RecalledTurn,
    RenderedTrace,
    TraceParameters,
    TraceTurnKind,
    recent_history,
    render_trace,
)
from hiori.r16.commands import parse_command
from hiori.working_memory_contracts import working_memory_item_id
from hiori.runtime.context import (
    ContextFrame,
    ContextNotFound,
    ContextRegistry,
    ContextRegistryState,
    ContextStateInvalid,
    ContextStatus,
    ContextType,
    validate_context_registry_state,
)
from hiori.runtime.attention_state_codec import validated_attention_continuity
from hiori.runtime.attention_state_port import AttentionStatePort
from hiori.runtime.transaction_coordinator import (
    CoordinatedResult,
    TransactionBoundValue,
    TransactionParticipant,
    TransactionKind,
    TransactionCoordinator,
)
from hiori.runtime.working_memory import (
    WorkingMemory,
    WorkingMemorySourceKind,
    WorkingMemorySelection,
    WorkingMemoryView,
)
from hiori.runtime.r13_codec import (
    R13_CODEC_SCHEMA_VERSION,
    R13GraphSnapshot,
    R13StateSnapshot,
)

if TYPE_CHECKING:
    from hiori.r16.source_owner import _MotivationSourceOwner
    from hiori.r16.goal_owner import _GoalSourceOwner
    from hiori.r16.commitment_owner import _CommitmentSourceOwner
    from hiori.r16.plan_preview import _PlanPreviewOwner
    from hiori.r16.outcomes import R16OwnerOutcome
    from hiori.r15.state_port import R15StatePort
    from hiori.memory.episodic_participant import MemoryEpisodicParticipant
    from hiori.memory.experience_participant import MemoryExperienceParticipant
    from hiori.runtime.agent_state import (
        CommitmentStatePort,
        GoalStatePort,
        MotivationStatePort,
    )


# Closed R15 status classes the private projection may carry (IP-8a).
_PRIVATE_STATUS_CLASSES = frozenset(
    {"PRESENT", "CONTESTED", "CONTRADICTORY", "UNKNOWN"}
)


@dataclass(frozen=True, slots=True)
class FileRead:
    """How much of a file the model input showed.  Characters, or for a PDF its pages (the last one shown may be cut)."""

    shown: int
    total: int
    cut: bool
    pages: bool = False
    no_text: int = 0  # pages read that have no text

    @classmethod
    def of(cls, shown: FileText | None, file: FileText) -> FileRead:
        if file.pages is None:
            return cls(0 if shown is None else len(shown.text), file.total, shown is None or shown.cut)
        if shown is None:
            return cls(0, file.pages.total, True, True)
        return cls(shown.last_page, file.pages.total, shown.cut, True, shown.no_text)


@dataclass(frozen=True)
class ChatResult:
    """Visible/structured result safe to pass to ordinary callers."""

    episode_id: str
    response: str
    loss: float | None
    valence: float
    arousal: float
    optimal_loss: float
    model_id: str
    adapter_id: str | None
    # IP-6 (#370 D2 P0-1, DRV-3): facts about the committed turn, so the R16
    # driver never has to read a store. ``experience_id`` is None when no
    # Experience was created; ``eligible_for_u2a`` is False for a neutral
    # appraisal (the same condition U2a re-checks); ``context_id`` is the
    # Context of that Experience (None without one). None is authority.
    # ``participant_scoped`` is True when that Context names a participant
    # (``interlocutor_key``): U2a admits no event-time participant identity
    # yet, so such a turn is never eligible and its commands HOLD up front.
    experience_id: str | None = None
    eligible_for_u2a: bool = False
    context_id: str | None = None
    participant_scoped: bool = False
    # The generation stopped at ``generation.max_new_tokens``: the reply is cut mid-way.  Display-only (the stored
    # response is unchanged); known only to the process that generated it.
    truncated: bool = False
    # How much of the owner's file the model input showed (``read_file``): with the file itself, and in a later turn that had
    # room for less of it.  Display-only, like ``truncated``.
    file_read: FileRead | None = None


LOGGER = logging.getLogger(__name__)
_ROW_MISMATCH_LOGGED: set[str] = set()  # warn-once marker (static method has no instance)
# (rendered evidence rows, how many of the first ones stay | exactly which ones stay)
_RowLimit = tuple[int, int | tuple[int, ...]]

@dataclass(frozen=True)
class ConversationTraceItemDiagnostic:
    """One trace item as this turn saw it (#417 D1 §6-2; admin debug only)."""

    episode_id: str
    retention: float
    stability_hours: float
    display: str  # shown | faint | hidden_by_budget | in_working_memory | unreadable | hidden | history
    double_recall: bool
    read_status: str  # resolved | archived | missing | unavailable | malformed


@dataclass(frozen=True)
class ConversationTraceDiagnostics:
    state: str  # enabled | frozen | disabled | participant_scoped | no_event
    items: tuple[ConversationTraceItemDiagnostic, ...] = ()


@dataclass(frozen=True)
class _TraceTurnView:
    now: datetime
    context_id: str
    rendered: RenderedTrace
    # Only items the model saw (shown here, or shown by Working Memory) and
    # that DB1 also retrieved this turn (D1 §3-§5, #425 review P3-1).
    double_recall_ids: frozenset[str]
    in_working_memory_ids: frozenset[str]
    diagnostics: ConversationTraceDiagnostics
    # Every readable turn of this Context, including those Working Memory
    # already shows (the rendered trace omits those). Index for history only.
    readable_turns: tuple[RecalledTurn, ...] = ()

    def history(self, limit: int) -> tuple[HistoryEntry, ...]:
        """Chronological raw-text history of the latest chat turns (#500 3b-3).

        The window is bounded by ``trace.candidates()`` (retention >= forget_below and
        the per-Context item cap), so N is effectively capped by trace retention.
        """

        return recent_history(self.readable_turns, limit)


@dataclass(frozen=True)
class DebugChatTrace:
    """Request-scoped diagnostic data that must never become durable authority."""

    hidden_thought: str
    prompt: str
    memory_context: MemoryContext
    working_memory_view: WorkingMemoryView
    diagnostics: ChatDiagnostics
    conversation_trace: ConversationTraceDiagnostics = ConversationTraceDiagnostics("disabled")
    # #500 3b-5: only set on a non-legacy turn. ``prompt`` stays the legacy joined string.
    composed_messages: tuple[ChatMessage, ...] | None = None
    composition_report: CompositionReport | None = None
    evidence_limit: dict[str, int | str | None] | None = None


@dataclass(frozen=True)
class ChatDiagnostics:
    """Request-scoped structured cognition diagnostics."""

    measurement: LossMeasurement
    appraisal: AppraisalResult
    temporal_update: EmotionUpdate
    emotion_update: EmotionUpdate


@dataclass(frozen=True)
class _ComputedChat:
    response: str
    loss: float | None
    valence: float
    arousal: float
    optimal_loss: float
    trace: DebugChatTrace | None
    diagnostics: ChatDiagnostics
    memory_participant: MemoryEpisodicParticipant
    experience_participant: MemoryExperienceParticipant | None
    session_participant: SessionTurnParticipant
    truncated: bool = False
    file_read: FileRead | None = None


@dataclass(frozen=True, slots=True)
class _CommittedR13Bundle:
    """One atomically published, detached R13 view and its source states."""

    motivation_state: MotivationSystemSnapshot
    goal_state: GoalSystemSnapshot
    commitment_state: CommitmentSystemSnapshot
    view: R13PromptView


@dataclass(frozen=True, slots=True)
class _CommittedReadViews:
    """Atomically published ordinary read views across all owned domains."""

    value_snapshot: ValueSystemSnapshot
    belief_snapshot: BeliefSystemSnapshot
    r13_bundle: _CommittedR13Bundle
    attention_view: AttentionSelectedView


@dataclass(frozen=True, slots=True)
class _AgentStatePorts:
    """The existing state ports, plus this loop's concrete Attention owner."""

    motivation_state_port: MotivationStatePort
    goal_state_port: GoalStatePort
    commitment_state_port: CommitmentStatePort
    attention_state_port: AttentionStatePort
    r15_state_port: R15StatePort | None = None


def _validated_attention_view(value: object) -> AttentionSelectedView:
    """Return a detached, revalidated copy of an Attention metadata view."""

    if type(value) is not AttentionSelectedView:
        raise TypeError("attention view must be an exact AttentionSelectedView")
    value.__post_init__()
    event = (
        None
        if value.event is None
        else AttentionEvent.from_canonical_value(value.event.canonical_value())
    )
    focused_targets = tuple(
        AttentionTarget.from_canonical_value(target.canonical_value())
        for target in value.focused_targets
    )
    unfinished_targets = tuple(
        AttentionTarget.from_canonical_value(target.canonical_value())
        for target in value.unfinished_targets
    )
    competition = value.competition
    if competition is not None:
        competition_value = competition.canonical_value()
        competition = copy.deepcopy(competition)
        competition.__post_init__()
        if competition.canonical_value() != competition_value:
            raise ValueError("Attention competition changed while copying its view")
    prompt = value.prompt
    if prompt is not None:
        prompt_value = prompt.canonical_value()
        prompt = copy.deepcopy(prompt)
        prompt.__post_init__()
        if prompt.canonical_value() != prompt_value:
            raise ValueError("Attention prompt changed while copying its view")
    result = AttentionSelectedView(
        revision=value.revision,
        event=event,
        state_digest=value.state_digest,
        authority_digest=value.authority_digest,
        focused_targets=focused_targets,
        unfinished_targets=unfinished_targets,
        competition=competition,
        prompt=prompt,
    )
    result.__post_init__()
    return result


def _attention_view_matches_state(
    view: AttentionSelectedView, snapshot: AttentionContinuity
) -> bool:
    """Check that the selection metadata is bound to an exact continuity root."""

    target_by_id = {item.candidate_id: item.target for item in snapshot.candidates}
    return (
        view.revision == snapshot.revision
        and view.event == snapshot.last_event
        and view.state_digest == snapshot.state_digest
        and view.authority_digest == snapshot.authority_digest
        and tuple(target.candidate_id for target in view.focused_targets)
        == snapshot.focused_ids
        and all(
            target_by_id.get(target.candidate_id) == target
            for target in view.focused_targets
        )
        and tuple(target.candidate_id for target in view.unfinished_targets)
        == snapshot.unfinished_ids
        and all(
            target_by_id.get(target.candidate_id) == target
            for target in view.unfinished_targets
        )
    )


class HioriMainLoop:
    """Connect prediction error, emotion, memory, generation, and storage."""

    def __init__(
        self,
        settings: Settings,
        provider: ModelProvider,
        memory_system: DualMemorySystem,
        *,
        session_state: SessionState | None = None,
        working_memory: WorkingMemory | None = None,
        emotion_engine: EmotionEngineAllostasis | None = None,
        loss_calibration: LossCalibration | None = None,
        prompt_builder: PromptBuilder | None = None,
        agent: ConsciousAgent | None = None,
        postprocessor: ResponsePostprocessor | None = None,
        adapter_id: str | None = None,
        context_registry: ContextRegistry | None = None,
        value_system: ValueSystem | None = None,
        belief_system: BeliefSystem | None = None,
        experience_store: ExperienceStore | None = None,
        motivation_system: MotivationSystem | None = None,
        goal_system: GoalSystem | None = None,
        commitment_system: CommitmentSystem | None = None,
        attention_system: AttentionSystem | None = None,
    ) -> None:
        from hiori.memory.working_memory_resolver import MemoryWorkingMemoryResolver

        self.settings = settings
        self.provider = provider
        self.memory_system = memory_system
        self.experience_store = experience_store or ExperienceStore.from_memory_root(
            memory_system.settings.memory.persist_directory
        )
        self._runtime: object | None = None
        self._motivation_source_owner: _MotivationSourceOwner | None = None
        self._goal_source_owner: _GoalSourceOwner | None = None
        self._commitment_source_owner: _CommitmentSourceOwner | None = None
        self._plan_preview_owner: _PlanPreviewOwner | None = None
        self.working_memory_resolver = MemoryWorkingMemoryResolver(memory_system)
        self.session_state = session_state or SessionState()
        # #417: always present so a V11 snapshot can be restored; it only adds,
        # recalls or forgets when enabled (wired into Chat in PR-C).
        trace_settings = settings.conversation_trace
        self.conversation_trace = ConversationTrace(
            TraceParameters.from_settings(trace_settings),
            enabled=trace_settings.enabled,
        )
        self._trace_defects_logged: set[str] = set()
        # #489/#488: created lazily on the first recorded turn, and only when recall_ledger.enabled.
        self._recall_ledger: RecallLedger | None = None
        self._recall_ledger_failures = 0  # consecutive failed constructions (bounded backoff; gives up after 20 failures for this process)
        self._recall_ledger_retry_turn = 0  # the turn counter at which the next construction attempt is allowed
        self._recall_ledger_turns = 0
        self._recall_ledger_last_error: str | None = None
        # Reasons for which a non-legacy prompt_composition mode already fell back (warn once).
        self._composition_fallbacks_logged: set[str] = set()
        self._kept_page: KeptPage | None = None  # read_url, read_file: in memory only, never part of a snapshot
        self.working_memory = (
            working_memory
            if working_memory is not None
            else WorkingMemory(
                item_capacity=settings.working_memory.item_capacity,
                projection_max_bytes=settings.working_memory.projection_max_bytes,
            )
        )
        self.surprisal_calculator = SurprisalCalculator(provider)
        self.appraiser = CognitiveAppraiser()
        self.primary_model_key = model_key(
            settings.model.provider, settings.model.primary_id
        )
        approved_keys = tuple(
            sorted(
                {
                    self.primary_model_key,
                    model_key(settings.model.provider, settings.model.fallback_id),
                }
            )
        )
        restorable_keys = tuple(
            sorted(
                {
                    *model_key_aliases(settings.model.provider, settings.model.primary_id),
                    *model_key_aliases(settings.model.provider, settings.model.fallback_id),
                }
            )
        )
        if loss_calibration is None:
            self.loss_calibration = LossCalibration(
                approved_keys,
                initial_baseline=settings.emotion.baseline_surprisal,
                initial_scale=settings.appraisal.initial_loss_scale,
                minimum_scale=settings.appraisal.minimum_loss_scale,
                restorable_keys=restorable_keys,
            )
        else:
            if not isinstance(loss_calibration, LossCalibration):
                raise TypeError("loss_calibration must be LossCalibration")
            if loss_calibration.approved_keys != approved_keys:
                raise ValueError("loss_calibration approved keys do not match settings")
            self.loss_calibration = loss_calibration
        self.emotion_engine = emotion_engine or EmotionEngineAllostasis(
            EmotionState(optimal_loss=settings.emotion.baseline_surprisal),
            adaptation_rate=settings.emotion.decay_rate,
            appraisal_response_rate=settings.emotion.appraisal_response_rate,
            resting_valence=settings.emotion.resting_valence,
            resting_arousal=settings.emotion.resting_arousal,
            valence_recovery_rate=settings.emotion.valence_recovery_rate,
            arousal_recovery_rate=settings.emotion.arousal_recovery_rate,
        )
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.agent = agent or ConsciousAgent(provider)
        self.postprocessor = postprocessor or ResponsePostprocessor()
        self.adapter_id = adapter_id
        self.context_registry = (
            context_registry if context_registry is not None else ContextRegistry()
        )
        configured_seeds = tuple(
            seed.to_declaration() for seed in settings.values.seeds
        )
        configured_conflicts = tuple(
            ValueConflictDefinition(
                left_value_id=conflict.left_value_id,
                right_value_id=conflict.right_value_id,
            )
            for conflict in settings.values.conflicts
        )
        if value_system is None:
            authority = ValueSystem.from_seed_declarations(
                configured_seeds, configured_conflicts
            )
        else:
            if not isinstance(value_system, ValueSystem):
                raise TypeError("value_system must be ValueSystem")
            authority = ValueSystem.restore_snapshot(value_system.snapshot())
        self._value_system = authority
        if belief_system is None:
            belief_authority = BeliefSystem(event_provider=self._current_belief_event)
        else:
            if not isinstance(belief_system, BeliefSystem):
                raise TypeError("belief_system must be BeliefSystem")
            belief_authority = BeliefSystem.restore_snapshot(
                belief_system.snapshot(), event_provider=self._current_belief_event
            )
        self._belief_system = belief_authority
        if motivation_system is None:
            motivation_authority = MotivationSystem()
        else:
            if not isinstance(motivation_system, MotivationSystem):
                raise TypeError("motivation_system must be MotivationSystem")
            motivation_authority = MotivationSystem()
            motivation_authority.restore_motivation_state(motivation_system.snapshot())
        self._motivation_system = motivation_authority
        if goal_system is None:
            goal_authority = GoalSystem()
        else:
            if not isinstance(goal_system, GoalSystem):
                raise TypeError("goal_system must be GoalSystem")
            goal_authority = GoalSystem()
            goal_authority.restore_goal_state(goal_system.snapshot())
        self._goal_system = goal_authority
        if commitment_system is None:
            commitment_authority = CommitmentSystem()
        else:
            if not isinstance(commitment_system, CommitmentSystem):
                raise TypeError("commitment_system must be CommitmentSystem")
            commitment_authority = CommitmentSystem()
            commitment_authority.restore_commitment_state(commitment_system.snapshot())
        self._commitment_system = commitment_authority
        if attention_system is None:
            attention_authority = AttentionSystem()
        else:
            if type(attention_system) is not AttentionSystem:
                raise TypeError("attention_system must be AttentionSystem")
            attention_authority = AttentionSystem(attention_system.snapshot())
        self._attention_system = attention_authority
        self._attention_state_port = AttentionStatePort(attention_authority)
        self._r15_state_port: R15StatePort | None = None
        self._agent_state_ports = _AgentStatePorts(
            self,
            self,
            self,
            self._attention_state_port,
        )
        initial_r13_state = R13StateSnapshot(
            schema_version=R13_CODEC_SCHEMA_VERSION,
            motivation=R13GraphSnapshot.capture(self._motivation_system.snapshot()),
            goal=R13GraphSnapshot.capture(self._goal_system.snapshot()),
            commitment=R13GraphSnapshot.capture(self._commitment_system.snapshot()),
        )
        self._committed_read_views = self._prepare_committed_attention_read_views(
            authority.snapshot(),
            belief_authority.snapshot(),
            initial_r13_state,
            attention_authority.snapshot(),
            retain_selection=False,
        )

    @property
    def agent_state_ports(self) -> _AgentStatePorts:
        """Expose the exact state-port topology consumed by AgentState only."""

        return self._agent_state_ports

    def _enable_r15_state_port(self) -> R15StatePort:
        """Attach the unique R15 U2/U3/U4 technical port at startup only.

        This is NOT a new public Model/Operator setter or API. Older direct
        MainLoop instances without this port continue emitting V9 state.
        """
        # Import lazily: Memory participants load the runtime package while
        # the hiori.memory module is only partially initialized.
        from hiori.r15.state_port import R15StatePort

        if self._r15_state_port is not None:
            return self._r15_state_port
        port = R15StatePort(self.context_registry, self.emotion_engine)
        self._r15_state_port = port
        self._agent_state_ports = replace(self._agent_state_ports, r15_state_port=port)
        return port

    @property
    def value_system(self) -> ValueSystem:
        """Return a detached read-only-by-convention Value projection."""

        return ValueSystem.restore_snapshot(self._committed_read_views.value_snapshot)

    @property
    def _committed_value_snapshot(self) -> ValueSystemSnapshot:
        """Compatibility read for event validation from the shared bundle."""

        return self._committed_read_views.value_snapshot

    @property
    def _committed_belief_snapshot(self) -> BeliefSystemSnapshot:
        """Compatibility read for event validation from the shared bundle."""

        return self._committed_read_views.belief_snapshot

    @property
    def _committed_r13_bundle(self) -> _CommittedR13Bundle:
        """Compatibility read from the shared ordinary-view bundle."""

        return self._committed_read_views.r13_bundle

    def _value_system_for_state(self) -> ValueSystem:
        """Return the internal Value authority to AgentState only."""

        return self._value_system

    def _replace_value_system_for_state(self, value_system: ValueSystem) -> None:
        if not isinstance(value_system, ValueSystem):
            raise TypeError("value_system must be ValueSystem")
        self._value_system = value_system

    def _publish_committed_value_view(self) -> None:
        """Publish the Value state after the runtime commit protocol succeeds."""

        snapshot = self._value_system.snapshot()
        current = self._committed_read_views
        self._committed_read_views = _CommittedReadViews(
            snapshot,
            current.belief_snapshot,
            current.r13_bundle,
            current.attention_view,
        )

    def _committed_read_view_checkpoint(self) -> _CommittedReadViews:
        """Return the opaque last-published handle for trusted server recovery."""

        return self._committed_read_views

    @property
    def belief_system(self) -> BeliefSystem:
        """Return a detached read-only-by-convention Belief projection."""

        return BeliefSystem.restore_snapshot(self._committed_read_views.belief_snapshot)

    def export_belief_state(self) -> BeliefSystemSnapshot:
        """Export an immutable Belief snapshot for AgentState capture."""

        return self._belief_system.snapshot()

    def restore_belief_state(self, snapshot: BeliefSystemSnapshot) -> None:
        """Replace Belief authority through the explicit AgentState port."""

        if not isinstance(snapshot, BeliefSystemSnapshot):
            raise TypeError("snapshot must be BeliefSystemSnapshot")
        restored = BeliefSystem.restore_snapshot(
            snapshot, event_provider=self._current_belief_event
        )
        self._belief_system = restored

    def _current_belief_event(self) -> object | None:
        runtime = self._runtime
        if not isinstance(runtime, AgentRuntime):
            return None
        return runtime.current_event()

    def _publish_committed_belief_view(self) -> None:
        """Publish Belief state after the runtime commit protocol succeeds."""

        snapshot = self._belief_system.snapshot()
        current = self._committed_read_views
        self._committed_read_views = _CommittedReadViews(
            current.value_snapshot,
            snapshot,
            current.r13_bundle,
            current.attention_view,
        )

    def export_motivation_state(self) -> MotivationSystemSnapshot:
        """Export a complete immutable Motivation snapshot for AgentState."""

        return self._motivation_system.snapshot()

    def restore_motivation_state(self, snapshot: MotivationSystemSnapshot) -> None:
        """Replace only Motivation authority through the AgentState port."""

        self._motivation_system.restore_motivation_state(snapshot)

    def _bind_motivation_source_owner(self, owner: _MotivationSourceOwner) -> None:
        from hiori.r16.source_owner import _MotivationSourceOwner

        if type(owner) is not _MotivationSourceOwner or owner._loop is not self:
            raise RuntimeError("invalid Motivation source owner")
        if self._motivation_source_owner is not None:
            raise RuntimeError("Motivation source owner is already bound")
        self._motivation_source_owner = owner

    def _apply_motivation_source(
        self, owner: _MotivationSourceOwner, nonce: object
    ) -> str:
        """Worker-only mutation from the bound presenter, never caller evidence.

        The existing R13 policy may retain a first-threshold proposal witness;
        this method never presents it to GoalSystem or CommitmentSystem.
        """
        if (
            self._motivation_source_owner is None
            or owner is not self._motivation_source_owner
        ):
            raise RuntimeError("unbound Motivation source presenter")
        # R13 MainLoop deliberately owns no producer calls: only the verified
        # R16 source owner may present and apply previously committed evidence.
        return owner._apply_verified_source(self, nonce)

    def _bind_goal_source_owner(self, owner: _GoalSourceOwner) -> None:
        from hiori.r16.goal_owner import _GoalSourceOwner

        if type(owner) is not _GoalSourceOwner or owner._loop is not self:
            raise RuntimeError("invalid Goal Source owner")
        if self._goal_source_owner is not None:
            raise RuntimeError("Goal Source owner already bound")
        self._goal_source_owner = owner

    def _propose_goal_source(
        self, owner: _GoalSourceOwner, nonce: object
    ) -> R16OwnerOutcome:
        if owner is not self._goal_source_owner or owner is None:
            raise RuntimeError("unbound Goal proposal owner")
        return owner._propose(self, nonce)

    def _propose_self_goal_source(
        self, owner: _GoalSourceOwner, nonce: object
    ) -> R16OwnerOutcome:
        """IP-11 (#379): the subject's own Goal proposal event."""
        if owner is not self._goal_source_owner or owner is None:
            raise RuntimeError("unbound self-Goal proposal owner")
        return owner._propose_self(self, nonce)

    def _review_goal_source(
        self, owner: _GoalSourceOwner, nonce: object
    ) -> R16OwnerOutcome:
        if owner is not self._goal_source_owner or owner is None:
            raise RuntimeError("unbound Goal review owner")
        return owner._review(self, nonce)

    def export_goal_state(self) -> GoalSystemSnapshot:
        """Export a complete immutable Goal snapshot for AgentState."""

        return self._goal_system.snapshot()

    def restore_goal_state(self, snapshot: GoalSystemSnapshot) -> None:
        """Replace only Goal authority through the AgentState port."""

        self._goal_system.restore_goal_state(snapshot)

    def _bind_commitment_source_owner(self, owner: _CommitmentSourceOwner) -> None:
        from hiori.r16.commitment_owner import _CommitmentSourceOwner

        if type(owner) is not _CommitmentSourceOwner or owner._loop is not self:
            raise RuntimeError("invalid Commitment Source owner")
        if self._commitment_source_owner is not None:
            raise RuntimeError("Commitment Source owner already bound")
        self._commitment_source_owner = owner

    def _propose_commitment_source(
        self, owner: _CommitmentSourceOwner, nonce: object
    ) -> R16OwnerOutcome:
        if owner is not self._commitment_source_owner or owner is None:
            raise RuntimeError("unbound Commitment proposal owner")
        return owner._propose(self, nonce)

    def _review_commitment_source(
        self, owner: _CommitmentSourceOwner, nonce: object
    ) -> R16OwnerOutcome:
        if owner is not self._commitment_source_owner or owner is None:
            raise RuntimeError("unbound Commitment acceptance owner")
        return owner._review(self, nonce)

    def _bind_plan_preview_owner(self, owner: _PlanPreviewOwner) -> None:
        from hiori.r16.plan_preview import _PlanPreviewOwner

        if type(owner) is not _PlanPreviewOwner or owner._loop is not self:
            raise RuntimeError("invalid Plan Preview owner")
        if self._plan_preview_owner is not None:
            raise RuntimeError("Plan Preview owner already bound")
        self._plan_preview_owner = owner

    def _review_plan_preview(
        self, owner: _PlanPreviewOwner, nonce: object
    ) -> object:
        if owner is not self._plan_preview_owner or owner is None:
            raise RuntimeError("unbound Plan Preview owner")
        return owner._preview(self, nonce)

    def export_commitment_state(self) -> CommitmentSystemSnapshot:
        """Export a complete immutable Commitment snapshot for AgentState."""

        return self._commitment_system.snapshot()

    def restore_commitment_state(self, snapshot: CommitmentSystemSnapshot) -> None:
        """Replace only Commitment authority through the AgentState port."""

        self._commitment_system.restore_commitment_state(snapshot)

    def r13_view(self) -> R13PromptView:
        """Return the one atomically committed immutable R13 prompt view."""

        return self._committed_read_views.r13_bundle.view

    def attention_view(self) -> AttentionSelectedView:
        """Return a detached copy of only the last committed Attention metadata."""

        return _validated_attention_view(self._committed_read_views.attention_view)

    @staticmethod
    def _prepare_committed_r13_view(
        r13_state: R13StateSnapshot,
    ) -> _CommittedR13Bundle:
        """Decode, validate, and project R13 without changing runtime state."""

        if type(r13_state) is not R13StateSnapshot:
            raise TypeError("r13_state must be an exact R13StateSnapshot")
        validated = R13StateSnapshot(
            schema_version=r13_state.schema_version,
            motivation=R13GraphSnapshot.model_validate(
                r13_state.motivation.model_dump(mode="python")
            ),
            goal=R13GraphSnapshot.model_validate(
                r13_state.goal.model_dump(mode="python")
            ),
            commitment=R13GraphSnapshot.model_validate(
                r13_state.commitment.model_dump(mode="python")
            ),
        )
        motivation_state = validated.motivation.restore()
        goal_state = validated.goal.restore()
        commitment_state = validated.commitment.restore()
        if type(motivation_state) is not MotivationSystemSnapshot:
            raise ValueError("R13 motivation graph has an invalid root type")
        if type(goal_state) is not GoalSystemSnapshot:
            raise ValueError("R13 goal graph has an invalid root type")
        if type(commitment_state) is not CommitmentSystemSnapshot:
            raise ValueError("R13 commitment graph has an invalid root type")
        view = R13PromptView.from_snapshots(
            motivation_state, goal_state, commitment_state
        )
        return _CommittedR13Bundle(
            motivation_state,
            goal_state,
            commitment_state,
            view,
        )

    def _publish_committed_r13_view(self, bundle: _CommittedR13Bundle) -> None:
        """Publish R13 while preserving Value/Belief views for compatibility."""

        current = self._committed_read_views
        self._committed_read_views = _CommittedReadViews(
            current.value_snapshot,
            current.belief_snapshot,
            bundle,
            current.attention_view,
        )

    def _prepare_committed_read_views(
        self,
        value_snapshot: ValueSystemSnapshot,
        belief_snapshot: BeliefSystemSnapshot,
        r13_state: R13StateSnapshot,
    ) -> _CommittedReadViews:
        """Validate every ordinary read projection before atomic publication."""

        (
            validated_value_snapshot,
            validated_belief_snapshot,
            r13_bundle,
        ) = self._prepare_committed_domain_read_views(
            value_snapshot,
            belief_snapshot,
            r13_state,
        )
        current = getattr(self, "_committed_read_views", None)
        attention_view = (
            self._attention_system.selected_view()
            if current is None
            else current.attention_view
        )
        return _CommittedReadViews(
            validated_value_snapshot,
            validated_belief_snapshot,
            r13_bundle,
            _validated_attention_view(attention_view),
        )

    def _prepare_committed_domain_read_views(
        self,
        value_snapshot: ValueSystemSnapshot,
        belief_snapshot: BeliefSystemSnapshot,
        r13_state: R13StateSnapshot,
    ) -> tuple[ValueSystemSnapshot, BeliefSystemSnapshot, _CommittedR13Bundle]:
        """Stage the existing Value, Belief, and R13 roots without side reads."""

        if type(value_snapshot) is not ValueSystemSnapshot:
            raise TypeError("value_snapshot must be an exact ValueSystemSnapshot")
        if type(belief_snapshot) is not BeliefSystemSnapshot:
            raise TypeError("belief_snapshot must be an exact BeliefSystemSnapshot")
        validated_value_snapshot = ValueSystem.restore_snapshot(
            value_snapshot
        ).snapshot()
        validated_belief_snapshot = BeliefSystem.restore_snapshot(
            belief_snapshot
        ).snapshot()
        r13_bundle = self._prepare_committed_r13_view(r13_state)
        return (
            validated_value_snapshot,
            validated_belief_snapshot,
            r13_bundle,
        )

    def _prepare_committed_attention_read_views(
        self,
        value_snapshot: ValueSystemSnapshot,
        belief_snapshot: BeliefSystemSnapshot,
        r13_state: R13StateSnapshot,
        attention_state: AttentionContinuity,
        *,
        retain_selection: bool = False,
    ) -> _CommittedReadViews:
        """Stage all committed read projections for one explicit Attention root."""

        if type(retain_selection) is not bool:
            raise TypeError("retain_selection must be an exact bool")
        validated_attention = validated_attention_continuity(attention_state)
        (
            validated_value_snapshot,
            validated_belief_snapshot,
            r13_bundle,
        ) = self._prepare_committed_domain_read_views(
            value_snapshot,
            belief_snapshot,
            r13_state,
        )
        if retain_selection:
            selected_view = self._attention_system.selected_view()
            if not _attention_view_matches_state(selected_view, validated_attention):
                raise ValueError(
                    "live Attention selection does not match the committed root"
                )
        else:
            # Restore/constructor staging must use the supplied target root, not
            # speculative metadata belonging to the current live owner.
            selected_view = AttentionSystem(validated_attention).selected_view()
        return _CommittedReadViews(
            validated_value_snapshot,
            validated_belief_snapshot,
            r13_bundle,
            _validated_attention_view(selected_view),
        )

    def _publish_committed_read_views(self, bundle: _CommittedReadViews) -> None:
        """Publish all ordinary domain reads with one non-fallible ref swap."""

        self._committed_read_views = bundle

    def _validate_belief_event_commit(self, event: AgentEvent) -> None:
        """Require every newly published Belief revision to bind this event."""

        if event.processing_sequence is None or event.processing_sequence <= 0:
            raise BeliefDomainError("Belief commit event has no processing sequence")
        self._belief_system.validate()
        current = self._belief_system.snapshot()
        previous = self._committed_belief_snapshot
        if current == previous:
            return
        previous_records = {record.belief_id: record for record in previous.records}
        current_records = {record.belief_id: record for record in current.records}
        if set(previous_records) - set(current_records):
            raise BeliefDomainError("Belief authority removed a committed record")

        for belief_id, record in current_records.items():
            prior = previous_records.get(belief_id)
            if prior == record:
                continue
            prior_digests = (
                {revision.record_digest for revision in prior.revision_history}
                if prior is not None
                else set()
            )
            new_revisions = tuple(
                revision
                for revision in record.revision_history
                if revision.record_digest not in prior_digests
            )
            if not new_revisions:
                raise BeliefDomainError("Belief change has no committing revision")
            for revision in new_revisions:
                if (
                    revision.event_id != event.event_id
                    or revision.event_sequence != event.processing_sequence
                ):
                    raise BeliefDomainError(
                        "Belief revision is not bound to the committing event"
                    )

    def _validate_value_event_commit(self, event: AgentEvent) -> None:
        """Require newly introduced Value history to name the committing event."""

        self._value_system.validate()
        current = self._value_system.snapshot()
        previous = self._committed_value_snapshot
        if current == previous:
            return
        if current.conflicts != previous.conflicts:
            raise ValueDomainError("Value conflicts changed outside their authority")
        previous_values = {value.value_id: value for value in previous.values}
        current_values = {value.value_id: value for value in current.values}
        previous_histories = {
            history.value_id: history for history in previous.histories
        }
        current_histories = {history.value_id: history for history in current.histories}
        previous_ledgers = dict(previous.evidence_ledgers)
        current_ledgers = dict(current.evidence_ledgers)
        previous_ledger_digests = dict(previous.evidence_ledger_digests)
        current_ledger_digests = dict(current.evidence_ledger_digests)
        if not (
            set(current_values)
            == set(current_histories)
            == set(current_ledgers)
            == set(current_ledger_digests)
        ):
            raise ValueDomainError("Value authority keys are inconsistent at commit")
        if set(previous_values) - set(current_values):
            raise ValueDomainError("Value state was removed outside its authority")

        for value_id, value in current_values.items():
            previous_value = previous_values.get(value_id)
            previous_history = previous_histories.get(value_id)
            current_history = current_histories.get(value_id)
            if current_history is None:
                raise ValueDomainError("Value history is missing at commit")
            prior_record_digests = (
                {record.record_digest for record in previous_history.records}
                if previous_history is not None
                else set()
            )
            new_records = tuple(
                record
                for record in current_history.records
                if record.record_digest not in prior_record_digests
            )
            changed = (
                previous_value != value
                or previous_history != current_history
                or previous_ledgers.get(value_id) != current_ledgers.get(value_id)
                or previous_ledger_digests.get(value_id)
                != current_ledger_digests.get(value_id)
            )
            if not changed:
                continue
            if not new_records:
                raise ValueDomainError("Value change has no committing revision")
            for record in new_records:
                expected_source = {
                    ValueRevisionOperation.ADMISSION: AgentEventSource.API_VALUES_SEED_ADOPT,
                    ValueRevisionOperation.FREEZE: AgentEventSource.API_VALUES_FREEZE,
                    ValueRevisionOperation.UNFREEZE: AgentEventSource.API_VALUES_UNFREEZE,
                    ValueRevisionOperation.ORIGIN_REVIEW: AgentEventSource.API_VALUES_ORIGIN_REVIEW,
                    ValueRevisionOperation.ROLLBACK: AgentEventSource.API_VALUES_ROLLBACK,
                }.get(record.operation)
                if (
                    event.event_type is not AgentEventType.VALUE_GOVERNANCE
                    or expected_source is None
                    or event.source is not expected_source
                ):
                    raise ValueDomainError(
                        "Value revision is not authorized by a governance event"
                    )
                governance_origin_id = IdentityOrigin(
                    OriginActor.OPERATOR,
                    OriginInputKind.CONSTRAINT,
                    ValueAdmissionStatus.PENDING,
                    source_ref=event.source.value,
                    event_id=event.event_id,
                    event_sequence=event.processing_sequence,
                ).origin_id
                if record.origin_id != governance_origin_id:
                    raise ValueDomainError(
                        "Value revision origin is not bound to governance provenance"
                    )
                if (
                    record.event_id != event.event_id
                    or record.event_sequence != event.processing_sequence
                ):
                    raise ValueDomainError(
                        "Value revision is not bound to the committing event"
                    )

    def bind_runtime(self, runtime: object) -> None:
        """Bind the one application runtime allowed to govern this authority."""

        if self._runtime is not None and self._runtime is not runtime:
            raise RuntimeError("HioriMainLoop is already bound to another runtime")
        self._runtime = runtime

    def _validated_chat_event(self, *, capture_debug: bool) -> AgentEvent | None:
        """Validate the chat method against the active runtime event, when bound."""

        if self._runtime is None:
            return None
        if not isinstance(self._runtime, AgentRuntime):
            raise RuntimeError("chat runtime binding is invalid")
        event = self._runtime.current_event()
        if event is None:
            raise RuntimeError("chat requires the active runtime event")
        expected_type = (
            AgentEventType.DEBUG_CHAT if capture_debug else AgentEventType.CHAT
        )
        expected_source = (
            AgentEventSource.API_CHAT_DEBUG
            if capture_debug
            else AgentEventSource.API_CHAT
        )
        if event.event_type is not expected_type or event.source is not expected_source:
            raise RuntimeError("chat method does not match the active runtime event")
        if event.processing_sequence is None or event.processing_sequence <= 0:
            raise RuntimeError("chat event has no processing sequence")
        return event

    def _governance_context(
        self, runtime: AgentRuntime, expected_source: AgentEventSource
    ) -> tuple[ValueMutationEvidence, IdentityOrigin]:
        if not isinstance(runtime, AgentRuntime):
            raise TypeError("governance runtime must be an AgentRuntime")
        if self._runtime is not runtime:
            raise ValueDomainError(
                "governance runtime is not the bound application runtime"
            )
        event = runtime.current_event()
        if event is None:
            raise ValueDomainError("Value governance requires the active runtime event")
        if event.event_type is not AgentEventType.VALUE_GOVERNANCE:
            raise ValueDomainError("Value governance requires a governance event")
        if event.source is not expected_source:
            raise ValueDomainError("Value governance source is not authorized")
        if event.processing_sequence is None:
            raise ValueDomainError("Value governance event has no processing sequence")
        evidence = ValueMutationEvidence(
            event_id=event.event_id,
            event_sequence=event.processing_sequence,
            recorded_at=event.requested_at,
        )
        origin = IdentityOrigin(
            OriginActor.OPERATOR,
            OriginInputKind.CONSTRAINT,
            ValueAdmissionStatus.PENDING,
            source_ref=event.source.value,
            event_id=event.event_id,
            event_sequence=event.processing_sequence,
            confidence=1.0,
        )
        return evidence, origin

    def freeze_value(self, runtime: AgentRuntime, value_id: str) -> ValueMutationResult:
        evidence, origin = self._governance_context(
            runtime, AgentEventSource.API_VALUES_FREEZE
        )
        return self._value_system.freeze(value_id, evidence, governance_origin=origin)

    def unfreeze_value(
        self, runtime: AgentRuntime, value_id: str
    ) -> ValueMutationResult:
        evidence, origin = self._governance_context(
            runtime, AgentEventSource.API_VALUES_UNFREEZE
        )
        return self._value_system.unfreeze(value_id, evidence, governance_origin=origin)

    def rollback_value(
        self, runtime: AgentRuntime, value_id: str, target_revision: int
    ) -> ValueMutationResult:
        evidence, origin = self._governance_context(
            runtime, AgentEventSource.API_VALUES_ROLLBACK
        )
        return self._value_system.rollback(
            value_id,
            target_revision,
            evidence,
            governance_origin=origin,
        )

    def adopt_configured_value_seed(
        self, runtime: AgentRuntime, value_id: str
    ) -> ValueMutationResult:
        evidence, origin = self._governance_context(
            runtime, AgentEventSource.API_VALUES_SEED_ADOPT
        )
        for configured_seed in self.settings.values.seeds:
            if configured_seed.value_id == value_id:
                return self._value_system.adopt_seed(
                    configured_seed.to_declaration(),
                    evidence,
                    governance_origin=origin,
                )
        raise ValueNotFound("configured Value seed not found")

    def review_value_origin(
        self,
        runtime: AgentRuntime,
        value_id: str,
        decision: ValueOriginReviewDecision,
    ) -> ValueMutationResult:
        evidence, origin = self._governance_context(
            runtime, AgentEventSource.API_VALUES_ORIGIN_REVIEW
        )
        return self._value_system.review_origin(
            value_id,
            decision,
            evidence,
            governance_origin=origin,
        )

    def chat(
        self,
        user_input: str,
        selectors: ChatContextSelectors | None = None,
        file: FileText | None = None,
    ) -> CoordinatedResult[ChatResult]:
        """Compute one live turn inside the serialized AgentRuntime handler.

        ``file``: what the owner gave with it (``read_file``); ``user_input`` then starts with its mark and is stored like that.
        """

        return self._chat_plan(
            user_input,
            capture_debug=False,
            selectors=selectors,
            file=file,
        )

    def _chat_plan(
        self,
        user_input: str,
        *,
        capture_debug: bool,
        selectors: ChatContextSelectors | None,
        file: FileText | None = None,
    ) -> CoordinatedResult[ChatResult]:
        computed = self._run_chat(
            user_input,
            capture_debug=capture_debug,
            selectors=selectors,
            context_registry=self.context_registry,
            working_memory=self.working_memory,
            emotion_engine=self.emotion_engine,
            file=file,
        )
        return CoordinatedResult(
            TransactionBoundValue(
                lambda transaction_id: self._chat_result(computed, transaction_id)
            ),
            self._participants(computed),
        )

    def chat_debug(
        self,
        user_input: str,
        selectors: ChatContextSelectors | None = None,
    ) -> CoordinatedResult[tuple[ChatResult, DebugChatTrace]]:
        """Compute one live debug turn inside the serialized AgentRuntime handler."""

        return self._debug_chat_plan(
            user_input,
            selectors=selectors,
        )

    def emotion_tick(self) -> None:
        """Advance idle emotion state inside the serialized runtime handler."""

        self.emotion_engine.advance_to()
        return None

    def _debug_chat_plan(
        self,
        user_input: str,
        *,
        selectors: ChatContextSelectors | None,
    ) -> CoordinatedResult[tuple[ChatResult, DebugChatTrace]]:
        computed = self._run_chat(
            user_input,
            capture_debug=True,
            selectors=selectors,
            context_registry=self.context_registry,
            working_memory=self.working_memory,
            emotion_engine=self.emotion_engine,
        )
        if computed.trace is None:  # pragma: no cover - internal invariant
            raise RuntimeError("Debug trace was not captured")
        trace = computed.trace
        return CoordinatedResult(
            TransactionBoundValue(
                lambda transaction_id: (
                    self._chat_result(computed, transaction_id),
                    trace,
                )
            ),
            self._participants(computed),
        )

    def _run_chat(
        self,
        user_input: str,
        *,
        capture_debug: bool,
        selectors: ChatContextSelectors | None,
        context_registry: ContextRegistry,
        working_memory: WorkingMemory,
        emotion_engine: EmotionEngineAllostasis,
        file: FileText | None = None,
    ) -> _ComputedChat:
        from hiori.memory.episodic_participant import (
            EpisodicWrite,
            MemoryEpisodicParticipant,
            episodic_episode_id,
        )
        from hiori.memory.experience_participant import (
            ExperienceCreateIntent,
            MemoryExperienceParticipant,
            experience_id_for_event,
        )

        event = self._validated_chat_event(capture_debug=capture_debug)
        pre_context_state = context_registry.state
        current_context = resolve_chat_context(context_registry, selectors)
        provenance = (
            current_context.context_id,
            current_context.source_channel,
            current_context.source_session_id,
        )
        context_view = ContextPromptView.from_frame(current_context)
        value_view = self.value_system.prompt_view(current_context.context_id)
        participant_turn = is_participant_turn(current_context)
        if participant_turn:
            # A Value HIORI endorsed itself may have come from the owner's conversations.
            value_view = replace(
                value_view,
                entries=tuple(
                    entry
                    for entry in value_view.entries
                    if entry.authority_class is ValueAdmissionStatus.SYSTEM_AUTHORIZED
                ),
            )
        temporal_update = emotion_engine.advance_to()
        measurement = (
            self.surprisal_calculator.measure(
                self.session_state.context_text(),
                user_input,
                model_key=self.primary_model_key,
                calibration=self.loss_calibration,
            )
            if self.settings.emotion.surprise_enabled
            else loss_not_measured(self.primary_model_key)
        )
        appraisal = self.appraiser.appraise(measurement, AppraisalSignals())
        emotion_update = emotion_engine.update_from_appraisal(
            appraisal,
            primary_loss=measurement.raw_loss if measurement.valid else None,
        )
        emotion_state = emotion_update.state
        scoped_interaction = None
        # Prompt privacy must not depend on whether a scoped observation
        # was admitted (cross-Context collisions must also remain private).
        r15_context_safe_chat = (
            not capture_debug
            and event is not None
            and self._r15_state_port is not None
            and context_registry is self.context_registry
            and emotion_engine is self.emotion_engine
        )
        if (
            r15_context_safe_chat
            and event is not None
            and self._r15_state_port is not None
        ):
            scoped_interaction = self._r15_state_port._scoped_interaction_in_chat(
                event,
                pre_context_state,
                current_context,
                emotion_engine,
                emotion_state,
                None if selectors is None else selectors.interlocutor_key,
            )
        select_hits = self.settings.prompt_composition.evidence_selection == "turn_hits"
        history_ids = (
            self._history_to_send(event, current_context) if select_hits else frozenset()
        )
        # What guests said is left out before anything is ranked, so it takes no place in an owner's turn.
        left_out = (
            LeftOut()
            if participant_turn
            else self.memory_system.left_out(owner_conversations(context_registry))
        )
        retrieval_options: dict[str, Any] = {}
        if history_ids:
            retrieval_options["known_episode_ids"] = history_ids
        if left_out:
            retrieval_options["left_out"] = left_out
        memory_context = self.memory_system.retrieve_context(
            user_input if file is None else words_of(user_input), **retrieval_options
        )
        quote_dates = (
            self.settings.prompt_composition.quote_dates
            and self.settings.prompt_composition.mode != "legacy"
            and event is not None
            and not participant_turn
        )
        if quote_dates:
            memory_context = replace(
                memory_context,
                db1_results=newest_gets_a_place(
                    memory_context.db1_results, self.settings.prompt_composition.evidence_top_k
                ),
            )
        working_memory.advance()
        candidates = [
            (WorkingMemorySourceKind.EPISODIC, record.id, rank)
            for rank, record in enumerate(memory_context.db1_results)
        ] + [
            (WorkingMemorySourceKind.SEMANTIC, record.id, rank)
            for rank, record in enumerate(memory_context.db2_results)
        ]
        if left_out:
            make_room(working_memory, [(kind, source_id) for kind, source_id, _rank in candidates], left_out)
        # Admit larger rank numbers first (lower retrieval priority). Equal-rank
        # references use ascending source kind and source ID as the total tie-break.
        for source_kind, source_id, rank in sorted(
            candidates,
            key=lambda candidate: (-candidate[2], candidate[0].value, candidate[1]),
        ):
            working_memory.admit(
                source_kind,
                source_id,
                activation=1.0,
                salience=1.0 / (rank + 1),
            )
        working_memory_view = working_memory.select_contextual(
            OwnerResolver(self.working_memory_resolver, left_out) if left_out else self.working_memory_resolver,
            context_registry,
            current_context.context_id,
        )
        attention_payload = (
            self._refresh_attention_prompt(
                event,
                current_context,
                emotion_state,
                working_memory_view,
                working_memory,
            )
            if event is not None
            else None
        )
        # #500 3b-5: decided per turn, before any history read. None = legacy path.
        composition = self._turn_composition(
            event,
            current_context,
            attention_payload,
            user_input,
        )
        row_limit = (
            self._hit_row_limit(
                attention_payload, composition, working_memory_view, memory_context, history_ids
            )
            if select_hits
            else self._evidence_row_limit(attention_payload, composition)
        )
        if participant_turn:
            row_limit = self._participant_row_limit(
                attention_payload, working_memory_view, current_context
            )
        trace_view = self._conversation_trace_view(
            event,
            current_context,
            capture_debug=capture_debug,
            working_memory_view=working_memory_view,
            attention_payload=attention_payload,
            memory_context=memory_context,
            wm_row_limit=row_limit,
        )
        if trace_view is not None and not self._builder_shows_trace(attention_payload):
            # The injected builder drops the block: nothing was shown, so only
            # double recalls of what Working Memory showed may reinforce.
            trace_view = replace(
                trace_view,
                rendered=RenderedTrace("", (), ()),
                double_recall_ids=trace_view.double_recall_ids & trace_view.in_working_memory_ids,
            )
        prompt_context_view = context_view
        if r15_context_safe_chat:
            # The Context remains authoritative only in R09. These literal
            # categories are not a second Context or an identity projection.
            if current_context.context_type is not ContextType.CONVERSATION:
                raise RuntimeError("unsupported scoped interaction Context type")
            prompt_context_view = ContextPromptView(
                context_id="context.withheld",
                context_type=ContextType.CONVERSATION.value,
                source_channel=(
                    current_context.source_channel
                    if current_context.source_channel in ("chat", "web")
                    else "other"
                ),
                source_session_id=None,
                participant_refs=(),
            )
        sections: PromptSections | None = None
        if composition is not None and trace_view is not None:
            # The exact PromptBuilder with an Attention payload (checked in
            # ``_turn_composition``); ``render()`` is what ``build`` returns.
            sections = self.prompt_builder.build_sections(
                user_input,
                emotion_state,
                working_memory_view,
                prompt_context_view,
                value_view,
                attention_payload=attention_payload,
                conversation_trace_text=trace_view.rendered.text,
            )
            prompt = sections.render()
        elif participant_turn:
            composition = None
            prompt = self._build_participant_prompt(
                user_input,
                emotion_state,
                working_memory_view,
                prompt_context_view,
                value_view,
                attention_payload,
                row_limit,
            )
        else:
            composition = None
            prompt = self._build_prompt(
                user_input,
                emotion_state,
                working_memory_view,
                prompt_context_view,
                value_view,
                attention_payload=attention_payload,
                conversation_trace_text=(
                    trace_view.rendered.text if trace_view is not None else ""
                ),
            )
        # Fixed code text that precedes the built prompt, kept separately so a
        # non-legacy turn can put it in the system message (order: U6b, R15, header).
        r15_prefix = ""
        private_prefix = ""
        if scoped_interaction is not None:
            from hiori.r15.scoped_interaction import neutral_prompt_line

            r15_prefix = neutral_prompt_line(scoped_interaction)
            prompt = r15_prefix + prompt
        # U6b: strictly current, source-qualified *private* interpretation.
        # Only an explicit request about the previous option warrants a
        # response-conditioning hint.  All other Chat/debug paths are unchanged.
        narrative_view = None
        if (
            not capture_debug
            and event is not None
            and self._r15_state_port is not None
            and self._requests_prior_interpretation(user_input)
        ):
            proposed = self._r15_state_port._read_private_narrative_in_chat(
                event, current_context.context_id
            )
            if proposed.qualified:
                narrative_view = proposed
                private_prefix = self._private_interpretation_prefix(
                    proposed.original_referent,
                    proposed.current_referent,
                    proposed.revision,
                    proposed.later_user_reported,
                    proposed.status_class,
                )
                prompt = private_prefix + prompt

        composed_messages: tuple[ChatMessage, ...] | None = None
        composition_report: CompositionReport | None = None
        evidence_numbers: dict[str, int | str | None] | None = None
        shown_file: FileText | None = None
        linked = None if composition is None or capture_debug or file is not None else self._linked_page(user_input)
        kept = (
            None
            if composition is None or capture_debug
            else self._page_still_kept(current_context.context_id, brings_new=linked is not None or file is not None)
        )
        if composition is not None and sections is not None and trace_view is not None:
            # Only the pre-model composition may fall back; the model call is never retried.
            try:
                (
                    composed_messages,
                    composition_report,
                    evidence_numbers,
                    trace_view,
                    shown_file,
                ) = self._compose_chat_messages(
                    composition,
                    sections,
                    trace_view,
                    user_input,
                    system_prefix=private_prefix + r15_prefix,
                    memory_context=memory_context,
                    row_limit=row_limit,
                    said=(
                        self._quote_times(attention_payload, working_memory_view, memory_context, row_limit)
                        if quote_dates
                        else None
                    ),
                    now=event.requested_at if event is not None else None,
                    linked=linked,
                    kept=kept,
                    file=file,
                )
            except (ValueError, TypeError):
                self._warn_composition_fallback(composition.mode, "composition_error")
                composed_messages = None
                composition_report = None
                evidence_numbers = None
                if linked is not None:  # this path does not show the page: never let the reply sound as if it had
                    why = linked[0].reason if isinstance(linked[0], PageRefused) else PageReason.TOO_LONG
                    prompt = not_read(why) + "\n\n" + prompt
        if file is not None and composed_messages is None:  # the same for a file; also a guest's turn, which never shows one
            shown_file = None
            prompt = not_shown() + "\n\n" + prompt
        # #489/#488: what ENTERED the model input, recorded best-effort (OFF by default; never raises).
        self._record_recall_events(
            event,
            current_context,
            capture_debug=capture_debug,
            working_memory_view=working_memory_view,
            attention_payload=attention_payload,
            row_limit=row_limit if composed_messages is not None or participant_turn else None,
            trace_view=trace_view,
            composed_messages=composed_messages,
            composition_report=composition_report,
        )
        if composed_messages is not None:
            raw_response = self.agent.generate_messages(
                [{"role": m.role, "content": m.content} for m in composed_messages]
            )
        else:
            raw_response = self.agent.generate(prompt, user_input=user_input)
        # ``is True``: a provider without the attribute (or a mock) never marks a reply as cut.
        truncated = getattr(getattr(self.agent, "provider", None), "last_generation_truncated", False) is True
        if scoped_interaction is not None:
            if (
                self._r15_state_port is None
                or event is None
                or self._r15_state_port._scoped_interaction_in_chat(
                    event,
                    pre_context_state,
                    current_context,
                    emotion_engine,
                    emotion_state,
                    None if selectors is None else selectors.interlocutor_key,
                )
                != scoped_interaction
            ):
                raise RuntimeError("scoped interaction source changed during Chat")
        # The model may have run while an external Source was retired or the
        # committed WAL changed. Reject *before* creating response participants:
        # no stale source-conditioned words may escape/commit on such a race.
        if narrative_view is not None:
            if (
                self._runtime is None
                or not isinstance(self._runtime, AgentRuntime)
                or self._runtime.current_event() is not event
                or self._r15_state_port is None
                or event is None
                or self._r15_state_port._read_private_narrative_in_chat(
                    event, current_context.context_id
                )
                != narrative_view
            ):
                raise RuntimeError(
                    "private interpretation became unavailable during Chat"
                )
        processed_response = self.postprocessor.process(
            raw_response,
            plain_completion=continues_a_plain_prompt(getattr(self.agent, "provider", None)),
        )
        linking_message = (
            user_input
            if file is not None or (linked is not None and isinstance(linked[0], Page))
            else kept.message
            if kept is not None and self._kept_page is not None and composed_messages is not None
            else None
        )
        if linking_message is not None:
            # Before anything is stored or shown: what is stored and what is shown are the same reply.
            processed_response = replace(
                processed_response,
                visible_response=only_these_links(
                    processed_response.visible_response, [*own_links(linking_message), *own_links(user_input)]
                ),
            )
        if linked is not None and isinstance(linked[0], Page) and self.settings.read_url.keep_turns:
            self._kept_page = KeptPage(linked[0], user_input, current_context.context_id, self._kept_until(linked[0]))
        file_read: FileRead | None = None
        if file is not None:
            LOGGER.info("read_file: %s", "no_room" if shown_file is None else "read")
            file_read = FileRead.of(shown_file, file)
            if composed_messages is not None and self.settings.read_file.keep_turns:
                before = frozenset() if trace_view is None else frozenset(t.item.episode_id for t in trace_view.readable_turns)
                self._kept_page = KeptPage(file, user_input, current_context.context_id, self._kept_until(file), before)
        elif shown_file is not None and kept is not None and len(shown_file.text) < len(kept.page.text):
            file_read = FileRead.of(shown_file, shown_file)
        memory_participant = MemoryEpisodicParticipant(
            self.memory_system,
            EpisodicWrite(
                user_input=user_input,
                response=processed_response.visible_response,
                loss=measurement.raw_loss,
                emotion_valence=emotion_state.valence,
                emotion_arousal=emotion_state.arousal,
                record_type=MemoryRecordType.EPISODIC_LOG,
                created_at=datetime.now(UTC).isoformat(),
                context_id=provenance[0],
                source_channel=provenance[1],
                source_session_id=provenance[2],
                schema_version=3,
            ),
        )
        experience_participant: MemoryExperienceParticipant | None = None
        if not capture_debug and event is not None:
            event_sequence = event.processing_sequence
            if event_sequence is None:  # pragma: no cover - validated above
                raise RuntimeError("chat event has no processing sequence")
            transaction_id = TransactionCoordinator.derive_transaction_id(
                event, TransactionKind.EVENT_MUTATION
            )
            measurement_evidence = ExperienceMeasurementEvidence.from_measurement(
                measurement
            )
            appraisal_evidence = ExperienceAppraisalEvidence.from_result(appraisal)
            pre_appraisal_emotion = ExperienceEmotionProjection.from_state(
                temporal_update.state
            )
            post_appraisal_emotion = ExperienceEmotionProjection.from_state(
                emotion_update.state
            )
            emotion_contributions = ExperienceEmotionContributions.from_update(
                emotion_update
            )
            temporal_reasons = tuple(
                ExperienceEmotionUpdateReasonCode(reason.value)
                for reason in temporal_update.reasons
            )
            emotion_reasons = tuple(
                ExperienceEmotionUpdateReasonCode(reason.value)
                for reason in emotion_update.reasons
            )
            experience_record = ExperienceRecord(
                experience_id=experience_id_for_event(event.event_id, event_sequence),
                revision=0,
                lifecycle=ExperienceLifecycle.ACTIVE,
                source_event_id=event.event_id,
                source_event_sequence=event_sequence,
                source_episode_id=episodic_episode_id(
                    transaction_id,
                    memory_participant.participant_id,
                    memory_participant.operation_digest,
                ),
                context_id=provenance[0],
                measurement=measurement_evidence,
                appraisal=appraisal_evidence,
                pre_appraisal_emotion=pre_appraisal_emotion,
                temporal_update_reasons=temporal_reasons,
                post_appraisal_emotion=post_appraisal_emotion,
                emotion_contributions=emotion_contributions,
                emotion_update_reasons=emotion_reasons,
                subjective_salience=calculate_subjective_salience(
                    measurement_evidence,
                    pre_appraisal_emotion,
                    post_appraisal_emotion,
                ),
                created_at=event.requested_at,
                revision_history=(
                    ExperienceRevisionRecord(
                        experience_id=experience_id_for_event(
                            event.event_id, event_sequence
                        ),
                        revision=0,
                        operation=ExperienceRevisionOperation.CREATE,
                        reason=ExperienceRevisionReason.CREATION,
                        created_at=event.requested_at,
                        event_id=event.event_id,
                        event_sequence=event_sequence,
                        evidence_refs=(event.event_id,),
                    ),
                ),
            )
            experience_participant = MemoryExperienceParticipant(
                self.memory_system,
                self.experience_store,
                ExperienceCreateIntent(
                    experience_record,
                    memory_participant.operation_digest,
                ),
            )
            if trace_view is not None:
                # In the handler, before commit: a failure restores the
                # committed trace with the rest of AgentState (D1 §4).
                self.conversation_trace.reinforce(
                    trace_view.context_id,
                    trace_view.now,
                    turn_sequence=event_sequence,
                    shown_episode_ids=trace_view.rendered.shown_episode_ids,
                    double_recall_episode_ids=trace_view.double_recall_ids,
                )
                self.conversation_trace.add(
                    trace_view.context_id,
                    episode_id=experience_record.source_episode_id,
                    turn_kind=(
                        TraceTurnKind.COMMAND
                        if parse_command(user_input) is not None
                        else TraceTurnKind.CHAT
                    ),
                    requested_at=trace_view.now,
                    event_sequence=event_sequence,
                    surprise=appraisal.novelty if appraisal.novelty_valid else None,
                )
        session_participant = SessionTurnParticipant(
            self.session_state,
            SessionTurnOperation(
                user_input=user_input,
                response=processed_response.visible_response,
            ),
        )
        trace = None
        diagnostics = ChatDiagnostics(
            measurement=measurement,
            appraisal=appraisal,
            temporal_update=temporal_update,
            emotion_update=emotion_update,
        )
        if capture_debug:
            trace = DebugChatTrace(
                hidden_thought=processed_response.hidden_thought,
                prompt=prompt,
                memory_context=memory_context,
                working_memory_view=working_memory_view,
                diagnostics=diagnostics,
                conversation_trace=(
                    trace_view.diagnostics
                    if trace_view is not None
                    else self._conversation_trace_state_label(event, current_context)
                ),
                composed_messages=composed_messages,
                composition_report=composition_report,
                evidence_limit=evidence_numbers,
            )
        return _ComputedChat(
            truncated=truncated,
            file_read=file_read,
            response=processed_response.visible_response,
            loss=measurement.raw_loss,
            valence=emotion_state.valence,
            arousal=emotion_state.arousal,
            optimal_loss=emotion_state.optimal_loss,
            trace=trace,
            diagnostics=diagnostics,
            memory_participant=memory_participant,
            experience_participant=experience_participant,
            session_participant=session_participant,
        )

    def _refresh_attention_prompt(
        self,
        event: AgentEvent,
        current_context: ContextFrame,
        emotion_state: EmotionState,
        working_memory_view: WorkingMemoryView,
        working_memory: WorkingMemory,
    ) -> AttentionPromptPayload:
        """Refresh Attention once from exact sources inside this active chat."""

        runtime = self._runtime
        if not isinstance(runtime, AgentRuntime):
            raise RuntimeError(
                "Attention refresh requires the exact bound handler event"
            )
        if runtime.current_event() is not event:
            raise RuntimeError(
                "Attention refresh requires the exact bound handler event"
            )
        if type(event) is not AgentEvent or (
            type(event.processing_sequence) is not int or event.processing_sequence <= 0
        ):
            raise RuntimeError("Attention refresh requires a validated runtime event")
        if type(current_context) is not ContextFrame:
            raise TypeError("Attention refresh requires the resolved Context frame")

        context_state = self.context_registry.state
        if type(context_state) is not ContextRegistryState:
            raise RuntimeError("Context authority returned an invalid state")
        validate_context_registry_state(context_state)
        registered_context = next(
            (
                frame
                for frame in context_state.frames
                if frame.context_id == context_state.current_context_id
            ),
            None,
        )
        if (
            context_state.current_context_id != current_context.context_id
            or registered_context != current_context
            or registered_context is None
            or registered_context.status is not ContextStatus.ACTIVE
            or self.context_registry.current_context != registered_context
        ):
            raise RuntimeError(
                "Attention refresh Context does not match the current R09 authority"
            )

        attention_event = AttentionEvent(
            event.event_id,
            event.processing_sequence,
            event.requested_at,
        )
        working_memory_revision = working_memory.revision
        working_memory_items = working_memory.items
        if (
            type(working_memory_items) is not tuple
            or working_memory_view.revision != working_memory_revision
            or working_memory.revision != working_memory_revision
            or working_memory.items != working_memory_items
        ):
            raise RuntimeError(
                "Attention refresh requires one coherent complete Working Memory view"
            )

        belief_snapshot = self._belief_system.snapshot()
        if type(belief_snapshot) is not BeliefSystemSnapshot:
            raise RuntimeError("Belief authority returned an invalid current snapshot")
        motivation_state = self._motivation_system.snapshot()
        goal_state = self._goal_system.snapshot()
        commitment_state = self._commitment_system.snapshot()
        global_emotion = project_global_emotion(
            emotion_state,
            event=attention_event,
        )
        projections = project_attention_candidates(
            working_memory_items=working_memory_items,
            working_memory_revision=working_memory_revision,
            working_memory_view=working_memory_view,
            motivation_snapshot=motivation_state,
            goal_snapshot=goal_state,
            commitment_snapshot=commitment_state,
            event=attention_event,
        )
        if (
            runtime.current_event() is not event
            or self.context_registry.state != context_state
            or working_memory.revision != working_memory_revision
            or working_memory.items != working_memory_items
        ):
            raise RuntimeError("Attention source capture changed before refresh")
        refresh = self._attention_system.refresh(
            projections,
            attention_event,
            global_emotion=global_emotion,
        )
        if type(refresh) is not AttentionRefreshResult:
            raise RuntimeError("Attention owner returned an invalid refresh result")
        return build_attention_prompt_payload(
            refresh,
            working_memory_items=working_memory_items,
            working_memory_revision=working_memory_revision,
            working_memory_view=working_memory_view,
            motivation_state=motivation_state,
            goal_state=goal_state,
            commitment_state=commitment_state,
        )

    @staticmethod
    def _requests_prior_interpretation(user_input: str) -> bool:
        """Conservative explicit-recall use, not a generic conversation setter."""
        if type(user_input) is not str or len(user_input.encode("utf-8")) > 512:
            return False
        # Recalling any "previous plan" is insufficient: the bounded U3
        # evidence only concerns the one referent-resolution exercise.
        # Require both a retrospective cue and an explicit exercise cue.
        lowered = user_input.casefold()
        retrospective = (
            "前の案",
            "前回の案",
            "以前の案",
            "先ほどの案",
            "前回の解釈",
            "以前の解釈",
            "解釈の訂正",
            "以前の参照先",
            "prior interpretation",
            "earlier interpretation",
        )
        exercise = (
            "暫定解釈",
            "比較実験",
            "参照先の解釈",
            "referent interpretation",
            "referent-resolution",
            "provisional interpretation",
        )
        return any(cue in lowered for cue in retrospective) and any(
            cue in lowered for cue in exercise
        )

    @staticmethod
    def _prepend_private_interpretation(
        prompt: str,
        original: str | None,
        current: str | None,
        revision: int | None,
        later_reported: bool,
        status_class: str | None,
    ) -> str:
        """The legacy concatenation: the fixed prefix, then ``prompt`` (bytes unchanged)."""

        return (
            HioriMainLoop._private_interpretation_prefix(
                original, current, revision, later_reported, status_class
            )
            + prompt
        )

    @staticmethod
    def _private_interpretation_prefix(
        original: str | None,
        current: str | None,
        revision: int | None,
        later_reported: bool,
        status_class: str | None,
    ) -> str:
        """Finite public-safe semantics only; never append owner Source text.

        IP-8a (#374 D3 §2, D4 §6): an UNKNOWN class hides both options and
        states only that the interpretation is undetermined; CONTESTED and
        CONTRADICTORY add one fixed disagreement line.  No rationale.
        """
        if (
            type(revision) is not int
            or revision not in (1, 2)
            or type(original) is not str
            or original not in ("A", "B")
            or type(current) is not str
            or current not in ("A", "B", "UNKNOWN")
            or type(later_reported) is not bool
            or later_reported != (revision == 2)
            or status_class not in _PRIVATE_STATUS_CLASSES
            or (current == "UNKNOWN") != (revision == 2 and status_class == "UNKNOWN")
        ):
            raise ValueError("unqualified private interpretation cannot be used")
        report = "yes" if later_reported else "no"
        if status_class == "UNKNOWN":
            options = "- Current interpretation: undetermined.\n"
        else:
            options = (
                f"- My earlier tentative option: {original}\n"
                f"- My current tentative option: {current}\n"
            )
            if status_class in ("CONTESTED", "CONTRADICTORY"):
                options += (
                    "- The earlier interpretation and the later report disagree.\n"
                )
        return (
            "Internal bounded first-person provisional interpretation, "
            "for the user's explicit request about the preceding exercise ONLY:\n"
            + options
            + f"- Later user-reported correction exists: {report}\n"
            "The user's later report is not independently verified human intent. "
            "Do not claim competence, personal identity, trust, objective success, "
            "or certainty. No hidden history or Source IDs are available. "
            "Use the current provisional option, not a stale earlier one.\n\n"
        )

    def _build_prompt(
        self,
        user_input: str,
        emotion_state: EmotionState,
        working_memory_view: WorkingMemoryView,
        context_view: ContextPromptView | None,
        value_view: ValuePromptView,
        *,
        attention_payload: AttentionPromptPayload | None = None,
        conversation_trace_text: str = "",
    ) -> str:
        """Pass prompt projections while retaining older injected builders."""

        build = cast(Callable[..., str], self.prompt_builder.build)
        trace_arguments: dict[str, object] = (
            {"conversation_trace_text": conversation_trace_text}
            if conversation_trace_text
            else {}
        )
        if attention_payload is not None:
            if type(attention_payload) is not AttentionPromptPayload:
                raise TypeError(
                    "attention_payload must be an exact AttentionPromptPayload"
                )
            if type(self.prompt_builder) is not PromptBuilder:
                raise TypeError(
                    "Attention prompt payload requires the exact PromptBuilder"
                )
            return build(
                user_input,
                emotion_state,
                working_memory_view,
                context_view=context_view,
                value_view=value_view,
                attention_payload=attention_payload,
                **trace_arguments,
            )
        parameters = tuple(inspect.signature(build).parameters.values())
        keyword_names = {
            parameter.name
            for parameter in parameters
            if parameter.kind
            in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
        }
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters
        )
        keyword_arguments: dict[str, object] = {}
        r13_view = self.r13_view()
        if accepts_kwargs or "context_view" in keyword_names:
            keyword_arguments["context_view"] = context_view
        if accepts_kwargs or "value_view" in keyword_names:
            keyword_arguments["value_view"] = value_view
        if accepts_kwargs or "r13_view" in keyword_names:
            keyword_arguments["r13_view"] = r13_view
        if trace_arguments and (
            accepts_kwargs or "conversation_trace_text" in keyword_names
        ):
            keyword_arguments.update(trace_arguments)
        return build(
            user_input,
            emotion_state,
            working_memory_view,
            **keyword_arguments,
        )

    def _participant_row_limit(
        self,
        payload: AttentionPromptPayload | None,
        view: WorkingMemoryView,
        current_context: ContextFrame,
    ) -> tuple[int, tuple[int, ...]]:
        """``(rows, the participant's own rows)``; no row at all when the speaker or a row's source is in doubt."""

        rows = None if payload is None else self._rendered_working_memory_rows(view, payload)
        if rows is None or len(current_context.participant_refs) != 1:
            return 0, ()
        return len(rows), own_rows(rows, current_context.context_id)

    def _build_participant_prompt(
        self,
        user_input: str,
        emotion_state: EmotionState,
        working_memory_view: WorkingMemoryView,
        context_view: ContextPromptView | None,
        value_view: ValuePromptView,
        attention_payload: AttentionPromptPayload | None,
        row_limit: _RowLimit | None,
    ) -> str:
        """The legacy prompt of a turn with a named participant: only that participant's own turns are quoted.

        Nothing stored or selected changes; only the text sent to the model is reduced. Without an
        Attention payload nothing is quoted.
        """

        if type(self.prompt_builder) is not PromptBuilder:
            raise RuntimeError("a turn with a participant requires the exact PromptBuilder")
        sections = self.prompt_builder.build_sections(
            user_input,
            emotion_state,
            replace(working_memory_view, selected=()),
            context_view=context_view,
            value_view=value_view,
            attention_payload=attention_payload,
        )
        count, kept = row_limit if row_limit is not None else (0, ())
        return replace(
            sections,
            sections=tuple(
                replace(
                    section,
                    text=participant_attention_text(
                        section.text, count, kept if isinstance(kept, tuple) else ()
                    ),
                )
                if section.name == "attention"
                else section
                for section in sections.sections
            ),
        ).render()

    def _conversation_trace_state_label(
        self, event: AgentEvent | None, current_context: ContextFrame
    ) -> ConversationTraceDiagnostics:
        trace = self.conversation_trace
        if trace.frozen:
            return ConversationTraceDiagnostics("frozen")
        if not trace.enabled:
            return ConversationTraceDiagnostics("disabled")
        if event is None:
            return ConversationTraceDiagnostics("no_event")
        return ConversationTraceDiagnostics("participant_scoped")

    def _conversation_trace_view(
        self,
        event: AgentEvent | None,
        current_context: ContextFrame,
        *,
        capture_debug: bool,
        working_memory_view: WorkingMemoryView,
        attention_payload: AttentionPromptPayload | None,
        memory_context: MemoryContext,
        wm_row_limit: _RowLimit | None = None,
    ) -> _TraceTurnView | None:
        """Forget, read and render this Context's trace for one Chat turn (#417 D1 §3-§5).

        Returns None when the trace does nothing this turn: disabled, frozen
        after V11 (D1-b), no runtime event, or a Context with participants
        (D1-c). DEBUG_CHAT only reads: it never forgets, drops or reinforces.
        """

        trace = self.conversation_trace
        if not trace.enabled or event is None or current_context.participant_refs:
            return None
        now = event.requested_at
        context_id = current_context.context_id
        if not capture_debug:
            for removal in trace.forget(now):
                LOGGER.info(
                    "ConversationTrace forgot %s (%s)", removal.episode_id, removal.reason.value
                )
        retrieved_ids = (
            frozenset(record.id for record in memory_context.db1_results)
            | memory_context.already_known_ids
        )
        in_working_memory = self._episodes_in_working_memory_prompt(
            working_memory_view, attention_payload, wm_row_limit
        )
        recalled: list[RecalledTurn] = []
        readable: list[RecalledTurn] = []
        seen: list[tuple[str, float, float, str, str]] = []
        for item, retention in trace.candidates(context_id, now):
            status, record = self._read_trace_episode(item.episode_id)
            if status == "archived":
                if not capture_debug and trace.drop(context_id, item.episode_id):
                    LOGGER.info("ConversationTrace forgot %s (archived)", item.episode_id)
                seen.append((item.episode_id, retention, item.stability_hours, "hidden", status))
                continue
            if status != "resolved" or record is None:
                if status in {"missing", "malformed"} and (
                    item.episode_id not in self._trace_defects_logged
                ):
                    self._trace_defects_logged.add(item.episode_id)
                    LOGGER.warning(
                        "ConversationTrace defect: episode %s is %s", item.episode_id, status
                    )
                seen.append((item.episode_id, retention, item.stability_hours, "unreadable", status))
                continue
            turn = RecalledTurn(item, retention, record.user_input, record.response)
            readable.append(turn)
            if item.episode_id in in_working_memory:
                seen.append(
                    (item.episode_id, retention, item.stability_hours, "in_working_memory", status)
                )
                continue
            recalled.append(turn)
            seen.append((item.episode_id, retention, item.stability_hours, "", status))
        rendered = render_trace(recalled, now, trace.parameters)
        shown = set(rendered.shown_episode_ids)
        faint = set(rendered.faint_episode_ids)
        seen_ids = {episode_id for episode_id, *_rest in seen}
        visible_in_wm = frozenset(in_working_memory & seen_ids)
        double_recall_ids = retrieved_ids & (shown | visible_in_wm)
        items = []
        for episode_id, retention, stability, display, status in seen:
            if not display:
                display = (
                    "hidden_by_budget"
                    if episode_id not in shown
                    else "faint"
                    if episode_id in faint
                    else "shown"
                )
            items.append(
                ConversationTraceItemDiagnostic(
                    episode_id=episode_id,
                    retention=retention,
                    stability_hours=stability,
                    display=display,
                    double_recall=episode_id in double_recall_ids,
                    read_status=status,
                )
            )
        return _TraceTurnView(
            now=now,
            context_id=context_id,
            rendered=rendered,
            double_recall_ids=frozenset(double_recall_ids),
            in_working_memory_ids=visible_in_wm,
            diagnostics=ConversationTraceDiagnostics("enabled", tuple(items)),
            readable_turns=tuple(readable),
        )

    def _builder_shows_trace(self, attention_payload: AttentionPromptPayload | None) -> bool:
        """Whether the prompt builder will render ``conversation_trace_text``."""

        if attention_payload is not None:
            return True  # the Attention path requires the exact PromptBuilder
        parameters = inspect.signature(self.prompt_builder.build).parameters.values()
        return any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            or parameter.name == "conversation_trace_text"
            for parameter in parameters
        )

    def _turn_composition(
        self,
        event: AgentEvent | None,
        current_context: ContextFrame,
        attention_payload: AttentionPromptPayload | None,
        user_input: str,
    ) -> PromptCompositionSettings | None:
        """The prompt-composition settings if THIS turn may use a chat mode, else None (legacy).

        Decided before any history read. ``legacy`` (the default) returns None silently and
        touches nothing. For a chat mode every condition below must hold; otherwise the turn
        takes the unchanged legacy path, with one warning per reason (never a failure).
        Participant Contexts get no history (R15 ``context.withheld`` stays intact).
        """

        composition = self.settings.prompt_composition
        if composition.mode == "legacy":
            return None
        supports = getattr(self.agent, "supports_messages", None)
        trace = self.conversation_trace
        reason: str | None = None
        try:
            can_send = callable(supports) and bool(supports())
        except (ValueError, TypeError):
            can_send = False
        if not can_send:
            reason = "provider_without_messages_or_chat_template"
        elif type(self.prompt_builder) is not PromptBuilder:
            reason = "custom_prompt_builder"
        elif event is None or attention_payload is None:
            reason = "no_attention_payload"
        elif trace.frozen:
            reason = "conversation_trace_frozen"
        elif not trace.enabled:
            reason = "conversation_trace_disabled"
        elif current_context.participant_refs:
            reason = "participant_context"
        elif not user_input.strip():
            reason = "blank_user_input"
        if reason is None:
            return composition
        self._warn_composition_fallback(composition.mode, reason)
        return None

    def _recall_ledger_or_none(self) -> RecallLedger | None:
        """The recall ledger when ``recall_ledger.enabled``; None otherwise (nothing is created). Never raises.

        A failed construction (e.g. another process holds the lock) is retried on later turns with a bounded
        backoff (1, 2, 4 ... capped at 64 turns between attempts, at most 20 attempts), logging once per distinct
        failure class and once on recovery.
        """

        ledger = self._recall_ledger
        if ledger is not None:
            return ledger
        try:
            settings = getattr(self.settings, "recall_ledger", None)
            if settings is None or settings.enabled is not True:
                return None
            self._recall_ledger_turns += 1
            if self._recall_ledger_failures >= 20 or self._recall_ledger_turns < self._recall_ledger_retry_turn:
                return None
            try:
                self._recall_ledger = RecallLedger(settings.path, max_page_count=settings.max_page_count)
            except Exception as error:  # noqa: BLE001 - an observation must never stop Chat
                self._recall_ledger_failures += 1
                self._recall_ledger_retry_turn = self._recall_ledger_turns + min(2 ** (self._recall_ledger_failures - 1), 64)
                name = type(error).__name__
                if name != self._recall_ledger_last_error:
                    self._recall_ledger_last_error = name
                    LOGGER.warning("recall ledger unavailable (%s); not recording, will retry", name)
                return None
            if self._recall_ledger_last_error is not None:
                LOGGER.warning("recall ledger recovered; recording resumed")
                self._recall_ledger_last_error = None
        except Exception as error:  # noqa: BLE001 - an observation must never stop Chat
            LOGGER.warning("recall ledger setup failed (%s)", type(error).__name__)
            return None
        return self._recall_ledger

    def _record_recall_events(
        self,
        event: AgentEvent | None,
        current_context: ContextFrame,
        *,
        capture_debug: bool,
        working_memory_view: WorkingMemoryView,
        attention_payload: AttentionPromptPayload | None,
        row_limit: _RowLimit | None,
        trace_view: _TraceTurnView | None,
        composed_messages: tuple[ChatMessage, ...] | None,
        composition_report: CompositionReport | None,
    ) -> None:
        """Record which memory items are IN the model input of this turn (ids and ranks, no text).

        Called right before the model call, after the composition (or its fallback) is final, so it sees what the
        model really gets: history exchanges actually sent (``rendered.shown_episode_ids`` after
        ``_compose_chat_messages``), Working Memory rows that survived the evidence limit, or the trace lines of the
        legacy block. A DEBUG_CHAT or an event-less turn is not a real turn and is not recorded.
        """

        try:
            if capture_debug or event is None:
                return
            ledger = self._recall_ledger_or_none()
            if ledger is None:
                return
            items: list[RecallItem] = []
            if trace_view is not None:
                history = composed_messages is not None and composition_report is not None and bool(
                    composition_report.exchanges_used
                )
                kind = RecallSourceKind.HISTORY if history else RecallSourceKind.TRACE_LINE
                items.extend(
                    RecallItem(kind, RecallDomain.EPISODIC, episode_id, rank)
                    for rank, episode_id in enumerate(trace_view.rendered.shown_episode_ids)
                )
            shown = {
                source_kind: self._episodes_in_working_memory_prompt(
                    working_memory_view, attention_payload, row_limit, source_kind
                )
                for source_kind in (WorkingMemorySourceKind.EPISODIC, WorkingMemorySourceKind.SEMANTIC)
            }
            items.extend(
                RecallItem(
                    RecallSourceKind.WM_EVIDENCE,
                    RecallDomain.EPISODIC
                    if selection.source_kind is WorkingMemorySourceKind.EPISODIC
                    else RecallDomain.SEMANTIC,
                    selection.source_id,
                    rank,
                )
                for rank, selection in enumerate(
                    selection
                    for selection in working_memory_view.selected
                    if selection.source_id in shown.get(selection.source_kind, frozenset())
                )
            )
            ledger.record_turn(
                event_id=event.event_id,
                context_id=current_context.context_id,
                event_sequence=event.processing_sequence,
                items=items,
            )
        except Exception as error:  # noqa: BLE001 - never fail or slow a Chat turn over an observation
            LOGGER.warning("recall ledger hook failed (%s)", type(error).__name__)

    def _warn_composition_fallback(self, mode: str, reason: str) -> None:
        if reason not in self._composition_fallbacks_logged:
            self._composition_fallbacks_logged.add(reason)
            LOGGER.warning(
                "prompt_composition.mode=%s falls back to the legacy prompt (%s); "
                "logged once per reason",
                mode,
                reason,
            )

    @staticmethod
    def _evidence_row_limit(
        attention_payload: AttentionPromptPayload | None,
        composition: PromptCompositionSettings | None,
    ) -> tuple[int, int] | None:
        """``(rows_before, rows_after)`` of the evidence limit for this turn's Attention text.

        None when no limit is applied (legacy, or the limit skipped on doubt: nothing is cut).
        Computed on a copy of the rendered text; the same pure function the composition uses.
        """

        if composition is None or attention_payload is None:
            return None
        try:
            _text, numbers = limit_attention_text(
                attention_payload.validated_copy().rendered_text,
                composition.evidence_top_k,
                composition.evidence_item_max_chars,
            )
        except (ValueError, TypeError):
            return None  # the composition step hits the same error and falls back
        before, after = numbers["rows_before"], numbers["rows_after"]
        if numbers["skipped"] is not None or type(before) is not int or type(after) is not int:
            return None
        return before, after

    @staticmethod
    def _composition_caps(settings: PromptCompositionSettings) -> CompositionCaps:
        return CompositionCaps(
            max_exchanges=settings.history_window,
            max_history_bytes=settings.max_history_bytes,
            max_state_block_bytes=settings.max_state_block_bytes,
        )

    def _history_to_send(
        self, event: AgentEvent | None, current_context: ContextFrame
    ) -> frozenset[str]:
        """The episodes this turn will send as history, known before retrieval (``turn_hits`` only).

        Same order, window and byte cap as ``_compose_chat_messages``. Empty when the turn sends no
        history (legacy, no event, trace off or frozen, participant Context). Reads only.
        ``max_input_tokens`` can only be applied to the finished input, so with it the oldest of these may
        still be left out; such a turn is then neither sent nor offered as a remembered row.
        """

        settings = self.settings.prompt_composition
        trace = self.conversation_trace
        if (
            settings.mode == "legacy"
            or event is None
            or trace.frozen
            or not trace.enabled
            or current_context.participant_refs
        ):
            return frozenset()
        turns = []
        for item, retention in trace.candidates(current_context.context_id, event.requested_at):
            _status, record = self._read_trace_episode(item.episode_id)
            if record is not None and record.user_input.strip() and record.response.strip():
                turns.append(RecalledTurn(item, retention, record.user_input, record.response))
        entries = recent_history(turns, settings.history_window)
        count = sent_exchange_count(
            tuple(HistoryExchange(e.user_text, e.assistant_text) for e in entries),
            self._composition_caps(settings),
        )
        return frozenset(entry.episode_id for entry in entries[len(entries) - count :])

    def _hit_row_limit(
        self,
        attention_payload: AttentionPromptPayload | None,
        composition: PromptCompositionSettings | None,
        view: WorkingMemoryView,
        memory_context: MemoryContext,
        history_ids: frozenset[str],
    ) -> _RowLimit | None:
        """``(rows_before, kept row indices)`` of the ``turn_hits`` choice; None on a legacy turn.

        A choice among the rows Attention already selected and rendered. When the rows cannot be
        matched to their sources, none is kept.
        """

        if composition is None or attention_payload is None:
            return None
        rows = self._rendered_working_memory_rows(view, attention_payload)
        if rows is None:
            return 0, ()
        episodic, semantic = WorkingMemorySourceKind.EPISODIC.value, WorkingMemorySourceKind.SEMANTIC.value
        ranked = [(rank, episodic, record.id) for rank, record in enumerate(memory_context.db1_results)]
        ranked += [(rank, semantic, record.id) for rank, record in enumerate(memory_context.db2_results)]
        return len(rows), select_evidence_rows(
            [(row.source_kind.value, row.source_id) for row in rows],
            [(kind, source_id) for _rank, kind, source_id in sorted(ranked)],
            {(episodic, episode_id) for episode_id in history_ids},
            composition.evidence_top_k,
            composition.evidence_max_carryover,
        )

    def _quote_times(
        self,
        attention_payload: AttentionPromptPayload | None,
        view: WorkingMemoryView,
        memory_context: MemoryContext,
        row_limit: _RowLimit | None,
    ) -> tuple[datetime | None, ...]:
        """When each kept evidence row was said, in rendered order.  Only turns found this time are dated: a summary is
        dated by when it was written, not by when the thing was said, so it stays without a day."""

        rows = None if attention_payload is None else self._rendered_working_memory_rows(view, attention_payload)
        if rows is None or row_limit is None or isinstance(row_limit[1], int):
            return ()
        times = {record.id: said_at(record.created_at) for record in memory_context.db1_results}
        episodic = WorkingMemorySourceKind.EPISODIC
        return tuple(times.get(rows[i].source_id) if rows[i].source_kind is episodic else None for i in row_limit[1])

    def _compose_chat_messages(
        self,
        settings: PromptCompositionSettings,
        sections: PromptSections,
        trace_view: _TraceTurnView,
        user_input: str,
        *,
        system_prefix: str,
        memory_context: MemoryContext,
        row_limit: _RowLimit | None = None,
        said: tuple[datetime | None, ...] | None = None,
        now: datetime | None = None,
        linked: tuple[Page | PageRefused, int] | None = None,
        kept: KeptPage | None = None,
        file: FileText | None = None,
    ) -> tuple[
        tuple[ChatMessage, ...],
        CompositionReport,
        dict[str, int | str | None],
        _TraceTurnView,
        FileText | None,
    ]:
        """The model-input messages of a chat mode, plus the trace view the reinforce uses and the file it shows.

        Only the model input is transformed here; nothing stored changes. ``system_prefix`` is
        fixed code text only. History is the readable turns of this Context from DB1 (raw text);
        turns with a blank side are left out because chat templates reject empty turns.

        'Shown' for the trace means 'sent as history': when exchanges are sent, the last
        ``exchanges_used`` history episodes are the shown ones (verbatim faint turns count as a
        recall) and double recalls are retrieved & (sent | Working Memory rows that survived
        the evidence limit). With no history sent the legacy trace block stays in the message
        and the legacy view is kept as is.
        """

        limited, numbers = limit_sections(
            sections,
            settings.evidence_top_k,
            settings.evidence_item_max_chars,
            None if row_limit is None or isinstance(row_limit[1], int) else (row_limit[0], row_limit[1]),
        )
        if said is not None and now is not None:
            dated = dated_sections(limited, said, now)
            if dated is not None:
                limited = dated
            elif "quote_dates" not in self._composition_fallbacks_logged:
                self._composition_fallbacks_logged.add("quote_dates")
                LOGGER.warning("quote_dates: unexpected Attention text, sent without dates (logged once)")
        if settings.quoted_text == "plain_json":
            readable = readable_sections(limited)
            if readable is not None:
                limited = readable
            elif "quoted_text" not in self._composition_fallbacks_logged:
                self._composition_fallbacks_logged.add("quoted_text")
                LOGGER.warning("quoted_text=plain_json: unexpected Attention text, sent as ascii_json (logged once)")
        usable = tuple(
            turn
            for turn in trace_view.readable_turns
            if turn.user_text.strip() and turn.response_text.strip()
        )
        entries = recent_history(usable, settings.history_window)
        history = tuple(HistoryExchange(e.user_text, e.assistant_text) for e in entries)
        # Read from the stored messages, so "that page is gone" also holds after a restart.
        with_address = sum(1 for e in entries if addresses(e.user_text)) if self.settings.read_url.enabled else 0
        with_mark = sum(1 for e in entries if has_mark(e.user_text)) if self.settings.read_file.enabled else 0
        place = (
            None
            if kept is None
            else kept.place([e.user_text for e in entries], self._keep_settings(kept.page).keep_turns, self._brings_new)
        )
        if kept is not None and place is not None and entries[place].episode_id in kept.before:
            place = None
        old = None if kept is None or place is None else kept.page
        caps = self._composition_caps(settings)
        limit = settings.max_input_tokens
        count_tokens = getattr(getattr(self.agent, "provider", None), "count_message_tokens", None)

        def count(sent: tuple[ChatMessage, ...]) -> int:
            assert callable(count_tokens)
            return int(count_tokens([{"role": m.role, "content": m.content} for m in sent]))

        def size(exchanges: tuple[HistoryExchange, ...]) -> int:
            return sum(len(e.user_text.encode("utf-8", "surrogatepass")) for e in exchanges)

        def composed(
            page: Page | FileText | PageRefused | None, old: Page | FileText | None
        ) -> tuple[tuple[ChatMessage, ...], CompositionReport]:
            """With ``page`` after this message, or ``old`` after the earlier message it belongs to."""

            told, text, exchanges, bounds = limited, user_input, history, caps
            if old is not None and place is not None:
                message = history[place].user_text
                told, quoted = (
                    with_kept_file(limited, message, old, others=with_mark > 1)
                    if isinstance(old, FileText)
                    else with_kept_page(limited, message, old, len(addresses(message)), with_address > 1)
                )
                exchanges = (*history[:place], replace(history[place], user_text=quoted), *history[place + 1 :])
            if with_mark:
                exchanges = tuple(
                    e if i == place and isinstance(old, FileText) else replace(e, user_text=as_gone(e.user_text))
                    for i, e in enumerate(exchanges)
                )
            if exchanges is not history:
                # The byte cap is for what was said: the page pushes no exchange out there, only in the token limit.
                added = size(exchanges) - size(history)
                bounds = replace(caps, max_history_bytes=caps.max_history_bytes + added)
            if with_address and not isinstance(old, Page):
                told = with_earlier_page(told)
            if with_mark and not isinstance(old, FileText):
                told = with_earlier_file(told)
            if file is not None:
                left = self.settings.read_url.enabled and bool(addresses(user_input))
                told, text = with_file(told, user_input, page if isinstance(page, FileText) else None, address_left=left)
            elif linked is not None and page is not None and not isinstance(page, FileText):
                told, text = with_page(told, user_input, page, linked[1])
            composition_input = composition_input_from_sections(told, exchanges, text, system_prefix=system_prefix)
            if limit is None or not callable(count_tokens):
                return compose_with_report(settings.mode, composition_input, bounds)
            return compose_within_tokens(settings.mode, composition_input, bounds, limit, count)

        page: Page | FileText | PageRefused | None = file if file is not None else None if linked is None else linked[0]
        messages, report = composed(page, old)
        # Too long: the exchanges before the kept page go first, then parts of the page; what was said after it stays.
        while old is not None and place is not None and report.exchanges_used < len(entries) - place:
            smaller = shorter(old)
            old = None if isinstance(smaller, PageRefused) else smaller
            messages, report = composed(page, old)
        if kept is not None and old is None:
            self._kept_page = None  # too many turns ago, no room, or its message is not in the talk
        if limit is not None and callable(count_tokens):
            # Without a single earlier exchange left and still too long: give up part of the page, never the turn.
            while page is not None and count(messages) > limit and (less := shorter(page)) is not None:
                page = less
                messages, report = composed(page, None)
        if report.exchanges_used:
            sent = tuple(entry.episode_id for entry in entries[len(entries) - report.exchanges_used :])
            sent_ids = frozenset(sent)
            retrieved = (
                frozenset(record.id for record in memory_context.db1_results)
                | memory_context.already_known_ids
            )
            double = retrieved & (sent_ids | trace_view.in_working_memory_ids)
            items = tuple(
                replace(
                    item,
                    display=(
                        "history"
                        if item.episode_id in sent_ids and item.display in ("shown", "faint")
                        else "hidden_by_budget"
                        if item.display in ("shown", "faint")
                        else item.display
                    ),
                    double_recall=item.episode_id in double,
                )
                for item in trace_view.diagnostics.items
            )
            trace_view = replace(
                trace_view,
                rendered=RenderedTrace("", sent, ()),
                double_recall_ids=double,
                diagnostics=ConversationTraceDiagnostics(trace_view.diagnostics.state, items),
            )
        shown = page if isinstance(page, FileText) else old if isinstance(old, FileText) else None
        return messages, report, dict(numbers), trace_view, shown

    def _keep_settings(self, page: Page | FileText) -> ReadUrlSettings | ReadFileSettings:
        return self.settings.read_file if isinstance(page, FileText) else self.settings.read_url

    def _kept_until(self, page: Page | FileText) -> float:
        return time.monotonic() + self._keep_settings(page).keep_minutes * 60

    def _brings_new(self, text: str) -> bool:
        """Whether a message with ``text`` ended the page or file before it."""

        return (self.settings.read_url.enabled and bool(addresses(text))) or (
            self.settings.read_file.enabled and has_mark(text)
        )

    def _page_still_kept(self, context_id: str, *, brings_new: bool) -> KeptPage | None:
        """The page or file of an earlier turn of this conversation, if it may still be shown (``keep_turns``).

        Only called for a turn that can show it: the owner's, in a chat mode.  A new address or file ends it, also when that page
        could not be read.  A turn of another conversation does not see it.
        """

        kept = self._kept_page
        if kept is None:
            return None
        if brings_new or time.monotonic() >= kept.until:
            self._kept_page = None
            return None
        if kept.context_id != context_id:
            return None
        self._kept_page = replace(kept, until=self._kept_until(kept.page))
        return kept

    def _linked_page(self, user_input: str) -> tuple[Page | PageRefused, int] | None:
        """The page behind the first web address of the owner's message, and how many addresses it has (``read_url``).

        Only called for a turn that can show it: the owner's, in a chat mode.  The page is never stored: what
        is stored is the message as it was written and the reply.  Never raises; the log gets a closed reason, no address.
        """

        settings = self.settings.read_url
        if not settings.enabled or parse_command(user_input) is not None:
            return None
        found = addresses(user_input)
        if not found:
            return None
        result = read_address(found[0], settings.max_chars, settings.timeout_seconds)
        LOGGER.info("read_url: %s", result.reason.value if isinstance(result, PageRefused) else "read")
        return result, len(found)

    def _read_trace_episode(self, episode_id: str) -> tuple[str, EpisodicMemoryRecord | None]:
        """Read one DB1 episode, mapping each failure to a named status (D1 §4)."""

        from hiori.memory import EpisodicMemoryFormatError, EpisodicMemoryReadError

        try:
            committed = self.memory_system.get_committed_episodic(episode_id)
        except EpisodicMemoryReadError:
            return "unavailable", None
        except EpisodicMemoryFormatError:
            return "malformed", None
        if committed is None:
            return "missing", None
        if committed.record.archived:
            return "archived", None
        return "resolved", committed.record

    @staticmethod
    def _working_memory_candidate_id(selection: WorkingMemorySelection) -> str:
        return AttentionTarget(
            AttentionTargetKind.WORKING_MEMORY,
            working_memory_item_id(selection.source_kind, selection.source_id),
        ).candidate_id

    @staticmethod
    def _rendered_working_memory_rows(
        view: WorkingMemoryView, payload: AttentionPromptPayload
    ) -> list[WorkingMemorySelection] | None:
        """The selections behind the rendered Working Memory rows, in row order; None when they do not match.

        The attention renderer writes the rows in ``included_candidate_ids`` order. Do not trust that: the
        rendered row lines must equal the rows rebuilt from the selections in this order, as one contiguous run.
        """

        by_candidate = {
            HioriMainLoop._working_memory_candidate_id(selection): selection for selection in view.selected
        }
        rows = [by_candidate[c] for c in payload.included_candidate_ids if c in by_candidate]
        expected = [
            canonical_json({"source_kind": row.source_kind.value, "text": row.rendered_content}).decode("ascii")
            for row in rows
        ]
        lines = payload.validated_copy().rendered_text.split("\n")
        if expected and not any(
            lines[i : i + len(expected)] == expected for i in range(len(lines) - len(expected) + 1)
        ):
            return None
        return rows

    @staticmethod
    def _episodes_in_working_memory_prompt(
        view: WorkingMemoryView,
        payload: AttentionPromptPayload | None,
        row_limit: _RowLimit | None = None,
        source_kind: WorkingMemorySourceKind = WorkingMemorySourceKind.EPISODIC,
    ) -> frozenset[str]:
        """Episodes the prompt already shows through Working Memory (dedupe, D1 §5).

        ``row_limit`` is ``(rows_before, rows_after)`` of the evidence limit that a
        non-legacy turn applies to the model input (#500 3b-5). The Attention text
        lists the Working Memory rows in ``included_candidate_ids`` order and the
        limit keeps the first ``rows_after`` of them, so rows it dropped are NOT
        shown and must not count (no double-recall overcount). If the row count the
        limit saw differs from the payload's, nothing from Working Memory counts
        (fail closed). ``None`` (every legacy turn) keeps the exact old behaviour.
        """

        episodic = [
            selection
            for selection in view.selected
            if selection.source_kind is source_kind
        ]
        if payload is None:
            return frozenset(selection.source_id for selection in episodic)
        included = set(payload.included_candidate_ids)
        if row_limit is not None:
            rows_before, kept = row_limit
            rows = HioriMainLoop._rendered_working_memory_rows(view, payload)
            if rows is not None and len(rows) == rows_before:
                kept_rows = set(range(kept)) if isinstance(kept, int) else set(kept)
                included -= {
                    HioriMainLoop._working_memory_candidate_id(row)
                    for index, row in enumerate(rows)
                    if index not in kept_rows
                }
            else:
                if "evidence_row_mismatch" not in _ROW_MISMATCH_LOGGED:
                    _ROW_MISMATCH_LOGGED.add("evidence_row_mismatch")
                    LOGGER.warning(
                        "evidence limit rows (%d) do not match the Attention rows; "
                        "no Working Memory row counts as shown (logged once)",
                        rows_before,
                    )
                included -= {HioriMainLoop._working_memory_candidate_id(row) for row in view.selected}
        return frozenset(
            selection.source_id
            for selection in episodic
            if AttentionTarget(
                AttentionTargetKind.WORKING_MEMORY,
                working_memory_item_id(source_kind, selection.source_id),
            ).candidate_id
            in included
        )

    def _chat_result(self, computed: _ComputedChat, transaction_id: str) -> ChatResult:
        from hiori.memory.experience_participant import ExperienceCreateIntent

        experience = computed.experience_participant
        record = (
            experience.operation.record
            if experience is not None
            and isinstance(experience.operation, ExperienceCreateIntent)
            else None
        )
        appraisal = None if record is None else record.appraisal
        participant_scoped = record is not None and self._participant_scoped(
            record.context_id
        )
        return ChatResult(
            episode_id=computed.memory_participant.episode_id(transaction_id),
            response=computed.response,
            loss=computed.loss,
            valence=computed.valence,
            arousal=computed.arousal,
            optimal_loss=computed.optimal_loss,
            model_id=self.settings.model.primary_id,
            adapter_id=self.adapter_id,
            experience_id=None if record is None else record.experience_id,
            eligible_for_u2a=appraisal is not None
            and not participant_scoped
            and (
                appraisal.novelty_valid
                or appraisal.goal_progress is not None
                or appraisal.threat is not None
            ),
            context_id=None if record is None else record.context_id,
            participant_scoped=participant_scoped,
            truncated=computed.truncated,
            file_read=computed.file_read,
        )

    def _participant_scoped(self, context_id: str) -> bool:
        """The same Context condition U2a re-checks; an unreadable Context counts as scoped."""

        try:
            return bool(self.context_registry.get(context_id).participant_refs)
        except (ContextNotFound, ContextStateInvalid):
            # Unreachable for the id this turn just resolved, but never fail
            # a CHAT over a fact that only gates U2a (review P3-1).
            return True

    @staticmethod
    def _participants(computed: _ComputedChat) -> tuple[TransactionParticipant, ...]:
        if computed.experience_participant is None:
            return (computed.memory_participant, computed.session_participant)
        return (
            computed.memory_participant,
            computed.experience_participant,
            computed.session_participant,
        )
