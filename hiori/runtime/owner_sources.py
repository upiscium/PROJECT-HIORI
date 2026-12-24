"""What an owner's reply may be made from: every conversation except those with a named participant (a guest).

Owns: which conversations are the owner's, and keeping other people's rows out of the owner's view of Working Memory.
May: drop a guest's reference from Working Memory when the owner's own new ones need its place.
Must not: touch a stored memory, a guest's own turn, or anything when there is nothing to leave out.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

from hiori.memory.other_speakers import LeftOut
from hiori.runtime.chat_context import DEFAULT_CHAT_CONTEXT_ID, is_participant_turn
from hiori.runtime.context import ContextRegistry
from hiori.runtime.working_memory import (
    WorkingMemory,
    WorkingMemoryItem,
    WorkingMemoryResolution,
    WorkingMemoryResolutionStatus,
    WorkingMemorySourceKind,
)
from hiori.working_memory_contracts import WorkingMemoryResolver, WorkingMemoryResolverResult


def owner_conversations(registry: ContextRegistry) -> Callable[[str], bool]:
    """Whether a Context is one of the owner's.  One that is not registered is not: its speaker cannot be checked."""

    allowed = {frame.context_id for frame in registry.state.frames if not is_participant_turn(frame)}
    allowed.add(DEFAULT_CHAT_CONTEXT_ID)
    return allowed.__contains__


def _is_left_out(item: WorkingMemoryItem, left_out: LeftOut) -> bool:
    ids = left_out.episodic if item.source_kind is WorkingMemorySourceKind.EPISODIC else left_out.semantic
    return item.source_id in ids


class OwnerResolver:
    """The usual resolver, except that a left-out memory has no content (so it also uses none of the byte budget)."""

    def __init__(self, resolver: WorkingMemoryResolver, left_out: LeftOut) -> None:
        self._resolver = resolver
        self._left_out = left_out

    def __call__(self, item: WorkingMemoryItem) -> WorkingMemoryResolverResult:
        if _is_left_out(item, self._left_out):
            return WorkingMemoryResolution(WorkingMemoryResolutionStatus.UNAVAILABLE)
        return self._resolver(item)

    def resolve_contextual(self, item: WorkingMemoryItem, registry: ContextRegistry, context_id: str) -> WorkingMemoryResolverResult:
        contextual = getattr(self._resolver, "resolve_contextual", None)
        if _is_left_out(item, self._left_out) or not callable(contextual):
            return self(item)
        return cast(WorkingMemoryResolverResult, contextual(item, registry, context_id))


def make_room(
    working_memory: WorkingMemory,
    incoming: Sequence[tuple[WorkingMemorySourceKind, str]],
    left_out: LeftOut,
) -> None:
    """Free only the places ``incoming`` needs, weakest left-out reference first, so that they never push out an own one."""

    items = working_memory.items
    present = {(item.source_kind, item.source_id) for item in items}
    missing = len(items) + len(set(incoming) - present) - working_memory.item_capacity
    others = sorted((item for item in items if _is_left_out(item, left_out)), key=working_memory.score)
    for item in others[: max(0, missing)]:
        working_memory.forget(item.item_id)


__all__ = ["OwnerResolver", "make_room", "owner_conversations"]
