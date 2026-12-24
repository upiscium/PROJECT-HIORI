"""Which stored memories come from a conversation the current reply may not use (the owner's replies: guests' talk).

Owns: the rule that turns "which conversations are allowed" into the ids of the memories to leave out, before any
ranking, so a left-out memory never takes a place.
May: read ids and metadata of DB1 / DB2, and remember which conversation a stored turn belongs to (it never changes).
Must not: delete or change a memory, return text, or decide which conversations are allowed (the caller knows that).

A memory WITHOUT a recorded conversation is used: the conversation and the speaker began to be recorded in the same
change (R09, 2026-09-20), so such a memory is older than the first possible guest turn (the Discord bridge: 2026-12-14).
A memory whose conversation IS recorded but is not allowed, or is not known any more, is left out.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from typing import Any, Final

_BATCH: Final[int] = 500


@dataclass(frozen=True, slots=True)
class LeftOut:
    """Ids only.  Falsy when nothing is left out: the caller then does exactly what it did without this rule."""

    contexts: frozenset[str] = frozenset()
    episodic: frozenset[str] = frozenset()
    semantic: frozenset[str] = frozenset()

    def __bool__(self) -> bool:
        return bool(self.episodic or self.semantic)


class SpeakerLedger:
    """Remembers the conversation of each stored turn, so a chat turn reads only the metadata of new ones."""

    def __init__(self, db1: Any, db2: Any) -> None:
        self._db1 = db1
        self._db2 = db2
        self._context_of: dict[str, str | None] = {}

    def left_out(self, allowed: Callable[[str], bool]) -> LeftOut:
        self._learn()
        context_of = self._context_of
        contexts = frozenset(c for c in set(context_of.values()) if c is not None and not allowed(c))
        episodic = frozenset(key for key, context in context_of.items() if context in contexts)
        found = self._db2.get(include=["metadatas"])
        semantic = frozenset(
            key
            for key, metadata in zip(found["ids"], found["metadatas"] or [], strict=True)
            if not self._semantic_allowed(metadata or {}, episodic, allowed)
        )
        return LeftOut(contexts, episodic, semantic)

    def _learn(self) -> None:
        new = [key for key in self._db1.get(include=[])["ids"] if key not in self._context_of]
        for start in range(0, len(new), _BATCH):
            found = self._db1.get(ids=new[start : start + _BATCH], include=["metadatas"])
            for key, metadata in zip(found["ids"], found["metadatas"] or [], strict=True):
                context = (metadata or {}).get("context_id")
                self._context_of[key] = None if context is None else str(context)

    def _semantic_allowed(
        self, metadata: Mapping[str, Any], episodic: frozenset[str], allowed: Callable[[str], bool]
    ) -> bool:
        """A summary is allowed only when nothing it was made from is left out or cannot be checked."""

        context = metadata.get("context_id")
        if context is not None and not allowed(str(context)):
            return False
        try:
            sources: Sequence[Any] = json.loads(str(metadata.get("source_episode_ids", "[]")))
        except ValueError:
            return False
        if not isinstance(sources, list) or any(source in episodic for source in sources if isinstance(source, str)):
            return False
        if context is not None:
            return True
        # No conversation on the summary itself.  In the old format that is simply how it was written; in the present
        # format every source must be a turn that is still there to be checked.
        if "semantic_projection_schema" in metadata and not sources:
            return False
        return all(source in self._context_of for source in sources)


__all__ = ["LeftOut", "SpeakerLedger"]
