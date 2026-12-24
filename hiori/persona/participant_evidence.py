"""What a turn with a named participant (a guest) may show the model from stored memory: that participant's own turns.

Owns: which rendered evidence rows belong to the current conversation, the byte cap on them, and the reduced Attention text.
May: return row indices, or a COPY of the rendered text with rows removed.
Must not: add or rerank a row, change the Attention payload, its digest or anything stored, or touch an owner turn.

FAILS CLOSED: a row whose source is unknown, mixed, incomplete or from another Context is left out, and a text whose rows
cannot be read is replaced by the empty frame.  Motivation, Goal and Commitment rows never appear: they carry no speaker,
and guests cannot create them, so they come from the owner's conversations.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from hiori.attention.policy import ATTENTION_PROMPT_AUTHORITY_INTRO, ATTENTION_PROMPT_SECTION_HEADERS
from hiori.context_contracts import ContextRelation
from hiori.persona.evidence_limit import limit_attention_text
from hiori.working_memory_contracts import WorkingMemorySelection, WorkingMemorySourceKind

# Fixed here on purpose: raising ``working_memory.projection_max_bytes`` for the owner must not lengthen a guest's prompt.
# Counted like that setting, in UTF-8 bytes of the row texts.
PARTICIPANT_EVIDENCE_MAX_BYTES: Final[int] = 2048

_HEADINGS: Final[tuple[str, ...]] = tuple(heading for _kind, heading in ATTENTION_PROMPT_SECTION_HEADERS)
EMPTY_ATTENTION_TEXT: Final[str] = ATTENTION_PROMPT_AUTHORITY_INTRO + "".join(_HEADINGS)


def is_own_row(row: WorkingMemorySelection, context_id: str) -> bool:
    """Whether every source of ``row`` is known and is this conversation."""

    if row.source_kind is WorkingMemorySourceKind.EPISODIC:
        return row.source_context_id == context_id
    # The projection is opaque in its contract; a field that is not there counts as doubt.
    projection = row.context_projection
    evidence = getattr(projection, "source_evidence", ())
    if not evidence or any(getattr(projection, flag, True) for flag in ("unknown", "incomplete", "cross_context")):
        return False
    return all(
        source.captured_context_id == context_id and source.relation is ContextRelation.SAME_CONTEXT for source in evidence
    )


def own_rows(rows: Sequence[WorkingMemorySelection], context_id: str) -> tuple[int, ...]:
    """Indices of the participant's own rows, in rendered order, that fit the byte cap (a row that does not fit is skipped)."""

    kept: list[int] = []
    used = 0
    for index, row in enumerate(rows):
        size = len(row.rendered_content.encode("utf-8", "surrogatepass"))
        if is_own_row(row, context_id) and used + size <= PARTICIPANT_EVIDENCE_MAX_BYTES:
            kept.append(index)
            used += size
    return tuple(kept)


def participant_attention_text(text: str, row_count: int, kept: tuple[int, ...]) -> str:
    """The rendered Attention text with only the ``kept`` evidence rows and no other row of any kind."""

    if not kept:
        return EMPTY_ATTENTION_TEXT
    limited, numbers = limit_attention_text(text, None, None, (row_count, kept))
    if numbers["skipped"] is not None or numbers["rows_after"] != len(kept):
        return EMPTY_ATTENTION_TEXT
    # ``limit_attention_text`` has checked the headings: each is there once, in order.
    evidence = limited[len(ATTENTION_PROMPT_AUTHORITY_INTRO):].split("\n" + _HEADINGS[1], 1)[0]
    return ATTENTION_PROMPT_AUTHORITY_INTRO + evidence + "\n" + "".join(_HEADINGS[1:])


__all__ = [
    "EMPTY_ATTENTION_TEXT", "PARTICIPANT_EVIDENCE_MAX_BYTES", "is_own_row", "own_rows", "participant_attention_text",
]
