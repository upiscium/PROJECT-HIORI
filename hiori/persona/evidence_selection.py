"""Pure choice of which already-rendered WorkingMemory evidence rows stay in the model INPUT text.

Owns: the ``turn_hits`` rule.  Rows are filled from what THIS turn's retrieval found; a row whose turn is also sent as
history is never repeated; with nothing found, nothing is quoted.
May: return indices of rows that Attention already selected and rendered.
Must not: score, rerank or add a row, feed anything back into Attention or WorkingMemory (R14: similarity is not a
signal there), read or return text.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

RowKey = tuple[str, str]  # (source kind, source id)


def select_evidence_rows(
    rows: Sequence[RowKey],
    hits: Sequence[RowKey],
    sent_as_history: Collection[RowKey],
    top_k: int | None,
    max_carryover: int,
) -> tuple[int, ...]:
    """Indices into ``rows`` to keep, in the rendered order.

    ``hits`` is best first.  Rows of earlier turns (carryover) only fill places the hits leave free, at most
    ``max_carryover`` of them, and only when at least one hit is shown.
    """

    position = {key: index for index, key in enumerate(rows) if key not in sent_as_history}
    limit = len(rows) if top_k is None else top_k
    kept = [position[key] for key in dict.fromkeys(hits) if key in position][:limit]
    if not kept:
        return ()
    others = [index for index in position.values() if index not in set(kept)]
    kept += others[: min(max_carryover, limit - len(kept))]
    return tuple(sorted(kept))


__all__ = ["RowKey", "select_evidence_rows"]
