"""Dates for the quoted memories of the model INPUT copy (``prompt_composition.quote_dates``, OFF by default).

Without it a quoted memory has no time, the rows are in Attention's order and the model does not know today's date, so of
two memories that disagree it cannot tell which one is the present state.

Owns: which day a stored turn is said to be from (Asia/Tokyo), the order of the quoted rows, the fixed sentence about them,
and the place that the newest found memory gets.
May: rewrite a COPY of the ``attention`` section, add one ``code`` section, move one record inside a retrieval result.
Must not: add a memory that retrieval did not find, touch the Attention payload or anything stored, decide that something
changed, or read a row's text to decide anything.  A turn with a named participant (a guest) never comes here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from typing import Final, Protocol, TypeVar

from hiori.persona.evidence_limit import ATTENTION_SECTION_NAME, rewrite_evidence_rows
from hiori.persona.prompt_builder import PromptSection, PromptSections

TOKYO: Final = timezone(timedelta(hours=9))  # no summer time since 1951, so no time zone database is needed
SECTION_NAME: Final[str] = "quote_dates"


class _Dated(Protocol):
    @property
    def created_at(self) -> str: ...


_Record = TypeVar("_Record", bound=_Dated)


def said_at(created_at: str) -> datetime | None:
    """The stored time, or None when it is missing, unreadable or has no time zone (then the day is not known)."""

    try:
        value = datetime.fromisoformat(created_at)
        return None if value.tzinfo is None else value.astimezone(UTC)
    except (ValueError, OverflowError, TypeError):
        return None


def newest_gets_a_place(records: Sequence[_Record], shown: int | None) -> list[_Record]:
    """``records`` (best first), with the newest one moved to the second place if it would not be among the ``shown``.

    Only what retrieval found is looked at, so something new but not similar never comes in.  The best one stays first.
    """

    result = list(records)
    if shown is None or shown < 2 or len(result) <= shown:
        return result
    dated = [(time, -index) for index, record in enumerate(result) if (time := said_at(record.created_at)) is not None]
    if dated and (index := -max(dated)[1]) >= shown:
        result.insert(1, result.pop(index))
    return result


def _guidance(today: datetime) -> str:
    return (
        f"Today is {today.astimezone(TOKYO).date().isoformat()}. The WorkingMemory evidence is listed from the oldest to the "
        "newest; said_on is the day it was said, and a row without it has no known day. Only when two rows disagree about the "
        "same thing, take the later row as the present state; you may then mention what it was before. If the user asks whether "
        "it has changed, say that it has and give both: what it was before and what it is now. Otherwise do not say that "
        "anything has changed."
    )


def dated_sections(sections: PromptSections, said: Sequence[datetime | None], today: datetime) -> PromptSections | None:
    """``sections`` with dated evidence rows, oldest first (unknown days before all others), and the sentence about them.

    ``said`` belongs to the rows as they are in ``sections``.  With no row nothing changes.  None when the rows cannot be
    matched to ``said``: the caller then sends them as they were.
    """

    if not said:
        return sections
    order = sorted(range(len(said)), key=lambda i: (said[i] is not None, said[i] or today, i))

    def rewrite(rows: list[dict[str, str]]) -> list[dict[str, str]] | None:
        if len(rows) != len(said):
            return None
        return [
            rows[i] if (time := said[i]) is None else {**rows[i], "said_on": time.astimezone(TOKYO).date().isoformat()}
            for i in order
        ]

    places = [index for index, item in enumerate(sections.sections) if item.name == ATTENTION_SECTION_NAME]
    if len(places) != 1:
        return None
    index = places[0]
    old = sections.sections[index]
    text = rewrite_evidence_rows(old.text, rewrite)
    if text is None:
        return None
    return replace(
        sections,
        sections=(
            *sections.sections[:index],
            PromptSection(SECTION_NAME, _guidance(today), "code", old.lead),
            replace(old, text=text),
            *sections.sections[index + 1 :],
        ),
    )


__all__ = ["dated_sections", "newest_gets_a_place", "said_at"]
