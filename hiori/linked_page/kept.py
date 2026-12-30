"""The last page that was read, for the few turns in which the owner may still ask about it.

Owns: one page in memory, the message it belongs to, and when it is too old.
Must not: write it anywhere, show its text in ``repr``, or hold more than one page.

Nothing counts turns: the place of the message among the stored exchanges says how many came after it.  So a turn that
was not stored, was deleted, or belongs to another conversation can never bring a page with it, and a restart ends it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from hiori.linked_page.quote import addresses, readings
from hiori.linked_page.text import Page


@dataclass(frozen=True, slots=True)
class KeptPage:
    page: Page = field(repr=False)
    message: str = field(repr=False)  # the owner's message with the address, as it is stored
    context_id: str
    until: float  # on the monotonic clock

    def place(self, user_texts: Sequence[str], turns: int) -> int | None:
        """Where its message is among the recent ones (oldest first); None when more than ``turns`` ago, or not there."""

        for index in range(len(user_texts) - 1, max(-1, len(user_texts) - 1 - turns), -1):
            if addresses(user_texts[index]):  # a later address ends the page, whether or not it could be read
                return index if user_texts[index] == self.message else None
        return None


def own_links(message: str) -> list[str]:
    """The addresses of ``message`` that a reply may show."""

    return [part for address in addresses(message) for part in readings(address)]


__all__ = ["KeptPage", "own_links"]
