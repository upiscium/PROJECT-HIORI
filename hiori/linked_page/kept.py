"""The last page or file that was read, for the few turns in which the owner may still ask about it.

Owns: one page or file in memory, the message it belongs to, and when it is too old.
Must not: write it anywhere, show its text in ``repr``, or hold more than one.

Nothing counts turns: the place of the message among the stored exchanges says how many came after it.  So a turn that
was not stored, was deleted, or belongs to another conversation can never bring a page with it, and a restart ends it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from hiori.attached_file.read import FileText
from hiori.linked_page.quote import addresses, readings
from hiori.linked_page.text import Page


@dataclass(frozen=True, slots=True)
class KeptPage:
    page: Page | FileText = field(repr=False)
    message: str = field(repr=False)  # the owner's message it came with, as it is stored
    context_id: str
    until: float  # on the monotonic clock
    # The exchanges that were there before it.  Two messages with the same words may come with different files, so a turn that was
    # not stored must not lend its file to an earlier one.
    before: frozenset[str] = frozenset()

    def place(
        self, user_texts: Sequence[str], turns: int, brings_new: Callable[[str], bool] = lambda text: bool(addresses(text))
    ) -> int | None:
        """Where its message is among the recent ones (oldest first); None when more than ``turns`` ago, or not there."""

        for index in range(len(user_texts) - 1, max(-1, len(user_texts) - 1 - turns), -1):
            if brings_new(user_texts[index]):  # a later address or file ends it, whether or not it could be read
                return index if user_texts[index] == self.message else None
        return None


def own_links(message: str) -> list[str]:
    """The addresses of ``message`` that a reply may show."""

    return [part for address in addresses(message) for part in readings(address)]


__all__ = ["KeptPage", "own_links"]
