"""Which episodes a sleep may summarise.  Pure: no store, model, clock or setting is read here.

Owns: the two selection rules, and the check for a reply that is not worth remembering.
Must not: change, archive or delete an episode, or start a sleep.

``high_emotion`` is the fixed rule (arousal > 0.7 or |valence| > 0.6).  An ordinary chat cannot reach it: its valence is
always 0 and its arousal stays below 0.6.  ``ranked`` compares the episodes with each other instead: the strongest ones
that have no summary yet, as long as they belong to the stronger half.  Without that half, sleeping again and again would
walk down to the dullest episode and end with a summary of everything.

While surprise is switched off (``newest_first``), new chats have no strength to compare, and only old ones would win.
``ranked`` then takes the newest ones without a summary, with no half: sleeping again goes on to older chats.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
import re
from typing import Final, Literal, Protocol, TypeVar

SelectionRule = Literal["high_emotion", "ranked"]
HIGH_AROUSAL: Final[float] = 0.7
HIGH_VALENCE: Final[float] = 0.6

# The same piece at least five times in a row (white space made equal first).
_LOOP: Final = re.compile(r"(.{1,200}?)\1{4,}")
_SENTENCE_END: Final = re.compile(r"[\s。.!?！？…]")


class Episode(Protocol):
    @property
    def id(self) -> str: ...
    @property
    def response(self) -> str: ...
    @property
    def emotion_arousal(self) -> float: ...
    @property
    def emotion_valence(self) -> float: ...
    @property
    def created_at(self) -> str: ...


E = TypeVar("E", bound=Episode)


def is_high_emotion(episode: Episode) -> bool:
    return episode.emotion_arousal > HIGH_AROUSAL or abs(episode.emotion_valence) > HIGH_VALENCE


def is_broken_text(text: str) -> bool:
    """Empty, or at least half of it is one piece said over and over.

    Not broken: a word of joy said three times, a long laugh, a ruler of signs, a list whose items differ.
    """

    flat = " ".join(text.split()) + " "
    return flat == " " or any(
        len(loop.group(0)) >= len(flat) / 2 and _is_stuck(loop.group(1), len(loop.group(0)))
        for loop in _LOOP.finditer(flat)
    )


def _is_stuck(piece: str, length: int) -> bool:
    if not any(char.isalpha() for char in piece):
        return False
    if len(set(piece)) < 3 and not _SENTENCE_END.search(piece):
        return False
    return length >= 30 or length // len(piece) >= 8


def select_episodes(
    episodes: Sequence[E],
    *,
    summarised: Collection[str],
    rule: SelectionRule,
    limit: int,
    newest_first: bool = False,
) -> list[E]:
    """At most ``limit`` episodes to summarise; never one that has a summary or a broken reply.

    ``newest_first`` changes ``ranked`` only.
    """

    sound = [episode for episode in episodes if not is_broken_text(episode.response)]
    if rule == "high_emotion":
        chosen = [episode for episode in sound if is_high_emotion(episode)]
    else:
        # Newest first among equals, then the ID, so that the order never depends on the store.
        ranked = sorted(sound, key=lambda episode: episode.id)
        ranked.sort(
            key=lambda episode: (0.0 if newest_first else _strength(episode), episode.created_at), reverse=True
        )
        chosen = ranked if newest_first else ranked[: (len(ranked) + 1) // 2]
    return [episode for episode in chosen if episode.id not in summarised][:limit]


def _strength(episode: Episode) -> float:
    return max(episode.emotion_arousal, abs(episode.emotion_valence))
