"""Which episodes a sleep may summarise.  Pure: no store, model, clock or setting is read here.

Owns: the two selection rules, and the check for a reply that is not worth remembering.
Must not: change, archive or delete an episode, or start a sleep.

``high_emotion`` is the fixed rule (arousal > 0.7 or |valence| > 0.6).  An ordinary chat cannot reach it: its valence is
always 0 and its arousal stays below 0.6.  ``ranked`` compares the episodes with each other instead: the strongest ones
that have no summary yet, as long as they belong to the stronger half.  Without that half, sleeping again and again would
walk down to the dullest episode and end with a summary of everything.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
import re
from typing import Final, Literal, Protocol, TypeVar

SelectionRule = Literal["high_emotion", "ranked"]
HIGH_AROUSAL: Final[float] = 0.7
HIGH_VALENCE: Final[float] = 0.6

_UNIT_END: Final = re.compile(r"[\n。！？!?]+")
# The same short piece at least six times in a row, for a loop without punctuation.
_LOOP: Final = re.compile(r"(.{1,40}?)\1{5,}", flags=re.DOTALL)
_LOOP_MIN_CHARS: Final[int] = 30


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
    """Empty, or mostly the same sentence, line or piece over and over."""

    stripped = text.strip()
    if not stripped:
        return True
    units = [unit.strip() for unit in _UNIT_END.split(stripped) if unit.strip()]
    if len(units) - len(set(units)) >= max(2, len(units) / 2):
        return True
    return any(
        len(loop.group(0)) >= max(_LOOP_MIN_CHARS, len(stripped) / 2) for loop in _LOOP.finditer(stripped)
    )


def select_episodes(
    episodes: Sequence[E], *, summarised: Collection[str], rule: SelectionRule, limit: int
) -> list[E]:
    """At most ``limit`` episodes to summarise; never one that has a summary or a broken reply."""

    sound = [episode for episode in episodes if not is_broken_text(episode.response)]
    if rule == "high_emotion":
        chosen = [episode for episode in sound if is_high_emotion(episode)]
    else:
        # Newest first among equals, then the ID, so that the order never depends on the store.
        ranked = sorted(sound, key=lambda episode: episode.id)
        ranked.sort(key=lambda episode: (_strength(episode), episode.created_at), reverse=True)
        chosen = ranked[: (len(ranked) + 1) // 2]
    return [episode for episode in chosen if episode.id not in summarised][:limit]


def _strength(episode: Episode) -> float:
    return max(episode.emotion_arousal, abs(episode.emotion_valence))
