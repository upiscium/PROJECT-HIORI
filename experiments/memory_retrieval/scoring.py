"""Pure scoring of what was retrieved or quoted.  Input and output hold keys, labels and numbers, never text."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import math
from statistics import median
from typing import Any

from experiments.memory_retrieval.dataset import FILLER, SPLITS

NEUTRAL = "neutral"  # a turn of the current conversation, not one of the stored experiences
OTHER = "other"  # a quoted row that matches nothing we stored


@dataclass(frozen=True, slots=True)
class Outcome:
    """One question and the topic labels it got back, best first."""

    key: str
    split: str
    kind: str
    topic: str | None
    labels: tuple[str, ...]
    seconds: float
    history_duplicates: int = 0  # quoted rows whose turn was also sent as history


def percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile."""

    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _rate(flags: Sequence[bool]) -> float | None:
    return round(sum(flags) / len(flags), 4) if flags else None


def _related(outcomes: Sequence[Outcome]) -> dict[str, Any]:
    top3 = [label == o.topic for o in outcomes for label in o.labels[:3]]
    return {
        "questions": len(outcomes),
        "hit_at_3": _rate([o.topic in o.labels[:3] for o in outcomes]),
        "hit_at_5": _rate([o.topic in o.labels[:5] for o in outcomes]),
        # Of the (at most three) first results, how many are on the topic.  None when nothing came back at all.
        "precision_at_3": _rate(top3),
        "returned_nothing": _rate([not o.labels for o in outcomes]),
    }


def _unrelated(outcomes: Sequence[Outcome]) -> dict[str, Any]:
    experiences = [sum(label not in (NEUTRAL, OTHER) for label in o.labels) for o in outcomes]
    return {
        "questions": len(outcomes),
        "returned_nothing": _rate([not o.labels for o in outcomes]),
        # How far experience reaches a topic it has nothing to do with (needed for the G4 design).
        "no_experience": _rate([count == 0 for count in experiences]),
        "experiences_per_question": round(sum(experiences) / len(experiences), 4) if experiences else None,
    }


def summarize(outcomes: Sequence[Outcome]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for split in SPLITS:
        chosen = [o for o in outcomes if o.split == split]
        related = [o for o in chosen if o.kind != "unrelated"]
        seconds = [o.seconds for o in chosen]
        result[split] = {
            "related": _related(related),
            "shared": _related([o for o in related if o.kind == "shared"]),
            "paraphrase": _related([o for o in related if o.kind == "paraphrase"]),
            "unrelated": _unrelated([o for o in chosen if o.kind == "unrelated"]),
            "history_duplicate_rows": sum(o.history_duplicates for o in chosen),
            "rows": sum(len(o.labels) for o in chosen),
            "ms_median": round(1000 * median(seconds), 2) if seconds else None,
            "ms_p95": round(1000 * percentile(seconds, 0.95), 2) if seconds else None,
        }
    return result


def record(outcomes: Sequence[Outcome]) -> list[dict[str, Any]]:
    return [asdict(o) for o in outcomes]


__all__ = ["FILLER", "NEUTRAL", "OTHER", "Outcome", "percentile", "record", "summarize"]
