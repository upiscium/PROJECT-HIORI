"""The record of how-to-respond choices: numbers and ids only, never a word of the conversation.  Nothing reads it back."""

from __future__ import annotations

from datetime import UTC, datetime
import json
import os
from pathlib import Path

from hiori.cognition.response_mode import MODES, ORDERS, Choice


def append_choice(path: Path, *, event_id: str, choice: Choice, readings: list[list[float]], seconds: float, max_bytes: int) -> bool:
    """One line.  False when the file is full: it is never cut or rotated."""

    row = {
        "event_id": event_id, "recorded_utc": datetime.now(UTC).isoformat(), "mode": choice.mode.value, "reason": choice.reason.value,
        "modes": [mode.value for mode in MODES], "probabilities": [round(p, 6) for p in choice.probabilities], "mass": round(choice.mass, 6),
        "orders": [[mode.value for mode in order] for order in ORDERS], "readings": [[round(p, 6) for p in found] for found in readings],
        "seconds": round(seconds, 3),
    }
    line = (json.dumps(row) + "\n").encode()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        if os.fstat(descriptor).st_size + len(line) > max_bytes:
            return False
        os.write(descriptor, line)
    finally:
        os.close(descriptor)
    return True
