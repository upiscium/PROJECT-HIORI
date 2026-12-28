"""Is there room on the GPU for a training run beside what is there now?  (24 GB, one GPU.)

HIORI's replies come from a llama.cpp server, which holds a fixed amount from its start (7.9 GiB measured), and a
training run is a process of its own.  A run may start only when what the GPU holds now and the most a run is expected
to take stay within ``LINE_BYTES`` together.  Nothing here stops, unloads or starts anything: when there is no room the
job is not started and the reason says what to do.

``NEED_BYTES`` is an estimate from separate measurements on this model (#626): 10.9 GiB for an example of 1,024 tokens
with a reply of 512, about 0.5 GiB more for 2,048 tokens, and some room.  It holds for the worker's own limits
(``MAX_SEQ_DEFAULT``, ``MAX_ANSWER_TOKENS``); a bundle with a longer ``max_seq_len`` needs a new measurement.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
import subprocess
from typing import Any, Final

GIB: Final = 2**30
LINE_BYTES: Final = 21 * GIB  # replies and training together; the rest of the 24 GB is for peaks nobody measured
NEED_BYTES: Final = 12 * GIB
PROBE_SECONDS: Final = 120.0


def shortage(free_bytes: int, total_bytes: int) -> str | None:
    """None when a run fits, else why not, in numbers."""

    used, line = total_bytes - free_bytes, min(LINE_BYTES, total_bytes)
    if used + NEED_BYTES <= line:
        return None
    return (f"the GPU holds {used / GIB:.1f} GiB now and a training run takes up to {NEED_BYTES / GIB:.1f} GiB: "
            f"{(used + NEED_BYTES) / GIB:.1f} GiB together, above the line of {line / GIB:.1f} GiB")


def read_gpu(python: str, environment: Mapping[str, str], run: Callable[..., Any] = subprocess.run) -> tuple[int, int] | None:
    """(free, total) bytes as the training process will see them, or None when they cannot be read.

    Asked in a short process of its own with the job's environment: a CUDA context here would stay on the GPU for the
    whole run, and ``nvidia-smi`` fails while the driver on disk and the loaded one differ (after an update, before a
    reboot).  The process counts its own context (about 0.3 GiB), which errs on the careful side."""

    argv: Sequence[str] = [python, "-m", "hiori.learning.qlora_worker", "--check-environment"]
    try:
        done = run(argv, env=dict(environment), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=PROBE_SECONDS, check=False)
        cuda = json.loads(done.stdout)["cuda"]
        free, total = cuda["free_bytes"], cuda["total_bytes"]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return None
    return (free, total) if type(free) is int and type(total) is int and 0 <= free <= total else None


def room_check(python: str, environment: Mapping[str, str], run: Callable[..., Any] = subprocess.run) -> Callable[[], str | None]:
    """What the job runner asks before it starts a job.  A GPU that cannot be read has no known room: it is a refusal."""

    def reason() -> str | None:
        read = read_gpu(python, environment, run)
        if read is None:
            return "the GPU's memory could not be read (training_cli check-env shows why)"
        short = shortage(*read)
        return None if short is None else (
            f"{short}. Nothing was stopped and the job is still QUEUED. To train now, stop what holds the GPU yourself "
            "(without llama.cpp HIORI cannot talk) and run the job again")

    return reason


__all__ = ["LINE_BYTES", "NEED_BYTES", "read_gpu", "room_check", "shortage"]
