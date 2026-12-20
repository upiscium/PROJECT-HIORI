"""Read-only polling of live stores (D1 sec. 4-3).

SubjectHistory and the target use ``journal_mode = DELETE``: a reader holds a
read lock that can block the server's writer.  Every poll is therefore ONE
short read transaction, opened and closed per call (``mode=ro``,
``query_only``, a small busy timeout, no held cursor).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
import sqlite3
import time
from typing import Any

BUSY_TIMEOUT_S = 0.25
#: How long ``short_read`` keeps retrying a store that is locked by the live server's writer (#520).
LOCKED_PATIENCE_S = 20.0


def _is_locked(error: sqlite3.OperationalError) -> bool:
    text = str(error).lower()
    return "locked" in text or "busy" in text


def short_read(
    path: Path,
    sql: str,
    params: Sequence[Any] = (),
    *,
    busy_timeout_s: float = BUSY_TIMEOUT_S,
    patience_s: float = LOCKED_PATIENCE_S,
) -> list[tuple[Any, ...]]:
    """One SELECT in one read transaction on a ``mode=ro`` connection.

    A store locked by the live server's writer (``database is locked``: the writer's commit, with its fsync, can outlast the
    short busy timeout on a loaded machine) is retried, each try a NEW short transaction (nothing is held between tries, so
    the writer is never blocked longer than before), until ``patience_s`` has passed; then the last error is raised.  Any
    other error is raised at once.  Before this, one single 0.25 s collision failed whole tests (#520)."""

    deadline = time.monotonic() + patience_s
    while True:
        try:
            return _short_read_once(path, sql, params, busy_timeout_s)
        except sqlite3.OperationalError as error:
            if not _is_locked(error) or time.monotonic() >= deadline:
                raise
            time.sleep(0.02)


def _short_read_once(path: Path, sql: str, params: Sequence[Any], busy_timeout_s: float) -> list[tuple[Any, ...]]:
    if not sql.lstrip().upper().startswith("SELECT"):
        raise ValueError("short_read runs one SELECT only")
    connection = sqlite3.connect(
        f"{Path(path).resolve().as_uri()}?mode=ro",
        uri=True,
        timeout=busy_timeout_s,
        isolation_level=None,
        check_same_thread=False,
    )
    try:
        connection.execute("PRAGMA query_only = ON")
        connection.execute("BEGIN")
        try:
            return connection.execute(sql, tuple(params)).fetchall()
        finally:
            connection.execute("COMMIT")
    finally:
        connection.close()


def poll_until(
    condition: Callable[[], Any],
    *,
    timeout_s: float,
    interval_s: float = 0.05,
) -> Any:
    """Call ``condition`` until it returns something truthy; a locked store
    (the server's writer) is a retry, never a failure.  Returns the value, or
    ``None`` on timeout."""

    deadline = time.monotonic() + timeout_s
    while True:
        try:
            value = condition()
        except sqlite3.OperationalError:
            value = None
        if value:
            return value
        if time.monotonic() >= deadline:
            return None
        time.sleep(interval_s)


__all__ = ["BUSY_TIMEOUT_S", "LOCKED_PATIENCE_S", "poll_until", "short_read"]
