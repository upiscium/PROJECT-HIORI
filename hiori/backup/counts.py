"""How much is in a copy of the state.  Always counted on a throwaway clone: opening Chroma, SQLite or the Journal writes."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import json
import shutil
import sqlite3
import tempfile
from typing import cast

from hiori.backup.manifest import BackupRefused, Counts
from hiori.config.schema import Settings


def count(root: Path, settings: Settings) -> tuple[Counts, tuple[str, ...]]:
    """The counts of ``root`` (a bundle or a restored directory) and the work the Journal has not finished."""

    # beside the copy, never in a shared /tmp: the clone is the whole conversation in plain text (mkdtemp makes it 0700)
    with tempfile.TemporaryDirectory(prefix=".hiori-count-", dir=root.parent) as scratch:
        clone = Path(scratch)
        shutil.copytree(root / ".suzka", clone / ".suzka", symlinks=True)
        try:
            return _count(clone, settings)
        except BackupRefused:
            raise
        except Exception as error:  # any store that cannot be read is a copy that must not be used
            raise BackupRefused("STATE_UNREADABLE", type(error).__name__) from error


def _count(clone: Path, settings: Settings) -> tuple[Counts, tuple[str, ...]]:
    from hiori.runtime.event_journal import EventJournal

    config = settings.event_journal
    journal = EventJournal(
        clone / config.path,
        config.max_bytes,
        config.retained_files,
        archive_dir=None if config.archive_dir is None else clone / config.archive_dir,
    )
    with closing(journal):
        seen = journal.inspect()
        alerts = len(journal.archive_alerts)
    if seen.tail_record_hash is None:
        raise BackupRefused("STATE_INCOMPLETE", "the Journal is empty")
    open_work = {
        "events": seen.open_events,
        "recoveries": seen.open_recoveries,
        "transactions": seen.open_transactions,
        "startup reconciliations": seen.open_startup_reconciliations,
        "gate clear": seen.open_gate_clear,
        "WAL rollover": seen.open_wal_rollover,
    }
    state = json.loads((clone / settings.agent_state.path).read_bytes())
    chroma = clone / settings.memory.persist_directory
    databases = sorted(p for p in (clone / ".suzka").rglob("*.sqlite3") if chroma not in p.parents)
    counts = Counts(
        journal_last_sequence=seen.processing_high_water,
        journal_last_record_hash=seen.tail_record_hash,
        journal_live_records=len(seen.records),
        journal_archive_alerts=alerts,
        agent_state_last_sequence=state["last_processed_event_sequence"],
        chroma=_chroma_rows(chroma),
        experiences=_records(chroma.parent / "experience" / "records"),
        semantic=_records(chroma.parent / "semantic" / "records"),
        sqlite={p.relative_to(clone / ".suzka").as_posix(): _sqlite_rows(p) for p in databases},
    )
    return counts, tuple(name for name, work in open_work.items() if work)


def _records(root: Path) -> int:
    return sum(1 for path in root.iterdir() if any(path.glob("*.json"))) if root.is_dir() else 0


def _chroma_rows(directory: Path) -> dict[str, int]:
    import chromadb
    from chromadb.api.client import Client
    from chromadb.config import Settings as ChromaSettings

    with closing(sqlite3.connect(directory / "chroma.sqlite3")) as connection:
        _quick_check(connection)
    client = cast(Client, chromadb.PersistentClient(path=str(directory), settings=ChromaSettings(anonymized_telemetry=False)))
    try:
        return {collection.name: collection.count() for collection in client.list_collections()}
    finally:
        client.close()


def _sqlite_rows(path: Path) -> dict[str, int]:
    with closing(sqlite3.connect(path)) as connection:
        _quick_check(connection)
        names = [row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return {name: connection.execute('SELECT count(*) FROM "{}"'.format(name.replace('"', '""'))).fetchone()[0] for name in names}


def _quick_check(connection: sqlite3.Connection) -> None:
    if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
        raise BackupRefused("STATE_UNREADABLE", "a SQLite file is damaged")
