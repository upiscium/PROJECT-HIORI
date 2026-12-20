"""Refuse to start a fresh subject next to the pre-rename data directory.

The project was renamed (SUZKA -> HIORI).  The default data directory is STILL ``.suzka``: it changes to ``.hiori`` together with the
operator moving the data (the rename runbook, phase P2).  A deployment whose state lives in ``./.suzka`` but whose config (or a default
that was changed too early) points at ``./.hiori`` would otherwise start with EMPTY stores and quietly become a brand-new subject.  The data directory is moved by the operator (stop the service, ``mv .suzka .hiori``), never by the code.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

NEW_DIR = ".hiori"
LEGACY_DIR = ".suzka"
# The subject id of an existing SubjectHistory store is the config's project.name AT CREATION.  Stores created before the rename carry
# this id; it is never rewritten (the subject is the same subject), so a store carrying it is accepted whatever project.name says now.
LEGACY_SUBJECT_IDS = ("PROJECT-SUZKA",)


class LegacyDataDirectoryError(RuntimeError):
    """The legacy data directory exists and the new one does not, while the config uses the new one."""


def check_legacy_data_directory(paths: Iterable[Path], cwd: Path | None = None) -> None:
    uses_new = any(not p.is_absolute() and p.parts[:1] == (NEW_DIR,) for p in paths)
    if not uses_new:
        return  # nothing relative to protect: no cwd lookup at all (a deleted cwd must not stop an app that never needed it)
    try:
        base = Path.cwd() if cwd is None else cwd
    except OSError:
        return  # the working directory is gone: relative paths cannot resolve to a legacy directory either
    if (base / LEGACY_DIR).is_dir() and not (base / NEW_DIR).exists():
        raise LegacyDataDirectoryError(
            f"{base / LEGACY_DIR} exists but {base / NEW_DIR} does not, and the config uses {NEW_DIR}/... paths. Starting now would create an "
            f"EMPTY subject. Stop the service and move the data first: mv {LEGACY_DIR} {NEW_DIR} (see the rename runbook), "
            f"or keep the {LEGACY_DIR}/... paths in the config until then.")
