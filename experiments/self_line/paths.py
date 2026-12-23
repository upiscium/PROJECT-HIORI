"""Where this package may read and write.  Production uses the old system names (suzka) today and may use the new ones later."""

from __future__ import annotations

import os
from pathlib import Path

PRODUCTION_ROOTS = tuple(
    Path(p) for p in ("/opt/project-suzka", "/opt/project-hiori", "/var/lib/suzka", "/var/lib/hiori", "/etc"))


class PathRefused(Exception):
    pass


def _inside(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def refuse_production(path: Path) -> Path:
    resolved = Path(os.path.realpath(path))
    for root in PRODUCTION_ROOTS:
        if _inside(resolved, root) or _inside(resolved, Path(os.path.realpath(root))):
            raise PathRefused(f"inside a production location: {root}")
    if {".suzka", ".hiori"} & set(resolved.parts):
        raise PathRefused("inside a subject's data directory")
    return resolved


def new_run_dir(path: Path) -> Path:
    """A new private directory for replies: never inside a git work tree, so that no reply can be committed."""

    if not path.is_absolute():
        raise PathRefused("the output directory must be an absolute path")
    resolved = refuse_production(path)
    for parent in (resolved, *resolved.parents):
        if os.path.lexists(parent / ".git"):
            raise PathRefused(f"inside a git work tree: {parent}")
    resolved.mkdir(mode=0o700, parents=True, exist_ok=False)
    return resolved
