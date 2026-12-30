"""Make a copy of the stopped subject, check it, and put it back into an empty place."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile

from pydantic import BaseModel

from hiori.backup.counts import count
from hiori.backup.manifest import FORMAT, MANIFEST_NAME, BackupRefused, Counts, FileEntry, Manifest, ModelEntry, build, dump, load
from hiori.config.schema import Settings
from hiori.config.settings import load_settings
from hiori.r18.obligation import SECRET_FILE

STATE = ".suzka"
CONFIG = "config.yaml"
# Everything outside the state directory that a copy must hold.  A closed list: a token file has no place here.
OUTSIDE: tuple[str, ...] = (
    CONFIG,
    "discord/discord_bridge.yaml",
    "discord/discord_bridge_state.json",
    "units/10-hiori-llama.conf",
    "units/hiori-discord-bridge.service",
    "units/hiori-llama.service",
)
# Paths of the settings that are not the subject's data.
_NOT_STATE = {"model.llama_server.socket_path", "delegation_watch.roots"}
_SECRET = re.compile(
    r"""(?ix) (?:^|[\s"'=])[a-z_]*(?:token|secret|password|api_key)["']?\s*[:=]\s*["']?[^\s"'#]
    | \bhf_[a-z0-9]{20,} | \b[\w-]{23,28}\.[\w-]{6,7}\.[\w-]{27,}"""
)


def _setting_paths(value: object, where: str = "") -> Iterator[tuple[str, Path]]:
    if isinstance(value, Path):
        yield where, value
    elif isinstance(value, BaseModel):
        for name in type(value).model_fields:
            yield from _setting_paths(getattr(value, name), f"{where}.{name}".lstrip("."))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _setting_paths(item, where)


def _settings(config: Path) -> Settings:
    """The settings of a copy.  A store outside ``.suzka`` would be left out silently, and an absolute path would make the
    restored subject write into the original: both are refused."""

    try:
        settings = load_settings(config)
    except Exception as error:
        raise BackupRefused("CONFIG_UNREADABLE", type(error).__name__) from None
    for where, path in _setting_paths(settings):
        if where not in _NOT_STATE and (path.is_absolute() or path.parts[:1] != (STATE,) or ".." in path.parts):
            raise BackupRefused("STATE_ELSEWHERE", f"{where} is not a relative path in {STATE}/")
    return settings


def _lock_path(settings: Settings) -> Path:
    path = settings.event_journal.path
    return path.with_name(f".{path.name}.lock")


@contextmanager
def _stopped(root: Path, settings: Settings) -> Iterator[None]:
    """Hold the Journal's own lock: refused while an API holds it, and no API can start until this is over."""

    try:
        descriptor = os.open(root / _lock_path(settings), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        raise BackupRefused("NOT_A_STATE", "no Journal lock file: this subject never ran here") from None
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise BackupRefused("RUNNING", "the API is running: stop it first") from None
        yield
    finally:
        os.close(descriptor)


def _walk(root: Path) -> dict[str, os.stat_result]:
    """Every file under ``root``.  A link or a special file is refused: a copy of it would not be the data."""

    found: dict[str, os.stat_result] = {}

    def fail(error: OSError) -> None:
        raise BackupRefused("UNREADABLE", type(error).__name__)

    for directory, names, files in os.walk(root, onerror=fail):
        for name in names + files:
            path = Path(directory, name)
            info, relative = path.lstat(), path.relative_to(root).as_posix()
            if not relative.isprintable():
                raise BackupRefused("STRANGE_FILE", ascii(relative))
            if stat.S_ISREG(info.st_mode):
                found[relative] = info
            elif not stat.S_ISDIR(info.st_mode):
                raise BackupRefused("STRANGE_FILE", relative)
    return found


def _same(before: Mapping[str, os.stat_result], after: Mapping[str, os.stat_result]) -> bool:
    def key(info: os.stat_result) -> tuple[int, ...]:
        return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    return before.keys() == after.keys() and all(key(before[name]) == key(after[name]) for name in before)


def _hash(path: Path) -> tuple[str, int]:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest(), os.fstat(source.fileno()).st_size


def _copy(source: Path, target: Path) -> str:
    """Returns the hash of the bytes that were READ, to compare with what then lies on the disk."""

    digest = hashlib.sha256()
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as output, source.open("rb") as data:
        while block := data.read(1024 * 1024):
            digest.update(block)
            output.write(block)
        output.flush()
        os.fsync(output.fileno())
    return digest.hexdigest()


def _copy_tree(source: Path, target: Path, names: Iterable[str]) -> dict[str, str]:
    """The files, and every directory even when it is empty; private whatever the source's modes were."""

    target.mkdir(mode=0o700, exist_ok=True)
    for directory, children, _ in os.walk(source):
        for child in children:
            (target / Path(directory, child).relative_to(source)).mkdir(mode=0o700, parents=True, exist_ok=True)
    return {name: _copy(source / name, target / name) for name in names}


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _staged(target: Path) -> Iterator[Path]:
    """A directory beside ``target`` that becomes it only when everything inside the block passed."""

    if target.is_symlink() or (target.exists() and (not target.is_dir() or any(target.iterdir()))):
        raise BackupRefused("TARGET_NOT_EMPTY")
    if not target.parent.is_dir():
        raise BackupRefused("TARGET_PARENT_MISSING")
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.partial-", dir=target.parent))
    try:
        yield staging
        try:
            staging.rename(target)  # onto nothing or an empty directory; anything else fails
        except OSError:
            raise BackupRefused("TARGET_NOT_EMPTY") from None
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    _sync_directory(target.parent)


def code_version(code: Path) -> tuple[str, bool]:
    def git(*args: str) -> str:
        # safe.directory: root copies a checkout that belongs to the service user; only this one directory is trusted
        line = ["git", "-c", f"safe.directory={code.resolve()}", "-C", str(code), *args]
        try:
            done = subprocess.run(line, capture_output=True, text=True, check=False, timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            raise BackupRefused("CODE_VERSION_UNKNOWN", "git did not run") from None
        if done.returncode != 0:
            raise BackupRefused("CODE_VERSION_UNKNOWN", "git could not read the checkout")
        return done.stdout.strip()

    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))


def model_file(path: Path) -> ModelEntry:
    return ModelEntry(name=path.name, sha256=_hash(path)[0], source="computed")


def model_sums(path: Path) -> list[ModelEntry]:
    """The lines of a SHA256SUMS file."""

    entries = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        if match is None:
            raise BackupRefused("MODEL_SUMS_UNREADABLE")
        entries.append(ModelEntry(name=Path(match[2]).name, sha256=match[1], source="recorded"))
    return entries


def create(root: Path, outside: Mapping[str, Path], target: Path, *, commit: tuple[str, bool], models: list[ModelEntry]) -> Manifest:
    """Copy the stopped subject in ``root`` (the directory that holds ``.suzka``) to ``target``.  ``outside`` names a source
    for each of ``OUTSIDE``.  The source is never written."""

    if set(outside) != set(OUTSIDE):
        raise BackupRefused("OUTSIDE_FILES", "exactly these are needed: " + ", ".join(OUTSIDE))
    if not models:
        raise BackupRefused("MODEL_UNKNOWN", "name at least one model file")
    root, target = root.resolve(), target.absolute()
    if (target.parent.resolve() / target.name).is_relative_to(root / STATE):
        raise BackupRefused("TARGET_IN_STATE")
    for name, path in outside.items():
        if path.is_symlink() or not path.is_file():
            raise BackupRefused("OUTSIDE_FILES", f"missing or not a plain file: {name}")
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if not line.lstrip().startswith("#") and _SECRET.search(line):
                raise BackupRefused("SECRET_IN_FILE", f"{name} line {number}")
    settings = _settings(outside[CONFIG])
    needed = [settings.event_journal.path, settings.agent_state.path, settings.memory.persist_directory / "chroma.sqlite3"]
    if settings.subject_history.enabled:
        needed.append(settings.subject_history.path)
    with _staged(target) as staging:
        with _stopped(root, settings):  # short: the API stays down only for this block
            copied_at = datetime.now(timezone.utc)
            before = _walk(root / STATE)
            lock = _lock_path(settings).relative_to(STATE).as_posix()
            set_aside = sorted(f"{STATE}/{name}" for name in before if name.rsplit("/", 1)[-1] == SECRET_FILE)
            for path in needed:
                if path.relative_to(STATE).as_posix() not in before:
                    raise BackupRefused("STATE_INCOMPLETE", str(path))
            experience = settings.memory.persist_directory.parent / "experience"
            if not (root / experience).is_dir() or not (root / settings.state_wal.directory).is_dir():
                raise BackupRefused("STATE_INCOMPLETE", f"{experience} or {settings.state_wal.directory}")
            wanted = [name for name in sorted(before) if name != lock and f"{STATE}/{name}" not in set_aside]
            read = {f"{STATE}/{name}": digest for name, digest in _copy_tree(root / STATE, staging / STATE, wanted).items()}
            if not _same(before, _walk(root / STATE)):
                raise BackupRefused("CHANGED_WHILE_COPYING", "something other than the API writes here")
        read |= {name: _copy(path, staging / name) for name, path in outside.items()}
        counts, open_work = count(staging, _settings(staging / CONFIG))
        if open_work:
            raise BackupRefused("UNFINISHED_WORK", ", ".join(open_work) + ": start the API once, stop it normally, and copy again")
        files = _entries(staging)
        if {entry.path: entry.sha256 for entry in files} != read:
            raise BackupRefused("COPY_DIFFERS", "the disk does not hold what was read")
        manifest = build(
            {
                "format": FORMAT,
                "copied_at": copied_at.isoformat(timespec="seconds"),
                "code_commit": commit[0],
                "code_modified": commit[1],
                "models": [model.model_dump() for model in models],
                "set_aside": set_aside,
                "counts": counts.model_dump(),
                "files": [entry.model_dump() for entry in files],
            }
        )
        (staging / MANIFEST_NAME).write_bytes(dump(manifest))
        os.chmod(staging / MANIFEST_NAME, 0o600)
    return manifest


def _entries(root: Path) -> list[FileEntry]:
    entries = []
    for name in sorted(_walk(root)):
        if name != MANIFEST_NAME:
            sha256, size = _hash(root / name)
            entries.append(FileEntry(path=name, sha256=sha256, size=size))
    return entries


@dataclass(frozen=True)
class Difference:
    missing: tuple[str, ...]
    extra: tuple[str, ...]
    changed: tuple[str, ...]


def _difference(root: Path, manifest: Manifest) -> Difference:
    expected, found = {e.path: e for e in manifest.files}, {e.path: e for e in _entries(root)}
    return Difference(
        missing=tuple(sorted(expected.keys() - found.keys())),
        extra=tuple(sorted(found.keys() - expected.keys())),
        changed=tuple(name for name in sorted(expected.keys() & found.keys()) if expected[name] != found[name]),
    )


def _count_differences(expected: Counts, found: Counts) -> list[str]:
    a, b = expected.model_dump(), found.model_dump()
    return [f"{name}: {a[name]} -> {b[name]}" for name in a if a[name] != b[name]]


def verify(root: Path) -> Manifest:
    """Refuse unless ``root`` is exactly the copy its manifest describes.  To be used BEFORE the first start; reads only."""

    root = root.absolute()
    manifest = load(root)
    names = {entry.path for entry in manifest.files}
    if not set(OUTSIDE) <= names or not all(name in OUTSIDE or name.startswith(f"{STATE}/") for name in names):
        raise BackupRefused("MANIFEST_DAMAGED", "it does not list the files of a copy")
    difference = _difference(root, manifest)
    for code, paths in (("FILE_MISSING", difference.missing), ("FILE_EXTRA", difference.extra), ("FILE_CHANGED", difference.changed)):
        if paths:
            raise BackupRefused(code, f"{len(paths)}: " + ", ".join(paths[:5]))
    counts, open_work = count(root, _settings(root / CONFIG))
    if different := _count_differences(manifest.counts, counts):
        raise BackupRefused("COUNT_DIFFERS", "; ".join(different))
    if open_work:
        raise BackupRefused("UNFINISHED_WORK", ", ".join(open_work))
    return manifest


def restore(bundle: Path, target: Path) -> Manifest:
    """Put a copy into ``target`` (absent or empty).  It appears there only after the check passed on the restored files."""

    bundle, target = bundle.absolute(), target.absolute()
    load(bundle)  # nothing is copied for a missing, damaged or unknown manifest
    names = sorted(_walk(bundle))
    with _staged(target) as staging:
        _copy_tree(bundle, staging, names)
        return verify(staging)


@dataclass(frozen=True)
class AfterStart:
    files: Difference
    counts: tuple[str, ...]
    open_work: tuple[str, ...]


def after_start(root: Path) -> AfterStart:
    """What a first start (and a normal stop, with no talk) changed in a restored directory."""

    root = root.absolute()
    manifest, settings = load(root), _settings(root / CONFIG)
    with _stopped(root, settings):
        difference = _difference(root, manifest)
        counts, open_work = count(root, settings)
    lock = _lock_path(settings).as_posix()
    extra = tuple(name for name in difference.extra if name != lock)
    return AfterStart(Difference(difference.missing, extra, difference.changed), tuple(_count_differences(manifest.counts, counts)), open_work)
