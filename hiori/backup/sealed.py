"""The two encrypted bundles: ``memory.age`` and ``secrets.age``, each for its own key, and the little that is said outside them.

age authenticates every part of a bundle for whoever holds the key, so a cut or changed bundle is refused.  It does not say who
made it: anyone with the public keys can make a bundle."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from typing import IO, Annotated, Literal

from pydantic import Field, ValidationError

from hiori.backup.bundle import Snapshot, _copy, _hash, _walk, staged, verify
from hiori.backup.manifest import MANIFEST_NAME, BackupRefused, Count, Manifest, Sha256, _Model, _relative, load

INDEX_NAME = "index.json"
MEMORY, SECRETS = "memory.age", "secrets.age"
RUN_NAME = "run.json"


class BundleEntry(_Model):
    name: str
    sha256: Sha256
    size: Count


class Index(_Model):
    """All that can be read without a key: no count, no name of a file, nothing about the talk."""

    format: Literal["hiori.backup-index/v1"]
    copied_at: str
    bundles: Annotated[tuple[BundleEntry, ...], Field(min_length=2, max_length=2)]


class _Run(_Model):
    format: Literal["hiori.backup-secrets/v1"]
    run_id: str


def find_age(given: Path | None) -> str:
    found = shutil.which(str(given) if given is not None else "age")
    if found is None:
        raise BackupRefused("AGE_MISSING", "age is not on the PATH (nix shell nixpkgs#age)")
    return found


def recipients(path: Path) -> list[str]:
    """The public keys of a file.  A file with a private key is refused: it has no place on the machine that encrypts."""

    text = path.read_text(encoding="utf-8", errors="replace")
    if "AGE-SECRET-KEY" in text.upper():
        raise BackupRefused("PRIVATE_KEY_HERE", "this file must hold the PUBLIC key only")
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if not lines or not all(line.startswith("age1") for line in lines):
        raise BackupRefused("PUBLIC_KEY_UNREADABLE", "expected lines that start with age1")
    return lines


# ------------------------------------------------------------------ encrypt


def _write_tar(root: Path, output: IO[bytes]) -> None:
    with tarfile.open(fileobj=output, mode="w|", format=tarfile.PAX_FORMAT) as archive:
        for directory, names, _ in os.walk(root):
            for name in sorted(names):
                item = tarfile.TarInfo(Path(directory, name).relative_to(root).as_posix())
                item.type, item.mode = tarfile.DIRTYPE, 0o700
                archive.addfile(item)
        for relative, info in sorted(_walk(root).items()):
            item = tarfile.TarInfo(relative)
            item.size, item.mode = info.st_size, 0o600
            with (root / relative).open("rb") as source:
                archive.addfile(item, source)


def _encrypt(age: str, keys: list[str], root: Path, target: Path) -> None:
    line = [age, "--encrypt", *(part for key in keys for part in ("--recipient", key))]
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as output:
        process = subprocess.Popen(line, stdin=subprocess.PIPE, stdout=output, stderr=subprocess.DEVNULL)
        assert process.stdin is not None
        try:
            _write_tar(root, process.stdin)
            process.stdin.close()
            failed = process.wait() != 0
        except BrokenPipeError:
            failed = True
        finally:
            _end(process)
        if failed:
            raise BackupRefused("AGE_FAILED", "age did not encrypt")
        os.fsync(output.fileno())


def _end(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.kill()
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
    process.wait()


def separate(memory_keys: list[str], secret_keys: list[str]) -> None:
    if set(memory_keys) & set(secret_keys):
        raise BackupRefused("KEYS_NOT_SEPARATE", "the two bundles need different keys")


def seal(snapshot: Snapshot, target: Path, *, age: str, memory_keys: list[str], secret_keys: list[str]) -> Index:
    """Write the two bundles and the index to ``target`` (absent or empty)."""

    separate(memory_keys, secret_keys)
    run = _Run(format="hiori.backup-secrets/v1", run_id=snapshot.manifest.run_id)
    (snapshot.secrets / RUN_NAME).write_text(run.model_dump_json(), encoding="utf-8")
    with staged(target.absolute()) as staging:
        entries = []
        for name, keys, root in ((MEMORY, memory_keys, snapshot.memory), (SECRETS, secret_keys, snapshot.secrets)):
            _encrypt(age, keys, root, staging / name)
            sha256, size = _hash(staging / name)
            entries.append(BundleEntry(name=name, sha256=sha256, size=size))
        index = Index(format="hiori.backup-index/v1", copied_at=snapshot.manifest.copied_at, bundles=tuple(entries))
        with os.fdopen(os.open(staging / INDEX_NAME, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as output:
            output.write(index.model_dump_json(indent=1).encode() + b"\n")
            output.flush()
            os.fsync(output.fileno())
    return index


# ------------------------------------------------------------------ decrypt


def read_index(root: Path) -> Index:
    """The index, after both bundles were compared with it.  Needs no key: also a check after the bundles were moved."""

    path = root / INDEX_NAME
    if path.is_symlink() or not path.is_file():
        raise BackupRefused("INDEX_MISSING")
    try:
        index = Index.model_validate_json(path.read_bytes()[:65536])
    except ValidationError:
        raise BackupRefused("INDEX_DAMAGED") from None
    if [entry.name for entry in index.bundles] != [MEMORY, SECRETS]:
        raise BackupRefused("INDEX_DAMAGED", "it must name the two bundles")
    for entry in index.bundles:
        bundle = root / entry.name
        if bundle.is_symlink() or not bundle.is_file():
            raise BackupRefused("BUNDLE_MISSING", entry.name)
        if _hash(bundle) != (entry.sha256, entry.size):
            raise BackupRefused("BUNDLE_CHANGED", entry.name)
    return index


def read_keys(text: str) -> bytes:
    """The private keys of what a person typed or piped in.  They go to age through a pipe: not to a file, an argument or a log."""

    lines = [line.strip() for line in text.splitlines() if line.strip().upper().startswith("AGE-SECRET-KEY-")]
    if not lines:
        raise BackupRefused("KEY_MISSING", "no private key was given")
    return ("\n".join(lines) + "\n").encode()


@contextmanager
def _decrypting(age: str, keys: bytes, bundle: Path) -> Iterator[IO[bytes]]:
    process = subprocess.Popen(
        [age, "--decrypt", "--identity", "-", str(bundle)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    assert process.stdin is not None and process.stdout is not None and process.stderr is not None
    problem: Exception | None = None
    try:
        try:
            process.stdin.write(keys)
            process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            yield process.stdout
            while process.stdout.read(1024 * 1024):
                pass  # to the end: age checks the last part only there
        except (tarfile.TarError, EOFError) as error:
            problem = error
            while process.stdout.read(1024 * 1024):
                pass
        said = process.stderr.read(65536)
        if process.wait() != 0:
            # age's own words are not shown: they can quote what was typed
            if b"no identity matched" in said:
                raise BackupRefused("WRONG_KEY", f"{bundle.name}: not this key, or the beginning of the bundle is damaged")
            raise BackupRefused("KEY_UNREADABLE" if b"identit" in said or b"secret key" in said else "BUNDLE_DAMAGED", bundle.name)
        if problem is not None:
            raise BackupRefused("BUNDLE_DAMAGED", f"{bundle.name}: not an archive of a copy")
    finally:
        _end(process)


def _open(age: str, keys: bytes, bundle: Path, target: Path) -> None:
    target.mkdir(mode=0o700)
    with _decrypting(age, keys, bundle) as plain:
        with tarfile.open(fileobj=plain, mode="r|") as archive:
            for item in archive:
                try:
                    path = target / _relative(item.name)
                except ValueError:
                    raise BackupRefused("BUNDLE_DAMAGED", f"{bundle.name}: a path that leaves the copy") from None
                if item.isdir():
                    path.mkdir(mode=0o700, parents=True, exist_ok=True)
                    continue
                source = archive.extractfile(item) if item.isreg() else None
                if source is None or os.path.lexists(path):
                    raise BackupRefused("BUNDLE_DAMAGED", f"{bundle.name}: a link, a special file or a name twice")
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with source, path.open("xb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)


def unseal(root: Path, work: Path, *, age: str, keys: bytes) -> tuple[Path, Manifest]:
    """Decrypt both bundles into the private working place, join them, and refuse unless the result is exactly the copy."""

    index = read_index(root)
    tree, secrets = work / "opened", work / "opened-secrets"
    _open(age, keys, root / MEMORY, tree)
    _open(age, keys, root / SECRETS, secrets)
    manifest = load(tree)
    try:
        run = _Run.model_validate_json((secrets / RUN_NAME).read_bytes())
    except (OSError, ValidationError):
        raise BackupRefused("BUNDLE_DAMAGED", f"{SECRETS}: not a bundle of secrets") from None
    if run.run_id != manifest.run_id:
        raise BackupRefused("PAIR_DIFFERS", "the two bundles are from different runs")
    if index.copied_at != manifest.copied_at:
        raise BackupRefused("INDEX_DAMAGED", "its time is not the time inside the bundle")
    for name in sorted(_walk(secrets)):
        if name != RUN_NAME:
            if name == MANIFEST_NAME or os.path.lexists(tree / name):
                raise BackupRefused("BUNDLE_DAMAGED", "a file is in both bundles")
            _copy(secrets / name, tree / name)
    return tree, verify(tree, work)


def secrets_inside(manifest: Manifest) -> str:
    return "、".join(entry.path for entry in manifest.secrets) or "なし(空の束)"


def describe(index: Index) -> str:
    return "\n".join([f"写した日時: {index.copied_at}"] + [f"{b.name}: {b.size:,} バイト、sha256 {b.sha256}" for b in index.bundles])
