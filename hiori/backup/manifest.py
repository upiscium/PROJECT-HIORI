"""The manifest of a backup: what was copied, how much is in it, and up to which event."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, cast

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, model_validator

FORMAT = "hiori.backup-manifest/v1"
MANIFEST_NAME = "manifest.json"
MAX_MANIFEST_BYTES = 64 * 1024 * 1024


class BackupRefused(Exception):
    """A copy that must not be made, or must not be started.  ``code`` is fixed; ``detail`` never holds file contents."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}" if detail else code)


def _relative(value: str) -> str:
    path = PurePosixPath(value)
    if value != str(path) or path.is_absolute() or not path.parts or ".." in path.parts or not value.isprintable():
        raise ValueError("not a plain relative path")
    return value


RelativePath = Annotated[str, AfterValidator(_relative)]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Count = Annotated[int, Field(ge=0)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class FileEntry(_Model):
    path: RelativePath
    sha256: Sha256
    size: Count


class ModelEntry(_Model):
    """A model file that is NOT in the copy.  ``recorded``: the hash was read from a SHA256SUMS file, not calculated now."""

    name: Annotated[str, Field(min_length=1)]
    sha256: Sha256
    source: Literal["computed", "recorded"]


class Counts(_Model):
    journal_last_sequence: Count
    journal_last_record_hash: Sha256
    journal_live_records: Count
    journal_archive_alerts: Count
    agent_state_last_sequence: Count
    chroma: dict[str, Count]  # collection -> rows (episodes, and the older semantic rows)
    experiences: Count
    semantic: Count
    sqlite: dict[str, dict[str, Count]]  # path under the state directory -> table -> rows


class Manifest(_Model):
    format: Literal["hiori.backup-manifest/v1"]
    run_id: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]  # the same in both bundles of one run
    copied_at: str
    code_commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    code_modified: bool
    models: tuple[ModelEntry, ...]
    secrets: tuple[FileEntry, ...]  # these are in the OTHER bundle, under its own key
    counts: Counts
    files: tuple[FileEntry, ...]
    digest: Sha256

    @model_validator(mode="after")
    def _check(self) -> Manifest:
        if datetime.fromisoformat(self.copied_at).tzinfo is None:
            raise ValueError("copied_at has no time zone")
        for entries in (self.files, self.secrets):
            paths = [entry.path for entry in entries]
            if paths != sorted(set(paths)):
                raise ValueError("files are not unique and sorted")
        if {entry.path for entry in self.files} & {entry.path for entry in self.secrets}:
            raise ValueError("a file is in both bundles")
        if self.digest != digest_of(self.model_dump(mode="json")):
            raise ValueError("the manifest does not match its own digest")
        return self


def digest_of(body: dict[str, object]) -> str:
    """Finds a damaged manifest.  It does NOT prove who wrote it."""

    rest = {key: value for key, value in body.items() if key != "digest"}
    return hashlib.sha256(json.dumps(rest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build(body: dict[str, object]) -> Manifest:
    return parse(json.dumps({**body, "digest": digest_of(body)}, ensure_ascii=False).encode())


def dump(manifest: Manifest) -> bytes:
    return (json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=1) + "\n").encode()


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def parse(raw: bytes) -> Manifest:
    try:
        body = json.loads(raw, object_pairs_hook=_no_duplicates)
    except (ValueError, RecursionError):
        raise BackupRefused("MANIFEST_DAMAGED", "not readable as JSON") from None
    if not isinstance(body, dict):
        raise BackupRefused("MANIFEST_DAMAGED", "not an object")
    if body.get("format") != FORMAT:
        raise BackupRefused("MANIFEST_UNKNOWN_VERSION", f"this code reads only {FORMAT}")
    try:
        return Manifest.model_validate_json(json.dumps(body, ensure_ascii=False))
    except ValidationError as error:
        first = cast(dict[str, object], error.errors(include_input=False, include_url=False)[0])
        raise BackupRefused("MANIFEST_DAMAGED", str(first["msg"])) from None


def load(root: Path) -> Manifest:
    path = root / MANIFEST_NAME
    if path.is_symlink() or not path.is_file():
        raise BackupRefused("MANIFEST_MISSING")
    if path.stat().st_size > MAX_MANIFEST_BYTES:
        raise BackupRefused("MANIFEST_DAMAGED", "too large")
    return parse(path.read_bytes())
