"""A talk must not leave files open: the API stays up for weeks, and at the limit of open files every talk fails."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hiori.memory.episodic_participant import MemoryEpisodicParticipant
from hiori.runtime.transaction_coordinator import ParticipantDivergedError, ParticipantUnavailableError

from test_fastapi_backend import _client

STAGING = ".r07-episodic-pending"

pytestmark = pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="needs /proc")


def _open_files(under: Path) -> list[str]:
    found = []
    for name in os.listdir("/proc/self/fd"):
        try:
            found.append(os.readlink(f"/proc/self/fd/{name}"))
        except OSError:  # the listing's own descriptor
            continue
    return [path for path in found if path.startswith(str(under)) and STAGING in path]


def _memory(tmp_path: Path) -> Any:
    (tmp_path / STAGING).mkdir(mode=0o700)
    return SimpleNamespace(settings=SimpleNamespace(memory=SimpleNamespace(persist_directory=tmp_path)))


def _load(memory: Any, name: str) -> Any:
    return MemoryEpisodicParticipant._load_memory_optional(memory, name)


def test_a_missing_record_leaves_nothing_open(tmp_path: Path) -> None:
    memory = _memory(tmp_path)
    for _ in range(5):
        assert _load(memory, "none.json") is None
    assert _open_files(tmp_path) == []


def test_an_unreadable_or_wrong_record_leaves_nothing_open(tmp_path: Path) -> None:
    memory = _memory(tmp_path)
    (tmp_path / STAGING / "link.json").symlink_to("elsewhere")
    wrong = tmp_path / STAGING / "wrong.json"
    wrong.write_text("[]")
    wrong.chmod(0o600)
    with pytest.raises(ParticipantUnavailableError):
        _load(memory, "link.json")
    with pytest.raises(ParticipantDivergedError):
        _load(memory, "wrong.json")
    assert _open_files(tmp_path) == []


def test_the_directory_is_closed_only_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second close could hit a file that another thread has opened in between."""

    closed: list[int] = []
    real_close, real_mkdir = os.close, os.mkdir

    def close(descriptor: int) -> None:
        closed.append(descriptor)
        real_close(descriptor)  # raises for a descriptor that is closed already

    def refuse(*args: Any, **kwargs: Any) -> None:
        closed.clear()
        raise PermissionError

    memory = SimpleNamespace(settings=SimpleNamespace(memory=SimpleNamespace(persist_directory=tmp_path)))
    monkeypatch.setattr(os, "mkdir", refuse)
    monkeypatch.setattr(os, "close", close)
    with pytest.raises(PermissionError):
        MemoryEpisodicParticipant._open_staging_descriptor(memory, create=True)
    monkeypatch.setattr(os, "mkdir", real_mkdir)
    assert len(closed) == 1


def test_talks_do_not_add_open_files(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        for number in range(6):
            assert client.post("/api/chat", json={"message": f"記録 {number}"}).status_code == 200
            assert _open_files(tmp_path) == []
