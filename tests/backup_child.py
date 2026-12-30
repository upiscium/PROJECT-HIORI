"""A child process for tests/test_backup.py: the real application with the dummy model and made-up talk, in ROOT/.suzka.

    python tests/backup_child.py ROOT TURNS [finalize|idle|wait|rich]

Runs TURNS durable chat turns and stops normally.  finalize: SIGKILL inside the LAST turn, after the Journal prepared it.  idle:
SIGKILL after the last turn.  wait: prints UP and stays up until stdin closes.  rich: also a
sleep that makes a Semantic record, and a reviewed experience that becomes a Goal with R16 Decisions.  A process of its own: the settings are the
relative ones production uses, and tests/conftest.py would switch SubjectHistory off for those."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
import os
from pathlib import Path
import signal
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from hiori.api.server import create_app  # noqa: E402
from hiori.config.settings import load_settings  # noqa: E402
from hiori.memory import memory_index  # noqa: E402
from hiori.memory.episodic_participant import MemoryEpisodicParticipant  # noqa: E402

from hiori.runtime.agent_runtime import AgentEventType  # noqa: E402
from hiori.runtime.event_journal import EventLifecycle  # noqa: E402


def die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


class FakeEmbedder(memory_index.SentenceTransformerEmbedder):
    """The size of the production model's vectors, without the model."""

    def __init__(self, settings: object) -> None:
        self._settings = settings  # type: ignore[assignment]

    def _encode(self, prefix: str, texts: Sequence[str]) -> memory_index.Vectors:
        rows = np.array([np.random.default_rng(zlib.crc32(text.encode())).normal(size=256) for text in texts], dtype=np.float32)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)  # type: ignore[no-any-return]


def until(ready: Callable[[], object]) -> None:
    end = time.monotonic() + 60
    while not ready():
        assert time.monotonic() < end
        time.sleep(0.02)


def rich(client: TestClient) -> None:
    state = client.app.state  # type: ignore[attr-defined]
    client.app.state.memory_system.save_episodic("made up sleep", "made up answer", emotion_arousal=0.9)  # type: ignore[attr-defined]
    assert client.post("/api/sleep/run").json()["semantic_memory_ids"]
    assert client.post("/api/r16/driver/activate").status_code == 200
    said = client.post("/api/chat", json={"message": "作り話のうれしい出来事", "attachments": []}).json()
    until(lambda: any(r.target.reference == said["experience_id"] for r in state.main_loop.export_motivation_state().records))
    asked = client.post("/api/chat", json={"message": f"REVIEW_EXPERIENCE:{said['experience_id']}", "attachments": []}).json()
    ticket = asked["command_ticket"]["ticket_id"]
    until(lambda: client.get(f"/api/chat/commands/{ticket}").json()["status"] == "adopted")
    until(lambda: any(r.event_type is AgentEventType.PLAN_PREVIEW_REVIEW and r.lifecycle is EventLifecycle.COMPLETED for r in state.event_journal.records))


def main(root: str, turns: int, mode: str = "") -> None:
    os.chdir(root)
    memory_index.SentenceTransformerEmbedder.__init__ = FakeEmbedder.__init__  # type: ignore[method-assign, assignment]
    memory_index.SentenceTransformerEmbedder._encode = FakeEmbedder._encode  # type: ignore[method-assign, assignment]
    app = create_app(load_settings(Path("config.yaml")))
    with TestClient(app) as client:
        session = client.post("/api/chat/sessions", json={"title": "made up"}).json()["session_id"] if turns else ""
        for index in range(turns):
            if mode == "finalize" and index == turns - 1:
                MemoryEpisodicParticipant.finalize = lambda *args, **kwargs: die()  # type: ignore[assignment, method-assign, misc]
            request = f"{time.time_ns()}-{index}"
            client.post("/api/chat/turns", json={"request_id": request, "message": f"作り話 {index}", "attachments": [], "chat_session_id": session})
            end = time.monotonic() + 60
            while client.get(f"/api/chat/turns/{request}").json()["state"] != "COMPLETED":
                assert time.monotonic() < end
                time.sleep(0.01)
        if mode == "rich":
            rich(client)
        if app.state.memory_system.memory_index is not None:
            index = app.state.memory_system.memory_index
            assert index.wait_until_indexed(60.0)
        if mode == "idle":
            die()
        if mode == "wait":
            print("UP", flush=True)
            sys.stdin.read()
        state = app.state
        print(json.dumps({
            "episodes": state.memory_system.db1.count(),
            "experiences": len(list(Path(".suzka/experience/records").iterdir())),
            "sequence": state.agent_state_store.load().last_processed_event_sequence,
        }))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *sys.argv[3:])
