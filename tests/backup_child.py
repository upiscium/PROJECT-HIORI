"""A child process for tests/test_backup.py: the real application with the dummy model and made-up talk, in ROOT/.suzka.

    python tests/backup_child.py ROOT TURNS [finalize|idle|wait]

Runs TURNS durable chat turns and stops normally.  finalize: SIGKILL inside the LAST turn, after the Journal prepared it.  idle:
SIGKILL after the last turn.  wait: prints UP and stays up until stdin closes.  A process of its own: the settings are the
relative ones production uses, and tests/conftest.py would switch SubjectHistory off for those."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from hiori.api.server import create_app  # noqa: E402
from hiori.config.settings import load_settings  # noqa: E402
from hiori.memory.episodic_participant import MemoryEpisodicParticipant  # noqa: E402


def die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


def main(root: str, turns: int, mode: str = "") -> None:
    os.chdir(root)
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
