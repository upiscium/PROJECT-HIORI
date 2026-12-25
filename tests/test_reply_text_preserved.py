"""#158 again: the reply's own text survives chat, storage and the sleep summary; thoughts still do not."""

from pathlib import Path

import pytest

from hiori.models import DummyProvider
from test_fastapi_backend import _client, _settings as _backend_settings

REPLY = "x<y かつ z>0 のとき\n例:\nUser: こんにちは\nAssistant: やあ\nこの形だよ。"
RAW = f"<think>ひみつ\nUser: 内緒</think>{REPLY}<end_of_turn>"


class _ChatModel(DummyProvider):
    """A checkpoint with a chat template (the production kind)."""

    roles = True

    def uses_chat_roles(self) -> bool:
        return self.roles

    def generate_chat(self, system_text: str, user_text: str) -> str:
        return RAW

    def generate(self, prompt: str) -> str:
        return RAW


class _PlainModel(_ChatModel):
    """A checkpoint without one: it may write the next turns itself."""

    roles = False


def _run(tmp_path: Path, provider: DummyProvider) -> tuple[str, str, str]:
    settings = _backend_settings(tmp_path)
    settings = settings.model_copy(
        update={
            "subject_history": settings.subject_history.model_copy(
                update={"path": tmp_path / "private" / "subject_history" / "subject_history.sqlite3"}
            )
        }
    )
    with _client(tmp_path, settings=settings, provider=provider) as client:
        response = client.post("/api/chat", json={"message": "書き方を教えて"})
        assert response.status_code == 200
        memory = client.app.state.memory_system
        stored = memory.get_committed_episodic(response.json()["episode_id"]).record.response
        memory.save_episodic("つよい出来事", "返事", emotion_arousal=0.9, emotion_valence=0.0)
        assert client.post("/api/sleep/run").status_code == 200
        (summary,) = memory.db2.get()["documents"]
    return response.json()["response"], stored, summary


def test_chat_memory_and_summary_keep_the_text_of_a_chat_checkpoint(tmp_path: Path) -> None:
    reply, stored, summary = _run(tmp_path, _ChatModel())
    assert (reply, stored, summary) == (REPLY, REPLY, REPLY)


def test_a_plain_checkpoint_still_stops_at_the_turns_it_invents(tmp_path: Path) -> None:
    reply, stored, summary = _run(tmp_path, _PlainModel())
    assert (reply, stored, summary) == ("x<y かつ z>0 のとき\n例:",) * 3


@pytest.mark.parametrize("model", [_ChatModel, _PlainModel])
def test_no_thought_reaches_any_of_them(tmp_path: Path, model: type[_ChatModel]) -> None:
    for text in _run(tmp_path, model()):
        assert "ひみつ" not in text and "内緒" not in text and "<" not in text.replace("x<y", "")
