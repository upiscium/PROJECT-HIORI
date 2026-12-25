"""Which episodes a sleep summarises: the rules themselves, then the same thing through the real app."""

from collections.abc import Iterator
from itertools import count
from pathlib import Path

from pydantic import ValidationError
import pytest

from hiori.config import Settings, load_settings
from hiori.config.schema import SleepSettings
from hiori.learning.episode_selection import is_broken_text, select_episodes
from hiori.memory import EpisodicMemoryRecord
from hiori.models import DummyProvider
from test_fastapi_backend import _client, _settings as _backend_settings

ROOT = Path(__file__).resolve().parents[1]


def _episode(index: int, arousal: float, *, valence: float = 0.0, response: str = "返事") -> EpisodicMemoryRecord:
    return EpisodicMemoryRecord(
        id=f"ep-{index:03d}", user_input="話", response=response, emotion_arousal=arousal, emotion_valence=valence,
        created_at=f"2026-12-01T10:{index:02d}:00+00:00", context_id="ctx",
    )


def _ids(episodes: list[EpisodicMemoryRecord], rule: str = "ranked", *, done: tuple[str, ...] = (), limit: int = 8) -> list[str]:
    return [e.id for e in select_episodes(episodes, summarised=done, rule=rule, limit=limit)]  # type: ignore[arg-type]


# --- the rules


def test_ranked_takes_the_strongest_of_ordinary_chats_and_the_fixed_rule_takes_none() -> None:
    episodes = [_episode(i, arousal) for i, arousal in enumerate((0.10, 0.30, 0.05, 0.42, 0.20, 0.15))]
    assert _ids(episodes) == ["ep-003", "ep-001", "ep-004"]
    assert _ids(episodes, limit=2) == ["ep-003", "ep-001"]
    assert _ids(episodes, "high_emotion") == []


def test_a_strong_negative_valence_counts_and_equals_go_newest_first() -> None:
    episodes = [_episode(0, 0.1), _episode(1, 0.1, valence=-0.5), _episode(2, 0.1), _episode(3, 0.1)]
    assert _ids(episodes) == ["ep-001", "ep-003"]
    assert _ids(episodes[::-1]) == ["ep-001", "ep-003"]


def test_sleeping_again_never_walks_down_to_the_dull_half() -> None:
    episodes = [_episode(i, i / 100) for i in range(40)]
    done: list[str] = []
    rounds = []
    while chosen := _ids(episodes, done=tuple(done)):
        rounds.append(len(chosen))
        done += chosen
    assert rounds == [8, 8, 4]
    assert sorted(done) == [f"ep-{i:03d}" for i in range(20, 40)]


@pytest.mark.parametrize("rule", ["ranked", "high_emotion"])
def test_summarised_and_broken_episodes_are_left_out_of_both_rules(rule: str) -> None:
    episodes = [_episode(0, 0.9), _episode(1, 0.95, response=" "), _episode(2, 0.95, response="あ。" * 9), _episode(3, 0.1)]
    assert _ids(episodes, rule) == ["ep-000"]
    assert _ids(episodes, rule, done=("ep-000",)) == []


@pytest.mark.parametrize(
    "text",
    ["", " \n", "そうだね。そうだね。そうだね。", "うん\nうん\nうん\nでも", "はじめに。" + "同じことを言うね。" * 6, "それは大切" * 8],
)
def test_empty_or_repeating_text_is_broken(text: str) -> None:
    assert is_broken_text(text)


@pytest.mark.parametrize(
    "text",
    ["うん。", "うん。うん。", "はははははは", "そうだね。今日は晴れ。そうだね。散歩に行こう。", "- 卵\n- 牛乳\n- パン\n- 卵", "=" * 20 + "\n" + "表の中身。" + "説明" * 3 + "を読む。長めの本文がここに続いていく。"],
)
def test_ordinary_text_is_not(text: str) -> None:
    assert not is_broken_text(text)


# --- the settings


def test_the_default_rule_is_unchanged_everywhere() -> None:
    assert load_settings(ROOT / "config.yaml").sleep.selection == "high_emotion"
    raw = load_settings(ROOT / "config.yaml").sleep.model_dump()
    del raw["selection"], raw["ranked_max_episodes"]
    old = SleepSettings.model_validate(raw)
    assert (old.selection, old.ranked_max_episodes) == ("high_emotion", 8)
    for bad in ({"selection": "all"}, {"ranked_max_episodes": 0}, {"ranked_max_episodes": 129}):
        with pytest.raises(ValidationError):
            SleepSettings.model_validate(raw | bad)


# --- the real app


class _Model(DummyProvider):
    """Every reply and every summary is different, unless ``fixed`` says otherwise."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: Iterator[int] = count()
        self.fixed: str | None = None

    def generate(self, prompt: str) -> str:
        return f"{next(self.calls)}番目の文だよ。" if self.fixed is None else self.fixed


def _settings(tmp_path: Path, **sleep: object) -> Settings:
    settings = _backend_settings(tmp_path)
    return settings.model_copy(
        update={
            "subject_history": settings.subject_history.model_copy(
                update={"path": tmp_path / "private" / "subject_history" / "subject_history.sqlite3"}
            ),
            "sleep": settings.sleep.model_copy(update=sleep),
        }
    )


def _summaries(client: object) -> list[str]:
    return client.app.state.memory_system.db2.get()["documents"]  # type: ignore[attr-defined, no-any-return]


def test_ordinary_chats_are_summarised_once_by_hand_only(tmp_path: Path) -> None:
    settings = _settings(tmp_path, selection="ranked")
    with _client(tmp_path, settings=settings, provider=_Model()) as client:
        chats = [client.post("/api/chat", json={"message": f"話題{i}のこと"}).json()["episode_id"] for i in range(12)]
        assert _summaries(client) == []  # nothing starts by itself
        first = client.post("/api/sleep/run").json()
        assert len(first["selected_episode_ids"]) == len(first["semantic_memory_ids"]) == 6
        assert set(first["selected_episode_ids"]) < set(chats)
        assert first["learning_skipped_reason"] == "ranked_selection_summarises_only"
        assert first["adapter_id"] is None and not settings.sleep.dream_dataset_path.exists()
        assert client.post("/api/sleep/run").json()["selected_episode_ids"] == []
        assert len(_summaries(client)) == 6
    with _client(tmp_path, settings=settings, provider=_Model()) as client:  # and after a restart
        assert client.post("/api/sleep/run").json()["selected_episode_ids"] == []


def test_the_default_still_leaves_ordinary_chats_and_no_longer_repeats_a_strong_one(tmp_path: Path) -> None:
    with _client(tmp_path, settings=_settings(tmp_path), provider=_Model()) as client:
        for i in range(3):
            client.post("/api/chat", json={"message": f"話題{i}のこと"})
        assert client.post("/api/sleep/run").json()["selected_episode_ids"] == []
        strong = client.app.state.memory_system.save_episodic("つよい", "返事", emotion_arousal=0.9)
        first = client.post("/api/sleep/run").json()
        assert first["selected_episode_ids"] == [strong] and first["adapter_id"] is not None
        assert client.post("/api/sleep/run").json()["selected_episode_ids"] == []
        assert len(_summaries(client)) == 1


def test_an_unusable_summary_is_not_stored_and_can_be_tried_again(tmp_path: Path) -> None:
    model = _Model()
    with _client(tmp_path, settings=_settings(tmp_path, selection="ranked"), provider=model) as client:
        episode = client.post("/api/chat", json={"message": "はなし"}).json()["episode_id"]
        for model.fixed in ("<think>x</think>", "まとめ。" * 9):
            result = client.post("/api/sleep/run")
            assert result.status_code == 200
            assert result.json()["skipped_episode_ids"] == [episode]
            assert result.json()["selected_episode_ids"] == [] == _summaries(client)
        model.fixed = None
        assert client.post("/api/sleep/run").json()["selected_episode_ids"] == [episode]
        assert len(_summaries(client)) == 1
