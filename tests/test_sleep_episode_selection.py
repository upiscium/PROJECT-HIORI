"""Which episodes a sleep summarises: the rules themselves, then the same thing through the real app."""

from collections.abc import Iterator
from itertools import count
import json
from pathlib import Path
from time import perf_counter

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
    [
        "", " \n", "あ。" * 9, "うん…" * 9, "うん\n" * 8, "はじめに。" + "同じことを言うね。" * 6, "それは大切" * 8,
        "I am here for you. " * 5, "I really think that you should take a rest today, my friend. " * 15,
        "今日はとてもよく晴れているから、少しだけ遠くまで歩いて、川のそばで休もうと思っているんだ、" * 12,
        "そうだね。\nでもね。\n" * 6,
    ],
)
def test_empty_or_looping_text_is_broken(text: str) -> None:
    assert is_broken_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "うん。", "うん。うん。", "はははははは", "あ" + "は" * 32, "あは" * 20, "★" * 30, "ありがとう。ありがとう。ありがとう。",
        "おめでとう！おめでとう！おめでとう！本当に嬉しいよ！", "やった！やった！やった！合格したんだね、すごいよ！",
        "A: はい\nB: いいえ\nA: はい\nB: いいえ\nA: はい\nB: いいえ",
        "<ul>\n" + "".join(f"<li>\n品物{i}\n</li>\n" for i in range(9)) + "</ul>",
        "| 名前 | 数 |\n" + "|---" * 12 + "|\n| 卵 | 3 |", "\n".join(f"- 手順{i}: 混ぜる" for i in range(9)),
    ],
)
def test_ordinary_text_is_not(text: str) -> None:
    assert not is_broken_text(text)


def test_a_very_long_reply_is_checked_quickly() -> None:
    started = perf_counter()
    for text in ("a" * 20000 + "b", "ab" * 10000 + "c" * 20001, "".join(chr(0x4E00 + i % 199) for i in range(40000))):
        is_broken_text(text)
    assert perf_counter() - started < 5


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
        self.unusable: tuple[str, ...] = ()
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        if prompt.startswith("Extract one concise"):
            self.prompts.append(prompt)
            if any(f"User: {word}\n" in prompt for word in self.unusable):
                return "<think>x</think>"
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
    model = _Model()
    with _client(tmp_path, settings=_settings(tmp_path), provider=model) as client:
        for i in range(3):
            client.post("/api/chat", json={"message": f"話題{i}のこと"})
        assert client.post("/api/sleep/run").json()["selected_episode_ids"] == []
        strong = client.app.state.memory_system.save_episodic("つよい", "返事", emotion_arousal=0.9)
        first = client.post("/api/sleep/run").json()
        assert first["selected_episode_ids"] == [strong] and first["adapter_id"] is not None
        assert "from this high-emotion episode." in model.prompts[-1]
        assert _rows(client) == 1

        for name in ("つよい2", "つよい3"):
            client.app.state.memory_system.save_episodic(name, "返事", emotion_arousal=0.9)
        assert len(client.post("/api/sleep/run").json()["selected_episode_ids"]) == 2
        assert _rows(client) == 3  # learning still uses every strong episode, not only the new ones
        again = client.post("/api/sleep/run").json()
        assert again["selected_episode_ids"] == [] and again["adapter_id"] is not None
        assert _rows(client) == 3 == len(_summaries(client))


def _rows(client: object) -> int:
    path = client.app.state.settings.sleep.dream_dataset_path  # type: ignore[attr-defined]
    return len(path.read_text(encoding="utf-8").splitlines())


def _save(client: object, *names: str) -> dict[str, str]:
    """Episodes of falling strength, all below the fixed rule."""

    memory = client.app.state.memory_system  # type: ignore[attr-defined]
    return {name: memory.save_episodic(name, "返事", emotion_arousal=0.5 - i / 100) for i, name in enumerate(names)}


def test_an_unusable_summary_in_the_middle_gives_its_place_to_the_next(tmp_path: Path) -> None:
    model = _Model()
    with _client(tmp_path, settings=_settings(tmp_path, selection="ranked", ranked_max_episodes=3), provider=model) as client:
        ids = _save(client, *"ABCDEFGHIJ")
        model.unusable = ("B",)
        result = client.post("/api/sleep/run").json()
        assert result["selected_episode_ids"] == [ids[name] for name in "ACD"]
        assert result["skipped_episode_ids"] == [ids["B"]]
        store = client.app.state.memory_system.db2.get()
        sources = {key: json.loads(row["source_episode_ids"]) for key, row in zip(store["ids"], store["metadatas"], strict=True)}
        assert [sources[key] for key in result["semantic_memory_ids"]] == [[ids[name]] for name in "ACD"]
        assert all("from this episode." in prompt for prompt in model.prompts)

        model.unusable = tuple("ABCDEFGHIJ")
        model.prompts.clear()
        assert client.post("/api/sleep/run").json()["selected_episode_ids"] == []
        assert len(model.prompts) == 2  # B and E: the upper half has no more


def test_model_calls_stay_within_twice_the_limit(tmp_path: Path) -> None:
    model = _Model()
    model.unusable = tuple("ABCDEFGHIJ")
    with _client(tmp_path, settings=_settings(tmp_path, selection="ranked", ranked_max_episodes=2), provider=model) as client:
        _save(client, *"ABCDEFGHIJ")
        assert len(client.post("/api/sleep/run").json()["skipped_episode_ids"]) == 4 == len(model.prompts)


def test_either_record_of_a_summary_is_enough(tmp_path: Path) -> None:
    model = _Model()
    with _client(tmp_path, settings=_settings(tmp_path, selection="ranked"), provider=model) as client:
        memory = client.app.state.memory_system
        ids = _save(client, "A", "B")
        assert client.post("/api/sleep/run").json()["selected_episode_ids"] == [ids["A"]]
        memory.db2.delete(ids=memory.db2.get()["ids"])  # only the authority is left
        assert client.post("/api/sleep/run").json()["selected_episode_ids"] == []
        old = _save(client, "C", "D", "E", "F")["C"]
        memory.save_legacy_semantic("むかしの要約", source_episode_ids=[old])  # only the searchable copy
        assert old not in client.post("/api/sleep/run").json()["selected_episode_ids"]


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
