"""``emotion.surprise_enabled: false``: nothing is calculated, nothing is invented, and the switch goes back."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import pytest

from hiori.config import Settings, load_settings
from hiori.config.schema import EmotionSettings
from hiori.experience import ExperienceMeasurementInvalidReason
from hiori.memory import ExperienceStore
from hiori.runtime.conversation_trace import TraceParameters
from test_fastapi_backend import _client, _settings as _backend_settings
from test_r16_ip6b_driver import _activate, _chat, _interest, _settled
from test_sleep_episode_selection import _Model, _episode, select_episodes

ROOT = Path(__file__).resolve().parents[1]


class _Counting(_Model):
    def __init__(self) -> None:
        super().__init__()
        self.losses = 0

    def calculate_loss(self, context_text: str, target_text: str) -> float:
        self.losses += 1
        return 3.0


def _settings(tmp_path: Path, *, surprise: bool, **trace: object) -> Settings:
    settings = _backend_settings(tmp_path)
    private = tmp_path / "private"
    return settings.model_copy(
        update={
            "subject_history": settings.subject_history.model_copy(
                update={"path": private / "subject_history" / "subject_history.sqlite3"}
            ),
            "emotion": settings.emotion.model_copy(update={"surprise_enabled": surprise}),
            "conversation_trace": settings.conversation_trace.model_copy(update={"enabled": True, **trace}),
            "sleep": settings.sleep.model_copy(update={"selection": "ranked"}),
        }
    )


def _record(client: Any, settings: Settings, experience_id: str) -> Any:
    store = ExperienceStore.from_memory_root(settings.memory.persist_directory)
    return store.load_committed_current(experience_id).record


def test_it_is_on_unless_switched_off() -> None:
    raw = load_settings(ROOT / "config.yaml").emotion.model_dump()
    assert raw.pop("surprise_enabled") is True
    assert EmotionSettings.model_validate(raw).surprise_enabled is True


def test_off_calculates_nothing_and_on_again_continues_from_the_same_calibration(tmp_path: Path) -> None:
    model = _Counting()
    on, off = _settings(tmp_path, surprise=True), _settings(tmp_path, surprise=False)
    with _client(tmp_path, settings=on, provider=model) as client:
        measured = _chat(client, "はじめの話")
        loop = client.app.state.main_loop
        calibration, optimal = loop.loss_calibration.export(), loop.emotion_engine.state.optimal_loss
        assert model.losses == 1 and calibration[0].count == 1
        assert loop.emotion_engine.state.arousal > 0.0

    with _client(tmp_path, settings=off, provider=model) as client:
        first, second = _chat(client, "つぎの話"), _chat(client, "そのつぎの話")
        loop = client.app.state.main_loop
        assert model.losses == 1
        assert loop.loss_calibration.export() == calibration
        state = loop.emotion_engine.state
        assert state.optimal_loss == optimal
        assert second["emotion"]["arousal"] <= first["emotion"]["arousal"] < measured["emotion"]["arousal"]
        record = _record(client, off, first["experience_id"])
        assert record.measurement.invalid_reason is ExperienceMeasurementInvalidReason.DISABLED
        assert record.measurement.calibrated_novelty is None and record.appraisal.novelty is None
        assert record.subjective_salience == 0.0
        # What was measured before stays as it was.
        assert _record(client, off, measured["experience_id"]).measurement.valid is True

    with _client(tmp_path, settings=on, provider=model) as client:
        again = _chat(client, "また測る")
        assert model.losses == 2
        assert client.app.state.main_loop.loss_calibration.export()[0].count == 2
        assert _record(client, on, again["experience_id"]).measurement.valid is True
        assert _record(client, on, first["experience_id"]).measurement.valid is False


def test_two_hours_of_base_keep_the_average_length_of_the_short_term_memory(tmp_path: Path) -> None:
    def hours(settings: Settings, message: str) -> float:
        with _client(tmp_path, settings=settings, provider=_Counting()) as client:
            _chat(client, message)
            item = client.app.state.main_loop.conversation_trace.state.contexts[0].items[-1]
            assert item.surprise_measured is False
            return item.stability_hours * math.log(1 / settings.conversation_trace.forget_below)

    default = TraceParameters()
    average = default.base_stability_hours * (1 + default.surprise_gain * 0.5) * math.log(1 / default.forget_below)
    assert average == pytest.approx(3.2, abs=0.05)
    assert hours(_settings(tmp_path, surprise=False), "一") == pytest.approx(average / 2)
    assert hours(_settings(tmp_path, surprise=False, base_stability_hours=2.0), "二") == pytest.approx(average)


def test_chat_raises_no_interest_and_a_review_request_on_it_is_held(tmp_path: Path) -> None:
    with _client(tmp_path, settings=_settings(tmp_path, surprise=False), provider=_Counting()) as client:
        _activate(client)
        target = _chat(client, "見直したい話")
        asked = _chat(client, f"REVIEW_EXPERIENCE:{target['experience_id']}")
        view = _settled(client, asked["command_ticket"]["ticket_id"])
        assert (view["status"], view["reason"]) == ("hold", "motivation_unavailable")
        assert client.app.state.main_loop.export_motivation_state().records == ()
    with _client(tmp_path, settings=_settings(tmp_path, surprise=True), provider=_Counting()) as client:
        _interest(client, _chat(client, "測る話")["experience_id"])


def test_ranked_takes_the_newest_while_off(tmp_path: Path) -> None:
    old_and_strong = [_episode(i, 0.5) for i in range(4)]
    new = [_episode(i, 0.0) for i in range(4, 10)]
    ids = [e.id for e in select_episodes(old_and_strong + new, summarised=(), rule="ranked", limit=8, newest_first=True)]
    assert ids == [f"ep-{i:03d}" for i in range(9, 1, -1)]
    rest = select_episodes(old_and_strong + new, summarised=ids, rule="ranked", limit=8, newest_first=True)
    assert [e.id for e in rest] == ["ep-001", "ep-000"]
    assert select_episodes(new, summarised=(), rule="high_emotion", limit=8, newest_first=True) == []

    with _client(tmp_path, settings=_settings(tmp_path, surprise=False), provider=_Counting()) as client:
        strong = client.app.state.memory_system.save_episodic("まえの話", "返事", emotion_arousal=0.6)
        time.sleep(0.01)
        chats = [_chat(client, f"話題{i}のこと")["episode_id"] for i in range(10)]
        first = client.post("/api/sleep/run").json()["selected_episode_ids"]
        assert sorted(first) == sorted(chats[2:])
        second = client.post("/api/sleep/run").json()["selected_episode_ids"]
        assert sorted(second) == sorted([strong, *chats[:2]])
