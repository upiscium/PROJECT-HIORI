"""A full unfinished set must not end the conversation (survey 2026-12-25, F9/F20 of #281).

The app, its stores and the restart are the real ones; only the model is a dummy.  Motivations are added
directly instead of by the R16 driver, one after each reply, so that the test needs no background waiting.
"""

from collections.abc import Iterator
from pathlib import Path
import random

from fastapi.testclient import TestClient
import pytest

import hiori.attention.system as attention_system_module
from hiori.attention.common import ATTENTION_MAX_FOCUS, AttentionTargetKind
from hiori.attention.contracts import AttentionCandidateProjection, AttentionContinuity, AttentionEvent, AttentionSignalVector
from hiori.attention.policy import AttentionCompetitionResult
from hiori.attention.system import AttentionSystem
from hiori.config import Settings
from hiori.models import DummyProvider
from hiori.motivation import MotivationKind
from hiori.motivation.common import R13Reference, R13ReferenceKind
from test_attention_system_boundaries import _event, _projection
from test_fastapi_backend import _client, _settings as _backend_settings
from test_motivation_system import make_evidence, source_event

FULL = 32
TOPICS = ("とても悲しくて怖い事が起きた", "after", "旅行の計画を立てたい", "猫が窓辺で寝ている")


class _Provider(DummyProvider):
    def __init__(self, seed: int) -> None:
        super().__init__()
        self.random = random.Random(seed)
        self.replies = 0

    def generate(self, prompt: str) -> str:
        self.replies += 1
        return f"visible reply {self.replies}"

    def calculate_loss(self, context_text: str, target_text: str) -> float:
        return self.random.uniform(1.5, 4.0)


@pytest.fixture
def results(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[AttentionCompetitionResult]]:
    seen: list[AttentionCompetitionResult] = []
    real = attention_system_module.compete_attention

    def spy(*args: object, **kwargs: object) -> AttentionCompetitionResult:
        seen.append(real(*args, **kwargs))  # type: ignore[arg-type]
        return seen[-1]

    monkeypatch.setattr(attention_system_module, "compete_attention", spy)
    yield seen


def _settings(tmp_path: Path) -> Settings:
    settings = _backend_settings(tmp_path)
    return settings.model_copy(
        update={
            "subject_history": settings.subject_history.model_copy(
                update={"path": tmp_path / "private" / "subject_history" / "subject_history.sqlite3"}
            )
        }
    )


def _talk(client: TestClient, messages: list[str], *, grow: bool = False) -> list[int]:
    loop = client.app.state.main_loop  # type: ignore[attr-defined]
    motivation = loop._motivation_system
    codes: list[int] = []
    for message in messages:
        codes.append(client.post("/api/chat", json={"message": message}).status_code)
        count = len(motivation.snapshot().records)
        if grow and count < FULL:
            evidence = make_evidence(
                R13Reference(R13ReferenceKind.EXPERIENCE, f"overflow:source:{count:03}"),
                target=R13Reference(R13ReferenceKind.VALUE, f"overflow:target:{count:03}"),
                kind=MotivationKind.INTEREST,
                salience=0.3 + 0.6 * count / FULL,  # each new one displaces an older one from the focus
            )
            chat = loop._attention_system.snapshot().last_event  # the committed chat this Motivation comes from
            motivation.apply_evidence(
                evidence,
                source_event(evidence, chat.event_sequence, event_id=chat.event_id, recorded_at=chat.occurred_at),
            )
    return codes


def test_a_full_subject_keeps_talking_after_a_topic_change_and_after_a_restart(
    tmp_path: Path, results: list[AttentionCompetitionResult]
) -> None:
    settings = _settings(tmp_path)
    provider = _Provider(11)
    with _client(tmp_path, settings=settings, provider=provider) as client:
        first = [f"{TOPICS[index // 4 % 4]} {index}" for index in range(33)]
        assert _talk(client, first, grow=True) == [200] * 33
        motivation = client.app.state.main_loop._motivation_system
        before = motivation.snapshot()
        assert len(before.records) == FULL
        assert _talk(client, [f"{TOPICS[index // 4 % 4]} {index}" for index in range(33, 37)]) == [200] * 4
        # Letting a reference go never lets the Motivation go.
        assert motivation.snapshot() == before
    assert any(result.released_unfinished_ids for result in results)
    with _client(tmp_path, settings=settings, provider=provider) as client:
        assert _talk(client, [f"restart {index}" for index in range(2)]) == [200] * 2
        assert client.app.state.main_loop._motivation_system.snapshot().records == before.records
    assert all(len(result.unfinished_ids) <= ATTENTION_MAX_FOCUS for result in results)


def _universe(
    event: AttentionEvent, strengths: list[float], topic: list[float], round_: int
) -> tuple[AttentionCandidateProjection, ...]:
    """Every Motivation, plus the memories this message found (a new set for a new topic)."""

    motivations = []
    for index, strength in enumerate(strengths):
        stored = _projection(_event(1), kind=AttentionTargetKind.MOTIVATION, index=index)
        motivations.append(
            AttentionCandidateProjection._create(
                target=stored.target,
                source=stored.source,
                signals=AttentionSignalVector(strength=strength, persistence=0.5, uncertainty=0.2),
                event=event,
                availability=stored.availability,
                rendered_bytes=stored.rendered_bytes,
                rendered_digest=stored.rendered_digest,
            )
        )
    memories = tuple(
        _projection(
            event,
            index=1_000 * round_ + index,
            signals=AttentionSignalVector(activation=value, salience=value, context_compatibility=1.0),
        )
        for index, value in enumerate(topic)
    )
    return (*motivations, *memories)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_long_mixed_conversations_and_restarts_always_get_a_focus(seed: int) -> None:
    """One topic (42 turns), a new one (14), a restart (5), then mixed topics (60): no turn is refused."""

    draw = random.Random(seed)
    attention = AttentionSystem()
    strengths: list[float] = []
    released = 0
    topics = [[draw.uniform(0.3, 1.0) for _ in range(draw.randint(0, 16))] for _ in range(8)]
    plan = [0] * 42 + [1] * 14 + [2] * 5 + [draw.randrange(8) for _ in range(60)]
    for turn, topic in enumerate(plan):
        if len(strengths) < FULL:
            strengths.append(draw.uniform(0.0, 1.0))
        else:  # the driver keeps reviewing: strengths move although nothing new is admitted
            strengths[draw.randrange(FULL)] = draw.uniform(0.0, 1.0)
        event = _event(turn + 1)
        if turn == 56:
            attention = AttentionSystem(AttentionContinuity.from_json(attention.snapshot().canonical_bytes()))
        result = attention.refresh(_universe(event, strengths, topics[topic], topic), event)
        assert result.view.competition is not None and result.view.competition.focused_ids
        assert len(attention.snapshot().unfinished_ids) <= ATTENTION_MAX_FOCUS
        released += len(result.view.competition.released_unfinished_ids)
    assert released
