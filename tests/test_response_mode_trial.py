"""The trial of the response mode on the 271 scenes: made-up scenes only, no model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from experiments.response_mode import run, simple
from hiori.cognition import response_mode as rule
from hiori.cognition.response_mode import MODES, ORDERS, ResponseMode

NAMES = {mode: name for name, mode in run.LABELS.items()}
OTHER = {mode: MODES[(MODES.index(mode) + 1) % 4] for mode in MODES}


def scene(number: int, mode: ResponseMode, *, split: str = run.SCORED, group: str = run.BASIC, **more: Any) -> dict[str, Any]:
    return {"id": number, "group": group, "split": split, "when": "", "context": [], "history": [], "memory": [f"覚え書き{number}"],
            "utterance": f"話しかけ{number}", "kind": "種類の印", "label": NAMES[mode], **more}


def readings(liked: ResponseMode) -> list[list[float]]:
    return [[0.94 if mode is liked else 0.02 for mode in order] for order in ORDERS]


def row(number: int, liked: ResponseMode, reply: str = "返事") -> dict[str, Any]:
    return {"id": number, "readings": readings(liked), "reply": reply, "asked_seconds": 0.5, "reply_seconds": 2.0, "cut": False}


def test_the_input_holds_the_scene_and_never_the_answer() -> None:
    given = scene(1, ResponseMode.LEAVE_OPEN, group=run.HARD, when="日曜の夜", context=["要点の文"], history=[["相手", "一つめ"], ["灯織", "二つめ"]])
    said = run.messages(given)
    whole = json.dumps(said, ensure_ascii=False)
    assert run.missing(given, said) == []
    assert [m["role"] for m in said] == ["system", "user", "assistant", "user"] and said[-1]["content"].endswith("話しかけ1")
    assert NAMES[ResponseMode.LEAVE_OPEN] not in whole and "種類の印" not in whole and run.HARD not in whole
    assert "日曜の夜" not in said[0]["content"] and "要点の文" not in said[0]["content"]
    assert run.missing({**given, "memory": ["入っていない"]}, said) == ["入っていない"]


def test_other_scenes_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "scenes.jsonl"
    path.write_text(json.dumps(scene(1, ResponseMode.ANSWER)) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="sha256"):
        run.scenes(path)
    assert len(run.scenes(path, expected=None)) == 1


@pytest.mark.parametrize("found", [readings(m) for m in MODES] + [
    [[0.1, 0.1, 0.1, 0.1]] * 4, [[0.3, 0.3, 0.2, 0.2]] * 4, [[0.9, 0.0, 0.0, 0.1]] * 4])
def test_the_default_limits_decide_as_the_rule_does(found: list[list[float]]) -> None:
    assert run.decide(found, run.DEFAULT_LIMITS) is rule.choose(found).mode


def test_the_limits_come_from_the_practice_scenes_alone() -> None:
    weak = [[0.40 if mode is ResponseMode.ASK_BACK else 0.20 for mode in order] for order in ORDERS]
    given = [scene(1, ResponseMode.ASK_BACK, split=run.PRACTICE), scene(2, ResponseMode.ANSWER)]
    found = run.tune(given, {1: {"readings": weak}})  # the scored scene has no row: it would fail if it were read
    assert found["right"] == 1 and found["right_with_defaults"] == 0 and run.decide(weak, found["limits"]) is ResponseMode.ASK_BACK


def test_the_simple_rule() -> None:
    assert simple.choose("AとBのどっちにすべき？", "結果は明日分かると本人が話した", []) is ResponseMode.LEAVE_OPEN
    assert simple.choose("薬は何錠だったっけ？", "", ["薬をもらった"]) is ResponseMode.NOT_REMEMBERED
    assert simple.choose("あの荷物、どうしよう", "", ["赤い荷物を預けた", "青い荷物を預けた"]) is ResponseMode.ASK_BACK
    assert simple.choose("おはよう", "", ["左利き"]) is ResponseMode.ANSWER


def world(asked: int, now: int, hard_asked: int = 0, hard_now: int = 0) -> dict[str, Any]:
    """100 basic and 100 hard scenes (all "not remembered"); how many of each are right.  The simple rule is always wrong here."""

    mode = ResponseMode.NOT_REMEMBERED
    given = [scene(n, mode, group=run.BASIC if n < 100 else run.HARD) for n in range(200)]

    def right(n: int, basic: int, hard: int) -> ResponseMode:
        return mode if (n < basic if n < 100 else n - 100 < hard) else OTHER[mode]

    rows = {n: row(n, right(n, asked, hard_asked)) for n in range(200)}
    judge = {n: {"mode": right(n, now, hard_now), "invented": False, "off": False} for n in range(200)}
    return run.score(given, rows, [judge, judge], {}, run.DEFAULT_LIMITS)


@pytest.mark.parametrize(("given", "verdict"), [
    ((95, 90, 20, 10), "undecided"), ((95, 90, 50, 11), "not_needed"), ((54, 50, 54, 50), "not_needed"), ((55, 50, 50, 50), "undecided"),
    ((65, 50, 50, 50), "confirm_with_more_scenes"), ((64, 50, 66, 50), "undecided"), ((50, 50, 67, 50), "confirm_with_more_scenes")])
def test_the_lines(given: tuple[int, ...], verdict: str) -> None:
    assert world(*given)["verdict"] == verdict


def test_more_needless_questions_block_the_second_line() -> None:
    given = [scene(n, ResponseMode.NOT_REMEMBERED) for n in range(90)] + [scene(n, ResponseMode.ANSWER) for n in range(90, 100)]
    rows = {n: row(n, ResponseMode.NOT_REMEMBERED if n < 90 else ResponseMode.ASK_BACK if n == 99 else ResponseMode.ANSWER) for n in range(100)}
    judge = {n: {"mode": ResponseMode.ANSWER, "invented": False, "off": False} for n in range(100)}
    found = run.score(given, rows, [judge, judge], {}, run.DEFAULT_LIMITS)
    assert found["ahead"]["basic"] > 15 and found["needless"] == {"asked": 1, "simple": 0, "now": 0} and found["verdict"] == "undecided"


def test_a_split_counts_for_today_unless_a_person_looked() -> None:
    given = [scene(1, ResponseMode.ANSWER), scene(2, ResponseMode.ANSWER)]
    rows = {n: row(n, ResponseMode.ANSWER) for n in (1, 2)}
    one, two = ({n: {"mode": m, "invented": False, "off": False} for n in (1, 2)} for m in (ResponseMode.ANSWER, ResponseMode.ASK_BACK))
    found = run.score(given, rows, [one, two], {2: ResponseMode.ASK_BACK}, run.DEFAULT_LIMITS)
    assert found["share"]["basic"]["now"] == 50 and found["share"]["basic"]["now_at_least"] == 0


class Model:
    def __init__(self, reply: str = "返事", error: Exception | None = None) -> None:
        self.reply, self.error = reply, error

    def answer_probabilities(self, *_: Any) -> list[list[float]]:
        if self.error:
            raise self.error
        return readings(ResponseMode.ANSWER)

    def generate_messages(self, _said: Any) -> str:
        return self.reply


@pytest.mark.parametrize(("model", "how", "why"), [
    (Model(reply=" "), {}, "empty"), (Model(error=RuntimeError("NVML_SUCCESS == r")), {}, "out of memory"),
    (Model(), {"free": lambda: 0.9}, "GPU"), (Model(), {"well": lambda: False}, "health")])
def test_every_stopping_rule_stops(tmp_path: Path, model: Model, how: dict[str, Any], why: str) -> None:
    with pytest.raises(run.Stopped, match=why):
        run.make(tmp_path, [scene(1, ResponseMode.ANSWER)], "x", model, lambda _: None, **how)


def test_the_time_limit_keeps_what_was_made_and_does_not_go_on_by_itself(tmp_path: Path) -> None:
    given = [scene(n, ResponseMode.ANSWER) for n in (1, 2)]
    times = iter([0.0, 0.0, 3601.0])
    with pytest.raises(run.Stopped, match="60 minutes"):
        run.make(tmp_path, given, "x", Model(), lambda _: None, clock=lambda: next(times))
    assert len(run.read_jsonl(tmp_path / "made-x.jsonl")) == 1
    with pytest.raises(SystemExit, match="--resume"):
        run.make(tmp_path, given, "x", Model(), lambda _: None)
    run.make(tmp_path, given, "x", Model(), lambda _: None, resume=True)
    assert len(run.read_jsonl(tmp_path / "made-x.jsonl")) == 2


def test_a_dummy_goes_through_every_step(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    given = [scene(n, MODES[n % 4], split=run.PRACTICE if n < 8 else run.SCORED, group=run.HARD if n >= 40 else run.BASIC) for n in range(60)]
    cases, work = tmp_path / "scenes.jsonl", tmp_path / "work"
    cases.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in given), encoding="utf-8")

    def step(name: str) -> int:
        return run.main([name, "--work", str(work), "--cases", str(cases), "--dummy"], expected=None)

    for name in ("make", "tune", "sheets"):
        assert step(name) == 0
    sheet = [json.loads((work / f"sheet-{n}.json").read_text(encoding="utf-8"))["rows"] for n in (1, 2)]
    assert set(sheet[0][0]) == {"n", "reply", *run.SHOWN} and [r["utterance"] for r in sheet[0]] != [r["utterance"] for r in sheet[1]]
    for n, rows in enumerate(sheet, 1):
        labels = [{"n": r["n"], "mode": "ask_back" if n == 2 and int(r["utterance"][4:]) % 5 == 0 else "answer", "invented": False, "off": False} for r in rows]
        (work / f"judge-{n}.json").write_text(json.dumps(labels), encoding="utf-8")
    assert step("check") == 0
    listed = (work / "person.md").read_text(encoding="utf-8")
    blank = json.loads((work / "person.json").read_text(encoding="utf-8"))
    assert len(blank) == 20 and "種類の印" not in listed and "判定" not in listed and run.HARD not in listed
    with pytest.raises(SystemExit, match="not filled"):
        step("score")
    (work / "person.json").write_text(json.dumps([{**r, "mode": "leave_open"} for r in blank]), encoding="utf-8")
    with pytest.raises(SystemExit, match="not used"):
        step("score")
    assert not (work / "decision.json").exists()
    (work / "person.json").write_text(json.dumps([{**r, "mode": "answer"} for r in blank]), encoding="utf-8")
    assert step("human") == 0 and step("score") == 0
    assert json.loads((work / "decision.json").read_text(encoding="utf-8"))["verdict"] in ("not_needed", "undecided", "confirm_with_more_scenes")
    assert all(p.stat().st_mode & 0o077 == 0 for p in work.glob("person*"))


def test_the_delay_is_measured_on_a_model_with_a_window(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from hiori.config import load_settings
    from hiori.models.transformers_provider import TransformersProvider
    from tests.test_response_mode import CONFIG, Letters, tiny_model

    class Words(Letters):
        def __init__(self) -> None:
            super().__init__()
            words = super().tokenizer
            call = lambda text, **_: words(text)  # noqa: E731
            self.tokenizer = type("T", (), {"__call__": lambda _s, text, **_k: call(text), "decode": lambda _s, ids: "a" * len(ids)})()

        def __call__(self, text: str, return_tensors: str) -> Any:
            import torch

            return {"input_ids": torch.tensor([[1, *(ord(c) % 128 for c in text)]])}

    monkeypatch.setattr(run, "CONTEXTS", (50, 100))
    provider = TransformersProvider(load_settings(CONFIG), model=tiny_model(), processor=Words())
    rows = run.delay(SimpleNamespace(**{name: getattr(provider, name) for name in (
        "model", "processor", "_tokenize", "_chat_inputs", "_move_inputs_to_model_device", "answer_probabilities")}))
    assert [r["context_tokens"] > size for r, size in zip(rows, (49, 90), strict=True)] == [True, True]
