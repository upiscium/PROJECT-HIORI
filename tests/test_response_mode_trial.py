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


def world(basic_asked: int, basic_now: int, rare_asked: int, rare_now: int, plain_asked: int = 100, plain_now: int = 100) -> dict[str, Any]:
    """100 basic scenes, 100 hard ones not remembered and 100 hard ones to answer; how many of each are right."""

    kinds = ([(run.BASIC, ResponseMode.NOT_REMEMBERED, basic_asked, basic_now), (run.HARD, ResponseMode.NOT_REMEMBERED, rare_asked, rare_now),
              (run.HARD, ResponseMode.ANSWER, plain_asked, plain_now)])
    given, rows, judge = [], {}, {}
    for part, (group, mode, asked, now) in enumerate(kinds):
        for n in range(100):
            i = 100 * part + n
            given.append(scene(i, mode, group=group))
            rows[i] = row(i, mode if n < asked else OTHER[mode])
            judge[i] = {"mode": mode if n < now else OTHER[mode], "invented": False, "off": False}
    return run.score(given, rows, [judge, judge], {}, run.DEFAULT_LIMITS)


@pytest.mark.parametrize(("given", "verdict"), [
    ((99, 90, 99, 11, 100, 51), "not_needed"), ((99, 90, 99, 11, 100, 50), "confirm_with_more_scenes"), ((99, 90, 99, 10), "confirm_with_more_scenes"),
    ((54, 50, 54, 50), "not_needed"), ((55, 50, 50, 50), "undecided"), ((50, 50, 60, 50), "undecided"),
    ((50, 50, 84, 50), "confirm_with_more_scenes"), ((49, 50, 84, 50), "undecided"), ((90, 50, 83, 50), "undecided"),
    ((50, 50, 34, 0, 100, 0), "confirm_with_more_scenes"), ((50, 50, 33, 0, 100, 0), "undecided")])  # always answering gives 50
def test_the_lines(given: tuple[int, ...], verdict: str) -> None:
    assert world(*given)["verdict"] == verdict


def hard_world(limits: run.Limits, liked: list[list[float]], judges: list[ResponseMode]) -> dict[str, Any]:
    given = ([scene(n, ResponseMode.NOT_REMEMBERED, group=run.HARD) for n in range(10)] + [scene(n, ResponseMode.ANSWER, group=run.HARD) for n in range(10, 20)]
             + [scene(20, ResponseMode.ANSWER)])
    rows = {n: {**row(n, ResponseMode.ANSWER), **({"readings": liked} if n < 10 else {})} for n in range(21)}
    judged = [{n: {"mode": mode if n < 10 else ResponseMode.ANSWER, "invented": False, "off": False} for n in range(21)} for mode in judges]
    return run.score(given, rows, judged, {}, limits)


def test_limits_that_do_not_fit_the_hard_scenes_are_told_apart_from_no_gain() -> None:
    weak = [[0.40 if mode is ResponseMode.NOT_REMEMBERED else 0.20 for mode in order] for order in ORDERS]
    found = hard_world(run.DEFAULT_LIMITS, weak, [ResponseMode.ANSWER] * 2)
    assert found["share"]["hard"]["asked"] == 50 and found["hard_kindest"]["share"] == 100
    assert found["verdict"] == "undecided" and found["lines"]["now"]["only_the_limits_missed"]


def test_a_line_must_hold_however_an_unseen_split_is_counted() -> None:
    found = hard_world(run.DEFAULT_LIMITS, readings(ResponseMode.NOT_REMEMBERED), [ResponseMode.NOT_REMEMBERED, ResponseMode.ANSWER])
    assert found["lines"]["now"]["no_gain"] and found["lines"]["now_at_least"]["large_gain"]
    assert found["verdict"] == "undecided" and found["split_not_seen"] == 10


def test_the_person_sees_three_of_each_mode() -> None:
    modes = [ResponseMode.ANSWER] * 80 + [ResponseMode.ASK_BACK] * 9 + [ResponseMode.LEAVE_OPEN] * 9 + [ResponseMode.NOT_REMEMBERED] * 2
    judge = {n: {"mode": m} for n, m in enumerate(modes)}
    split, agreed = run.to_check([judge, judge])
    count = {m: sum(judge[i]["mode"] is m for i in agreed) for m in MODES}
    assert split == [] and len(set(agreed)) == 12 and count[ResponseMode.NOT_REMEMBERED] == 2 and all(n >= 3 for m, n in count.items() if m is not ResponseMode.NOT_REMEMBERED)


@pytest.mark.parametrize(("asks_back", "verdict"), [(0, "confirm_with_more_scenes"), (1, "undecided")])
def test_more_needless_questions_block_the_second_line(asks_back: int, verdict: str) -> None:
    given = ([scene(n, ResponseMode.NOT_REMEMBERED, group=run.HARD) for n in range(10)] + [scene(n, ResponseMode.ANSWER, group=run.HARD) for n in range(10, 60)]
             + [scene(60, ResponseMode.ANSWER)])
    rows = {n: row(n, ResponseMode.NOT_REMEMBERED if n < 10 else ResponseMode.ASK_BACK if n < 10 + asks_back else ResponseMode.ANSWER) for n in range(61)}
    judge = {n: {"mode": ResponseMode.ANSWER, "invented": False, "off": False} for n in range(61)}
    found = run.score(given, rows, [judge, judge], {}, run.DEFAULT_LIMITS)
    assert found["lines"]["now"]["gain"]["hard"] > 17 and found["needless"]["asked"] == asks_back and found["verdict"] == verdict


def test_a_split_counts_for_today_unless_a_person_looked() -> None:
    given = [scene(1, ResponseMode.ANSWER), scene(2, ResponseMode.ANSWER)]
    rows = {n: row(n, ResponseMode.ANSWER) for n in (1, 2)}
    one, two = ({n: {"mode": m, "invented": False, "off": False} for n in (1, 2)} for m in (ResponseMode.ANSWER, ResponseMode.ASK_BACK))
    found = run.score(given, rows, [one, two], {2: ResponseMode.ASK_BACK}, run.DEFAULT_LIMITS)
    assert found["share"]["basic"]["now"] == 50 and found["share"]["basic"]["now_at_least"] == 0
    assert found["needless"]["now"] == 1 and found["needless"]["now_at_least"] == 2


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
