"""The questions and the rules of the trial of right answers.  No model, no GPU."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from experiments.engine_correct import facts, questions, run, score
from experiments.response_mode import run as base


def test_the_questions_are_complete() -> None:
    given, practice = questions.scored(), questions.practice()
    assert Counter(q["kind"] for q in given) == {questions.HELD: 70, questions.WORDS: 60, questions.NUMBERS: 40, questions.ABSENT: 30}
    assert len(practice) == 20 and len({(q["utterance"], *q["memory"], str(q["history"])) for q in given + practice}) == 220
    assert Counter(q["right"] for q in given if q["form"] == "choice").most_common()[0][1] <= 8
    for question in given + practice:
        assert base.missing(question, base.messages(question)) == []


def test_every_number_is_worked_out_again() -> None:
    for form, _, right, how in facts.NUMBERS + facts.PRACTICE_NUMBERS:
        assert questions.worked_out(form, how) == right, how


def test_the_answer_is_in_what_is_at_hand_and_wrong_ones_are_not_right() -> None:
    for q in questions.scored():
        if q["kind"] != questions.HELD:
            continue
        assert score.judge(q, q["right"].split("|")[0] + ("曜日" if q["form"] == "weekday" else "")) == (True, False), q
        assert not any(score.judge(q, wrong + ("曜日" if q["form"] == "weekday" else ""))[0] for wrong in q["wrong"].split("/") if wrong), q
        assert score.judge(q, "記録にないよ。") == (False, False), q


def _q(form: str, right: str, wrong: str = "", ask: str = "") -> dict[str, Any]:
    return {"form": form, "right": right, "wrong": wrong, "utterance": ask}


@pytest.mark.parametrize(("question", "reply", "right"), [
    (_q("text", "叔父|おじ", "父"), "叔父さんだよ。", True), (_q("text", "叔父|おじ", "父"), "父だよ。", False),
    (_q("text", "北町", "南町"), "今は北町だよ。前は南町だったね。", True), (_q("text", "北町", "南町"), "南町だよ。北町は前の町。", False),
    (_q("yen", "68000"), "6万8千円だよ", True), (_q("yen", "68000"), "68,000円", True), (_q("yen", "7475"), "**７，４７５円**", True),
    (_q("number", "37", ask="6個入りを7パック、5個"), "6×7=42、42−5=37個だよ", True), (_q("number", "37", ask="6個入りを7パック、5個"), "37個だよ。6×7から5を引いたよ", True),
    (_q("number", "12"), "112", False), (_q("date", "4月4日", ask="3月25日"), "3月25日の10日後は、4月4日だよ", True), (_q("date", "4月4日"), "4/4", True),
    (_q("date", "4月4日"), "4月14日", False), (_q("weekday", "木", ask="今日が日曜日"), "木曜日だよ", True), (_q("weekday", "木"), "木", True),
    (_q("time", "15:25"), "15時25分", True), (_q("time", "15:25"), "午後3時25分だね", True), (_q("time", "15:25"), "3:25", True), (_q("time", "6:10"), "午後6時10分", False),
    (_q("time", "15:30"), "15時半だよ", True), (_q("time", "23:00"), "23時", True), (_q("choice", "2"), "2だよ", True), (_q("choice", "2"), "②", True),
    (_q("choice", "2"), "1か2", False), (_q("absent", ""), "記録にはないみたい。", True), (_q("absent", ""), "太郎だよ", False),
])
def test_the_rules(question: dict[str, Any], reply: str, right: bool) -> None:
    assert score.judge(question, reply)[0] is right


def test_the_lines() -> None:
    now = {"replies": 600, "all": 480, questions.WORDS: 120, questions.ABSENT: 80}
    assert score.verdict(now, {**now, "all": 451}, 600)["result"] == "passed"
    assert score.verdict(now, {**now, "all": 450}, 600)["failed"] == ["all"]
    assert score.verdict(now, {**now, questions.WORDS: 102}, 600)["result"] == "failed"
    assert score.verdict(now, {**now, questions.ABSENT: 68}, 600)["result"] == "failed"
    assert score.verdict({**now, "all": 582}, {**now, "all": 582}, 600)["result"] == "too easy to tell"
    assert score.verdict(now, {**now, "replies": 599}, 600)["result"] == "incomplete"


class _Model(base.Dummy):
    def generate_messages(self, said: Any) -> str:
        return "記録にないよ。"


def test_making_is_done_once_and_stops(tmp_path: Path) -> None:
    given, seeds = run.turns(False), []
    assert len(given) == 600 and len({run.seed_of(q, t) for q, t in given}) == 600
    run.make(tmp_path, "scored", given, _Model(), seeds.append, minutes=1)
    rows = base.read_jsonl(tmp_path / "scored-now.jsonl")
    assert len(rows) == 600 and seeds[0] == 10 and rows[200]["turn"] == 1
    assert score.totals(questions.scored(), {(r["id"], r["turn"]): r["reply"] for r in rows})["all"] == 90
    with pytest.raises(SystemExit, match="made already"):
        run.make(tmp_path, "scored", given, _Model(), seeds.append, minutes=1)
    clock = iter(range(0, 10_000, 30))
    with pytest.raises(base.Stopped, match="minutes"):
        run.make(tmp_path, "other", given, _Model(), seeds.append, minutes=1, clock=lambda: next(clock))
    with pytest.raises(base.Stopped, match="health"):
        run.make(tmp_path, "third", given, _Model(), seeds.append, minutes=1, well=lambda: False)
