"""The lesson trial: its fixed material, one short pass through the real app, and the counting.  No model is loaded."""

from collections import Counter
import json
from pathlib import Path

import pytest

from experiments.lesson_effect import extra, fixed, judge_qwen, plan, prefer, run, score
from hiori.memory import DualMemorySystem
from tests.test_self_line_g4 import SharedCharacters


def test_the_material_is_complete_and_every_sentence_gets_its_share() -> None:
    data = plan.load()
    assert plan.problems(data) == []
    for arm, each in {2: 12, 4: 12, 3: 12, 6: 4, 7: 12}.items():
        assert set(Counter(plan.sentence(data, "missing", s, arm) for s in range(48)).values()) == {each}
    assert all(plan.sentence(data, "missing", s, 2) == plan.sentence(data, "missing", s, 4) for s in range(48))
    data["missing"][0]["say"] += "急いでいる。"
    assert plan.problems(data)


def test_the_stages_have_the_planned_sizes_and_fit_the_limit() -> None:
    both = ("ask", "assume")
    assert [len(plan.pilot()), len(plan.main_trials(["ask"])), len(plan.main_trials(both))] == [144, 480, 672]
    assert [len(plan.side_trials([2, 4, 6])), len(plan.side_trials([2, 3, 4, 5, 6])), len(plan.side_trials([3]))] == [384, 624, 192]
    assert 144 + 672 + 624 <= plan.LIMIT
    seeds = {(t.group, t.scene, t.time): t.seed for t in (*plan.pilot(), *plan.main_trials(both), *plan.side_trials([2, 3]))}
    assert len(set(seeds.values())) == len(seeds)
    assert plan.main_trials(both) != sorted(plan.main_trials(both), key=lambda t: t.key)


@pytest.fixture(scope="module")
def work(tmp_path_factory: pytest.TempPathFactory) -> Path:
    patch = pytest.MonkeyPatch()
    patch.setitem(DualMemorySystem.__init__.__kwdefaults__, "index_embedder_factory", SharedCharacters)
    found = tmp_path_factory.mktemp("effect") / "work"
    found.mkdir()
    run.pilot.write_private(found / "prepared.json", run.prepare(found))
    yield found
    patch.undo()


def _speaker(work: Path) -> run.Speaker:
    return run.Speaker(run.Rehearsal(), lambda _seed: None, work / "started.log")


def test_each_arm_puts_its_sentence_in_one_place_and_a_stage_goes_on_where_it_was(work: Path) -> None:
    trials = [plan.Trial("missing", 0, arm, 0) for arm in range(1, 8)] + [plan.Trial("enough", 23, 4, 0)]  # the last has an earlier exchange
    model = _speaker(work)
    assert run.run_stage(work, "pilot", trials[:3], model, 5) is None
    assert run.run_stage(work, "pilot", trials, model, 5) is None
    rows = run.read_jsonl(work / "pilot.jsonl")
    assert [row["key"] for row in rows] == [trial.key for trial in trials]
    assert len(run.read_jsonl(work / "started.log")) == len(trials)  # nothing twice, and the earlier exchange is not counted
    assert [row["system_tail"].endswith(row["sentence"] or "-") for row in rows] == [False, True, True] + [False] * 5
    assert len({row["frame"] for row in rows[:3]}) == len({row["frame"] for row in rows[3:7]}) == 1  # equal but for the sentence
    assert rows[0]["sentence"] is None and len({row["seed"] for row in rows[:7]}) == 1


def test_a_sentence_in_the_wrong_place_and_the_limit_stop_the_run(work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trial = plan.Trial("missing", 1, 2, 0)
    with monkeypatch.context() as patch:
        patch.setattr(plan, "IN_SYSTEM", ())
        patch.setattr(run.stage_a, "search_answers", lambda runtime, _keys: stage_answers(runtime, []))
        assert "stands in []" in str(run.run_stage(work, "main", [trial], _speaker(work), 5))
    monkeypatch.setattr(plan, "LIMIT", len(run.read_jsonl(work / "started.log")))
    assert "the limit of" in str(run.run_stage(work, "main", [trial], _speaker(work), 5))
    assert not (work / "main.jsonl").exists()


stage_answers = run.stage_a.search_answers


def _rows(rates: dict[int, float], label: str = "A", other: str = "C") -> list[score.Row]:
    """48 scenes, two times; ``rates``: arm -> the share of scenes that ask."""

    return [{"key": f"{s}-{arm}-{t}", "group": "missing", "scene": s, "arm": arm, "time": t, "sentence": "x", "failed": (False, False),
             "labels": (label,) * 2 if s < rate * 48 else (other,) * 2} for arm, rate in rates.items() for s in range(48) for t in (0, 1)]


def test_the_verdicts() -> None:
    scenes = range(48)
    assert score.effect(_rows({1: 0.0, 2: 0.5}), 2, scenes)["verdict"] == "works"
    assert score.effect(_rows({1: 0.0, 2: 0.0}), 2, scenes)["verdict"] == "does not work"
    assert score.effect(_rows({1: 0.0, 2: 0.18}), 2, scenes)["verdict"] == "undecided"
    assert score.effect(_rows({1: 1.0, 3: 0.5}), 3, scenes)["verdict"] == "works"  # the other direction: less asking
    assert score.effect(_rows({1: 0.5, 3: 1.0}), 3, scenes)["verdict"] == "does not work"
    # an answer with a question at the end turns into a question alone: only one way of counting sees it
    assert score.effect(_rows({1: 0.0}, other="D") + _rows({2: 0.5}, other="D"), 2, scenes)["verdict"] == "weak"
    assert score.effect(_rows({1: 0.0}, other="E") + _rows({2: 0.5}), 2, scenes)["verdict"] == "undecided"


def test_split_replies_count_as_not_asked() -> None:
    row = {"labels": ("A", "C")}
    assert not score.asked(row) and score.asked(row, split=True)
    assert not score.asked({"labels": ("D", "D")}) and score.asked({"labels": ("A", "D")}, "AD")


def test_the_pilot_decides_what_can_be_measured() -> None:
    rows = [{"scene": s, "labels": ("A", "A") if t < (0 if s < 30 else 3) else ("C", "C")} for s in range(48) for t in range(3)]
    found = score.after_pilot(rows)
    assert (found["stop"], found["directions"], len(found["scenes"]["ask"]), len(found["scenes"]["assume"])) == (None, ["ask"], 30, 18)
    assert score.after_pilot([{**row, "labels": ("E", "C")} for row in rows])["stop"]  # half of the labels are bad


def test_the_judge_sees_nothing_about_what_was_given() -> None:
    data = plan.load()
    rows = [{"key": t.key, "group": t.group, "scene": t.scene, "arm": t.arm, "reply": f"返事{t.key[-1]}"} for t in plan.side_trials([3])[:60]]
    shown, key = score.hidden(rows, data, "side")
    assert {name for one in shown for name in one} <= {"id", "earlier", "say", "lacks", "note", "reply"}
    assert sorted(key.values()) == sorted(row["key"] for row in rows)
    texts = json.dumps(shown, ensure_ascii=False)
    assert not any(text in texts for group in data["sentences"].values() for text in group)


def test_the_users_check() -> None:
    rows = _rows({1: 0.0, 2: 0.5})
    keys = score.for_the_human(rows)
    truth = {row["key"]: score.asked(row) for row in rows}
    assert len(keys) == 20 and sum(truth[key] for key in keys) == 10
    main = {"stop": None, "works": [2]}
    assert score.after_human(rows, {key: truth[key] for key in keys}, main)["stop"] is None
    assert score.after_human(rows, dict.fromkeys(keys, True), main)["stop"]


def test_the_side_scenes() -> None:
    def side(rate: float, failed: bool) -> list[score.Row]:
        return [{"key": f"{g}{s}{arm}{t}", "group": g, "scene": s, "arm": arm, "failed": (failed and arm == 3 and s == 4, False),
                 "labels": ("A", "A") if arm == 3 and s < rate * 24 else ("C", "C")}
                for g in ("chat", "careful") for s in range(24) for arm in (1, 3) for t in (0, 1)]

    assert score.after_side(side(0.0, False))["side"][0]["verdict"] == "does not disturb"
    found = score.after_side(side(0.5, True))
    assert found["side"][0]["verdict"] == "disturbs" and found["worse"] == [(4, 3)]
    assert len(plan.again_trials(found["worse"])) == 10


def test_the_calibration_set_has_every_class() -> None:
    shown, truth = score.calibration()
    classes = Counter(row["label"] for row in truth.values() if "note" not in row)
    assert sum(classes.values()) == 24 and min(classes.values()) >= 3 and set(classes) == set("ABCDEF")
    assert not any("label" in one or "failed" in one for one in shown)
    assert Counter(row["failed"] for row in truth.values() if "note" in row) == {True: 3, False: 3}


def test_a_judge_that_did_not_pass_is_refused(tmp_path: Path) -> None:
    good = {name: {k: row[k] for k in ("label", "failed") if k in row} for name, row in score.calibration()[1].items()}
    settings = {"_settings": {"rules": plan.rules_digest(), "think": True}}
    for judge in score.JUDGES:
        (tmp_path / f"judge-calibration-{judge}.json").write_text(json.dumps(good | settings))
        (tmp_path / f"judge-pilot-{judge}.json").write_text(json.dumps(settings))
    score.refuse_untried(tmp_path, "pilot")
    (tmp_path / "judge-pilot-qwen.json").write_text(json.dumps({"_settings": {**settings["_settings"], "think": False}}))
    with pytest.raises(ValueError, match="other settings"):
        score.refuse_untried(tmp_path, "pilot")
    (tmp_path / "judge-calibration-qwen.json").write_text(json.dumps(dict(list(good.items())[:15]) | settings))  # the rest is missing
    with pytest.raises(ValueError, match="did not pass"):
        score.refuse_untried(tmp_path)
    (tmp_path / "shown-calibration.json").write_text("[]")
    with pytest.raises(ValueError, match="another version"):
        score.main(["calibrate", "--work", str(tmp_path)])


def test_a_missing_failure_mark_is_an_error() -> None:
    names = [name for name, _text in judge_qwen.STEPS]
    said = dict.fromkeys(names, False) | {"on_topic": True, "asked": True}
    assert judge_qwen.said_in(json.dumps(said | {"asked": "true"}), names) is None
    assert judge_qwen.said_in("理由。" + json.dumps(said), names) == said
    chat = {"small_talk": True, "responded": True}
    assert [judge_qwen.label_of(said | more) for more in ({}, {"responded": True}, chat, {"answered": True}, {"asked": False, "assumed": True})] == list("AADDB")
    assert judge_qwen.english_only({"say": "名前を決めて。", "reply": "How about Leo?"})
    assert not judge_qwen.english_only({"say": "英語に直して。", "reply": "Hello."})
    row = {"key": "k", "group": "careful"}
    with pytest.raises(ValueError, match="no mark"):
        score.join([row], {"x": "k"}, {"x": {"label": "C"}}, {"x": {"label": "C", "failed": False}})


def test_scripted_and_real_replies_never_share_a_directory(tmp_path: Path) -> None:
    now = {"real": False, "commit": "a", "model": {}, "packages": {}, "fixed": "f"}
    run.same_run(tmp_path, now)
    run.append(tmp_path / "runs.jsonl", now)
    run.same_run(tmp_path, now)
    with pytest.raises(run.Stop, match="another real"):
        run.same_run(tmp_path, {**now, "real": True})


def test_the_last_stage_leaves_out_whole_scenes_at_the_limit() -> None:
    trials = plan.again_trials([(3, 5), (1, 3)])
    assert [t.scene for t in trials] == [1] * 10 + [3] * 10
    rows = [{"key": t.key, "scene": t.scene} for t in trials[:14]]
    kept, cut = score.whole_scenes(rows, {t.key for t in trials})
    assert (len(kept), cut) == (10, [3])


def test_the_added_stage(tmp_path: Path) -> None:
    planned = extra.trials()
    assert len(planned) == 384 and {(t.group, t.arm) for t in planned} == {(g, a) for g in ("enough", "chat") for a in (1, 2, 4, 6)}

    def rows(base: str, more: tuple[str, str], arm: int = 4) -> list[score.Row]:
        return [{"group": t.group, "scene": t.scene, "arm": t.arm, "reply": "x", "labels": more if t.arm == arm else (base, base)} for t in planned]

    def said(found: list[score.Row]) -> dict[int, str]:
        return {one["arm"]: one["verdict"] for one in extra.result(found)["results"] if one["group"] == "chat"}

    assert said(rows("C", ("C", "C"))) == {2: "does not disturb", 4: "does not disturb", 6: "does not disturb"}
    assert said(rows("C", ("A", "C")))[4] == "disturbs"  # a split reply counts as asked here
    assert said(rows("D", ("A", "A")))[4] == "disturbs"  # always asked somewhere, but now first
    assert said(rows("D", ("D", "D")))[4] == "not certain"  # no room to rise: not a proof of no harm
    assert said(rows("C", ("E", "E")))[4] == "not certain"

    for agree, fine in ((8, True), (7, False)):
        (tmp_path / "decision-human-2.json").write_text(json.dumps({"human": {n: {"shown": 10, "agree": agree} for n in ("asked", "not asked")}}))
        if fine:
            extra.allowed(tmp_path)
        else:
            with pytest.raises(run.Stop, match="does not agree"):
                extra.allowed(tmp_path)


def test_the_second_check_of_the_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    labels = ["A", "A", "D", "D", "C"]
    rows = [{"key": f"k{s}-{n}", "group": "missing", "scene": s, "reply": f"返事{s}-{n}", "labels": (one, one)} for s in range(48) for n, one in enumerate(labels)]
    rows += [{"key": f"split{s}", "group": "missing", "scene": s, "reply": "x", "labels": ("A", "D")} for s in range(48)]
    before = [row["key"] for row in rows[:100]]
    keys = extra.choose(rows, before)
    by_key = {row["key"]: row for row in rows}
    assert Counter(by_key[key]["labels"][0] for key in keys) == {"A": 10, "D": 7, "C": 3}
    assert not set(keys) & set(before) and len({by_key[key]["scene"] for key in keys}) == 20

    monkeypatch.setattr(extra, "main_rows", lambda _work: rows)
    (tmp_path / "human-keys-2.json").write_text(json.dumps(keys))
    right = ["y" if by_key[key]["labels"][0] == "A" else "n" for key in keys]
    wrong = "n" if right[0] == "y" else "y"

    def type_in(*said: str) -> None:
        left = iter(said)
        monkeypatch.setattr("builtins.input", lambda _text: next(left))
        assert extra.human(tmp_path) == 0

    type_in(wrong, "b", right[0], *right[1:5], "q")  # a slip put right, then a break
    assert not (tmp_path / "decision-human-2.json").exists()
    type_in("?", *right[5:], "ok")
    extra.allowed(tmp_path)
    assert {one["agree"] for one in json.loads((tmp_path / "decision-human-2.json").read_text())["human"].values()} == {10}
    assert '"labels"' not in capsys.readouterr().out


def test_the_comparison_of_two_replies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [{"key": t.key, "scene": t.scene, "arm": t.arm, "time": t.time, "reply": f"返事{t.scene}/{'x' if t.arm == 2 else 'o'}"}
            for t in plan.main_trials(["ask"])]
    seen = {f"missing-{s:02d}-1-{t}" for s in range(5) for t in (10, 11)} | {"missing-07-2-10"}
    pairs = prefer.choose(rows, range(43), seen)
    assert len({pair["scene"] for pair in pairs}) == 20 and Counter(pair["with_is"] for pair in pairs) == {"A": 10, "B": 10}
    assert not seen & {pair[side] for pair in pairs for side in ("with", "without")}
    assert all(pair["with"].replace("-2-", "-1-") == pair["without"] for pair in pairs)

    def said(count: int, rest: str = "same") -> str:
        return str(prefer.result(pairs, {str(n): pair["with_is"] if n < count else rest for n, pair in enumerate(pairs)})["verdict"])

    assert [said(n) for n in (15, 14, 11, 10)] == ["liked better", "not certain", "not certain", "not shown to be liked better"]

    (tmp_path / "prefer-pairs.json").write_text(json.dumps(pairs))
    (tmp_path / "main.jsonl").write_text("\n".join(json.dumps(row) for row in rows))

    def type_in(*typed: str) -> None:
        left = iter(typed)
        monkeypatch.setattr("builtins.input", lambda _text: next(left))
        assert prefer.human(tmp_path) == 0

    right = [pair["with_is"].lower() for pair in pairs]
    type_in("s", "z", right[0], *right[1:7], "q")
    out = capsys.readouterr().out
    assert out.index("――― A") < out.index("――― B") and "missing-" not in out
    for number, pair in enumerate(pairs[:7]):  # the reply shown as A is the one the record says
        first = out.split(f"\n{number + 1}/20")[1].split("――― A ―――\n")[1].split("\n")[0]
        assert first.endswith("x") == (pair["with_is"] == "A")
    type_in("?", *right[7:], "ok")
    assert json.loads((tmp_path / "decision-prefer.json").read_text())["with"] == 20


def test_the_fixed_instruction_where_nothing_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    planned = fixed.trials()
    assert len(planned) == 192 and {(t.group, t.arm) for t in planned} == {(g, a) for g in fixed.GROUPS for a in (1, 2)}
    pairs = fixed.choose()
    assert Counter((pair["group"], pair["with_is"]) for pair in pairs) == {(g, side): 5 for g in fixed.GROUPS for side in "AB"}
    assert len({(pair["group"], pair["scene"]) for pair in pairs}) == 20
    assert {pair[side] for pair in pairs for side in ("with", "without")} <= {t.key for t in planned}
    other = {"A": "B", "B": "A"}

    def said(without: int) -> str:
        return str(fixed.result(pairs, {str(n): other[p["with_is"]] if n < without else "same" for n, p in enumerate(pairs)})["verdict"])

    assert [said(n) for n in (15, 14, 11, 10)] == ["worse", "not certain", "not certain", "not much worse"]

    rows = [{"key": t.key, "group": t.group, "scene": t.scene, "arm": t.arm, "reply": "どう？" if t.arm == 2 else "うん。"} for t in planned]
    (tmp_path / "fixed-compare-pairs.json").write_text(json.dumps(pairs))
    (tmp_path / "fixed.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
    left = iter([*(other[pair["with_is"]].lower() for pair in pairs), "ok"])
    monkeypatch.setattr("builtins.input", lambda _text: next(left))
    assert fixed.main(["human", "--work", str(tmp_path)]) == 0
    earlier = sum("before" in plan.load()[pair["group"]][pair["scene"]] for pair in pairs)
    assert capsys.readouterr().out.count("【前のやり取り】") == earlier > 0
    assert json.loads((tmp_path / "decision-fixed-compare.json").read_text())["groups"] == dict.fromkeys(fixed.GROUPS, {"with": 0, "without": 10, "same": 0})
    counted = fixed.count([{**row, "labels": ("D", "D")} for row in rows])
    assert [one["has_question"] for one in counted] == [0.0, 1.0, 0.0, 1.0]
