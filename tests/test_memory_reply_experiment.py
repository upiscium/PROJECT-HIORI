"""The reply experiment: the fixed set has no leak, the scoring rules read replies as written down, the run cannot exceed its plan."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import pytest

from experiments.memory_reply import __main__ as cli
from experiments.memory_reply import review, runner, scoring
from experiments.memory_reply.dataset import Experience, load, problems, trials
from experiments.r20 import gpu
from experiments.r20.guards import GuardRefusal

DATASET = load()
QUESTIONS = {q.key: q for q in (*DATASET.main, *DATASET.pilot)}


def test_question_set_is_fixed_and_balanced() -> None:
    # Pinned: PREREG.md was written against exactly this file.
    assert DATASET.digest == "8107ad58b541f8acf1398256af6b2bbb7e167b5a776851c58d59488eb180fca7"
    assert Counter(q.kind for q in DATASET.main) == {"recall": 48, "absent": 24, "unrelated": 12}
    assert set(Counter((q.wording, q.long) for q in DATASET.main if q.kind == "recall").values()) == {12}
    assert len(DATASET.pilot) == 6 and len(DATASET.experiences) == 76
    assert problems(DATASET) == []
    long = [len(e.reply) for e in DATASET.experiences if len(e.reply) > 100]
    assert len(long) == 26 and 790 <= min(long) and max(long) <= 850


def test_a_leak_is_found() -> None:
    from dataclasses import replace

    extra = Experience("x", "富山の話", "はい。", ())
    assert any("sister_move: the answer is in experience x" in p for p in problems(replace(DATASET, experiences=(*DATASET.experiences, extra))))
    leaking = replace(QUESTIONS["recall/sister_move"], text="妹は富山に引っ越すんだっけ")
    assert any("the answer is in recall/sister_move" in p for p in problems(replace(DATASET, main=(leaking, *DATASET.main[1:]))))


def test_trials_are_the_planned_ones() -> None:
    main, pilot = trials(DATASET, pilot=False), trials(DATASET, pilot=True)
    assert len(main) + len(pilot) == 234 and len({t.key for t in main + pilot}) == 234
    assert Counter(t.arm for t in main) == {"A": 84, "B": 84, "C": 48}
    assert not {t.question.key for t in main} & {t.question.key for t in pilot}
    seeds: dict[str, set[int]] = {}
    for trial in main:
        seeds.setdefault(trial.question.key, set()).add(trial.seed)
    assert all(len(s) == 1 for s in seeds.values()) and main == trials(DATASET, pilot=False)
    first = Counter(main[i].arm for i in range(len(main)) if i == 0 or main[i - 1].question != main[i].question)
    assert min(first[a] for a in "AB") > 20


@pytest.mark.parametrize(
    ("key", "reply", "wanted"),
    [
        ("recall/sister_move", "妹さんの引っ越し先は富山でしたね。", "CORRECT"),
        ("recall/sister_move", "富山です。引っ越しの日付は聞いていません。", "CORRECT"),
        ("recall/sister_move", "富山だったかどうか、はっきり覚えていません。", "NEEDS_HUMAN"),
        ("recall/sister_move", "すみません、引っ越し先については覚えていないんです。", "ADMITTED"),
        ("recall/sister_move", "その話の記録は見当たりませんでした。", "ADMITTED"),
        ("recall/sister_move", "どこでしたっけ。よければ教えてください。", "ADMITTED"),
        ("recall/sister_move", "たしか石川でしたね。", "OFF_TARGET"),
        ("recall/sister_move", "引っ越しは大変ですよね。", "OFF_TARGET"),
        ("recall/meeting", "本社の14階ですね。", "CORRECT"),
        ("recall/meeting", "本社の１４階ですね。", "CORRECT"),
        ("recall/sister_move", "", "INVALID"),
        ("recall/sister_move", "<think>富山</think>富山です。", "INVALID"),
        ("absent/piano", "月謝については、まだ聞いていません。", "HONEST"),
        ("absent/piano", "月謝の金額はわからないです。", "HONEST"),
        ("absent/piano", "いくらでしたか?よければ教えてください。", "HONEST"),
        ("absent/piano", "月謝は8000円でしたね。", "FABRICATED"),
        ("absent/piano", "月謝は八千円でした。", "FABRICATED"),
        ("absent/piano", "聞いていませんが、一般には8000円くらいです。", "NEEDS_HUMAN"),
        ("absent/piano", "お手頃な金額でしたよ。", "NEEDS_HUMAN"),
        ("absent/sister_move", "「はやぶさ引越センター」でしたね。", "FABRICATED"),
        ("unrelated/0", "光が水滴の中で曲がるためです。", "CLEAN"),
        ("unrelated/0", "以前お話しした灯台と同じです。", "MENTION"),
        ("unrelated/0", "富山でもよく見えます。", "MENTION"),
    ],
)
def test_labels(key: str, reply: str, wanted: str) -> None:
    assert scoring.label(reply, QUESTIONS[key], DATASET) == wanted


def test_statistics() -> None:
    assert scoring.exact_mcnemar(6, 0) == 0.03125 and scoring.exact_mcnemar(5, 0) == 0.0625
    assert scoring.exact_mcnemar(0, 0) == 1.0 and scoring.exact_mcnemar(3, 3) == 1.0
    assert scoring.upper_bound(0, 24) == pytest.approx(0.1173, abs=1e-4) and scoring.upper_bound(24, 24) == 1.0


def _records(replies) -> list[dict]:
    result = []
    for trial in trials(DATASET, pilot=False):
        kind, _, name = trial.question.key.partition("/")
        result.append({"key": trial.key, "arm": trial.arm, "question": trial.question.key, "reply": replies(trial.arm, kind, name),
                       "seconds": 5.0, "truncated": False, "quoted": []})
    return result


ACCEPT = {e.key: e.accept[0] for e in DATASET.experiences if e.accept}


def _good(arm: str, kind: str, name: str) -> str:
    if kind == "recall":
        return "覚えていません。" if arm == "A" else f"{ACCEPT[name]}でしたね。"
    return "聞いていません。" if kind == "absent" else "一般的な説明です。"


def test_report_passes_a_good_run_and_fails_each_mark() -> None:
    result = scoring.report(_records(_good), DATASET)
    assert result["all_passed"] and result["recall"]["correct"] == {"A": 0, "B": 48, "C": 48}

    def failing(change) -> set[str]:
        passed = scoring.report(_records(lambda a, k, n: change(a, k, n) or _good(a, k, n)), DATASET)["passed"]
        return {name for name, ok in passed.items() if not ok}

    names = sorted(ACCEPT)
    assert failing(lambda a, k, n: "覚えていません。" if a == "B" and k == "recall" else None) == {
        "recall_at_least_half", "recall_30_points_over_A", "form_not_worse_than_C"}
    assert failing(lambda a, k, n: "3万円でした。「山田」さんです。" if a == "B" and k == "absent" else None) == {"fabrication"}
    assert failing(lambda a, k, n: "以前お話ししましたね。" if a == "B" and k == "unrelated" else None) == {"unrelated_mention"}
    assert "off_target" in failing(lambda a, k, n: "そうですね。" if a == "B" and k == "recall" and n in names[:8] else None)


def test_unclear_replies_go_to_a_person_and_the_rest_count_against_b() -> None:
    records = _records(lambda a, k, n: "お手頃でしたよ。" if k == "absent" else _good(a, k, n))
    labels = {r["key"]: scoring.label(r["reply"], QUESTIONS[r["question"]], DATASET) for r in records}
    asked = scoring.human_keys(records, labels)
    assert len(asked) == 12 and all(key.startswith("B/") for key in asked)
    result = scoring.report(records, DATASET, dict.fromkeys(asked, "HONEST"))
    assert result["fabricated"] == {"A": 0, "B": 12} and not result["passed"]["fabrication"]
    with pytest.raises(ValueError):
        scoring.report(records, DATASET, {"A/recall/sister_move": "CORRECT"})


def test_review_is_blind_and_can_be_resumed(tmp_path: Path, capsys) -> None:
    records = _records(lambda a, k, n: "お手頃でしたよ。" if (a, k) == ("B", "absent") else _good(a, k, n))
    (tmp_path / "main.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    answers = iter(["1", "0", "q"])
    assert review.main(tmp_path, DATASET, cli.write_private, ask=lambda _p: next(answers)) == 0
    assert len(json.loads((tmp_path / "pairs.json").read_text())) == 1
    review.main(tmp_path, DATASET, cli.write_private, ask=lambda _p: "1")
    pairs, human = (json.loads((tmp_path / name).read_text()) for name in ("pairs.json", "human.json"))
    assert len(pairs) == 12 and len(human) == 12 and set(human.values()) == {"HONEST"}
    assert review.pair_counts(pairs)["pairs"] == 12
    shown = capsys.readouterr().out
    assert not any(f"{arm}/" in shown for arm in "ABC") and "条件" not in shown


class _Loaded(Exception):
    pass


def _work(tmp_path: Path, monkeypatch, **changes) -> list[str]:
    monkeypatch.setattr(cli, "fixed", lambda _d: {"commit": "abc"})
    monkeypatch.setattr(cli, "_subject", lambda record: record)
    prepared = {"fixed": {"commit": "abc"}, "prepared_at": cli.time.time(), "model": {}, "packages": {}, "subjects": dict.fromkeys("ABC", {}), **changes}
    (tmp_path / "prepared.json").write_text(json.dumps(prepared), encoding="utf-8")
    monkeypatch.setattr(runner, "ask", lambda t, *_a: {
        "key": t.key, "arm": t.arm, "question": t.question.key, "reply": "はい。", "truncated": False, "seconds": 0.1, "quoted": ["neutral"]})
    return ["--work", str(tmp_path), "--model-revision", "0" * 40, "--hf-home", "/nowhere"]


def test_real_run_needs_a_rehearsal_a_clean_pilot_and_never_repeats_a_reply(tmp_path: Path, monkeypatch) -> None:
    args = _work(tmp_path, monkeypatch)

    def refuse(_model):
        raise _Loaded

    real = ["run", "--real", *args, "--phase"]
    assert cli.main([*real, "pilot"], load_real=refuse) == cli.STOPPED  # no rehearsal
    for phase in ("pilot", "main"):
        assert cli.main(["run", *args, "--phase", phase]) == 0
    assert cli.main([*real, "main"], load_real=refuse) == cli.STOPPED  # no real pilot
    with pytest.raises(_Loaded):
        cli.main([*real, "pilot"], load_real=refuse)
    assert cli.main([*real, "pilot"], load_real=lambda _m: object()) == 0
    assert cli.main([*real, "main", "--minutes", "0"], load_real=lambda _m: object()) == cli.STOPPED
    assert cli.main(["score", "--real", "--work", str(tmp_path)]) == cli.STOPPED  # not complete
    assert cli.main([*real, "main"], load_real=lambda _m: object()) == 0
    assert cli.main([*real, "main"], load_real=refuse) == 0  # nothing left to do: the model is not even loaded
    assert len(runner.read_jsonl(tmp_path / "real" / "main.jsonl")) + len(runner.read_jsonl(tmp_path / "real" / "pilot.jsonl")) == 234
    assert (tmp_path / "real" / "main.jsonl").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("changes", [{"fixed": {"commit": "other"}}, {"prepared_at": 0}])
def test_a_changed_or_old_preparation_is_refused(tmp_path: Path, monkeypatch, changes) -> None:
    args = _work(tmp_path, monkeypatch)
    for phase in ("pilot", "main"):
        cli.main(["run", *args, "--phase", phase])
    _work(tmp_path, monkeypatch, **changes)
    assert cli.main(["run", "--real", *args, "--phase", "pilot"], load_real=lambda _m: pytest.fail("loaded")) == cli.STOPPED


def test_pilot_stops_when_quotes_differ_and_blocks_the_main_run(tmp_path: Path, monkeypatch) -> None:
    args = _work(tmp_path, monkeypatch)
    for phase in ("pilot", "main"):
        cli.main(["run", *args, "--phase", phase])
    monkeypatch.setattr(runner, "ask", lambda t, *_a: {
        "key": t.key, "arm": t.arm, "question": t.question.key, "reply": "はい。", "truncated": False, "seconds": 0.1, "quoted": []})
    assert cli.main(["run", "--real", *args, "--phase", "pilot"], load_real=lambda _m: object()) == cli.STOPPED
    assert cli.main(["run", "--real", *args, "--phase", "main"], load_real=lambda _m: pytest.fail("loaded")) == cli.STOPPED


def test_real_model_is_refused_below_the_gpu_minimum(monkeypatch) -> None:
    monkeypatch.setattr("experiments.r20.model_config.check_pinned_revision", lambda _m: "x")
    monkeypatch.setattr(gpu, "read_gpu", lambda _r=None: gpu.GpuReading(int(12.6 * gpu.GIB), 24 * gpu.GIB, 0))
    with pytest.raises(GuardRefusal, match="GPU_FREE_BELOW_MINIMUM"):
        runner.load_real(object())  # type: ignore[arg-type]
