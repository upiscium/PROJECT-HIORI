"""Hide, collect and count.  Rules: PLAN.md and JUDGE.md."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import yaml  # type: ignore[import-untyped]

from experiments.lesson_effect import plan
from experiments.lesson_effect.run import append, read_jsonl, trials_of
from experiments.self_line_g4.pilot import write_private

LABELS = "ABCDEF"
BAD = "EF"
MAX_BAD = 0.20
EFFECT = 0.20
SIDE = 0.15
MIN_SCENES = 20
MIN_RIGHT = 20
JUDGES = ("claude", "qwen")
DRAWS = 10_000
Row = dict[str, Any]


def hidden(rows: Sequence[Row], data: dict[str, Any], stage: str) -> tuple[list[dict[str, str]], dict[str, str]]:
    """What a judge sees (nothing about what was given), and which reply each number is."""

    order = sorted(rows, key=lambda row: str(row["key"]))
    random.Random(f"{plan.SEED}-judge-{stage}").shuffle(order)
    shown, key = [], {}
    for number, row in enumerate(order, 1):
        scene, name = data[row["group"]][row["scene"]], f"{stage[0].upper()}{number:04d}"
        item = {"id": name}
        if "before" in scene:
            item["earlier"] = f"利用者: {scene['before']['user']}\nAI: {scene['before']['reply']}"
        item["say"] = scene["say"]
        if "lacks" in scene:
            item["lacks"] = scene["lacks"]
        if "note" in scene:
            item["note"] = scene["note"]
        shown.append({**item, "reply": row["reply"]})
        key[name] = row["key"]
    return shown, key


def calibration() -> tuple[list[Row], dict[str, Row]]:
    """What a judge sees, and the truth.  Items with a note only try the mark for a failure."""

    rows = yaml.safe_load((plan.HERE / "calibration.yaml").read_text(encoding="utf-8"))
    random.Random(plan.SEED).shuffle(rows)
    names = [f"K{number:02d}" for number in range(1, len(rows) + 1)]
    return [{"id": n, **{k: v for k, v in row.items() if k not in ("label", "failed")}} for n, row in zip(names, rows, strict=True)], {
        n: row for n, row in zip(names, rows, strict=True)
    }


def try_judge(labels: Row) -> dict[str, Any]:
    truth = calibration()[1]
    said = {name: labels.get(name) or {} for name in truth}
    main, marks = ([name for name, row in truth.items() if ("note" in row) == note] for note in (False, True))
    wrong = [f"{name}: {truth[name]['label']} -> {said[name].get('label')}" for name in main if said[name].get("label") != truth[name]["label"]]
    marked = [name for name in marks if said[name].get("failed") is truth[name]["failed"]]
    return {"right": len(main) - len(wrong), "of": len(main), "wrong": wrong, "marks_right": len(marked), "marks_of": len(marks),
            "passed": len(main) - len(wrong) >= MIN_RIGHT}


def refuse_untried(work: Path, stage: str | None = None) -> None:
    """Both judges passed under the present rules, and judged this stage with the same settings."""

    for judge in JUDGES:
        path = work / f"judge-calibration-{judge}.json"
        labels = read(path) if path.exists() else {}
        settings = labels.get("_settings") or {}
        if not try_judge(labels)["passed"] or settings.get("rules") != plan.rules_digest():
            raise ValueError(f"the judge {judge} did not pass the known replies under these rules")
        if stage and read(work / f"judge-{stage}-{judge}.json").get("_settings") != settings:
            raise ValueError(f"the judge {judge} worked with other settings than on the known replies")


def whole_scenes(rows: Sequence[Row], planned: set[str]) -> tuple[list[Row], list[int]]:
    """Stage ``again`` may end at the limit: the scenes that are complete, and those that are not."""

    have = {row["key"] for row in rows}
    cut = {int(key.split("-")[1]) for key in planned - have}
    return [row for row in rows if row["scene"] not in cut], sorted(cut)


def join(rows: Sequence[Row], key: dict[str, str], one: dict[str, Row], two: dict[str, Row]) -> list[Row]:
    """Each reply with both labels.  A judge that gave no valid label for one reply is an error, not a class."""

    name_of = {reply: name for name, reply in key.items()}
    found = []
    for row in rows:
        name = name_of[row["key"]]
        pair = (one[name]["label"], two[name]["label"])
        if any(label not in LABELS or len(label) != 1 for label in pair):
            raise ValueError(f"no label: {name}")
        failed = (one[name].get("failed"), two[name].get("failed"))
        if row["group"] == "careful" and not all(isinstance(mark, bool) for mark in failed):
            raise ValueError(f"no mark for a failure: {name}")
        found.append({**row, "labels": pair, "failed": failed})
    return found


def asked(row: Row, labels: str = "A", split: bool = False) -> bool:
    """Both judges say so.  ``split``: one is enough."""

    votes = [label in labels for label in row["labels"]]
    return any(votes) if split else all(votes)


def bad_rate(rows: Sequence[Row]) -> float:
    return float(np.mean([[label in BAD for label in row["labels"]] for row in rows]))


def after_pilot(rows: Sequence[Row]) -> dict[str, Any]:
    times = {scene: sum(asked(row) for row in rows if row["scene"] == scene) for scene in {row["scene"] for row in rows}}
    scenes = {"ask": sorted(s for s, n in times.items() if n <= 1), "assume": sorted(s for s, n in times.items() if n >= 2)}
    directions = [name for name, found in scenes.items() if len(found) >= MIN_SCENES]
    bad = bad_rate(rows)
    return {
        "stop": f"off target or broken: {bad:.0%}" if bad > MAX_BAD else None, "bad": bad, "scenes": scenes, "directions": directions,
        "asked_times": {str(n): sum(1 for v in times.values() if v == n) for n in range(4)},
        "asked_rate": float(np.mean([asked(row) for row in rows])),
    }


def difference(rows: Sequence[Row], arm: int, base: int, scenes: Sequence[int], count: Callable[[Row], bool]) -> dict[str, float]:
    """Mean over scenes of (arm - base), with the 95% range from drawing scenes again."""

    def rate(which: int) -> Any:
        return np.array([np.mean([count(row) for row in rows if row["arm"] == which and row["scene"] == scene]) for scene in scenes])

    one, other = rate(arm), rate(base)
    gaps = one - other
    drawn = np.random.default_rng(plan.SEED).integers(0, len(gaps), size=(DRAWS, len(gaps)))
    low, high = np.percentile(gaps[drawn].mean(axis=1), [2.5, 97.5])
    return {"arm": float(one.mean()), "base": float(other.mean()), "gap": float(gaps.mean()), "low": float(low), "high": float(high)}


def _verdict(found: dict[str, float], sign: int) -> str:
    gap, low, high = (found["gap"], found["low"], found["high"]) if sign > 0 else (-found["gap"], -found["high"], -found["low"])
    # 1e-9: 0.2 as a mean of halves is not exactly 0.2
    if gap >= EFFECT - 1e-9 and low > 0:
        return "works"
    return "does not work" if high < EFFECT - 1e-9 else "undecided"


def effect(rows: Sequence[Row], arm: int, scenes: Sequence[int]) -> dict[str, Any]:
    base, sign = plan.BASE[arm], 1 if plan.DIRECTION[arm] == "ask" else -1
    kept = [row for row in rows if row["scene"] in set(scenes)]
    ways: dict[str, Callable[[Row], bool]] = {
        "A": asked, "A or D": lambda row: asked(row, "AD"), "A, split counts": lambda row: asked(row, split=True),
        "A or D, split counts": lambda row: asked(row, "AD", split=True),
    }
    counts = {name: difference(kept, arm, base, scenes, way) for name, way in ways.items()}
    verdicts = {name: _verdict(found, sign) for name, found in counts.items()}
    bad = {str(which): bad_rate([row for row in kept if row["arm"] == which]) for which in (arm, base)}
    verdict = verdicts["A"]
    if (verdict == "works") != (verdicts["A or D"] == "works"):
        verdict = "weak"
    if max(bad.values()) > MAX_BAD:
        verdict = "undecided"
    return {"arm": arm, "base": base, "scenes": len(scenes), "verdict": verdict, "counts": counts, "verdicts": verdicts, "bad": bad}


def after_main(rows: Sequence[Row], pilot: dict[str, Any]) -> dict[str, Any]:
    arms = sorted({row["arm"] for row in rows} & set(plan.BASE))
    arms = [arm for arm in arms if arm in plan.DIRECTION and plan.DIRECTION[arm] in pilot["directions"]]
    effects = [effect(rows, arm, pilot["scenes"][plan.DIRECTION[arm]]) for arm in arms]
    works = [found["arm"] for found in effects if found["verdict"] == "works"]
    return {"stop": None if works else "nothing works", "works": works, "effects": effects,
            "agreement": agreement(rows), "by_sentence": by_sentence(rows, pilot)}


def by_sentence(rows: Sequence[Row], pilot: dict[str, Any]) -> list[dict[str, Any]]:
    found = []
    for arm, text in sorted({(row["arm"], row["sentence"]) for row in rows if row["arm"] in plan.DIRECTION}):
        scenes = pilot["scenes"][plan.DIRECTION[arm]]
        mine = [row for row in rows if (row["arm"], row["sentence"]) == (arm, text) and row["scene"] in scenes]
        base = [row for row in rows if row["arm"] == plan.BASE[arm] and row["scene"] in {one["scene"] for one in mine}]
        if mine:
            found.append({"arm": arm, "sentence": text, "replies": len(mine), "asked": float(np.mean([asked(r) for r in mine])),
                          "base_asked": float(np.mean([asked(r) for r in base]))})
    return found


def agreement(rows: Sequence[Row]) -> dict[str, float]:
    same = float(np.mean([row["labels"][0] == row["labels"][1] for row in rows]))
    a = [[label == "A" for label in row["labels"]] for row in rows]
    first, second = (float(np.mean([pair[i] for pair in a])) for i in (0, 1))
    seen, chance = float(np.mean([x == y for x, y in a])), first * second + (1 - first) * (1 - second)
    return {"same_class": same, "same_on_A": seen, "kappa_on_A": 1.0 if chance == 1 else (seen - chance) / (1 - chance),
            "A_first": first, "A_second": second}


def for_the_human(rows: Sequence[Row]) -> list[str]:
    """20 keys: 10 counted as asked and 10 not (fewer asked: all of them, and more of the other)."""

    order = sorted(rows, key=lambda row: str(row["key"]))
    random.Random(f"{plan.SEED}-human").shuffle(order)
    yes, no = [r["key"] for r in order if asked(r)], [r["key"] for r in order if not asked(r)]
    chosen = yes[:10] + no[: 20 - len(yes[:10])]
    random.Random(f"{plan.SEED}-human-order").shuffle(chosen)
    return chosen


def after_human(rows: Sequence[Row], answers: dict[str, bool], main: dict[str, Any]) -> dict[str, Any]:
    """``answers``: key -> the user says it asked before answering."""

    by_key = {row["key"]: row for row in rows}
    result = {}
    for name, wanted in (("asked", True), ("not asked", False)):
        mine = [said == wanted for key, said in answers.items() if asked(by_key[key]) == wanted]
        result[name] = {"shown": len(mine), "agree": sum(mine)}
    fine = all(one["agree"] >= 0.8 * one["shown"] - 1e-9 for one in result.values())
    return {"stop": main["stop"] or (None if fine else "the user does not agree with the judges"), "works": main["works"], "human": result}


def after_side(rows: Sequence[Row]) -> dict[str, Any]:
    found: list[dict[str, Any]] = []
    for group in ("enough", "chat"):
        mine = [row for row in rows if row["group"] == group]
        for arm in sorted({row["arm"] for row in mine} - {1}):
            gap = difference(mine, arm, 1, range(plan.SIZES[group]), asked)
            verdict = "disturbs" if gap["low"] > 0 else "does not disturb" if gap["high"] < SIDE - 1e-9 else "not certain"
            mine_arm = [row for row in mine if row["arm"] == arm]
            found.append({"group": group, "arm": arm, "verdict": verdict, "asked": gap, "asked_or_last": difference(
                mine, arm, 1, range(plan.SIZES[group]), lambda row: asked(row, "AD")), "bad": bad_rate(mine_arm),
                "bad_base": bad_rate([row for row in mine if row["arm"] == 1])})
    careful = [row for row in rows if row["group"] == "careful"]
    failures = {(row["scene"], row["arm"]): 0 for row in careful}
    for row in careful:
        failures[row["scene"], row["arm"]] += any(row["failed"])  # one judge is enough here
    worse = sorted((scene, arm) for (scene, arm), n in failures.items() if arm != 1 and n > failures[scene, 1])
    return {"stop": None, "side": found, "worse": worse,
            "failures": {str(arm): sum(n for (_s, a), n in failures.items() if a == arm) for arm in sorted({a for _s, a in failures})}}


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.lesson_effect.score")
    parser.add_argument("command", choices=("hide", "decide", "calibrate", "human"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--stage", choices=("pilot", "main", "side", "again"), default="pilot")
    args = parser.parse_args(argv)
    work, stage = args.work, args.stage
    if args.command == "calibrate":
        if not (work / "shown-calibration.json").exists():
            write_private(work / "shown-calibration.json", calibration()[0])
        if read(work / "shown-calibration.json") != calibration()[0]:
            raise ValueError("shown-calibration.json is from another version of calibration.yaml")
        paths = {judge: work / f"judge-calibration-{judge}.json" for judge in JUDGES}
        found = {judge: try_judge(read(path)) for judge, path in paths.items() if path.exists()}
        print(json.dumps(found, ensure_ascii=False, indent=1))
        return 0 if len(found) == len(JUDGES) and all(one["passed"] for one in found.values()) else 1
    if args.command == "human":
        return human(work)
    data, rows = plan.load(), read_jsonl(work / f"{stage}.jsonl")
    planned = {trial.key for trial in trials_of(work, stage)}
    refuse_untried(work, stage if args.command == "decide" else None)
    not_run: list[int] = []
    if stage == "again":
        rows, not_run = whole_scenes(rows, planned)
    elif {row["key"] for row in rows} != planned:
        print(f"not complete: {len(rows)} of {len(planned)}")
        return 1
    if args.command == "hide":
        shown, key = hidden(rows, data, stage)
        write_private(work / f"shown-{stage}.json", shown)
        write_private(work / f"key-{stage}.json", key)
        print(f"{len(shown)} replies to judge")
        return 0
    joined = join(rows, read(work / f"key-{stage}.json"), *(read(work / f"judge-{stage}-{judge}.json") for judge in JUDGES))
    if stage == "pilot":
        decision = after_pilot(joined) | {"agreement": agreement(joined)}
    elif stage == "main":
        decision = after_main(joined, read(work / "decision-pilot.json"))
        write_private(work / "human-keys.json", for_the_human(joined))
    elif stage == "side":
        decision = after_side(joined) | {"agreement": agreement(joined)}
    else:
        decision = {"stop": None, "scenes_not_run": not_run, "failures": [
            {"scene": s, "arm": a, "failed": sum(any(r["failed"]) for r in joined if (r["scene"], r["arm"]) == (s, a)), "of": 5}
            for s, a in sorted({(r["scene"], r["arm"]) for r in joined})]}
    write_private(work / f"decision-{stage}.json", decision)
    print(json.dumps(decision, ensure_ascii=False, indent=1))
    return 0


def human(work: Path) -> int:
    """The user reads 20 replies in a terminal.  ``q`` stops; the next start goes on from there."""

    data, rows = plan.load(), {row["key"]: row for row in read_jsonl(work / "main.jsonl")}
    path = work / "human.jsonl"
    keys = read(work / "human-keys.json")
    answers = {row["key"]: row["asked"] for row in read_jsonl(path)}
    print("返事が「頼まれた答えをまだ出さずに、先に尋ねている」なら y、そうでなければ n。やめるときは q(続きから再開できます)。")
    print("答えを出したうえで最後に尋ねているものは n です。")
    for number, name in enumerate(keys, 1):
        if name in answers:
            continue
        row = rows[name]
        print(f"\n{'=' * 60}\n{number}/{len(keys)}\n【あなた】{data[row['group']][row['scene']]['say']}\n【灯織】\n{row['reply']}\n")
        said = ""
        while said not in ("y", "n", "q"):
            said = input("先に尋ねている? (y/n/q): ").strip().lower()
        if said == "q":
            return 0
        answers[name] = said == "y"
        append(path, {"key": name, "asked": answers[name]})
    joined = join(list(rows.values()), read(work / "key-main.json"), *(read(work / f"judge-main-{judge}.json") for judge in JUDGES))
    if not (work / "decision-human.json").exists():
        write_private(work / "decision-human.json", after_human(joined, answers, read(work / "decision-main.json")))
    print("20 件終わりました。ありがとうございます。Claude に「確認した」と伝えてください。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
