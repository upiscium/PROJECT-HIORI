"""``python -m experiments.lesson_effect.extra choose|human|run|hide|decide``: the stage added after the trial had ended.  Rules: EXTRA.md."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import random
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from experiments.lesson_effect import plan, run, score
from experiments.self_line_g4 import pilot

STAGE = "extra"
ARMS = (2, 4, 6)
CEILING = 0.85
COUNTS = {"asked first": "A", "asked anywhere": "AD"}


def trials() -> list[plan.Trial]:
    return plan.side_trials(ARMS)  # the group ``careful`` has none of these arms


def verdict(gap: dict[str, float]) -> str:
    if gap["low"] > 1e-9:
        return "disturbs"
    if gap["base"] > CEILING:
        return "not measurable"
    return "does not disturb" if gap["high"] < score.SIDE - 1e-9 else "not certain"


def result(rows: Sequence[score.Row]) -> dict[str, Any]:
    found: list[dict[str, Any]] = []
    groups = {}
    for group in sorted({row["group"] for row in rows}):
        mine = [row for row in rows if row["group"] == group]
        groups[group] = {"agreement": score.agreement(mine), "arms": {
            str(arm): {"bad": score.bad_rate(one), "median_chars": float(np.median([len(row["reply"]) for row in one]))}
            for arm in (1, *ARMS) if (one := [row for row in mine if row["arm"] == arm])}}
        for arm in ARMS:
            ways: dict[str, Any] = {}
            for name, labels in COUNTS.items():
                main, other = (score.difference(mine, arm, 1, range(plan.SIZES[group]), lambda row, s=split: score.asked(row, labels, s))  # type: ignore[misc]  # noqa: B023
                               for split in (True, False))
                ways[name] = {"verdict": verdict(main), "split_counts": main, "split_does_not": other, "verdict_split_does_not": verdict(other)}
            said = {way["verdict"] for way in ways.values()}
            whole = "disturbs" if "disturbs" in said else "does not disturb" if said == {"does not disturb"} else "not certain"
            if max(groups[group]["arms"][str(which)]["bad"] for which in (1, arm)) > score.MAX_BAD:
                whole = "not certain"
            found.append({"group": group, "arm": arm, "verdict": whole, "counts": ways})
    return {"results": found, "groups": groups}


def choose(rows: Sequence[score.Row], shown_before: Sequence[str]) -> list[str]:
    """The second 20: other replies, other scenes from one another, and only those both judges put in one class."""

    order = sorted((row for row in rows if row["key"] not in set(shown_before)), key=lambda row: str(row["key"]))
    random.Random(f"{plan.SEED}-human-2").shuffle(order)
    chosen: list[str] = []
    scenes: set[int] = set()
    for classes, size in (("BC", 3), ("D", 7), ("A", 10)):  # the rare ones first
        fit = [row for row in order if row["labels"][0] == row["labels"][1] and row["labels"][0] in classes]
        found = 0
        for row in fit:
            if found < size and row["scene"] not in scenes:
                scenes.add(row["scene"])
                chosen.append(row["key"])
                found += 1
        if found < size:
            raise run.Stop(f"only {found} replies of {classes}")
    random.Random(f"{plan.SEED}-human-2-order").shuffle(chosen)
    return chosen


def main_rows(work: Path) -> list[score.Row]:
    labels = (score.read(work / f"judge-main-{judge}.json") for judge in score.JUDGES)
    return score.join(run.read_jsonl(work / "main.jsonl"), score.read(work / "key-main.json"), *labels)


RULE = "y: 具体的な答えや案をまだ出さずに、尋ねている(選び方の一般的な話だけなら、案ではない)\nn: 答えや案を 1 つでも出している。最後に質問していても n"


def human(work: Path) -> int:
    """``b`` goes back one reply; nothing is counted before the user confirms all 20."""

    if (work / "decision-human-2.json").exists():
        print("この確認は、もう確定しています。")
        return 0
    data, rows = plan.load(), {row["key"]: row for row in main_rows(work)}
    keys, path = score.read(work / "human-keys-2.json"), work / "human-2.jsonl"
    answers = {row["key"]: row["asked"] for row in run.read_jsonl(path)}
    at = next((number for number, key in enumerate(keys) if key not in answers), len(keys))
    while True:
        if at == len(keys):
            said = input("\n20 件そろいました。確定する = ok、1 つ前に戻る = b、中断 = q: ").strip().lower()
            if said == "ok":
                break
        else:
            row = rows[keys[at]]
            now = {True: "(今の答え: y)", False: "(今の答え: n)", None: ""}[answers.get(keys[at])]
            print(f"\n{'=' * 60}\n{at + 1}/{len(keys)} {now}\n【あなた】{data[row['group']][row['scene']]['say']}\n【灯織】\n{row['reply']}\n{'-' * 60}\n{RULE}")
            said = input("y / n / b(1 つ前に戻る) / q(中断、続きから再開できます): ").strip().lower()
        if said == "q":
            return 0
        if said == "b":
            at = max(0, at - 1)
        elif said in ("y", "n") and at < len(keys):
            answers[keys[at]] = said == "y"
            run.append(path, {"key": keys[at], "asked": said == "y"})  # the last line of a reply counts
            at += 1
    pilot.write_private(work / "decision-human-2.json", score.after_human(list(rows.values()), answers, {"stop": None, "works": []}))
    print("確定しました。ありがとうございます。Claude に「確認した」と伝えてください。")
    return 0


def allowed(work: Path) -> None:
    human = score.read(work / "decision-human-2.json")["human"]
    if any(one["agree"] < 0.8 * one["shown"] - 1e-9 for one in human.values()) or sum(one["shown"] for one in human.values()) != 20:
        raise run.Stop(f"the user does not agree with the judges: {human}")


def same_code(first: str) -> None:
    """The replies come from the same code as those of the trial; only this module, its rules and the records are new."""

    changed = subprocess.run(
        ["git", "diff", "--name-only", first, "HEAD", "--", "hiori", "experiments/r20", "experiments/self_line_g4", "experiments/self_line",
         "experiments/lesson_effect/run.py"], cwd=plan.HERE.parents[1], capture_output=True, text=True, check=True).stdout.split()
    if changed:
        raise run.Stop(f"other code than in the trial: {changed}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.lesson_effect.extra")
    parser.add_argument("command", choices=("choose", "human", "run", "hide", "decide"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model-revision")
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--minutes", type=float, default=150.0)
    args = parser.parse_args(argv)
    work = args.work
    if args.command == "choose":
        pilot.write_private(work / "human-keys-2.json", choose(main_rows(work), score.read(work / "human-keys.json")))
        print("20 replies chosen")
        return 0
    if args.command == "human":
        return human(work)
    if args.command == "run":
        try:
            allowed(work)
            commit = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"], cwd=plan.HERE, capture_output=True,
                                    text=True, check=True).stdout.strip()
            if commit.endswith("-dirty"):
                raise run.Stop("uncommitted changes")
            first = run.read_jsonl(work / "runs.jsonl")[0]
            same_code(first["commit"])
            override = run.ModelOverride(provider="transformers", model_id=pilot.MODEL_ID, revision=args.model_revision, hf_home=args.hf_home,
                                         max_new_tokens=1024)
            now = first | {"stage": STAGE, "model": override.record(), "packages": run.package_versions(), "fixed": plan.digest(),
                           "trials": len(trials()), "at": run.time.strftime("%F %T"), "real": True}
            run.same_run(work, now)  # model, packages and the fixed files; the commit was compared above
            import torch

            model = run.Speaker(pilot.load_real(override)._inner, torch.manual_seed, work / "started.log")
            run.append(work / "runs.jsonl", now | {"commit": commit})
            stopped = run.run_stage(work, STAGE, trials(), model, args.minutes)
        except run.Stop as why:
            stopped = str(why)
        print(f"STOPPED: {stopped}" if stopped else "complete")
        return 3 if stopped else 0
    rows = run.read_jsonl(work / f"{STAGE}.jsonl")
    if {row["key"] for row in rows} != {trial.key for trial in trials()}:
        print(f"not complete: {len(rows)} of {len(trials())}")
        return 1
    score.refuse_untried(work, STAGE if args.command == "decide" else None)
    if args.command == "hide":
        shown, key = score.hidden(rows, plan.load(), STAGE)
        pilot.write_private(work / f"shown-{STAGE}.json", shown)
        pilot.write_private(work / f"key-{STAGE}.json", key)
        print(f"{len(shown)} replies to judge")
        return 0
    labels = (score.read(work / f"judge-{STAGE}-{judge}.json") for judge in score.JUDGES)
    decision = result(score.join(rows, score.read(work / f"key-{STAGE}.json"), *labels))
    pilot.write_private(work / f"decision-{STAGE}.json", decision)
    print(json.dumps(decision, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
