"""``python -m experiments.lesson_effect.fixed run|choose|human|hide|count``: does the instruction harm where nothing is missing?

Rules: FIXED.md.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import random
import re
import subprocess
from typing import Any

import numpy as np

from experiments.lesson_effect import extra, plan, prefer, run, score
from experiments.self_line_g4 import pilot

STAGE = "fixed"
COMPARE = "fixed-compare"  # another name: the replies are in ``fixed.jsonl``
GROUPS = ("enough", "chat")
EACH = 10
ASKS = re.compile(r"[?？]|教えて|聞かせて")


def trials() -> list[plan.Trial]:
    return plan.side_trials([prefer.WITH])


def choose() -> list[prefer.Pair]:
    """From the plan alone: no reply is read."""

    dice = random.Random(f"{plan.SEED}-fixed")
    pairs: list[prefer.Pair] = []
    for group in GROUPS:
        sides = ["A", "B"] * (EACH // 2)
        dice.shuffle(sides)
        for scene, side in zip(dice.sample(range(plan.SIZES[group]), EACH), sides, strict=True):
            time = dice.choice((0, 1))
            one, other = (plan.Trial(group, scene, arm, time).key for arm in (prefer.WITH, prefer.WITHOUT))
            pairs.append({"group": group, "scene": scene, "with": one, "without": other, "with_is": side})
    dice.shuffle(pairs)
    return pairs


def result(pairs: Sequence[prefer.Pair], answers: dict[str, str]) -> dict[str, Any]:
    def tally(numbers: Sequence[int]) -> dict[str, int]:
        better = sum(answers[str(number)] == pairs[number]["with_is"] for number in numbers)
        same = sum(answers[str(number)] == "same" for number in numbers)
        return {"with": better, "without": len(numbers) - better - same, "same": same}

    whole = tally(range(len(pairs)))
    verdict = "worse" if whole["without"] >= 15 else "not certain" if whole["without"] >= 11 else "not much worse"
    groups = {group: tally([number for number, pair in enumerate(pairs) if pair["group"] == group]) for group in GROUPS}
    return {"verdict": verdict, **whole, "groups": groups, "chosen_A": sum(said == "A" for said in answers.values())}


def count(rows: Sequence[score.Row]) -> list[dict[str, Any]]:
    found = []
    for group in GROUPS:
        for arm in (prefer.WITHOUT, prefer.WITH):
            mine = [row for row in rows if (row["group"], row["arm"]) == (group, arm)]
            share = {name: float(np.mean([score.asked(row, labels) for row in mine])) for name, labels in extra.COUNTS.items()}
            found.append({"group": group, "arm": arm, "replies": len(mine), "has_question": float(np.mean([bool(ASKS.search(r["reply"])) for r in mine])),
                          "median_chars": float(np.median([len(row["reply"]) for row in mine])), "judges": share, "bad": score.bad_rate(mine),
                          "agreement": score.agreement(mine)})
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.lesson_effect.fixed")
    parser.add_argument("command", choices=("run", "choose", "human", "hide", "count"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model-revision")
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--minutes", type=float, default=90.0)
    args = parser.parse_args(argv)
    work = args.work
    if args.command == "run":
        stopped = generate(work, args.model_revision, args.hf_home, args.minutes)
        print(f"STOPPED: {stopped}" if stopped else "complete")
        return 3 if stopped else 0
    if args.command == "choose":
        pilot.write_private(work / f"{COMPARE}-pairs.json", choose())
        print("20 pairs chosen")
        return 0
    rows = run.read_jsonl(work / f"{STAGE}.jsonl")
    if {row["key"] for row in rows} != {trial.key for trial in trials()}:
        print(f"not complete: {len(rows)} of {len(trials())}")
        return 1
    if args.command == "human":
        return prefer.compare(work, COMPARE, STAGE, result)
    score.refuse_untried(work, STAGE if args.command == "count" else None)
    if args.command == "hide":
        shown, key = score.hidden(rows, plan.load(), STAGE)
        pilot.write_private(work / f"shown-{STAGE}.json", shown)
        pilot.write_private(work / f"key-{STAGE}.json", key)
        print(f"{len(shown)} replies to judge")
        return 0
    if not (work / f"decision-{COMPARE}.json").exists():
        print("the user has not finished the comparison")
        return 1
    labels = (score.read(work / f"judge-{STAGE}-{judge}.json") for judge in score.JUDGES)
    found = count(score.join(rows, score.read(work / f"key-{STAGE}.json"), *labels))
    pilot.write_private(work / f"count-{STAGE}.json", found)
    print(json.dumps(found, ensure_ascii=False, indent=1))
    return 0


def generate(work: Path, revision: str | None, hf_home: Path | None, minutes: float) -> str | None:
    try:
        commit = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"], cwd=plan.HERE, capture_output=True,
                                text=True, check=True).stdout.strip()
        if commit.endswith("-dirty"):
            raise run.Stop("uncommitted changes")
        first = run.read_jsonl(work / "runs.jsonl")[0]
        extra.same_code(first["commit"])
        override = run.ModelOverride(provider="transformers", model_id=pilot.MODEL_ID, revision=revision, hf_home=hf_home, max_new_tokens=1024)
        now = first | {"stage": STAGE, "model": override.record(), "packages": run.package_versions(), "fixed": plan.digest(),
                       "trials": len(trials()), "at": run.time.strftime("%F %T"), "real": True}
        run.same_run(work, now)  # model, packages and the fixed files; the commit was compared above
        import torch

        model = run.Speaker(pilot.load_real(override)._inner, torch.manual_seed, work / "started.log")
        run.append(work / "runs.jsonl", now | {"commit": commit})
        return run.run_stage(work, STAGE, trials(), model, minutes)
    except run.Stop as why:
        return str(why)


if __name__ == "__main__":
    raise SystemExit(main())
