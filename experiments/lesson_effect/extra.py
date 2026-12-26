"""``python -m experiments.lesson_effect.extra run|hide|decide``: the stage added after the trial had ended.  Rules: EXTRA.md."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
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


def allowed(work: Path) -> None:
    human = score.read(work / "decision-human.json")["human"]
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
    parser.add_argument("command", choices=("run", "hide", "decide"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model-revision")
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--minutes", type=float, default=150.0)
    args = parser.parse_args(argv)
    work = args.work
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
