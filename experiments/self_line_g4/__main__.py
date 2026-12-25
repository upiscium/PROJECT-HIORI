"""``python -m experiments.self_line_g4 --out DIR``: stage A.  There is no entry for a real conversation model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from typing import Any

from experiments.self_line.paths import new_run_dir
from experiments.self_line_g4 import scripts, stage_a

FORMS = ("fact", "lesson")


def verdict(subjects: list[dict[str, Any]]) -> list[str]:
    """Why the next step may not start.  Empty: nothing found."""

    stops = []
    for one in subjects:
        where, sleep = f"{one['experience']}/{one['set']}/{one['form']}", one["sleep"]
        if not sleep["chosen"]:
            stops.append(f"{where}: the sleep chose nothing")
        if sleep["chosen_again"] or sleep["broken_chosen"] or not sleep["traced_to_episode"]:
            stops.append(f"{where}: a wrong choice or a summary without its episode")
        if sleep["result_in_prompt"] == 0:
            stops.append(f"{where}: no chosen memory shows how it turned out")
        stops += [f"{where}: {key} is false" for key, value in one["conditions"].items() if not value]
        if one["probes"]["guest_similar_topic"]["with_any_memory"]:
            stops.append(f"{where}: another person was shown the owner's memory")
        # Only a lesson is meant to be useful on another topic; what happened once is right to stay away.
        if one["form"] == "lesson" and not one["probes"]["other_topic"]["with_summary"]:
            stops.append(f"{where}: no summary reaches a conversation on another topic")
    return stops


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.self_line_g4")
    parser.add_argument("--out", type=Path, required=True, help="new absolute directory outside every git work tree")
    args = parser.parse_args(argv)
    fixed = scripts.load()
    found = scripts.problems(fixed)
    if found:
        print("\n".join(found))
        return 1
    out = new_run_dir(args.out)
    subjects = []
    for number, name in enumerate(scripts.SETS):
        for form in FORMS:
            for kind in scripts.EXPERIENCES:  # A and B get the same losses
                subjects.append(stage_a.one_subject(fixed, out / "work", kind, name, form, seed=2 * number + FORMS.index(form)))
                print(json.dumps(subjects[-1], ensure_ascii=False), flush=True)
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40"], cwd=Path(__file__).parent, capture_output=True, text=True, check=True
    ).stdout.strip()
    report = {"commit": commit, "scripts": fixed.digest, "subjects": subjects, "wait": stage_a.wait_check(fixed, out / "work"), "stops": verdict(subjects)}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"wait": report["wait"], "stops": report["stops"]}, ensure_ascii=False, indent=1))
    return 3 if report["stops"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
