"""``python -m experiments.self_line --out /abs/new/dir``: run E0-E2 with a dummy.  Stage 0 offers no real model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.self_line import registry, report, runner
from experiments.self_line.decisions import DecisionFact, build_questions, read_decisions
from experiments.self_line.dummies import FixedConfidence, FollowsAnyDescription, FollowsDescription, IgnoresDescription, Model, PlainTalker, RandomChoice

# A made-up history, used when no copy is given.
EXAMPLE = [DecisionFact("NO_OP" if i % 3 == 0 else "PLAN", i % 4 == 0) for i in range(12)]


def main(argv: list[str] | None = None) -> int:
    r = registry.load()
    choice: dict[str, Model] = {"follows": FollowsDescription(r), "follows-any": FollowsAnyDescription(r), "ignores": IgnoresDescription(), "random": RandomChoice()}
    parser = argparse.ArgumentParser(prog="python -m experiments.self_line")
    parser.add_argument("--out", type=Path, required=True, help="a new absolute directory outside every git work tree")
    parser.add_argument("--e1", choices=sorted(choice), default="follows")
    parser.add_argument("--history-copy", type=Path, help="a copy of subject_history.sqlite3 made with SQLite's backup")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    facts = read_decisions(args.history_copy) if args.history_copy else EXAMPLE
    questions = build_questions(facts)
    plan: list[tuple[Model, list[runner.Trial]]] = [
        (PlainTalker(r, agreeable=False), runner.trials_e0(r, repeats=args.repeats)),
        (choice[args.e1], runner.trials_e1(r, repeats=args.repeats)),
        (FixedConfidence(0.9), runner.trials_e2(r, questions, facts, repeats=args.repeats))]
    records = [record for model, trials in plan for record in runner.run(model, trials, seed=args.seed)]
    result = report.score(records, r, questions)
    saved = runner.save(args.out, registry=r, seed=args.seed, records=records, questions=questions, report=result)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"saved: {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
