"""``python -m experiments.memory_retrieval retrieval|chat --out FILE`` and ``compare BEFORE AFTER``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import yaml

from experiments.memory_retrieval.dataset import load
from experiments.memory_retrieval.runner import run_chat, run_retrieval
from experiments.memory_retrieval.scoring import record, summarize


def _override(text: str) -> tuple[str, Any]:
    key, separator, value = text.partition("=")
    if not separator or "." not in key:
        raise argparse.ArgumentTypeError("use section.key=value")
    return key, yaml.safe_load(value)


def _flat(value: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: value}
    flat: dict[str, Any] = {}
    for key, inner in value.items():
        flat.update(_flat(inner, f"{prefix}.{key}" if prefix else key))
    return flat


def compare(before: dict[str, Any], after: dict[str, Any], split: str) -> str:
    if before["dataset"] != after["dataset"] or before["level"] != after["level"]:
        raise ValueError("the two results do not come from the same question set and level")
    old, new = _flat(before["summary"][split]), _flat(after["summary"][split])
    lines = [f"{before['level']} / {split}", "", "| measure | before | after |", "| --- | ---: | ---: |"]
    return "\n".join([*lines, *(f"| {key} | {old[key]} | {new[key]} |" for key in old)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="experiments.memory_retrieval")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("retrieval", "chat"):
        run = commands.add_parser(name)
        run.add_argument("--out", type=Path, required=True)
        run.add_argument("--set", dest="overrides", type=_override, action="append", default=[])
        run.add_argument("--long-replies", action="store_true")
        run.add_argument("--work", type=Path, help="existing empty directory for the throwaway data")
        if name == "retrieval":
            run.add_argument("--distractors", type=int, default=0)
        else:
            run.add_argument("--guest-talk", action="store_true", help="a guest says the same things, too")
    comparing = commands.add_parser("compare")
    comparing.add_argument("before", type=Path)
    comparing.add_argument("after", type=Path)
    comparing.add_argument("--split", default="held_out", choices=("tune", "held_out"))
    args = parser.parse_args(argv)

    if args.command == "compare":
        before, after = (json.loads(path.read_text(encoding="utf-8")) for path in (args.before, args.after))
        print(compare(before, after, args.split))
        return 0
    dataset = load()
    options: dict[str, Any] = {"overrides": dict(args.overrides), "long_replies": args.long_replies}
    with tempfile.TemporaryDirectory(prefix="memory-retrieval-", dir=args.work) as directory:
        if args.command == "retrieval":
            options["distractors"] = args.distractors
            outcomes = run_retrieval(dataset, Path(directory), **options)
        else:
            options["guest_talk"] = args.guest_talk
            outcomes = run_chat(dataset, Path(directory), progress=lambda s: print(s, file=sys.stderr), **options)
    summary = summarize(outcomes)
    result = {"level": args.command, "dataset": dataset.digest, **options, "summary": summary, "outcomes": record(outcomes)}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary["held_out"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
