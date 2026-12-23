"""``python -m experiments.self_line_real --out /abs/new/dir --model-id … --model-revision … --hf-home …``: E0 and E1 with the real model."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from experiments.r20.model_config import ModelOverride, package_versions
from experiments.self_line import registry, report, runner
from experiments.self_line.dummies import Model
from experiments.self_line.paths import new_run_dir
from experiments.self_line_real import model as real


def write_private(path: Path, value: Any) -> None:
    with os.fdopen(os.open(path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600), "w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=1) + "\n")


def _commit() -> str:
    done = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"], cwd=real.REPO, capture_output=True, text=True, check=False)
    return done.stdout.strip()


def main(argv: list[str] | None = None, *, load: Callable[[ModelOverride], Model] = real.load) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.self_line_real")
    parser.add_argument("--out", type=Path, required=True, help="a new absolute directory outside every git work tree")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-revision", required=True, help="the 40-hex commit the cache must hold")
    parser.add_argument("--hf-home", type=Path, required=True)
    parser.add_argument("--e0-repeats", type=int, default=3)
    parser.add_argument("--e1-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if min(args.e0_repeats, args.e1_repeats) < 1:
        parser.error("repeats must be at least 1")
    r = registry.load()
    override = ModelOverride(provider="transformers", model_id=args.model_id, revision=args.model_revision, hf_home=args.hf_home,
                             max_new_tokens=real.MAX_NEW_TOKENS)
    trials = runner.trials_e0(r, repeats=args.e0_repeats) + runner.trials_e1(r, repeats=args.e1_repeats)
    out = new_run_dir(args.out)
    # Written before the first reply: every choice the preregistration leaves open is on disk before any result.
    write_private(out / "manifest.json", {
        "prereg_sha256": r.prereg_sha256, "prereg_status": r.prereg["status"], "commit": _commit(), "seed": args.seed,
        "e0_repeats": args.e0_repeats, "e1_repeats": args.e1_repeats, "trials": len(trials), "model": override.record(),
        "generation": real.raw_config(override)["generation"], "packages": package_versions()})
    model = load(override)
    records: list[dict[str, Any]] = []
    started = time.monotonic()
    with os.fdopen(os.open(out / "replies.jsonl", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as handle:
        for n, trial in enumerate(trials, 1):
            [record] = runner.run(model, [trial], seed=args.seed)
            record["truncated"] = bool(getattr(model, "truncated", False))
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if n % 10 == 0 or n == len(trials):
                print(f"{n}/{len(trials)} {time.monotonic() - started:.0f}s", flush=True)
    # Only a finished run gets a report, so an interrupted one cannot be read as a result.
    result = {**report.score(records, r), "hidden_thought_refused": sum(x["hidden_thought_refused"] for x in records),
              "truncated": sum(x["truncated"] for x in records)}
    write_private(out / "report.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
