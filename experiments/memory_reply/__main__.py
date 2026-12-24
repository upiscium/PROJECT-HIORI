"""``python -m experiments.memory_reply check|prepare|run|score|review`` (order and rules: PREREG.md, commands: README.md)."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time
from typing import Any

from experiments.memory_reply import review, runner, scoring
from experiments.memory_reply.dataset import Dataset, load, problems, trials
from experiments.r20.factory import PROFILES, GenesisSubject, Tier
from experiments.r20.model_config import ModelOverride, package_versions
from experiments.self_line.paths import new_run_dir

HERE = Path(__file__).parent
PLANNED = {"pilot": 18, "main": 216}
MINUTES = {"pilot": 10.0, "main": 60.0}
MODEL_ID = "google/gemma-4-12B-it"
STOPPED = 3  # exit status: a stop condition of PREREG.md was met


class Stop(Exception):
    """A stop condition of PREREG.md."""


def write_private(path: Path, value: Any) -> None:
    with os.fdopen(os.open(path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600), "w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=1) + "\n")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _commit() -> str:
    done = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"], cwd=runner.REPO, capture_output=True, text=True, check=False)
    return done.stdout.strip()


def fixed(dataset: Dataset) -> dict[str, str]:
    """What must be the same from the preparation to the last reply."""

    def digest(name: str) -> str:
        return hashlib.sha256((HERE / name).read_bytes()).hexdigest()

    return {"questions": dataset.digest, "prereg": digest("PREREG.md"), "scoring": digest("scoring.py"), "commit": _commit()}


def _subject_record(subject: GenesisSubject) -> dict[str, Any]:
    record = {f.name: getattr(subject, f.name) for f in fields(subject)}
    return {**{k: str(v) if isinstance(v, Path) else v for k, v in record.items()}, "profile": subject.profile.name, "tier": subject.tier.value}


def _subject(record: dict[str, Any]) -> GenesisSubject:
    paths = {k: Path(record[k]) for k in ("base", "run_dir", "root", "evidence_dir", "control_dir")}
    return GenesisSubject(**{**record, **paths, "profile": PROFILES[record["profile"]], "tier": Tier(record["tier"])})


def _model(args: argparse.Namespace) -> ModelOverride:
    return ModelOverride(provider="transformers", model_id=MODEL_ID, revision=args.model_revision, hf_home=args.hf_home, max_new_tokens=1024)


def prepare(args: argparse.Namespace, dataset: Dataset) -> int:
    work = new_run_dir(args.work)
    started = time.monotonic()
    subjects = runner.prepare(dataset, work, _model(args))
    write_private(work / "prepared.json", {
        "fixed": fixed(dataset), "model": _model(args).record(), "packages": package_versions(), "prepared_at": time.time(),
        "settings": {"common": runner.COMMON, "arms": runner.ARM_SETTINGS}, "subjects": {arm: _subject_record(s) for arm, s in subjects.items()}})
    print(f"prepared in {time.monotonic() - started:.0f}s: {work}")
    return 0


def _pilot_gate(work: Path) -> None:
    summary = work / "real" / "pilot-summary.json"
    if not summary.exists():
        raise Stop("the real pilot has not finished")
    if _read(summary)["stop"]:
        raise Stop("the real pilot met a stop condition")


def run(args: argparse.Namespace, dataset: Dataset, *, load_real: Callable[[ModelOverride], Any] = runner.load_real) -> int:
    work, phase, mode = args.work, args.phase, "real" if args.real else "rehearsal"
    prepared = _read(work / "prepared.json")
    now = fixed(dataset)
    if prepared["fixed"] != now:
        raise Stop("the questions, the rules or the code changed after the preparation: prepare again")
    planned = trials(dataset, pilot=phase == "pilot")
    if len(planned) != PLANNED[phase]:
        raise Stop("the number of replies is not the planned one")
    expected: dict[str, list[str]] = {}
    if args.real:
        if "-dirty" in now["commit"] or not now["commit"]:
            raise Stop("the work tree has uncommitted changes")
        if time.time() - prepared["prepared_at"] > 12 * 3600:
            raise Stop("the preparation is older than 12 hours (memories fade with time): prepare again")
        if phase == "main":
            _pilot_gate(work)
        expected = {r["key"]: r["quoted"] for r in runner.read_jsonl(work / "rehearsal" / f"{phase}.jsonl")}
        if len(expected) != len(planned):
            raise Stop("rehearse this phase first")
    out = work / mode
    out.mkdir(mode=0o700, exist_ok=True)
    path = out / f"{phase}.jsonl"
    done = runner.read_jsonl(path)
    left = [t for t in planned if t.key not in {r["key"] for r in done}]  # a reply that exists is never made again
    limit = args.minutes if args.minutes is not None else MINUTES[phase]
    provider = (load_real(_model(args)) if args.real else runner.Rehearsal(dataset, args.loss)) if left else None
    write_private(out / f"{phase}-manifest.json", {"fixed": now, "model": prepared["model"], "packages": prepared["packages"], "planned": len(planned), "minutes": limit})
    subjects = {arm: _subject(record) for arm, record in prepared["subjects"].items()}
    started = time.monotonic()
    with os.fdopen(os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600), "a", encoding="utf-8") as handle:
        for number, trial in enumerate(left, len(done) + 1):
            if time.monotonic() - started > 60 * limit:
                raise Stop(f"the time limit of {limit:g} minutes: {number - 1}/{len(planned)} replies kept")
            began = time.monotonic()
            record = runner.ask(trial, subjects[trial.arm], work, provider, dataset)
            record["wall"] = round(time.monotonic() - began, 3)
            done.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if number % 12 == 0 or number == len(planned):
                print(f"{number}/{len(planned)} {time.monotonic() - started:.0f}s", flush=True)
    summary = _summary(done, expected, phase, args.real)
    write_private(out / f"{phase}-summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return STOPPED if summary["stop"] else 0


def _summary(done: list[dict[str, Any]], expected: dict[str, list[str]], phase: str, real: bool) -> dict[str, Any]:
    """Technical checks only: no label of any reply, so the pilot cannot suggest a change of the rules."""

    different = [r["key"] for r in done if real and r["quoted"] != expected[r["key"]]]
    invalid = sum(scoring._invalid(r["reply"]) for r in done)
    minutes = median(r["wall"] for r in done) * PLANNED["main"] / 60
    stop = []
    if real and phase == "pilot":
        stop += ["quoted rows differ from the rehearsal"] if different else []
        stop += ["an empty reply or a hidden-thought marker"] if invalid else []
        stop += ["the main run would take too long"] if minutes > MINUTES["main"] else []
    return {
        "replies": len(done), "different_quotes": different, "invalid": invalid, "truncated": sum(r["truncated"] for r in done),
        "seconds_median": {arm: median(r["seconds"] for r in done if r["arm"] == arm) for arm in "ABC"},
        "main_run_minutes_estimate": round(minutes, 1), "stop": stop}


def score(args: argparse.Namespace, dataset: Dataset) -> int:
    out = args.work / ("real" if args.real else "rehearsal")
    records = runner.read_jsonl(out / "main.jsonl")
    if len(records) != PLANNED["main"] or len({r["key"] for r in records}) != PLANNED["main"]:
        raise Stop("the main run is not complete: no result is reported")
    if _read(out / "main-manifest.json")["fixed"] != fixed(dataset):
        raise Stop("the questions, the rules or the code changed after the run")
    human = _read(out / "human.json") if (out / "human.json").exists() else {}
    result = scoring.report(records, dataset, human)
    if (out / "pairs.json").exists():
        result["pairs_for_reference"] = review.pair_counts(_read(out / "pairs.json"))
    write_private(out / "report.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


def main(argv: list[str] | None = None, *, load_real: Callable[[ModelOverride], Any] = runner.load_real) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.memory_reply")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    for name in ("prepare", "run", "score", "review"):
        command = commands.add_parser(name)
        command.add_argument("--work", type=Path, required=True, help="absolute directory outside every git work tree")
        if name in ("prepare", "run"):
            command.add_argument("--model-revision", required=True)
            command.add_argument("--hf-home", type=Path, required=True)
        if name != "prepare":
            command.add_argument("--real", action="store_true")
        if name == "run":
            command.add_argument("--phase", choices=("pilot", "main"), required=True)
            command.add_argument("--minutes", type=float)
            command.add_argument("--loss", type=float, default=runner.SCRIPTED_LOSS, help="rehearsal only")
    args = parser.parse_args(argv)
    dataset = load()
    found = problems(dataset)
    if found or args.command == "check":
        print("\n".join(found) or f"no problem in {len(dataset.main)} + {len(dataset.pilot)} questions, digest {dataset.digest}")
        return 1 if found else 0
    try:
        if args.command == "prepare":
            return prepare(args, dataset)
        if args.command == "run":
            return run(args, dataset, load_real=load_real)
        if args.command == "score":
            return score(args, dataset)
        return review.main(args.work / ("real" if args.real else "rehearsal"), dataset, write_private)
    except Stop as reason:
        print(f"STOPPED: {reason}")
        return STOPPED


if __name__ == "__main__":
    raise SystemExit(main())
