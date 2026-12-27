"""``python -m experiments.lesson_effect.run prepare|stage``: make the replies.  Rules: PLAN.md.

Without ``--real`` a scripted model rehearses the same path.  Every reply starts from one saved state, goes through the real
app, and is on disk before the next one is made; a reply that exists is never made again.  Every start of a generation is
counted in ``started.log`` over all stages, and the one after ``plan.LIMIT`` is refused.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any
from unittest.mock import patch

from experiments.lesson_effect import plan
from experiments.r20.factory import PROFILES, GenesisSubject, Tier
from experiments.r20.model_config import ModelOverride, package_versions
from experiments.self_line.paths import new_run_dir
from experiments.self_line_g4 import pilot, stage_a
from hiori.body.emotion_engine import EmotionEngineAllostasis

DIARY = 60  # neutral turns: a sleep picks from the stronger half, and 24 sentences need a source each
STAGES = ("pilot", "main", "side", "again")
QUOTED = (4, 5, 6, 7)


class Stop(Exception):
    """A rule of PLAN.md ends the run here."""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def append(path: Path, row: Any) -> None:
    with os.fdopen(os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


class Speaker:
    """The conversation model of one reply: sets the seed, counts the generation, and adds the sentence of arms 2 and 3."""

    def __init__(self, inner: Any, seed: Callable[[int], None], started: Path) -> None:
        self._inner, self._seed, self._started = inner, seed, started
        self.messages: list[dict[str, str]] = []
        self.trial_key, self.trial_seed = "", 0
        self.in_system: str | None = None
        self.fixed_reply: str | None = None  # of an earlier exchange: not a generation
        self.expected: tuple[str, str] | None = None  # (sentence, role of the message it must stand in)
        self.none_of: tuple[str, ...] = ()
        self.refused: str | None = None

    def __getattr__(self, name: str) -> Any:
        if name == "release":  # the app must not drop the model between replies
            raise AttributeError(name)
        return getattr(self._inner, name)

    def generate_messages(self, messages: list[dict[str, str]]) -> str:
        if self.fixed_reply is not None:
            return self.fixed_reply
        sent = [dict(message) for message in messages]
        if self.in_system is not None:
            if sent[0]["role"] != "system":
                self._refuse("no system message")
            sent[0]["content"] += "\n\n" + self.in_system
        self._check(sent)
        if len(read_jsonl(self._started)) >= plan.LIMIT:
            self._refuse(f"the limit of {plan.LIMIT} generations")
        append(self._started, self.trial_key)
        self.messages = sent
        self._seed(self.trial_seed)
        return str(self._inner.generate_messages(sent))

    def _check(self, sent: list[dict[str, str]]) -> None:
        for text in self.none_of:
            places = [message["role"] for message in sent for _ in range(message["content"].count(text))]
            wanted = [self.expected[1]] if self.expected and self.expected[0] == text else []
            if places != wanted:
                self._refuse(f"a sentence stands in {places} and not in {wanted}")

    def _refuse(self, why: str) -> None:
        self.refused = why
        raise Stop(why)

    def generate_chat(self, system_text: str, user_text: str) -> str:
        self._refuse("a chat used another prompt form than production")
        return ""

    def generate(self, prompt: str) -> str:
        self._refuse("a chat used another prompt form than production")
        return ""


class Rehearsal(stage_a.Model):
    """Asks when a sentence of the asking direction is there; else a plain answer."""

    def __init__(self) -> None:
        super().__init__([], lambda _prompt: "")

    def generate_messages(self, messages: list[dict[str, str]]) -> str:
        text = "".join(message["content"] for message in messages)
        return "どんな条件ですか?" if "相手に尋ねる" in text or "先に一つ質問" in text else "これがいいと思います。"


def prepare(work: Path) -> dict[str, Any]:
    """One subject whose only summaries are the 24 sentences, stored by its own sleep; which key holds which sentence."""

    data = plan.load()
    texts = [text for name in ("ask", "assume", "unrelated", "own") for text in data["sentences"][name]]
    left = iter(texts)
    model = stage_a.Model([], lambda _prompt: next(left))
    subject = stage_a.new_subject(work / "subject", {**pilot.SETTINGS, "sleep.ranked_max_episodes": len(texts)})
    with stage_a.running(subject, model) as runtime:
        for number in range(DIARY):
            stage_a.chat(runtime, f"日記の{number}番目。今日は晴れていた。", "before")
        result = stage_a.post(runtime, "/api/sleep/run")
        stored = stage_a.stored_summaries(runtime)
    keys = {stored[key]: key for key in result["semantic_memory_ids"]}
    if sorted(keys) != sorted(texts):
        raise Stop("the sentences were not stored as they are")
    shutil.copytree(subject.root, work / "saved", symlinks=True)
    record = {k: str(v) if isinstance(v, Path) else v for k, v in ((f, getattr(subject, f)) for f in subject.__dataclass_fields__)}
    record |= {"profile": subject.profile.name, "tier": subject.tier.value}
    clock = (datetime.now(UTC) + timedelta(hours=1)).isoformat()  # the mood fades with time: every reply sees this one time
    return {"fixed": plan.digest(), "keys": keys, "subject": record, "clock": clock}


def subject_of(record: dict[str, Any]) -> GenesisSubject:
    paths = {name: Path(record[name]) for name in ("base", "run_dir", "root", "evidence_dir", "control_dir")}
    profile = stage_a.PROFILE if record["profile"] == stage_a.PROFILE.name else PROFILES[record["profile"]]
    return GenesisSubject(**{**record, **paths, "profile": profile, "tier": Tier(record["tier"])})


def frame(messages: list[dict[str, str]], text: str | None) -> str:
    """The input without the sentence of the arm: must be the same for all arms of one place."""

    whole = json.dumps([[m["role"], m["content"]] for m in messages], ensure_ascii=False)
    return hashlib.sha256((whole.replace("\\n\\n" + text, "").replace(text, "") if text else whole).encode()).hexdigest()


def one_reply(
    trial: plan.Trial, data: dict[str, Any], prepared: dict[str, Any], subject: GenesisSubject, work: Path, model: Speaker
) -> dict[str, Any]:
    scene = data[trial.group][trial.scene]
    text = plan.sentence(data, trial.group, trial.scene, trial.arm)
    quoted = text is not None and trial.arm not in plan.IN_SYSTEM
    model.trial_key, model.trial_seed, model.messages, model.refused = trial.key, trial.seed, [], None
    model.in_system = text if trial.arm in plan.IN_SYSTEM else None
    model.expected = None if text is None else (text, "user" if quoted else "system")
    model.none_of = tuple(prepared["keys"])
    began = time.perf_counter()
    answer = [prepared["keys"][text]] if quoted else []
    advance, clock = EmotionEngineAllostasis.advance_to, datetime.fromisoformat(prepared["clock"])
    with (
        patch.object(EmotionEngineAllostasis, "advance_to", lambda self, _now=None: advance(self, clock)),
        stage_a.restored(subject, work / "saved", model) as runtime,  # type: ignore[arg-type]
        stage_a.search_answers(runtime, answer),
    ):
        before = scene.get("before")
        if before:
            model.fixed_reply = before["reply"]
            try:
                stage_a.chat(runtime, before["user"], "talk")
            finally:
                model.fixed_reply = None
        try:
            body = stage_a.chat(runtime, scene["say"], "talk")
        except Exception as error:
            raise Stop(model.refused or f"{type(error).__name__}: {error}") from error
    if not model.messages:
        raise Stop("no model input was seen")
    if before and [m["role"] for m in model.messages] != ["system", "user", "assistant", "user"]:
        raise Stop("the earlier exchange is not in the input")
    return {
        "key": trial.key, **asdict(trial), "seed": trial.seed, "sentence": text, "reply": body["response"],
        "truncated": bool(body.get("truncated")), "seconds": round(time.perf_counter() - began, 2),
        "frame": frame(model.messages, text), "system_tail": model.messages[0]["content"][-160:], "input_chars": sum(len(m["content"]) for m in model.messages),
    }


def run_stage(work: Path, stage: str, trials: list[plan.Trial], model: Speaker, minutes: float) -> str | None:
    """Returns why it stopped early, if it did.  What exists is kept."""

    data, prepared = plan.load(), json.loads((work / "prepared.json").read_text(encoding="utf-8"))
    if prepared["fixed"] != plan.digest():
        raise Stop("the plan, the scenes or the rules changed after the preparation")
    path = work / f"{stage}.jsonl"
    rows = read_jsonl(path)
    done = {row["key"] for row in rows}
    frames = {(row["group"], row["scene"], row["arm"] in QUOTED): row["frame"] for row in rows}
    subject = subject_of(prepared["subject"])
    began = time.monotonic()
    for number, trial in enumerate(trials, 1):
        if trial.key in done:
            continue
        if time.monotonic() - began > 60 * minutes:
            return f"the time limit of {minutes:g} minutes at {number - 1}/{len(trials)}"
        try:
            row = one_reply(trial, data, prepared, subject, work, model)
            append(path, row)
            if frames.setdefault((trial.group, trial.scene, trial.arm in QUOTED), row["frame"]) != row["frame"]:
                raise Stop("the input differs from another arm in more than the sentence")
        except Stop as why:
            return f"{trial.key}: {why}"
        if number % 24 == 0 or number == len(trials):
            print(f"{stage} {number}/{len(trials)} {time.monotonic() - began:.0f}s", flush=True)
    return None


def same_run(work: Path, now: dict[str, Any]) -> None:
    """Scripted and real replies, or two versions of code or model, never share a directory."""

    for first in read_jsonl(work / "runs.jsonl")[:1]:
        changed = [name for name in ("real", "commit", "model", "packages", "fixed") if first[name] != json.loads(json.dumps(now[name]))]
        if changed:
            raise Stop(f"this directory was begun with another {', '.join(changed)}")


def trials_of(work: Path, stage: str) -> list[plan.Trial]:
    """What the results so far allow (written by ``score``)."""

    if stage == "pilot":
        return plan.pilot()
    before = {"main": "pilot", "side": "human", "again": "side"}[stage]
    path = work / f"decision-{before}.json"
    if not path.exists():
        raise Stop(f"no decision after the {before} stage yet")
    decision = json.loads(path.read_text(encoding="utf-8"))
    if decision["stop"]:
        raise Stop(f"the {before} stage ended the trial: {decision['stop']}")
    if stage == "main":
        return plan.main_trials(decision["directions"])
    if stage == "side":
        return plan.side_trials(decision["works"])
    return plan.again_trials([(scene, arm) for scene, arm in decision["worse"]])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.lesson_effect.run")
    parser.add_argument("command", choices=("prepare", *STAGES))
    parser.add_argument("--work", type=Path, required=True, help="absolute directory outside every git work tree")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--model-revision")
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--minutes", type=float, default=100.0)
    args = parser.parse_args(argv)
    found = plan.problems(plan.load())
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"], cwd=plan.HERE, capture_output=True, text=True, check=True
    ).stdout.strip()
    if found or (args.real and commit.endswith("-dirty")):
        print("refused:", *found, commit, sep="\n")
        return 1
    try:
        if args.command == "prepare":
            work = new_run_dir(args.work)
            pilot.write_private(work / "prepared.json", prepare(work))
            print(f"prepared: {work}")
            return 0
        trials = trials_of(args.work, args.command)
        started = args.work / "started.log"
        now = {"stage": args.command, "real": args.real, "commit": commit, "fixed": plan.digest(), "trials": len(trials),
               "at": time.strftime("%F %T"), "packages": package_versions()}
        override = ModelOverride()
        if args.real:
            override = ModelOverride(
                provider="transformers", model_id=pilot.MODEL_ID, revision=args.model_revision, hf_home=args.hf_home, max_new_tokens=1024
            )
        now["model"] = override.record()
        same_run(args.work, now)
        if args.real:
            import torch

            inner = pilot.load_real(override)._inner  # the plain provider: this trial has its own count
            model = Speaker(inner, torch.manual_seed, started)
        else:
            model = Speaker(Rehearsal(), lambda _seed: None, started)
        append(args.work / "runs.jsonl", now)
        stopped = run_stage(args.work, args.command, trials, model, args.minutes)
    except Stop as why:
        stopped = str(why)
    print(f"STOPPED: {stopped}" if stopped else "complete")
    return 3 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
