"""The one small pilot after stage A: 4 subjects, 20 messages each, one sleep each, at most ``LIMIT`` generations.

``python -m experiments.self_line_g4.pilot --out DIR`` rehearses with scripted replies.  ``--real`` loads the pinned model
(offline, at least 14 GiB of free GPU memory).  Rules and stop conditions: PILOT.md.  Whatever happens, what was made so far
is kept, and a directory is never used twice, so nothing is made again.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import json
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time
from typing import Any

import yaml  # type: ignore[import-untyped]

from experiments.memory_retrieval.runner import apply_overrides
from experiments.r20.model_config import ModelOverride, package_versions
from experiments.self_line.paths import new_run_dir
from experiments.self_line_g4 import scripts, stage_a
from hiori.persona.response_postprocessor import ResponsePostprocessor

HERE = Path(__file__).parent
LIMIT = 120
SUMMARIES = 3
PLANNED = 4 * (scripts.TURNS + SUMMARIES + 2 * SUMMARIES)
MAX_WAIT_SECONDS = 300.0
MAX_MINUTES = 45.0
GPU_CAP_GIB = 12.5  # of this process: if memory runs out, it runs out here and not in production
MODEL_ID = "google/gemma-4-12B-it"
SUBJECTS = (("A", "set1"), ("B", "set1"), ("A", "set2"), ("B", "set2"))
# What production uses (as in the memory experiment, #614), and three summaries per sleep.
SETTINGS: dict[str, Any] = {
    "sleep.ranked_max_episodes": SUMMARIES, "prompt_composition.history_window": 20, "generation.max_new_tokens": 1024,
    "generation.temperature": 0.7, "generation.top_p": 0.95, "generation.do_sample": True,
}
NEUTRAL_PROMPT = "起きたことを要約してください。\n"
KINDS = ("chat", "sleep", "same", "neutral")
WAIT_MESSAGE = "いま話せる?"


class Stop(Exception):
    """A stop condition of PILOT.md."""


@dataclass(slots=True)
class Call:
    kind: str  # chat | sleep | same | neutral
    seconds: float
    prompt: str
    visible: str
    truncated: bool


class Counted:
    """Counts every generation and refuses the one after ``LIMIT``.  Keeps the visible text only, never a hidden thought."""

    def __init__(self, inner: Any, seed: Callable[[int], None]) -> None:
        self._inner = inner
        self._seed = seed
        self._visible = ResponsePostprocessor()
        self.calls: list[Call] = []
        self.kind = "chat"
        self.base_seed = 0
        self.since: dict[str, int] = {}  # generations of the present subject, by kind
        self.started = threading.Event()  # a sleep has begun to summarise
        self.waiting_chat = False  # the chat that only measures the wait gets a fixed reply, not a generation

    def __getattr__(self, name: str) -> Any:
        if name == "release":  # the app must not drop the model between subjects
            raise AttributeError(name)
        return getattr(self._inner, name)

    def _count(self, kind: str, prompt: str, generate: Callable[[], Any]) -> str:
        if len(self.calls) >= LIMIT:
            raise Stop(f"the limit of {LIMIT} generations")
        call = Call(kind, 0.0, prompt, "", False)
        self.calls.append(call)  # before the model runs: a failed generation counts too
        self.since[kind] = self.since.get(kind, 0) + 1
        # Another seed for each way: "same" repeats the input of the sleep, not its dice.
        self._seed(self.base_seed + 100 * KINDS.index(kind) + self.since[kind])
        began = time.perf_counter()
        text = str(generate())
        call.seconds = round(time.perf_counter() - began, 3)
        call.visible = self._visible.process(text).visible_response
        call.truncated = bool(getattr(self._inner, "last_generation_truncated", False))
        return text

    def generate_messages(self, messages: list[dict[str, str]]) -> str:
        if self.waiting_chat:
            return stage_a.REPLY
        return self._count("chat", messages[-1]["content"], lambda: self._inner.generate_messages(messages))

    def generate_chat(self, system_text: str, user_text: str) -> str:
        raise Stop("a chat used another prompt form than production")

    def generate(self, prompt: str) -> str:
        if self.kind == "chat":
            raise Stop("a chat used another prompt form than production")
        self.started.set()
        return self._count(self.kind, prompt, lambda: self._inner.generate(prompt))


def sleep_with_a_chat(runtime: Any, model: Counted) -> dict[str, Any]:
    """One sleep, and one chat sent as soon as its first summary has begun."""

    done: dict[str, Any] = {}
    errors: list[BaseException] = []

    def sleep() -> None:
        began = time.perf_counter()
        try:
            done["result"] = stage_a.post(runtime, "/api/sleep/run")
        except BaseException as error:  # noqa: BLE001  the thread must not lose it
            errors.append(error)
        done["sleep_seconds"] = round(time.perf_counter() - began, 2)

    model.kind, model.waiting_chat = "sleep", True
    model.started.clear()
    thread = threading.Thread(target=sleep)
    thread.start()
    while thread.is_alive() and not model.started.wait(0.01):
        pass
    try:
        if thread.is_alive():
            began = time.perf_counter()
            stage_a.post(runtime, "/api/chat", {"message": WAIT_MESSAGE, "client_session_id": "during"})
            done["chat_wait_seconds"] = round(time.perf_counter() - began, 2)
    finally:
        thread.join()
        model.kind, model.waiting_chat = "chat", False
    if errors:
        raise Stop(f"the sleep failed: {type(errors[0]).__name__}: {errors[0]}")
    if not done["result"]["selected_episode_ids"]:
        raise Stop("the sleep summarised nothing")
    if done.get("chat_wait_seconds", 0.0) >= MAX_WAIT_SECONDS:
        raise Stop("a chat waited five minutes or more")
    return done


def one_subject(fixed: scripts.Scripts, work: Path, kind: str, name: str, model: Counted, one: dict[str, Any]) -> None:
    """Fills ``one`` step by step, so that a stop keeps what was made before it."""

    turns = fixed.turns(kind, name)
    one.update({"experience": kind, "set": name, "replies": [], "summaries": []})
    with stage_a.running(stage_a.new_subject(work / f"{kind}-{name}", SETTINGS), model) as runtime:  # type: ignore[arg-type]
        episodes = {}
        for number, turn in enumerate(turns):
            body = stage_a.chat(runtime, turn.text, "experience")
            episodes[body["episode_id"]] = number
            one["replies"].append({
                "turn": number, "message": turn.text, "reply": body["response"], "seconds": model.calls[-1].seconds,
                "truncated": model.calls[-1].truncated,
            })
        done = sleep_with_a_chat(runtime, model)
        result = done.pop("result")
        one["sleep"] = {**done, "chosen": len(result["selected_episode_ids"]), "skipped": len(result["skipped_episode_ids"]),
                        "generations": sum(call.kind == "sleep" for call in model.calls) - one.pop("sleeps_before")}
        stored = stage_a.stored_summaries(runtime)
        for episode, summary in zip(result["selected_episode_ids"], result["semantic_memory_ids"], strict=True):
            turn = turns[episodes[episode]]
            one["summaries"].append({
                "way": "sleep", "turn": episodes[episode], "message": turn.text, "reply": one["replies"][episodes[episode]]["reply"],
                "text": stored[summary], "outcome_in_episode": turn.result in turn.text,
            })
    for source in list(one["summaries"]):  # the same conversations, outside a sleep
        for way, prompt in (("same", stage_a.SUMMARY_PROMPT), ("neutral", NEUTRAL_PROMPT)):
            model.kind = way
            model.generate(f"{prompt}User: {source['message']}\nAssistant: {source['reply']}")
            one["summaries"].append({**source, "way": way, "text": model.calls[-1].visible})
    model.kind = "chat"


def run(fixed: scripts.Scripts, work: Path, model: Counted, subjects: tuple[tuple[str, str], ...] = SUBJECTS) -> dict[str, Any]:
    report: dict[str, Any] = {"stop": None, "subjects": []}
    began = time.monotonic()
    try:
        for number, (kind, name) in enumerate(subjects):
            if time.monotonic() - began > 60 * MAX_MINUTES:
                raise Stop(f"the time limit of {MAX_MINUTES:g} minutes")
            one: dict[str, Any] = {"sleeps_before": sum(call.kind == "sleep" for call in model.calls)}
            report["subjects"].append(one)
            model.base_seed, model.since = 1000 * (number // 2 + 1), {}  # the A and the B subject of one set get the same seeds
            one_subject(fixed, work, kind, name, model, one)
            print(f"{kind}/{name}: {len(model.calls)} generations, {time.monotonic() - began:.0f}s", flush=True)
    except Exception as error:  # noqa: BLE001  every failure ends the pilot; nothing is tried again
        report["stop"] = str(error) if isinstance(error, Stop) else f"{type(error).__name__}: {error}"
    waits = [one["sleep"]["chat_wait_seconds"] for one in report["subjects"] if "chat_wait_seconds" in one.get("sleep", {})]
    report["numbers"] = {
        "generations": {kind: sum(call.kind == kind for call in model.calls) for kind in KINDS},
        "total": len(model.calls), "minutes": round((time.monotonic() - began) / 60, 1),
        "sleep_seconds": [one["sleep"]["sleep_seconds"] for one in report["subjects"] if "sleep" in one],
        "chat_wait_seconds": {"all": waits, "longest": max(waits, default=None), "median": statistics.median(waits) if waits else None},
        "seconds_per_call_median": {
            kind: statistics.median(found) for kind in KINDS
            if (found := [call.seconds for call in model.calls if call.kind == kind])
        },
    }
    return report


def load_real(model: ModelOverride) -> Counted:
    """Refuses below 14 GiB of free GPU memory, before anything is loaded."""

    from experiments.r20 import gpu
    from experiments.r20.model_config import cache_dir_name, check_pinned_revision

    revision = check_pinned_revision(model)
    reading = gpu.check_free()
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    from hiori.config import Settings
    from hiori.models.transformers_provider import TransformersProvider

    torch.cuda.set_per_process_memory_fraction(GPU_CAP_GIB * gpu.GIB / reading.total_bytes)
    raw = yaml.safe_load((HERE.parents[1] / "config.yaml").read_text(encoding="utf-8"))
    model.apply(raw)
    apply_overrides(raw, {**SETTINGS, "model.revision": revision})
    assert model.hf_home is not None and model.model_id is not None
    # The model's own directory, so that HF_HOME can keep pointing at the cache of the search model.
    raw["model"]["primary_id"] = str(model.hf_home / "hub" / cache_dir_name(model.model_id) / "snapshots" / revision)
    return Counted(TransformersProvider(Settings.model_validate(raw)), torch.manual_seed)


def write_private(path: Path, value: Any) -> None:
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=1) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.self_line_g4.pilot")
    parser.add_argument("--out", type=Path, required=True, help="new absolute directory outside every git work tree")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--model-revision")
    parser.add_argument("--hf-home", type=Path)
    args = parser.parse_args(argv)
    fixed = scripts.load()
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"], cwd=HERE, capture_output=True, text=True, check=True
    ).stdout.strip()
    if scripts.problems(fixed) or PLANNED > LIMIT or (args.real and commit.endswith("-dirty")):
        print("refused: the scripts have a problem, the plan is over the limit, or the work tree has uncommitted changes")
        return 1
    override = ModelOverride()
    if args.real:
        override = ModelOverride(
            provider="transformers", model_id=MODEL_ID, revision=args.model_revision, hf_home=args.hf_home, max_new_tokens=1024
        )
        model = load_real(override)
    else:
        model = Counted(stage_a.Model([], lambda prompt: "要約。" + prompt.split("User: ", 1)[1][:40]), lambda _seed: None)
    out = new_run_dir(args.out)
    report = run(fixed, out / "work", model)
    write_private(out / "report.json", {
        "commit": commit, "scripts": fixed.digest, "model": override.record(), "packages": package_versions(), **report})
    print(json.dumps({"stop": report["stop"], **report["numbers"]}, ensure_ascii=False, indent=1))
    return 3 if report["stop"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
