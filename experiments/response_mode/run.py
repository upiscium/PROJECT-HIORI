"""``python -m experiments.response_mode.run make|show|score|time --work DIR``.  Rules: PLAN.md.

``--dummy`` uses a stand-in that knows nothing (no model, no GPU).  Everything stays in ``--work``, outside every git work tree.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Sequence
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
from typing import Any

import yaml  # type: ignore[import-untyped]

from experiments.r20 import gpu
from experiments.r20.model_config import ModelOverride, cache_dir_name, check_pinned_revision
from experiments.self_line.paths import new_run_dir
from hiori.cognition import response_mode as rule
from hiori.cognition.response_mode import MODES, NUMBERS, ORDERS, ResponseMode
from hiori.persona.chat_composition import CompositionInput, HistoryExchange, StateSection, compose
from hiori.persona.prompt_builder import PROMPT_HEADER

HERE = Path(__file__).parent
MODEL_ID = "google/gemma-4-12B-it"
LIMIT, CAP_GIB = 260, 12.5
RIGHT, GAIN, KEPT, STOP_GAIN = 0.80, 0.10, 0.90, 0.05
CONTEXTS = (500, 1000, 2000, 4000)
Scene = dict[str, Any]


def scenes(part: str, path: Path = HERE / "cases.yaml") -> list[Scene]:
    found: list[Scene] = yaml.safe_load(path.read_text(encoding="utf-8"))
    if len({s["id"] for s in found}) != len(found):
        raise ValueError("two scenes have the same id")
    for scene in found:
        ResponseMode(scene["mode"])
        if scene["part"] not in ("practice", "test") or not scene["user"].strip():
            raise ValueError(f"scene {scene['id']} is not complete")
    return [s for s in found if s["part"] == part]


def messages(scene: Scene) -> list[dict[str, str]]:
    """The model input in production's form.  The right mode is never in it."""

    rows = [json.dumps({"source_kind": "semantic", "text": text}, ensure_ascii=False) for text in scene.get("known", [])]
    memory = StateSection("memory", "\n".join(["Retrieved Memory:", *(rows or ["- none"])]), "stored")
    history = tuple(HistoryExchange(user, reply) for user, reply in scene.get("history", []))
    made = compose("chat_roles_split", CompositionInput("\n".join(PROMPT_HEADER), (memory,), history, scene["user"]))
    return [{"role": m.role, "content": m.content} for m in made]


class Dummy:
    """Knows nothing: its numbers come from the text alone."""

    def answer_probabilities(self, said: Sequence[Any], endings: Sequence[str], answers: Sequence[str]) -> list[list[float]]:
        found = []
        for ending in endings:
            chance = random.Random(said[-1]["content"] + ending)
            raw = [chance.random() for _ in answers]
            found.append([p / sum(raw) for p in raw])
        return found

    def generate_messages(self, said: Sequence[Any]) -> str:
        return "ダミーの返事です。"


def load_real(where: ModelOverride) -> tuple[Any, Callable[[int], None]]:
    revision = check_pinned_revision(where)
    reading = gpu.check_free()
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    from hiori.config import load_settings
    from hiori.models.transformers_provider import TransformersProvider

    torch.cuda.set_per_process_memory_fraction(CAP_GIB * gpu.GIB / reading.total_bytes)
    assert where.hf_home is not None
    settings = load_settings(HERE.parents[1] / "config.yaml")
    path = str(where.hf_home / "hub" / cache_dir_name(MODEL_ID) / "snapshots" / revision)
    settings = settings.model_copy(update={
        "model": settings.model.model_copy(update={"primary_id": path, "provider": "transformers"}),
        "generation": settings.generation.model_copy(update={"max_new_tokens": 1024})})

    def seed(number: int) -> None:
        torch.manual_seed(number)

    return TransformersProvider(settings), seed


def fingerprint(cases: Path) -> str:
    files = [cases, HERE / "PLAN.md", HERE / "run.py", Path(rule.__file__)]
    return hashlib.sha256(b"\0".join(p.read_bytes() for p in files)).hexdigest()[:8]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def append(path: Path, row: Any) -> None:
    with os.fdopen(os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_new(path: Path, value: Any) -> None:
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=1) + "\n")


def make(work: Path, part: str, cases: Path, model: Any, seed: Callable[[int], None]) -> None:
    out, started = work / f"{part}-{fingerprint(cases)}.jsonl", work / "started.log"
    if part == "test" and any(p != out for p in work.glob("test-*.jsonl")):
        raise SystemExit("refused: the test was begun with other scenes, rules or wording")
    done = {row["id"] for row in read_jsonl(out)}
    for scene in scenes(part, cases):
        if scene["id"] in done:
            continue
        if len(read_jsonl(started)) >= LIMIT:
            raise SystemExit(f"refused: the limit of {LIMIT} replies")
        append(started, {"part": part, "id": scene["id"]})
        said = messages(scene)
        began = time.perf_counter()
        readings = model.answer_probabilities(said, [rule.question(order) for order in ORDERS], NUMBERS)
        asked = time.perf_counter()
        seed(scene["id"])
        reply = model.generate_messages(said)
        append(out, {"id": scene["id"], "readings": readings, "reply": reply, "asked_seconds": round(asked - began, 3),
                     "reply_seconds": round(time.perf_counter() - asked, 3)})
    print(f"{part}: {len(read_jsonl(out))} scenes, {len(read_jsonl(started))} replies in all")


def results(work: Path, part: str, cases: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(work / f"{part}-{fingerprint(cases)}.jsonl")
    if [r["id"] for r in rows] != [s["id"] for s in scenes(part, cases)]:
        raise SystemExit("refused: not every scene was made with these scenes, rules and wording")
    return rows


def show(work: Path, part: str, cases: Path) -> None:
    """The sheet for the judges: neither the right mode nor what the model chose."""

    given = {s["id"]: s for s in scenes(part, cases)}
    rows = results(work, part, cases)
    random.Random("judges").shuffle(rows)
    write_new(work / f"sheet-{part}.json", {
        "modes": {mode.value: rule.CHOICES[mode] for mode in MODES},
        "rows": [{"n": n, "known": given[r["id"]].get("known", []), "history": given[r["id"]].get("history", []), "user": given[r["id"]]["user"],
                  "reply": r["reply"]} for n, r in enumerate(rows)]})
    write_new(work / f"sheet-{part}-key.json", [r["id"] for r in rows])


def score(given: Sequence[Scene], rows: Sequence[dict[str, Any]], judges: Sequence[dict[int, str]]) -> dict[str, Any]:
    """``judges``: for each judge, scene id -> the mode the reply took."""

    right = {s["id"]: ResponseMode(s["mode"]) for s in given}
    chosen = {r["id"]: rule.choose(r["readings"]) for r in rows}
    each = {r["id"]: [rule.best(rule.by_mode(order, found)) for order, found in zip(ORDERS, r["readings"], strict=True)] for r in rows}
    now = {i: any(ResponseMode(judge[i]) is mode for judge in judges) for i, mode in right.items()}
    good = {i: chosen[i].mode is mode for i, mode in right.items()}
    first = [i for i, mode in right.items() if each[i][0] is mode]
    kept = sum(len(set(each[i])) == 1 for i in first) / len(first) if first else 0.0
    share, current = sum(good.values()) / len(right), sum(now.values()) / len(right)
    gain = round(share - current, 9)
    lines = {"right": share >= RIGHT, "gain": gain >= GAIN, "kept": kept >= KEPT}
    return {
        "verdict": "stop" if gain < STOP_GAIN else "pass" if all(lines.values()) else "hold", "lines": lines,
        "right": share, "now": current, "gain": gain, "kept": kept,
        "right_without_the_limits": sum(rule.best(chosen[i].probabilities) is mode for i, mode in right.items()) / len(right),
        "by_mode": {m.value: {"scenes": sum(v is m for v in right.values()), "right": sum(good[i] for i, v in right.items() if v is m),
                              "now": sum(now[i] for i, v in right.items() if v is m)} for m in MODES},
        "needless_ask_back": {
            "chosen": sum(chosen[i].mode is ResponseMode.ASK_BACK is not m for i, m in right.items()),
            "now_by_all_judges": sum(m is not ResponseMode.ASK_BACK and all(ResponseMode(j[i]) is ResponseMode.ASK_BACK for j in judges)
                                     for i, m in right.items())},
        "reasons": dict(Counter(c.reason.value for c in chosen.values())),
        "judges_agree": sum(len({judge[i] for judge in judges}) == 1 for i in right) / len(right),
        "asked_seconds": statistics.median(r["asked_seconds"] for r in rows),
    }


def delay(provider: Any) -> list[dict[str, float]]:
    """What the question adds, with and without going on from the same reading.  No text is generated."""

    import torch

    from hiori.models.transformers_provider import fork_cache

    model, tokens = provider.model, provider._tokenize("今日は寒いね。")["input_ids"][:, 1:]

    def clock(work: Callable[[], Any]) -> float:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        began = time.perf_counter()
        work()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter() - began

    rows = []
    for size in (CONTEXTS[0], *CONTEXTS):  # the first one only warms up
        text = provider.processor.tokenizer.decode(tokens.repeat(1, size // tokens.shape[1])[0])
        said = [{"role": "user", "content": text}]
        endings = [rule.question(order) for order in ORDERS]
        ids = provider._move_inputs_to_model_device({"input_ids": provider._chat_inputs(
            [{"role": "user", "content": [{"type": "text", "text": text}]}])["input_ids"]})["input_ids"]
        with torch.no_grad():
            held = model(input_ids=ids[:, :-8], use_cache=True, logits_to_keep=1).past_key_values
            rows.append({
                "context_tokens": float(ids.shape[1]), "read_seconds": clock(lambda: model(input_ids=ids, use_cache=True, logits_to_keep=1)),
                "asked_seconds": clock(lambda: provider.answer_probabilities(said, endings, NUMBERS)),
                "rest_seconds": clock(lambda: model(input_ids=ids[:, -8:], past_key_values=fork_cache(held), use_cache=True, logits_to_keep=1)),
            })
        rows[-1]["added_when_reused"] = rows[-1]["asked_seconds"] + rows[-1]["rest_seconds"] - rows[-1]["read_seconds"]
    return rows[1:]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.response_mode.run")
    parser.add_argument("command", choices=("make", "show", "score", "time"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--part", choices=("practice", "test"), default="practice")
    parser.add_argument("--cases", type=Path, default=HERE / "cases.yaml")
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--model-revision")
    args = parser.parse_args(argv)
    if args.command in ("make", "time"):
        if not args.dummy and subprocess.run(["git", "status", "--porcelain"], cwd=HERE, capture_output=True, text=True, check=True).stdout:
            raise SystemExit("refused: the work tree has uncommitted changes")
        if not args.work.exists():
            new_run_dir(args.work)
        model, seed = (Dummy(), lambda _: None) if args.dummy else load_real(
            ModelOverride(provider="transformers", model_id=MODEL_ID, revision=args.model_revision, hf_home=args.hf_home))
        if args.command == "make":
            make(args.work, args.part, args.cases, model, seed)
        else:
            write_new(args.work / "time.json", delay(model))
    elif args.command == "show":
        show(args.work, args.part, args.cases)
    else:
        key = json.loads((args.work / f"sheet-{args.part}-key.json").read_text(encoding="utf-8"))
        judges = [{key[row["n"]]: row["mode"] for row in json.loads((args.work / f"judge-{args.part}-{n}.json").read_text(encoding="utf-8"))}
                  for n in (1, 2)]
        found = score(scenes(args.part, args.cases), results(args.work, args.part, args.cases), judges)
        write_new(args.work / f"decision-{args.part}.json", found)
        print(json.dumps(found, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
