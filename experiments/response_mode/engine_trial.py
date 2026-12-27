"""``python -m experiments.response_mode.engine_trial jobs|collect|sheets|compare``: are llama.cpp's replies as good as today's?

Rules: ENGINE_PLAN.md.  The replies are made by ``experiments/speed/llama_probe.cpp`` (#627) from ``reply.jobs``; nothing here uses the GPU.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path
import random
import re
import statistics
from types import SimpleNamespace
from typing import Any

from experiments.response_mode import run
from hiori.cognition.response_mode import ResponseMode

WORSE = 6  # scenes, net
LIMIT, ENDS = 1024, (1, 106, 50)
SIDES = ("now", "llama")


def scored(given: Sequence[run.Scene]) -> list[run.Scene]:
    return sorted((s for s in given if s["split"] == run.SCORED), key=lambda s: s["id"])


def reader(snapshot: Path) -> Any:
    """The app's own code for the template and for decoding, without the model."""

    from transformers import AutoProcessor

    from hiori.config import load_settings
    from hiori.models.transformers_provider import TransformersProvider

    processor = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True)  # type: ignore[no-untyped-call]
    return TransformersProvider(load_settings(run.HERE.parents[1] / "config.yaml"), model=SimpleNamespace(), processor=processor)


def job(scene: run.Scene, ids: Sequence[int]) -> str:
    return " ".join(str(n) for n in ("S", scene["id"], LIMIT, len(ids), *ids))


def finished(ids: Sequence[int]) -> tuple[list[int], bool]:
    """The tokens before the first end token, and whether there was none."""

    end = next((n for n, token in enumerate(ids) if token in ENDS), None)
    return list(ids[:end]), end is None


def repeats(reply: str) -> bool:
    """The same sentence of eight letters or more three times."""

    said = Counter(part.strip() for part in re.split(r"[。！？!?\n]", reply))
    return any(count >= 3 and len(part) >= 8 for part, count in said.items())


def mixed(given: Sequence[run.Scene], replies: dict[str, dict[int, str]], judge: int) -> list[tuple[int, str, dict[str, Any]]]:
    rows = [(s["id"], side, {**run.seen(s), "reply": replies[side][s["id"]]}) for s in scored(given) for side in SIDES]
    random.Random(f"engine judge {judge}").shuffle(rows)
    return rows


def as_text(n: int, row: dict[str, Any]) -> str:
    lines = [f"===== n={n}", *([f"[日時] {row['when']}"] if row["when"] else []), *(f"[それまでの話] {t}" for t in row["context"]),
             *(f"[{who}] {t}" for who, t in row["history"]), *(f"[記憶] {t}" for t in row["memory"]),
             f"[相手の最後の発言] {row['utterance']}", "[返事]", row["reply"], ""]
    return "\n".join(lines) + "\n"


def compare(right: dict[int, ResponseMode], labels: Sequence[dict[tuple[int, str], dict[str, Any]]], replies: dict[str, dict[int, str]],
            cut: dict[str, int]) -> dict[str, Any]:
    """Each count is the mean of the two judges."""

    def count(side: str, what: str) -> float:
        return statistics.fmean(sum((row["mode"] == right[i].value) if what == "right" else bool(row[what]) for (i, of), row in judge.items() if of == side)
                                for judge in labels)

    found: dict[str, Any] = {what: {side: count(side, what) for side in SIDES} for what in ("right", "off", "invented")}
    found["empty"] = {side: sum(not r.strip() for r in replies[side].values()) for side in SIDES}
    found["repeats"] = {side: sum(map(repeats, replies[side].values())) + cut[side] for side in SIDES}
    net = {what: found[what]["llama"] - found[what]["now"] for what in found}
    found["net"] = net
    found["lines"] = {"right": net["right"] >= -WORSE, "off": net["off"] <= WORSE, "invented": net["invented"] <= WORSE,
                      "empty": net["empty"] <= 0, "repeats": net["repeats"] <= 0}
    found["passed"] = all(found["lines"].values())
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.response_mode.engine_trial")
    parser.add_argument("command", choices=("jobs", "collect", "sheets", "compare"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True, help="the work directory of the finished trial of the response mode")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, help="the model's files, for the tokenizer and the template")
    args = parser.parse_args(argv)
    work: Path = args.work
    given = run.scenes(args.cases)
    if args.command == "jobs":
        run.new_run_dir(work)
        app = reader(args.snapshot)
        parts = [[{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in run.messages(s)] for s in scored(given)]
        run.write_text(work / "reply.jobs", "".join(job(s, app._chat_inputs(p)["input_ids"][0].tolist()) + "\n" for s, p in zip(scored(given), parts, strict=True)))
        return 0
    if args.command == "collect":
        import torch

        app, made = reader(args.snapshot), {}
        for scene, row in zip(scored(given), run.read_jsonl(work / "reply.jsonl"), strict=True):
            ids, was_cut = finished(row["ids"])
            made[scene["id"]] = {"reply": app._decode_generated(torch.tensor(ids, dtype=torch.long), chat=True) if ids else "", "cut": was_cut,
                                 "tokens": len(ids), "seconds": row["seconds"]}
        run.write_new(work / "llama.json", made)
        print(json.dumps({"replies": len(made), "median_seconds": statistics.median(r["seconds"] for r in made.values()), "cut": sum(r["cut"] for r in made.values())}))
        return 0
    today = run.results(args.trial, given, run.fingerprint(args.cases))
    llama = {int(i): row for i, row in json.loads((work / "llama.json").read_text(encoding="utf-8")).items()}
    ids = [s["id"] for s in scored(given)]
    replies = {"now": {i: today[i]["reply"] for i in ids}, "llama": {i: llama[i]["reply"] for i in ids}}
    if args.command == "sheets":
        for judge in (1, 2):
            rows = mixed(given, replies, judge)
            folder = work / f"judge-{judge}"
            folder.mkdir(mode=0o700)
            for first in range(0, len(rows), 53):
                run.write_text(folder / f"part-{first // 53 + 1}.txt", "".join(as_text(first + n, row) for n, (_, _, row) in enumerate(rows[first:first + 53])))
            run.write_text(folder / "JUDGE.md", (run.HERE / "JUDGE.md").read_text(encoding="utf-8"))
            run.write_new(work / f"key-{judge}.json", [[i, side] for i, side, _ in rows])
        return 0
    judges = run.judged(args.trial)
    _, matching = run.person(args.trial, judges)
    if matching < run.AGREED_NEEDED:
        raise SystemExit("stop: the person does not agree with the judges")
    labels = []
    for judge in (1, 2):
        key = json.loads((work / f"key-{judge}.json").read_text(encoding="utf-8"))
        rows = json.loads((work / f"judge-{judge}" / "labels.json").read_text(encoding="utf-8"))
        if sorted(row["n"] for row in rows) != list(range(len(key))):
            raise SystemExit(f"refused: judge {judge} did not label every reply once")
        labels.append({(key[row["n"]][0], key[row["n"]][1]): {**row, "mode": ResponseMode(row["mode"]).value} for row in rows})
    found = compare({s["id"]: run.right_mode(s) for s in scored(given)}, labels, replies,
                    {"now": sum(today[i]["cut"] for i in ids), "llama": sum(llama[i]["cut"] for i in ids)})
    run.write_new(work / "compared.json", found)
    print(json.dumps(found, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
