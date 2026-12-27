"""``python -m experiments.surprise.less now|judge --work DIR``: the loss with the conversation, less the loss of the line alone.

Rules: LESS_PLAN.md.  ``now`` measures today's 12B and writes the same token lists for ``experiments/speed/llama_probe.cpp``;
``judge`` needs no model.  Nothing is written by the model; only numbers are kept.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import itertools
import json
import os
from pathlib import Path
import statistics
from typing import Any

import yaml  # type: ignore[import-untyped]

from experiments.r20.model_config import ModelOverride
from experiments.self_line.paths import new_run_dir
from experiments.speed import bench
from experiments.surprise import run

RIGHT_LINE, PAIRS_LINE = 30, 80.0
Question = tuple[str, int, list[str], str]


def material() -> dict[str, Any]:
    found: dict[str, Any] = yaml.safe_load((Path(__file__).parent / "less.yaml").read_text(encoding="utf-8"))
    return found


def questions() -> list[Question]:
    """(kind, number, conversation, line); an empty conversation is the line alone."""

    given = material()
    made, found = given["items"], []
    for number, item in enumerate(made):
        found += [("own", number, item["said"], item["next"]), ("swapped", number, made[(number + 1) % len(made)]["said"], item["next"]),
                  ("own_alone", number, [], item["next"])]
    for kind in ("odd", "short"):
        for number, line in enumerate(given[kind]):
            found += [(kind, number, made[number]["said"], line), (kind + "_alone", number, [], line)]
    return found


def judge(losses: dict[tuple[str, int], float]) -> dict[str, Any]:
    def less(kind: str) -> list[float]:
        alone = "own_alone" if kind == "swapped" else kind + "_alone"
        return [losses[kind, n] - losses[alone, n] for n in range(sum(k == kind for k, _ in losses))]

    def pairs(others: Sequence[float], own: Sequence[float]) -> float:
        return 100 * sum(b > a for a, b in itertools.product(own, others)) / (len(own) * len(others))

    def told(own: Sequence[float], others: Sequence[float]) -> int:
        return sum(a < b for a, b in zip(own, others, strict=True))

    own, swapped, odd, short = (less(kind) for kind in ("own", "swapped", "odd", "short"))
    raw = {kind: [losses[kind, n] for n in range(36)] for kind in ("own", "swapped", "odd")}
    half = len(odd) // 2
    found: dict[str, Any] = {
        "odd": told(own, odd), "swapped": told(own, swapped), "pairs_swapped": pairs(swapped, own), "pairs_odd": pairs(odd, own),
        "size": {name: {"mean": statistics.fmean(v), "sd": statistics.stdev(v), "min": min(v), "max": max(v)}
                 for name, v in (("own", own), ("swapped", swapped), ("odd", odd), ("short", short))},
        "odd_set_phrases": told(own[:half], odd[:half]), "odd_others": told(own[half:], odd[half:]),
        "without_taking_off": {"odd": told(raw["own"], raw["odd"]), "pairs_swapped": pairs(raw["swapped"], raw["own"]), "pairs_odd": pairs(raw["odd"], raw["own"])},
        "short_above_own_median": sum(v > statistics.median(own) for v in short)}
    found["lines"] = {"odd": found["odd"] >= RIGHT_LINE, "swapped": found["swapped"] >= RIGHT_LINE,
                      "pairs": found["pairs_swapped"] >= PAIRS_LINE and found["pairs_odd"] >= PAIRS_LINE}
    found["passed"] = all(found["lines"].values())
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.surprise.less")
    parser.add_argument("command", choices=("now", "judge"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--model-revision")
    args = parser.parse_args(argv)
    asked = [(kind, number) for kind, number, _, _ in questions()]
    if args.command == "judge":
        now = json.loads((args.work / "now.json").read_text(encoding="utf-8"))
        llama = [json.loads(line)["loss"] for line in (args.work / "llama.jsonl").read_text(encoding="utf-8").splitlines()]
        found = {name: judge(dict(zip(asked, losses, strict=True))) for name, losses in (("now", now), ("llama", llama))}
        bench.write_new(args.work / "judged.json", found)
        print(json.dumps(found, indent=1))
        return 0
    work = new_run_dir(args.work)
    provider = bench.load(ModelOverride(provider="transformers", model_id=bench.MODEL_ID, revision=args.model_revision, hf_home=args.hf_home), None).provider
    import torch

    mark = int(getattr(provider.processor, "tokenizer", provider.processor).bos_token_id)

    def tokens(text: str) -> list[int]:
        ids: list[int] = provider._tokenize(text)["input_ids"][0].tolist() if text else []
        return run.with_mark(ids, mark, True)

    losses, jobs = [], []
    for _, _, said, line in questions():
        before = run.history(said)
        ids = tokens(before + line)
        start = run.same_start(tokens(before), ids)
        jobs.append(" ".join(str(n) for n in ("L", start, len(ids), *ids)))
        given = torch.tensor([ids], device=provider.model.device)
        with torch.no_grad():
            logits = provider.model(input_ids=given, attention_mask=torch.ones_like(given), logits_to_keep=len(ids) - start + 1).logits[0, :-1]
        losses.append(float(torch.nn.functional.cross_entropy(logits.float(), given[0, start:])))
    bench.write_new(work / "now.json", losses)
    with os.fdopen(os.open(work / "llama.jobs", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as handle:
        handle.write("\n".join(jobs) + "\n")
    print(f"{len(losses)} losses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
