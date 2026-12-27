"""``python -m experiments.surprise.again --work DIR``: the start mark alone, on fresh lines.

Rules: AGAIN_PLAN.md.  Nothing is written by the model; only numbers are kept.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import statistics
from typing import Any

import yaml  # type: ignore[import-untyped]

from experiments.r20.model_config import ModelOverride
from experiments.self_line.paths import new_run_dir
from experiments.speed import bench
from experiments.surprise import run

SWAPPED_LINE, ODD_LINE = 30, 20
KINDS = ("own", "swapped", "odd")


def material() -> dict[str, Any]:
    found: dict[str, Any] = yaml.safe_load((Path(__file__).parent / "again.yaml").read_text(encoding="utf-8"))
    return found


def questions() -> list[tuple[str, int, list[str], str]]:
    made, odd = material()["items"], material()["odd"]
    found = []
    for number, item in enumerate(made):
        found.append(("own", number, item["said"], item["next"]))
        found.append(("swapped", number, made[(number + 1) % len(made)]["said"], item["next"]))
    return found + [("odd", number, made[number]["said"], line) for number, line in enumerate(odd)]


def judge(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for mark in (False, True):
        of = {(r["kind"], r["number"]): r["loss"] for r in rows if r["mark"] is mark}
        one: dict[str, Any] = {
            "swapped": sum(of["own", n] < of["swapped", n] for kind, n in of if kind == "swapped"),
            "odd": sum(of["own", n] < of["odd", n] for kind, n in of if kind == "odd")}
        for kind in KINDS:
            values = [v for k, v in of.items() if k[0] == kind]
            one[kind + "_size"] = {"mean": statistics.fmean(values), "sd": statistics.stdev(values), "min": min(values), "max": max(values)}
        one["tells_apart"] = one["swapped"] >= SWAPPED_LINE and one["odd"] >= ODD_LINE
        found["with_mark" if mark else "today"] = one
    found["ratio_to_today"] = {k: found["with_mark"][k + "_size"]["mean"] / found["today"][k + "_size"]["mean"] for k in KINDS}
    found["recommended"] = found["with_mark"]["tells_apart"]
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.surprise.again")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--hf-home", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    args = parser.parse_args(argv)
    work = new_run_dir(args.work)
    provider = bench.load(ModelOverride(provider="transformers", model_id=bench.MODEL_ID, revision=args.model_revision, hf_home=args.hf_home), None).provider
    import torch

    mark = int(getattr(provider.processor, "tokenizer", provider.processor).bos_token_id)
    rows: list[dict[str, Any]] = []
    gap = 0.0
    for kind, number, said, line in questions():
        before = run.history(said)
        head, whole = (provider._tokenize(t)["input_ids"][0].tolist() for t in (before, before + line))
        for wanted in (False, True):
            ids = run.with_mark(whole, mark, wanted)
            start = run.same_start(run.with_mark(head, mark, wanted), ids)
            given = torch.tensor([ids], device=provider.model.device)
            with torch.no_grad():
                logits = provider.model(input_ids=given, attention_mask=torch.ones_like(given), logits_to_keep=len(ids) - start + 1).logits[0, :-1]
            loss = float(torch.nn.functional.cross_entropy(logits.float(), given[0, start:]))
            rows.append({"kind": kind, "number": number, "mark": wanted, "tokens": len(ids) - start, "loss": loss})
        gap = max(gap, abs(rows[-2]["loss"] - provider.calculate_loss(before, line)))
    done = {"judged": judge(rows), "largest_gap_to_the_app": gap, "rows": rows}
    bench.write_new(work / "report.json", done)
    print(json.dumps({k: v for k, v in done.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
