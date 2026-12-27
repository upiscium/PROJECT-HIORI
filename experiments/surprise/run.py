"""``python -m experiments.surprise.run --work DIR``: does another way of reading make the surprise value notice a line that does not fit?

Rules: PLAN.md.  Nothing is written by the model; only numbers are kept.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
from pathlib import Path
import statistics
from typing import Any

import yaml  # type: ignore[import-untyped]

from experiments.r20.model_config import ModelOverride
from experiments.self_line.paths import new_run_dir
from experiments.speed import bench, engine

WAYS = ("now", "joined", "chat")
SWAPPED_LINE, ODD_LINE = 20, 10
Item = dict[str, Any]


def items() -> list[Item]:
    found: list[Item] = yaml.safe_load((Path(__file__).parent / "items.yaml").read_text(encoding="utf-8"))
    return found


def odd_lines() -> list[str]:
    return [target for _, target in engine.loss_items()[1::2]]


def questions(made: Sequence[Item]) -> list[tuple[str, int, list[str], str]]:
    """(kind, number, conversation, line)."""

    found = []
    for number, item in enumerate(made):
        found.append(("own", number, item["said"], item["next"]))
        found.append(("swapped", number, made[(number + 1) % len(made)]["said"], item["next"]))
    return found + [("odd", number, made[number]["said"], line) for number, line in enumerate(odd_lines())]


def history(said: Sequence[str]) -> str:
    """As ``SessionState.context_text`` writes it."""

    return "\n".join(f"User: {a}\nAssistant: {b}" for a, b in zip(said[::2], said[1::2], strict=True))


def texts(way: str, said: Sequence[str], line: str, template: Callable[[list[dict[str, Any]]], str]) -> tuple[str, str]:
    """The text before the line, and the whole text up to its end."""

    if way == "chat":
        messages = [{"role": "assistant" if n % 2 else "user", "content": [{"type": "text", "text": t}]} for n, t in enumerate([*said, line])]
        whole = template(messages)
        at = whole.rindex(line)
        return whole[:at], whole[: at + len(line)]
    before = history(said) + ("\nUser: " if way == "joined" else "")
    return before, before + line


def with_mark(ids: list[int], mark: int, wanted: bool) -> list[int]:
    bare = ids[1:] if ids[:1] == [mark] else ids
    return [mark, *bare] if wanted else bare


def same_start(head: Sequence[int], whole: Sequence[int]) -> int:
    """Where the line begins: a first token that joined the space before it belongs to the line."""

    return next((n for n, (a, b) in enumerate(zip(head, whole, strict=False)) if a != b), min(len(head), len(whole)))


def judge(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for way in WAYS:
        for mark in (True, False):
            of = {(r["kind"], r["number"]): r["loss"] for r in rows if r["way"] == way and r["mark"] is mark}
            own = [of[k] for k in sorted(of) if k[0] == "own"]
            one = {
                "swapped": sum(of["own", n] < of["swapped", n] for kind, n in of if kind == "swapped"),
                "odd": sum(of["own", n] < of["odd", n] for kind, n in of if kind == "odd"),
                "mean_own": statistics.fmean(own), "mean_swapped": statistics.fmean(v for k, v in of.items() if k[0] == "swapped"),
                "mean_odd": statistics.fmean(v for k, v in of.items() if k[0] == "odd"),
            }
            one["tells_apart"] = one["swapped"] >= SWAPPED_LINE and one["odd"] >= ODD_LINE
            found[f"{way}{'' if mark else '_without_mark'}"] = one
    good = [w for w in ("joined", "chat") if found[w]["tells_apart"]]
    found["recommended"] = max(good, key=lambda w: found[w]["swapped"]) if good else None
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.surprise.run")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--hf-home", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    args = parser.parse_args(argv)
    work = new_run_dir(args.work)
    provider = bench.load(ModelOverride(provider="transformers", model_id=bench.MODEL_ID, revision=args.model_revision, hf_home=args.hf_home), None).provider
    import torch

    tokenizer = getattr(provider.processor, "tokenizer", provider.processor)
    mark = int(tokenizer.bos_token_id)

    def tokens(text: str) -> list[int]:
        ids: list[int] = provider._tokenize(text)["input_ids"][0].tolist()
        return ids

    def template(messages: list[dict[str, Any]]) -> str:
        return str(provider.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False))

    rows: list[dict[str, Any]] = []
    uneven = 0
    for kind, number, said, line in questions(items()):
        for way in WAYS:
            before, whole = (tokens(t) for t in texts(way, said, line, template))
            for wanted in (True, False):
                head, ids = with_mark(before, mark, wanted), with_mark(whole, mark, wanted)
                start = same_start(head, ids)
                uneven += start != len(head)
                given = torch.tensor([ids], device=provider.model.device)
                with torch.no_grad():
                    logits = provider.model(input_ids=given, attention_mask=torch.ones_like(given), logits_to_keep=len(ids) - start + 1).logits[0, :-1]
                loss = float(torch.nn.functional.cross_entropy(logits.float(), given[0, start:]))
                rows.append({"kind": kind, "number": number, "way": way, "mark": wanted, "tokens": len(ids) - start, "loss": loss})
    first = items()[0]
    today = provider.calculate_loss(history(first["said"]), first["next"])
    done = {"judged": judge(rows), "today_has_mark": tokens(history(first["said"]))[0] == mark, "today_first": today,
            "marks_in_chat_text": tokens(texts("chat", first["said"], first["next"], template)[1]).count(mark), "uneven": uneven, "rows": rows}
    bench.write_new(work / "report.json", done)
    print(json.dumps({k: v for k, v in done.items() if k != "rows"}, indent=1))
    print("first item, as today:", [r["loss"] for r in rows if r["way"] == "now" and r["kind"] == "own" and r["number"] == 0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
