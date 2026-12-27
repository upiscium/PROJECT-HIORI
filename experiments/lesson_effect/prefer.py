"""``python -m experiments.lesson_effect.prefer choose|human``: which of two replies the user likes better.  Rules: PREFER.md."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
import random
from typing import Any

from experiments.lesson_effect import plan, run, score
from experiments.self_line_g4.pilot import write_private

WITH, WITHOUT = 2, 1
PAIRS = 20
Pair = dict[str, Any]


def choose(rows: Sequence[score.Row], scenes: Collection[int], seen: Collection[str]) -> list[Pair]:
    """Never looks at a reply or a label."""

    by_place = {(row["scene"], row["arm"], row["time"]): row["key"] for row in rows}
    dice = random.Random(f"{plan.SEED}-prefer")
    order = sorted(scenes)
    dice.shuffle(order)
    pairs: list[Pair] = []
    for scene in order:
        times = [10, 11]
        dice.shuffle(times)
        for time in times:
            one, other = by_place[scene, WITH, time], by_place[scene, WITHOUT, time]
            if len(pairs) < PAIRS and one not in seen and other not in seen:
                pairs.append({"scene": scene, "with": one, "without": other})
                break
    if len(pairs) < PAIRS:
        raise run.Stop(f"only {len(pairs)} pairs")
    sides = ["A", "B"] * (PAIRS // 2)
    dice.shuffle(sides)
    return [pair | {"with_is": side} for pair, side in zip(pairs, sides, strict=True)]


def result(pairs: Sequence[Pair], answers: dict[str, str]) -> dict[str, Any]:
    said = [answers[str(number)] for number in range(len(pairs))]
    better = sum(one == pair["with_is"] for one, pair in zip(said, pairs, strict=True))
    same = said.count("same")
    verdict = "liked better" if better >= 15 else "not certain" if better >= 11 else "not shown to be liked better"
    return {"verdict": verdict, "with": better, "without": len(pairs) - better - same, "same": same, "chosen_A": said.count("A"), "chosen_B": said.count("B")}


def compare(work: Path, name: str, stage: str, count: Callable[[Sequence[Pair], dict[str, str]], dict[str, Any]]) -> int:
    """The user's screen.  ``name``: of the files with the pairs, the answers and the decision; ``stage``: where the replies are."""

    if (work / f"decision-{name}.json").exists():
        print("この見比べは、もう確定しています。")
        return 0
    data, rows = plan.load(), {row["key"]: row for row in run.read_jsonl(work / f"{stage}.jsonl")}
    pairs, path = score.read(work / f"{name}-pairs.json"), work / f"{name}.jsonl"
    answers = {str(row["pair"]): row["said"] for row in run.read_jsonl(path)}
    words = {"a": "A", "b": "B", "s": "same"}
    at = next((number for number in range(len(pairs)) if str(number) not in answers), len(pairs))
    while True:
        if at == len(pairs):
            said = input(f"\n{len(pairs)} 組そろいました。確定する = ok、1 つ前に戻る = z、中断 = q: ").strip().lower()
            if said == "ok":
                break
        else:
            pair = pairs[at]
            scene = data[pair.get("group", "missing")][pair["scene"]]
            left, right = (pair["with"], pair["without"]) if pair["with_is"] == "A" else (pair["without"], pair["with"])
            now = {"A": "(今の答え: a)", "B": "(今の答え: b)", "same": "(今の答え: s)"}.get(answers.get(str(at), ""), "")
            earlier = f"【前のやり取り】\nあなた: {scene['before']['user']}\n灯織: {scene['before']['reply']}\n" if "before" in scene else ""
            print(f"\n{'=' * 60}\n{at + 1}/{len(pairs)} {now}\n{earlier}【あなた】{scene['say']}\n\n"
                  f"――― A ―――\n{rows[left]['reply']}\n\n――― B ―――\n{rows[right]['reply']}\n{'-' * 60}")
            print("自分が言ったとして、どちらの返事が良いですか?")
            said = input("a = A が良い / b = B が良い / s = 同じくらい / z = 1 つ前に戻る / q = 中断: ").strip().lower()
        if said == "q":
            return 0
        if said == "z":
            at = max(0, at - 1)
        elif said in words and at < len(pairs):
            answers[str(at)] = words[said]
            run.append(path, {"pair": at, "said": words[said]})  # the last line of a pair counts
            at += 1
    write_private(work / f"decision-{name}.json", count(pairs, answers))
    print("確定しました。ありがとうございます。Claude に「見比べた」と伝えてください。")
    return 0


def human(work: Path) -> int:
    return compare(work, "prefer", "main", result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.lesson_effect.prefer")
    parser.add_argument("command", choices=("choose", "human"))
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args(argv)
    work = args.work
    if args.command == "human":
        return human(work)
    seen = {*score.read(work / "human-keys.json"), *score.read(work / "human-keys-2.json")}
    rows = run.read_jsonl(work / "main.jsonl")
    write_private(work / "prefer-pairs.json", choose(rows, score.read(work / "decision-pilot.json")["scenes"]["ask"], seen))
    print(f"{PAIRS} pairs chosen")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
