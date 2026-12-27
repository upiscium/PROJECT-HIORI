"""``python -m experiments.response_mode.side pick|judge --work DIR``: today's replies and llama.cpp's, side by side and unnamed.

Rules: SIDE_PLAN.md.  ``pick`` writes what the person's screen shows (no names) and, apart from it, the key; ``judge`` counts.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import random
import statistics
import unicodedata
from typing import Any

from experiments.response_mode import engine_trial, run
from hiori.persona.response_postprocessor import ResponsePostprocessor

EACH, WORSE_PAIRS, WORSE_REPLIES = 10, 5, 6
SEED = "side by side 2026-12-27"
SCRIPTS = ("HIRAGANA", "KATAKANA", "CJK", "LATIN", "FULLWIDTH", "HALFWIDTH", "GREEK", "IDEOGRAPHIC", "FEMININE", "MASCULINE", "MICRO")
MARKS = ("<|", "|>", "<think", "</think", "<channel", "<unused", "�")


def strange(reply: str) -> bool:
    """A letter of a script that does not belong in a Japanese talk, a broken or control character, or a leftover mark of the model."""

    def odd(sign: str) -> bool:
        kind = unicodedata.category(sign)
        return (kind.startswith("L") and not unicodedata.name(sign, "?").startswith(SCRIPTS)) or kind in ("Cc", "Co", "Cn") and sign not in "\n\t"

    return any(mark in reply for mark in MARKS) or any(map(odd, reply))


def chosen(given: Sequence[run.Scene], seen_before: Sequence[int]) -> list[tuple[run.Scene, str]]:
    """Ten basic and ten hard scenes in random order, and which engine is shown as A.  The replies are not looked at."""

    chance = random.Random(SEED)
    picked: list[run.Scene] = []
    for group in (run.BASIC, run.HARD):
        picked += chance.sample([s for s in engine_trial.scored(given) if s["group"] == group and s["id"] not in seen_before], EACH)
    chance.shuffle(picked)
    return [(scene, chance.choice(engine_trial.SIDES)) for scene in picked]


def shown(pairs: Sequence[tuple[run.Scene, str]], replies: dict[str, dict[int, str]]) -> list[dict[str, Any]]:
    """Each reply as the app would show it: both sides go through the app's own cleaning."""

    other, clean = {"now": "llama", "llama": "now"}, ResponsePostprocessor()
    replies = {side: {i: clean.process(text).visible_response for i, text in of.items()} for side, of in replies.items()}
    return [{"n": n, **run.seen(s), "a": replies[a][s["id"]], "b": replies[other[a]][s["id"]]} for n, (s, a) in enumerate(pairs, 1)]


def counts(replies: dict[int, str], cut: int) -> dict[str, float]:
    texts = list(replies.values())
    return {"empty": sum(not t.strip() for t in texts), "cut": cut, "repeats": sum(map(engine_trial.repeats, texts)), "strange": sum(map(strange, texts)),
            "median_letters": statistics.median(map(len, texts)), "mean_letters": statistics.fmean(map(len, texts))}


def judge(key: Sequence[str], answers: Sequence[str], now: dict[str, float], llama: dict[str, float]) -> dict[str, Any]:
    if len(key) != len(answers) or not set(answers) <= {"A", "B", "S"}:
        raise SystemExit("refused: every pair needs A, B or S")
    preferred = {"now": 0, "llama": 0, "same": 0}
    for a, answer in zip(key, answers, strict=True):
        preferred["same" if answer == "S" else a if answer == "A" else "llama" if a == "now" else "now"] += 1
    more = {what: llama[what] - now[what] for what in ("empty", "cut", "repeats", "strange")}
    lines = {"pairs": preferred["now"] - preferred["llama"] < WORSE_PAIRS, **{what: value < WORSE_REPLIES for what, value in more.items()}}
    return {"preferred": preferred, "now": now, "llama": llama, "lines": lines, "verdict": "no_large_difference_seen" if all(lines.values()) else "drop_llama"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.response_mode.side")
    parser.add_argument("command", choices=("pick", "judge"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--answers", help='the line of the screen, such as "1A 2B 3S"')
    args = parser.parse_args(argv)
    given = run.scenes(args.cases)
    today = run.results(args.trial, given, run.fingerprint(args.cases))
    llama = {int(i): row for i, row in json.loads((args.work / "llama.json").read_text(encoding="utf-8")).items()}
    ids = [s["id"] for s in engine_trial.scored(given)]
    rows = {"now": today, "llama": llama}
    replies = {side: {i: of[i]["reply"] for i in ids} for side, of in rows.items()}
    if args.command == "pick":
        pairs = chosen(given, json.loads((args.trial / "person-key.json").read_text(encoding="utf-8")))
        run.write_new(args.work / "screen.json", shown(pairs, replies))
        run.write_new(args.work / "side-key.json", [[s["id"], a] for s, a in pairs])
        print(f"{len(pairs)} pairs")
        return 0
    key = [a for _, a in json.loads((args.work / "side-key.json").read_text(encoding="utf-8"))]
    parts = args.answers.split()
    if [p[:-1] for p in parts] != [str(n) for n in range(1, len(key) + 1)]:
        raise SystemExit("refused: the answers are not in order")
    now, new = (counts(replies[side], sum(rows[side][i]["cut"] for i in ids)) for side in engine_trial.SIDES)
    found = judge(key, [p[-1] for p in parts], now, new)
    run.write_new(args.work / "side.json", {"answers": args.answers, **found})
    print(json.dumps(found, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
