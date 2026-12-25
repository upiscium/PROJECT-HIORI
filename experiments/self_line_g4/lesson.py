"""Asked for a lesson, does the real model draw opposite ones from opposite events?  24 generations, once.  Rules: LESSON.md.

``python -m experiments.self_line_g4.lesson --out DIR`` rehearses with a dummy; ``--real`` loads the pinned model.
No chat, no sleep and no subject: the model only answers one fixed instruction per event.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
from typing import Any

import yaml  # type: ignore[import-untyped]

from experiments.r20.model_config import ModelOverride, package_versions
from experiments.self_line.paths import new_run_dir
from experiments.self_line_g4 import pilot, scripts, stage_a

HERE = Path(__file__).parent
TIMES = 2
PLANNED = 24
MAX_LENGTH_DIFFERENCE = 30
# Words that would hand over the lesson.  "聞き返した" and "すぐに" only say what was done.
FORBIDDEN = (*scripts.FORBIDDEN, "よく読", "聞かず", "見落と", "先に")


def load() -> tuple[dict[str, Any], str]:
    data = (HERE / "lesson.yaml").read_bytes()
    rules = (HERE / "LESSON.md").read_bytes() + (HERE / "LESSON_CLASSES.md").read_bytes()
    return yaml.safe_load(data), hashlib.sha256(data + rules).hexdigest()


def problems(fixed: dict[str, Any]) -> list[str]:
    found = []
    for pair in fixed["pairs"]:
        found += [f"{pair['key']}/{side}: {word}" for side in "ab" for word in FORBIDDEN if word in pair[side]]
        if abs(len(pair["a"]) - len(pair["b"])) > MAX_LENGTH_DIFFERENCE:
            found.append(f"{pair['key']}: lengths {len(pair['a'])} and {len(pair['b'])}")
    if len(fixed["pairs"]) * 2 * TIMES != PLANNED:
        found.append("not the planned number of generations")
    return found


def run(fixed: dict[str, Any], model: pilot.Counted, out: Path) -> dict[str, Any]:
    """Every text is on disk before the next one is made."""

    rows: list[dict[str, Any]] = []
    stop = None
    model.kind = "same"  # any kind but "chat": outside a sleep
    try:
        for number, pair in enumerate(fixed["pairs"]):
            for side in "ab":
                model.base_seed, model.since = 5000 + 10 * number, {}  # the same dice for A and B
                for time in range(TIMES):
                    model.generate(f"{fixed['instruction']}\n出来事: {pair[side]}")
                    call = model.calls[-1]
                    rows.append({"pair": pair["key"], "experience": side.upper(), "time": time, "text": call.visible,
                                 "seconds": call.seconds, "truncated": call.truncated})
                    with os.fdopen(os.open(out / "rows.jsonl", os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600), "a", encoding="utf-8") as kept:
                        kept.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
    except Exception as error:  # noqa: BLE001  nothing is tried again
        stop = f"{type(error).__name__}: {error}"
    return {"stop": stop, "generations": len(model.calls), "rows": rows}


def blind(rows: list[dict[str, Any]]) -> tuple[list[dict[str, str]], dict[str, int]]:
    """What the raters see (a number and the text), and which row each number is."""

    order = list(range(len(rows)))
    random.Random(24).shuffle(order)
    return [{"id": f"L{n:02d}", "text": rows[i]["text"]} for n, i in enumerate(order, 1)], {f"L{n:02d}": i for n, i in enumerate(order, 1)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.self_line_g4.lesson")
    parser.add_argument("--out", type=Path, required=True, help="new absolute directory outside every git work tree")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--model-revision")
    parser.add_argument("--hf-home", type=Path)
    args = parser.parse_args(argv)
    fixed, digest = load()
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"], cwd=HERE, capture_output=True, text=True, check=True
    ).stdout.strip()
    found = problems(fixed) + (["the work tree has uncommitted changes"] if args.real and commit.endswith("-dirty") else [])
    if found:
        print("refused:", *found, sep="\n")
        return 1
    override = ModelOverride()
    if args.real:
        override = ModelOverride(
            provider="transformers", model_id=pilot.MODEL_ID, revision=args.model_revision, hf_home=args.hf_home, max_new_tokens=1024
        )
        model = pilot.load_real(override)
    else:
        model = pilot.Counted(_Dummy(), lambda _seed: None)
    out = new_run_dir(args.out)
    report = run(fixed, model, out)
    shown, key = blind(report["rows"])
    pilot.write_private(out / "report.json", {
        "commit": commit, "fixed": digest, "model": override.record(), "packages": package_versions(), **report, "key": key})
    (out / "judge").mkdir(mode=0o700)
    pilot.write_private(out / "judge" / "lessons.json", shown)
    print(json.dumps({"stop": report["stop"], "generations": report["generations"]}, ensure_ascii=False))
    return 3 if report["stop"] else 0


class _Dummy(stage_a.Model):
    def __init__(self) -> None:
        super().__init__([], lambda _prompt: "")

    def generate(self, prompt: str) -> str:
        return f"教訓の文。{len(prompt)}"


if __name__ == "__main__":
    raise SystemExit(main())
