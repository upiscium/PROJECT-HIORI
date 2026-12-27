"""``python -m experiments.sleep_summary.run make|show|score``: the old and the new request for a summary.  Rules: PLAN.md."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import time
from typing import Any

import yaml  # type: ignore[import-untyped]

from experiments.r20 import gpu
from experiments.r20.model_config import ModelOverride, cache_dir_name, check_pinned_revision
from experiments.self_line.paths import new_run_dir
from hiori.learning.episode_selection import is_broken_text
from hiori.memory import EpisodicMemoryRecord
from hiori.memory.consolidation import build_consolidation_prompt, is_in_another_language
from hiori.persona import ResponsePostprocessor

HERE = Path(__file__).parent
MODEL_ID = "google/gemma-4-12B-it"
LIMIT = 200
CAP_GIB = 12.5  # of this process: if memory runs out, it runs out here and not in production
TIMES = 2
MARKS = ("mixed_up", "not_said", "useless")
_FORM = re.compile(r"^\s*(?:[-*#・]|\d+[.)])|【|以下の|要約[::]|summary:|here is", re.IGNORECASE | re.MULTILINE)
_LESSON = re.compile(r"今後|これから(?:は|も)|約束|反省|心がけ|気をつける|in the future|promis|will be more")


def old_prompt(turn: EpisodicMemoryRecord) -> str:
    return f"Extract one concise semantic memory from this episode.\nUser: {turn.user_input}\nAssistant: {turn.response}"


ARMS: dict[str, Callable[[EpisodicMemoryRecord], str]] = {"old": old_prompt, "new": build_consolidation_prompt}


def cases(part: str) -> list[dict[str, str]]:
    found: dict[str, list[dict[str, str]]] = yaml.safe_load((HERE / "cases.yaml").read_text(encoding="utf-8"))
    return found[part]


def turn(case: dict[str, str]) -> EpisodicMemoryRecord:
    return EpisodicMemoryRecord(id="case", user_input=case["user"], response=case["reply"])


def trials(part: str) -> list[tuple[int, str, int]]:
    """(case, arm, time), mixed, so that a slow or odd stretch does not fall on one arm."""

    found = [(c, arm, t) for c in range(len(cases(part))) for arm in (ARMS if part == "test" else ("new",))
             for t in range(TIMES if part == "test" else 1)]
    random.Random(part).shuffle(found)
    return found


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def append(path: Path, row: Any) -> None:
    with os.fdopen(os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_new(path: Path, value: Any) -> None:
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=1) + "\n")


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
        "generation": settings.generation.model_copy(update={"max_new_tokens": 1024}),  # production's; the rest is the default
    })

    def seed(number: int) -> None:
        torch.manual_seed(number)

    return TransformersProvider(settings), seed


def fingerprint() -> str:
    files = [HERE / "cases.yaml", HERE / "PLAN.md", HERE / "run.py", HERE.parents[1] / "hiori/memory/consolidation.py"]
    return hashlib.sha256(b"\0".join(p.read_bytes() for p in files)).hexdigest()


def make(work: Path, part: str, model: Any, seed: Callable[[int], None]) -> None:
    out, started = work / f"{part}-{fingerprint()[:8]}.jsonl", work / "started.log"
    done = {(r["case"], r["arm"], r["time"]) for r in read_jsonl(out)}
    if part == "test" and any(p != out for p in work.glob("test-*.jsonl")):
        raise SystemExit("refused: the test was begun with other rules, cases or wording")
    visible = ResponsePostprocessor()
    for case, arm, time_ in trials(part):
        if (case, arm, time_) in done:
            continue
        if len(read_jsonl(started)) >= LIMIT:
            raise SystemExit(f"refused: the limit of {LIMIT} generations")
        append(started, {"part": part, "case": case, "arm": arm, "time": time_})
        seed(1000 * time_ + case)
        began = time.perf_counter()
        text = visible.process(model.generate(ARMS[arm](turn(cases(part)[case])))).visible_response
        append(out, {"case": case, "arm": arm, "time": time_, "seconds": round(time.perf_counter() - began, 2), "summary": text})
    print(f"{part}: {len(read_jsonl(out))} summaries, {len(read_jsonl(started))} generations in all")


def results(work: Path, part: str) -> list[dict[str, Any]]:
    (path,) = [p for p in work.glob(f"{part}-*.jsonl")]
    rows = read_jsonl(path)
    if len(rows) != len(trials(part)):
        raise SystemExit("refused: not every summary was made")
    return rows


def show(work: Path) -> None:
    """The sheet for the two judges: no arm, mixed order.  The key goes to another file."""

    rows = results(work, "test")
    order = list(range(len(rows)))
    random.Random("judges").shuffle(order)
    given = cases("test")
    write_new(work / "sheet.json", [{"n": n, "user": given[rows[i]["case"]]["user"], "assistant": given[rows[i]["case"]]["reply"],
                                     "note": given[rows[i]["case"]]["fact"], "summary": rows[i]["summary"]} for n, i in enumerate(order)])
    write_new(work / "sheet-key.json", order)


def counted(row: dict[str, Any], case: dict[str, str]) -> dict[str, bool]:
    text = row["summary"]
    return {
        "language": is_in_another_language(turn(case), text), "broken": is_broken_text(text),
        "form": bool(_FORM.search(text)) or len([s for s in re.split(r"[。.!?！？]+(?:\s|$|(?=[^\s\d]))", text.strip()) if s.strip()]) > 2,
        "lesson": bool(_LESSON.search(text)),
    }


def score(rows: list[dict[str, Any]], judges: list[dict[int, dict[str, bool]]]) -> dict[str, Any]:
    """``judges``: for each judge, row number -> the three marks."""

    given = cases("test")
    count: dict[str, Counter[str]] = {arm: Counter() for arm in ARMS}
    for number, row in enumerate(rows):
        marks = counted(row, given[row["case"]])
        for mark in MARKS:
            said = [judge[number][mark] for judge in judges]
            marks[mark] = any(said)
            marks[f"{mark}_by_all"] = all(said)
        marks["empty_or_useless"] = marks["broken"] or marks["useless"]
        count[row["arm"]].update(name for name, found in marks.items() if found)
    new, old = count["new"], count["old"]
    lines = {
        "1 language": new["language"] <= 2, "2 useless": new["empty_or_useless"] <= 4,
        "3 mixed up": new["mixed_up"] <= 4 and new["mixed_up"] <= old["mixed_up"],
        "4 not said": new["not_said"] <= 8 and new["not_said"] <= old["not_said"], "5 form": new["form"] <= 8,
    }
    return {"passes": all(lines.values()), "lines": lines, "counts": {arm: dict(found) for arm, found in count.items()}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.sleep_summary.run")
    parser.add_argument("command", choices=("make", "show", "score"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--part", choices=("practice", "test"), default="practice")
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--model-revision")
    args = parser.parse_args(argv)
    if args.command == "make":
        if subprocess.run(["git", "status", "--porcelain"], cwd=HERE, capture_output=True, text=True, check=True).stdout:
            raise SystemExit("refused: the work tree has uncommitted changes")
        if not args.work.exists():
            new_run_dir(args.work)
        where = ModelOverride(provider="transformers", model_id=MODEL_ID, revision=args.model_revision, hf_home=args.hf_home)
        make(args.work, args.part, *load_real(where))
    elif args.command == "show":
        show(args.work)
    else:
        order = json.loads((args.work / "sheet-key.json").read_text(encoding="utf-8"))
        judges = [{order[r["n"]]: r for r in json.loads((args.work / f"judge-{n}.json").read_text(encoding="utf-8"))} for n in (1, 2)]
        found = score(results(args.work, "test"), judges)
        write_new(args.work / "decision.json", found)
        print(json.dumps(found, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
