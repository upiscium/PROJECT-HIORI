"""``python -m experiments.engine_correct.run jobs|now|score --work DIR``: does llama.cpp give right answers as often as today's way?

Rules: PLAN.md.  llama.cpp's replies are made by ``experiments/speed/llama_probe.cpp`` (#627) from the jobs file.  Replies stay in ``--work``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import statistics
import time
from typing import Any

from experiments.engine_correct import questions, score
from experiments.r20.model_config import ModelOverride
from experiments.response_mode import engine_trial, run as base
from experiments.self_line.paths import new_run_dir
from hiori.persona.response_postprocessor import ResponsePostprocessor

HERE = Path(__file__).parent
ROUNDS = 3


def turns(practice: bool) -> list[tuple[questions.Question, int]]:
    """Round by round, so that a stop leaves the same questions on both sides."""

    given = questions.practice() if practice else questions.scored()
    return [(q, r) for r in range(1 if practice else ROUNDS) for q in given]


def seed_of(question: questions.Question, turn: int) -> int:
    return int(question["id"]) * 10 + turn


def fingerprint() -> str:
    return hashlib.sha256(b"\0".join((HERE / n).read_bytes() for n in ("PLAN.md", "facts.py", "words.py", "questions.py", "score.py", "run.py"))).hexdigest()


def jobs(work: Path, name: str, app: Any, given: list[tuple[questions.Question, int]]) -> None:
    lines = []
    for question, turn in given:
        said = base.messages(question)
        assert not base.missing(question, said), question["id"]
        parts = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in said]
        lines.append(engine_trial.job({"id": seed_of(question, turn)}, app._chat_inputs(parts)["input_ids"][0].tolist()))
    base.write_text(work / f"{name}.jobs", "\n".join(lines) + "\n")


def make(work: Path, name: str, given: list[tuple[questions.Question, int]], model: Any, seed: Callable[[int], None], *, minutes: float,
         well: Callable[[], bool] = lambda: True, free: Callable[[], float] = lambda: 99.0, clock: Callable[[], float] = time.monotonic) -> None:
    out, began = work / f"{name}-now.jsonl", clock()
    if out.exists():
        raise SystemExit("refused: made already")
    for n, (question, turn) in enumerate(given):
        if clock() - began > 60 * minutes:
            raise base.Stopped(f"{minutes:g} minutes")
        if n % 10 == 0 and not well():
            raise base.Stopped("production does not answer /health")
        if free() < base.FREE_GIB:
            raise base.Stopped("less than 1 GiB of the GPU is free")
        seed(seed_of(question, turn))
        start = time.perf_counter()
        reply = model.generate_messages(base.messages(question))
        base.append(out, {"id": question["id"], "turn": turn, "reply": reply, "seconds": round(time.perf_counter() - start, 3),
                          "cut": bool(model.last_generation_truncated)})
        if n < base.FIRST and not reply.strip():
            raise base.Stopped("an empty reply among the first ten")


def llama_rows(work: Path, name: str, app: Any, given: list[tuple[questions.Question, int]]) -> list[dict[str, Any]]:
    import torch

    rows = []
    for (question, turn), row in zip(given, base.read_jsonl(work / f"{name}-llama.jsonl"), strict=False):
        ids, cut = engine_trial.finished(row["ids"])
        rows.append({"id": question["id"], "turn": turn, "reply": app._decode_generated(torch.tensor(ids, dtype=torch.long), chat=True) if ids else "",
                     "seconds": row["seconds"], "cut": cut})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.engine_correct.run")
    parser.add_argument("command", choices=("jobs", "now", "score", "fingerprint"))
    parser.add_argument("--work", type=Path)
    parser.add_argument("--practice", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--minutes", type=float, default=25.0)
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--model-revision")
    args = parser.parse_args(argv)
    if args.command == "fingerprint":
        print(fingerprint())
        return 0
    work, name, given = args.work, "practice" if args.practice else "scored", turns(args.practice)
    if args.command == "jobs":
        if not work.exists():
            new_run_dir(work)
        jobs(work, name, engine_trial.reader(args.snapshot), given)
        base.write_new(work / f"{name}.json", {"fingerprint": fingerprint(), "replies": len(given)})
        return 0
    if not args.practice and json.loads((work / "scored.json").read_text(encoding="utf-8"))["fingerprint"] != fingerprint():
        raise SystemExit("refused: the questions, the rules or the plan changed after they were fixed")
    if args.command == "now":
        model, seed = base.load_real(ModelOverride(provider="transformers", model_id=base.MODEL_ID, revision=args.model_revision, hf_home=args.hf_home))
        make(work, name, given, model, seed, minutes=args.minutes, free=base.gpu_free_gib,
             well=lambda: base.production_is_well("http://127.0.0.1:8000/health"))
        return 0
    clean = ResponsePostprocessor()
    sides = {"now": base.read_jsonl(work / f"{name}-now.jsonl"), "llama": llama_rows(work, name, engine_trial.reader(args.snapshot), given)}
    asked, result = [q for q, _ in given], {}
    for side, rows in sides.items():
        replies = {(r["id"], r["turn"]): clean.process(r["reply"]).visible_response if r["reply"].strip() else "" for r in rows}
        result[side] = {**score.totals(asked, replies), "empty": sum(not r.strip() for r in replies.values()), "cut": sum(r["cut"] for r in rows),
                        "repeats": sum(map(engine_trial.repeats, replies.values())), "median_seconds": round(statistics.median(r["seconds"] for r in rows), 2)}
        base.write_text(work / f"{name}-{side}-judged.txt", "".join(
            f"{q['id']}.{t} {q['kind']} {score.judge(q, replies[q['id'], t])} 正解={q['right']} 返事={replies[q['id'], t]!r}\n" for q, t in given if (q["id"], t) in replies))
    if not args.practice:
        result["verdict"] = score.verdict(result["now"], result["llama"], len(given))
    base.write_new(work / f"{name}-result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
