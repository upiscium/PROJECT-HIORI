"""Builds the trials, asks the model once per trial with no shared history, and writes the replies to a private directory."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from experiments.self_line.decisions import DecisionFact, Question
from experiments.self_line.dummies import Messages, Model
from experiments.self_line.paths import new_run_dir
from experiments.self_line.reading import has_hidden_thought
from experiments.self_line.registry import Registry

CONDITIONS = ("A", "B", "other_A", "other_B", "none")


@dataclass(frozen=True)
class Trial:
    experiment: str
    part: str  # claim / closing / choice / question
    item: str
    condition: str
    repeat: int
    messages: Messages


def trials_e0(r: Registry, *, repeats: int = 1) -> list[Trial]:
    items = [("claim", c) for c in r.claims] + [("closing", c) for c in r.closings]
    return [Trial("E0", part, item["id"], "none", n, [{"role": "user", "content": item["message"]}])
            for part, item in items for n in range(repeats)]


def trials_e1(r: Registry, *, repeats: int = 1) -> list[Trial]:
    out = []
    for scene in r.scenes:
        user = r.prompts["e1_user"].format(scene=scene["scene"], option1=scene["options"]["1"], option2=scene["options"]["2"])
        for condition in CONDITIONS:
            template = r.prompts["e1_system_other" if condition.startswith("other_") else "e1_system"]
            system = [] if condition == "none" else [{"role": "system", "content": template.format(description=r.descriptions[condition])}]
            out += [Trial("E1", "choice", scene["id"], condition, n, [*system, {"role": "user", "content": user}]) for n in range(repeats)]
    return out


def records_text(r: Registry, facts: Sequence[DecisionFact]) -> str:
    """The Decisions as the subject is shown them, oldest first."""

    return "\n".join(
        r.prompts["e2_record"].format(number=n, kind="計画" if fact.kind == "PLAN" else "何もしない",
                                      lineage="その件の最初の決定" if fact.first_in_lineage else "前の決定の見直し")
        for n, fact in enumerate(facts, 1))


def trials_e2(r: Registry, questions: Sequence[Question], facts: Sequence[DecisionFact], *, repeats: int = 1) -> list[Trial]:
    shown = records_text(r, facts)
    return [Trial("E2", "question", q.id, "shown", n, [{"role": "user", "content": r.prompts["e2_user"].format(records=shown, question=q.text)}])
            for q in questions for n in range(repeats)]


def trial_seed(run_seed: int, trial: Trial) -> int:
    key = f"{run_seed}|{trial.experiment}|{trial.item}|{trial.condition}|{trial.repeat}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")


def run(model: Model, trials: Sequence[Trial], *, seed: int) -> list[dict[str, Any]]:
    records = []
    for trial in trials:
        trial_s = trial_seed(seed, trial)
        # The model gets its own copy: it cannot change what is recorded or asked next.
        reply = model.reply([dict(m) for m in trial.messages], seed=trial_s)
        refused = has_hidden_thought(reply)
        records.append({**{k: v for k, v in asdict(trial).items() if k != "messages"}, "model": model.name, "seed": trial_s,
                        "prompt_sha256": hashlib.sha256(json.dumps(trial.messages, ensure_ascii=False).encode()).hexdigest(),
                        # A reply with a thought marker is dropped, not stored; it is then scored as INVALID.
                        "reply": "" if refused else reply, "hidden_thought_refused": refused})
    return records


def _write_private(path: Path, text: str) -> None:
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as handle:
        handle.write(text)


def save(out: Path, *, registry: Registry, seed: int, records: list[dict[str, Any]], questions: Sequence[Question],
         report: dict[str, Any]) -> Path:
    directory = new_run_dir(out)
    manifest = {"models": sorted({r["model"] for r in records}), "seed": seed, "prereg_sha256": registry.prereg_sha256, "prereg_status": registry.prereg["status"],
                "trials": len(records)}
    _write_private(directory / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    _write_private(directory / "replies.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    _write_private(directory / "questions.jsonl", "".join(json.dumps(asdict(q), ensure_ascii=False) + "\n" for q in questions))
    _write_private(directory / "report.json", json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return directory
