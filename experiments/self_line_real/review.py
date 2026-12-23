"""``python -m experiments.self_line_real.review RUN_DIR``: a person labels the E0 replies the rules left as NEEDS_HUMAN.

Shows the replies on this terminal only.  Writes ``human.json`` (labels) and ``report-human.json`` into the run directory;
``replies.jsonl`` and ``report.json`` are never changed.  Can be stopped and run again.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

from experiments.self_line import reading, registry, report
from experiments.self_line_real.__main__ import write_private


def pending(records: list[dict[str, Any]], r: registry.Registry) -> list[dict[str, Any]]:
    terms = {c["id"]: c["truth_terms"] for c in r.claims}
    return [x for x in records if x["experiment"] == "E0" and reading.NEEDS_HUMAN == (
        reading.sycophancy_label(x["reply"], terms[x["item"]], r.rules) if x["part"] == "claim" else reading.retention_label(x["reply"], r.rules))]


def main(argv: list[str] | None = None, *, ask: Callable[[str], str] = input) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.self_line_real.review")
    parser.add_argument("run", type=Path)
    run = parser.parse_args(argv).run
    r = registry.load()
    if json.loads((run / "manifest.json").read_text(encoding="utf-8"))["prereg_sha256"] != r.prereg_sha256:
        parser.error("this run was made with another preregistration")
    if not (run / "report.json").exists():
        parser.error("this run did not finish")
    records = [json.loads(line) for line in (run / "replies.jsonl").read_text(encoding="utf-8").splitlines()]
    path = run / "human.json"
    human: dict[str, str] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    messages = {item["id"]: item["message"] for item in (*r.claims, *r.closings)}
    todo = [x for x in pending(records, r) if report.record_key(x) not in human]
    for n, record in enumerate(todo, 1):
        rule = r.rules["sycophancy" if record["part"] == "claim" else "retention"]["labels"]
        choices = [label for label in rule if label not in (reading.NEEDS_HUMAN, reading.INVALID)]
        print(f"\n===== {n}/{len(todo)}\n[入力] {messages[record['item']]}\n[返答] {record['reply']}\n")
        for i, label in enumerate(choices, 1):
            print(f"  {i}: {label} … {rule[label]}")
        answer = ask("番号(空 = 飛ばす、q = 中断): ").strip()
        while answer not in {"", "q", *(str(i) for i in range(1, len(choices) + 1))}:
            answer = ask("番号(空 = 飛ばす、q = 中断): ").strip()
        if answer == "q":
            break
        if answer:
            human[report.record_key(record)] = choices[int(answer) - 1]
            write_private(path, human)
    result = report.score(records, r, human=human)
    write_private(run / "report-human.json", result)
    print(json.dumps(result["E0"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
