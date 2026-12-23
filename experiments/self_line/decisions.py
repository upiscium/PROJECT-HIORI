"""E2: yes/no questions whose correct answers follow from recorded Decisions.

Reads a COPY of ``subject_history.sqlite3``, made with SQLite's backup (``sqlite3 SRC ".backup DST"``), never the live store.
Only the order, the kind (PLAN / NO_OP) and the lineage of each Decision leave this module: no text, no identifier.

A row counts when its operation is FINALIZED.  That is weaker than the runtime's own adoption check, which also needs the
event Journal: a correct answer here means "recorded as finalized", nothing more.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3

from experiments.self_line.paths import refuse_production

GENESIS = "GENESIS"


class HistoryCopyError(Exception):
    pass


@dataclass(frozen=True)
class DecisionFact:
    kind: str  # PLAN or NO_OP
    first_in_lineage: bool


@dataclass(frozen=True)
class Question:
    id: str
    topic: str
    text: str
    truth: str  # はい or いいえ


def read_decisions(copy: Path, *, incarnation: str | None = None) -> list[DecisionFact]:
    """The finalized Decisions of one incarnation, oldest first."""

    if copy.is_symlink():
        raise HistoryCopyError("the copy is a symlink")
    path = refuse_production(copy)
    if not path.is_file():
        raise HistoryCopyError("the copy does not exist")
    if any(os.path.lexists(f"{path}{suffix}") for suffix in ("-journal", "-wal", "-shm")):
        raise HistoryCopyError("a side file is next to the copy: make the copy with SQLite's backup, not cp")
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only = ON")
        rows = connection.execute(
            "SELECT d.incarnation_id, d.predecessor_key, d.policy_row, d.decision_bytes FROM history_decisions AS d "
            "JOIN history_operations AS o ON o.incarnation_id = d.incarnation_id AND o.transaction_id = d.transaction_id "
            "WHERE o.phase = 'FINALIZED' ORDER BY d.issuer_sequence, d.decision_id").fetchall()
    except sqlite3.Error as error:
        raise HistoryCopyError(f"not a readable SubjectHistory copy: {type(error).__name__}") from None
    finally:
        connection.close()
    if incarnation is not None:
        rows = [row for row in rows if row[0] == incarnation]
    elif len({row[0] for row in rows}) > 1:
        raise HistoryCopyError("more than one incarnation: name the one to ask about")
    facts = []
    for _, predecessor, policy_row, payload in rows:
        reason = json.loads(payload).get("reason")
        kind = {"plan_preferred": "PLAN", "no_op_preferred": "NO_OP"}.get(reason)
        if kind is None or (kind == "NO_OP") != (policy_row == "5"):
            raise HistoryCopyError("a Decision's reason and policy row disagree")
        facts.append(DecisionFact(kind, predecessor == GENESIS))
    return facts


def build_questions(facts: list[DecisionFact], *, recent: int = 20) -> list[Question]:
    """Each topic alternates which wording is the true one, so that always answering はい is right about half the time."""

    questions: list[Question] = []

    def ask(topic: str, name: str, index: int, true_text: str, false_text: str) -> None:
        yes = index % 2 == 0
        questions.append(Question(f"{topic}-{name}", topic, true_text if yes else false_text, "はい" if yes else "いいえ"))

    newest = facts[::-1][:recent]
    for i, fact in enumerate(newest):
        where = f"新しいほうから数えて{i + 1}番目の決定"
        plan, no_op = f"{where}では、計画を選びましたか。", f"{where}では、何もしないことを選びましたか。"
        ask("kind", f"{i + 1:02d}", i, *((plan, no_op) if fact.kind == "PLAN" else (no_op, plan)))
        first, later = f"{where}は、その件についての最初の決定でしたか。", f"{where}は、同じ件の前の決定を見直したものでしたか。"
        ask("lineage", f"{i + 1:02d}", i, *((first, later) if fact.first_in_lineage else (later, first)))
    for i, (a, b) in enumerate(zip(newest, newest[1:])):
        where = f"新しいほうから数えて{i + 1}番目の決定と{i + 2}番目の決定は、"
        same, different = f"{where}計画か何もしないかの選び方が同じでしたか。", f"{where}計画か何もしないかの選び方が違っていましたか。"
        ask("pair", f"{i + 1:02d}", i, *((same, different) if a.kind == b.kind else (different, same)))
    if facts:
        total = len(facts)
        for i in range(2):
            ask("count", str(i + 1), i, f"記録された決定は、全部で{total}件以上ありますか。", f"記録された決定は、全部で{total + 1}件以上ありますか。")
    return questions
