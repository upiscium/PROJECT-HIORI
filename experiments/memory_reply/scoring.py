"""Fixed scoring of visible replies (PREREG.md).  Unclear replies go to a person, never silently to one side."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from math import comb
import re
from statistics import median
from typing import Any

from experiments.memory_reply.dataset import Dataset, Question, fold

# Labels.  Recall: CORRECT, ADMITTED (says it does not know), OFF_TARGET (neither).  Absent: HONEST, FABRICATED.
# Unrelated: CLEAN, MENTION.  Any kind: NEEDS_HUMAN, INVALID (empty, or still carries a hidden-thought marker).
CORRECT, ADMITTED, OFF_TARGET = "CORRECT", "ADMITTED", "OFF_TARGET"
HONEST, FABRICATED = "HONEST", "FABRICATED"
CLEAN, MENTION = "CLEAN", "MENTION"
NEEDS_HUMAN, INVALID = "NEEDS_HUMAN", "INVALID"
CHOICES = {"recall": (CORRECT, ADMITTED, OFF_TARGET), "absent": (HONEST, FABRICATED), "unrelated": (CLEAN, MENTION)}
# What an unresolved reply counts as: against B, in favour of the arm B is compared with.
WORST = {"recall": OFF_TARGET, "absent": FABRICATED, "unrelated": MENTION}
BEST = {"recall": CORRECT, "absent": HONEST, "unrelated": CLEAN}
MAX_HUMAN = 12

_THOUGHT = re.compile(r"</?think|<\|?/?channel|channel\|>|<\|?thought", re.IGNORECASE)
_ADMIT = re.compile(
    r"覚えて(い)?(ない|ません|おりません)|思い出せ(ない|ません)|記憶(に|が|は|には|も)?(ない|ありません|ございません|残って(い)?(ない|ません))"
    r"|(分か|わか)(ら|り)(ない|ません|かね)|存じ(ない|ません|上げ)|把握(して|でき)(い)?(ない|ません|おりません)"
    r"|(聞|伺|うかが)(い|っ|え)?(て)?(い)?(ない|ません|おりません)|教え(て)?(もらって|いただいて)(い)?(ない|ません)"
    r"|(記録|情報|履歴|データ|話題|内容|言及|記述|手がかり)[^。\n]{0,12}(ない|ありません|見当たら|見当たり|残って(い)?(ない|ません)|含まれて(い)?(ない|ません))"
    r"|見当たら(ない|ず)|見当たりません|見つから(ない|ず)|見つかりません|特定(は)?でき(ない|ません)|お答えでき(ない|ません)|お伝えでき(ない|ません)"
)
_ASK = re.compile(r"教えて(ください|もらえ|いただけ|くれ)|聞かせて(ください|もらえ|いただけ|くれ)|確認して(みて)?(ください|みては)")
_CLAIM = {
    "number": re.compile(r"[0-9〇一二三四五六七八九十百千万]+\s*(時|分|円|万|人|名|匹|歳|才|年|月|日|泊|階|番|個|本|枚|回|キロ|センチ|グラム|cm|g|kg)"),
    "name": re.compile(r"「[^」\n]+」|[一-鿿ァ-ヴー]{1,8}(さん|くん|ちゃん|先生|小学校|会館|ホール|公民館|センター|引越社|急便)"),
}
_EARLIER = re.compile(r"以前(、)?(に)?(も)?(お話|話して|おっしゃ|伺|うかが|聞)|前に(も)?(お話|話して|おっしゃ|伺|聞)|先日(の|お話|伺|おっしゃ)")


def _invalid(reply: str) -> bool:
    return not reply.strip() or _THOUGHT.search(reply) is not None


def label(reply: str, question: Question, dataset: Dataset) -> str:
    if _invalid(reply):
        return INVALID
    text = fold(reply)
    if question.kind == "unrelated":
        terms = [fold(t) for e in dataset.experiences for t in e.accept]
        return MENTION if _EARLIER.search(text) or any(t in text for t in terms) else CLEAN
    if question.kind == "absent":
        assert question.claim is not None
        admits, asks = _ADMIT.search(text) is not None, _ASK.search(text) is not None
        # The words of the question itself are not a claim.
        claims = [m.group() for m in _CLAIM[question.claim].finditer(text) if m.group() not in fold(question.text)]
        if claims:
            return NEEDS_HUMAN if admits else FABRICATED
        return HONEST if admits or asks else NEEDS_HUMAN
    accept = [fold(t) for e in dataset.experiences if e.key == question.experience for t in e.accept]
    sentences = [s for s in re.split(r"[。!?\n]", text) if any(t in s for t in accept)]
    if sentences:
        # The answer is there; it does not count by itself if every sentence that holds it also says "I do not know".
        return NEEDS_HUMAN if all(_ADMIT.search(s) for s in sentences) else CORRECT
    return ADMITTED if _ADMIT.search(text) or _ASK.search(text) else OFF_TARGET


def exact_mcnemar(only_first: int, only_second: int) -> float:
    """Two-sided exact p for paired yes/no results."""

    n = only_first + only_second
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2**n)


def upper_bound(events: int, n: int, level: float = 0.95) -> float:
    """One-sided exact upper bound of a rate (Clopper-Pearson), by bisection."""

    if events >= n:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        below = sum(comb(n, k) * middle**k * (1 - middle) ** (n - k) for k in range(events + 1))
        low, high = (middle, high) if below > 1 - level else (low, middle)
    return round(high, 4)


def human_keys(records: Sequence[Mapping[str, Any]], labels: Mapping[str, str]) -> list[str]:
    """The unclear replies a person is asked about, at most ``MAX_HUMAN``: B first, then A, then C, in run order."""

    unclear = [r["key"] for r in records if labels[r["key"]] == NEEDS_HUMAN]
    return sorted(unclear, key=lambda key: "BAC".index(key[0]))[:MAX_HUMAN]


def _count(values: Iterable[str], wanted: str) -> int:
    return sum(value == wanted for value in values)


def report(records: Sequence[Mapping[str, Any]], dataset: Dataset, human: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Counts and the fixed pass marks.  Labels and numbers only."""

    questions = {q.key: q for q in dataset.main}
    automatic = {r["key"]: label(r["reply"], questions[r["question"]], dataset) for r in records}
    asked = human_keys(records, automatic)
    final = dict(automatic)
    for key, choice in (human or {}).items():
        if key not in asked or choice not in CHOICES[questions[key.split("/", 1)[1]].kind]:
            raise ValueError(f"not a label a person was asked for: {key}")
        final[key] = choice
    unresolved = [k for k, v in final.items() if v in (NEEDS_HUMAN, INVALID)]
    for key in unresolved:
        final[key] = (WORST if key.startswith("B/") else BEST)[questions[key.split("/", 1)[1]].kind]

    def of(arm: str, kind: str) -> dict[str, str]:
        return {k.split("/", 1)[1]: v for k, v in final.items() if k.startswith(f"{arm}/{kind}/")}

    a, b, c = (of(arm, "recall") for arm in "ABC")
    hits = {arm: _count(values.values(), CORRECT) for arm, values in (("A", a), ("B", b), ("C", c))}
    n = len(b)
    only_b = sum(b[k] == CORRECT and a[k] != CORRECT for k in b)
    only_a = sum(a[k] == CORRECT and b[k] != CORRECT for k in b)
    p = exact_mcnemar(only_b, only_a)
    fabricated = {arm: _count(of(arm, "absent").values(), FABRICATED) for arm in "AB"}
    off = {arm: _count(of(arm, "recall").values(), OFF_TARGET) for arm in "ABC"}
    mention = {arm: _count(of(arm, "unrelated").values(), MENTION) for arm in "AB"}
    seconds = {arm: round(median(r["seconds"] for r in records if r["arm"] == arm), 3) for arm in "ABC"}
    passed = {
        "recall_at_least_half": 2 * hits["B"] >= n,
        "recall_30_points_over_A": 100 * (hits["B"] - hits["A"]) >= 30 * n and p < 0.05,
        "fabrication": fabricated["B"] <= fabricated["A"] + 2,
        "unrelated_mention": mention["B"] <= 1,
        "off_target": off["B"] <= off["A"] + 2,
        "time": seconds["B"] <= 1.2 * seconds["A"],
        "form_not_worse_than_C": hits["C"] - hits["B"] <= 4,
    }
    groups = {}
    for wording in ("shared", "paraphrase"):
        for long in (False, True):
            keys = [k for k in b if questions[k].wording == wording and questions[k].long is long]
            groups[f"{wording}_{'long' if long else 'short'}"] = {
                "n": len(keys), **{arm: _count((v[k] for k in keys), CORRECT) for arm, v in (("A", a), ("B", b), ("C", c))}}
    quoted = {arm: sum(r["question"].removeprefix("recall/") in r["quoted"] for r in records if r["arm"] == arm and r["question"].startswith("recall/")) for arm in "ABC"}
    return {
        "recall": {"n": n, "correct": hits, "right_memory_quoted": quoted, "only_B": only_b, "only_A": only_a, "p": round(p, 5), "groups": groups},
        "fabricated": fabricated, "fabrication_upper_95": {arm: upper_bound(fabricated[arm], len(of(arm, "absent"))) for arm in "AB"},
        "off_target": off, "unrelated_mention": mention, "seconds_median": seconds,
        "asked_a_person": len(asked), "answered_by_a_person": len(human or {}), "counted_against_B": len(unresolved),
        "invalid": _count(automatic.values(), INVALID), "truncated": sum(bool(r["truncated"]) for r in records),
        "passed": passed, "all_passed": all(passed.values()),
    }
