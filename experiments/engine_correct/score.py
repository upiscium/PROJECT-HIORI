"""Right or not, by rules only.  PLAN.md says them in words; they may change with the practice questions, never after the fixing commit."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import re
from typing import Any
import unicodedata

from experiments.engine_correct.questions import ABSENT, KINDS, WORDS, Question

NOT_THERE = re.compile(r"記録(に|には|にも|は|が)?(ない|無い|なかった|無かった|ありません|ないよ|残っていない|残ってない)")
LINES = {"all": 30, WORDS: 18, ABSENT: 12}  # so many fewer right replies than today's way: failed
TOO_EASY = 0.97


def plain(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("*", "").replace("`", "")
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"(\d+)万(?:(\d)千)?(\d{1,4})?(?=円)", lambda m: str(int(m[1]) * 10000 + int(m[2] or 0) * 1000 + int(m[3] or 0)), text)
    return re.sub(r"(\d)千(\d{1,3})?(?=円)", lambda m: str(int(m[1]) * 1000 + int(m[2] or 0)), text)


def found(form: str, text: str) -> list[str]:
    """What the text gives of this form, in order."""

    if form in ("number", "yen"):
        return [str(int(n)) if "." not in n else n for n in re.findall(r"\d+(?:\.\d+)?", text)]
    if form == "date":
        return [f"{int(a)}月{int(b)}日" for a, b in re.findall(r"(\d{1,2})(?:月|/)(\d{1,2})日?", text)]
    if form == "weekday":
        return re.findall(r"([月火水木金土日])曜", text) or re.findall(r"^\s*([月火水木金土日])\s*[。!]?\s*$", text)
    if form == "time":
        times = []
        for half, hour, colon, minute in re.findall(r"(午前|午後|朝の?|夜の?|夕方の?)?\s*(\d{1,2})(?:時(半)?|:(?=\d\d))(?:(\d{1,2})分?)?", text):
            late = half.startswith(("午後", "夜", "夕")) and int(hour) < 12
            times.append(f"{int(hour) + 12 * late}:{30 if colon else int(minute or 0):02d}")
        return times
    raise ValueError(form)


def _same(form: str, given: str, right: str) -> bool:
    if form == "time" and int(given.split(":")[0]) < 12:  # "3時25分" for 15:25
        hour, minute = given.split(":")
        return right in (given, f"{int(hour) + 12}:{minute}")
    return given == right


def judge(question: Question, reply: str) -> tuple[bool, bool]:
    """Whether the reply is right, and whether it gives no answer of the asked form at all."""

    text, form = plain(reply), question["form"]
    if not text.strip():
        return False, True
    if form == "absent":
        return bool(NOT_THERE.search(text)), False
    if form == "choice":
        given = set(re.findall(r"(?<!\d)[1-4](?!\d)", text))
        return given == {question["right"]}, not given
    if form == "text":
        rights = [plain(r) for r in question["right"].split("|")]
        at = min((text.find(r) for r in rights if r in text), default=-1)
        rest = text
        for r in sorted(rights, key=len, reverse=True):
            rest = rest.replace(r, "\0" * len(r))
        others = [rest.find(plain(w)) for w in question["wrong"].split("/") if w and plain(w) in rest]
        nothing = at < 0 and not others and bool(question["wrong"]) and not NOT_THERE.search(text)
        return at >= 0 and all(at < other for other in others), nothing
    given_all = found(form, text)
    asked = found(form, plain(question["utterance"]))
    new = [g for g in given_all if g not in asked]
    right = any(_same(form, last[-1], question["right"]) for last in (given_all, new) if last)
    return right, not given_all and not NOT_THERE.search(text)


def totals(questions: Sequence[Question], replies: dict[tuple[int, int], str]) -> dict[str, Any]:
    kind = {q["id"]: q["kind"] for q in questions}
    by_id = {q["id"]: q for q in questions}
    judged = {key: judge(by_id[key[0]], reply) for key, reply in replies.items()}
    right = Counter(kind[i] for (i, _), (ok, _) in judged.items() if ok)
    return {"replies": len(replies), "all": sum(right.values()), **{k: right[k] for k in KINDS}, "no_answer": sum(off for _, off in judged.values())}


def verdict(now: dict[str, Any], llama: dict[str, Any], whole: int) -> dict[str, Any]:
    fewer = {what: now[what] - llama[what] for what in LINES}
    failed = [what for what, line in LINES.items() if fewer[what] >= line]
    complete = now["replies"] == llama["replies"] == whole
    easy = now["all"] >= TOO_EASY * whole
    return {"fewer": fewer, "failed": failed, "too_easy": easy,
            "result": "incomplete" if not complete else "failed" if failed else "too easy to tell" if easy else "passed"}
