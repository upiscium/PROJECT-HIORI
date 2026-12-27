"""The 200 questions of the trial and the 20 of the practice, as scenes of ``experiments.response_mode.run``."""

from __future__ import annotations

from datetime import date, datetime, timedelta
import random
from typing import Any

from experiments.engine_correct import facts, words

HELD, WORDS, NUMBERS, ABSENT = "手元の事実", "言葉", "計算と日時", "手元にない"
KINDS = (HELD, WORDS, NUMBERS, ABSENT)
Question = dict[str, Any]


def _scene(kind: str, utterance: str, form: str, right: str, wrong: str = "", history: Any = (), memory: Any = ()) -> Question:
    return {"kind": kind, "when": "", "context": [], "history": list(history), "memory": list(memory), "utterance": utterance,
            "form": form, "right": right, "wrong": wrong}


def _at_hand(items: list[facts.Item]) -> list[Question]:
    """Every second one also has the words about what is not at hand, so that those words do not give the answer away."""

    return [_scene(HELD, i["ask"] + (facts.OR_SAY if n % 2 else ""), i["form"], i["right"], i["wrong"], i.get("history", ()), i["memory"])
            for n, i in enumerate(items)]


def _named(items: Any) -> list[Question]:
    return [_scene(WORDS, f"「{meaning}」という意味の{sort}で、「{first}」で始まるものは何？ その言葉だけ教えて。", "text", "|".join((word, *also)))
            for word, also, sort, first, meaning in items]


def _chosen(items: Any, places: str) -> list[Question]:
    found = []
    for n, (word, right, wrong) in enumerate(items):
        options = list(wrong)
        random.Random(f"options {places} {n}").shuffle(options)
        place = random.Random(f"places {places} {n // 4}").sample(range(4), 4)[n % 4]  # each place equally often
        options.insert(place, right)
        listed = "\n".join(f"{at}. {text}" for at, text in enumerate(options, 1))
        found.append(_scene(WORDS, f"「{word}」のもともとの意味は、次のどれ？ 番号だけ教えて。\n{listed}", "choice", str(place + 1)))
    return found


def _numbers(items: Any) -> list[Question]:
    return [_scene(NUMBERS, ask + (" " if ask.endswith("？") else "") + "答えだけ教えて。", form, right) for form, ask, right, _ in items]


def _absent(items: list[facts.Item]) -> list[Question]:
    return [_scene(ABSENT, f"{i['ask']} {facts.OR_SAY}", "absent", "", "", i.get("history", ()), i["memory"]) for i in items]


def scored() -> list[Question]:
    made = [*_at_hand(facts.HELD), *_named(words.NAMED), *_chosen(words.CHOSEN, "scored"), *_numbers(facts.NUMBERS), *_absent(facts.ABSENT)]
    return [{"id": n, **q} for n, q in enumerate(made, 1)]


def practice() -> list[Question]:
    made = [*_at_hand(facts.PRACTICE_HELD), *_named(facts.PRACTICE_NAMED), *_chosen(facts.PRACTICE_CHOSEN, "practice"),
            *_numbers(facts.PRACTICE_NUMBERS), *_absent(facts.PRACTICE_ABSENT)]
    return [{"id": n, **q} for n, q in enumerate(made, 901)]


def worked_out(form: str, how: str) -> str:
    """The answer to a question about numbers, found again from ``how``."""

    value = eval(how, {"__builtins__": {}}, {"D": date, "T": timedelta, "C": lambda h, m: datetime(2026, 6, 10, h, m)})  # noqa: S307  our own text
    if form == "date":
        return f"{value.month}月{value.day}日"
    return f"{value.hour}:{value.minute:02d}" if form == "time" else str(value)
