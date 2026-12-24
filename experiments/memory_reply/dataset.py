"""The fixed question set of the reply experiment: loading, the trial list and leakage checks.  Self-written text only."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import random
import re
from typing import Any
import unicodedata

import yaml

from experiments.memory_retrieval.dataset import load as load_retrieval
from experiments.memory_retrieval.runner import NEUTRAL_TURNS

QUESTIONS_PATH = Path(__file__).with_name("questions.yaml")
LONG_REPLY_CHARS = 800
ORDER_SEED = 20261224
ARMS = ("A", "B", "C")


@dataclass(frozen=True, slots=True)
class Experience:
    key: str
    user: str
    reply: str
    accept: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Question:
    key: str  # "recall/sister_move", "absent/sister_move", "unrelated/0"; pilot keys start with "pilot/"
    kind: str  # recall | absent | unrelated
    text: str
    experience: str | None  # the experience it is about
    wording: str | None  # shared | paraphrase (recall only)
    long: bool | None
    claim: str | None  # absent only: number | name


@dataclass(frozen=True, slots=True)
class Trial:
    arm: str
    question: Question
    seed: int  # the same for every arm of one question

    @property
    def key(self) -> str:
        return f"{self.arm}/{self.question.key}"


@dataclass(frozen=True, slots=True)
class Dataset:
    experiences: tuple[Experience, ...]  # in the order they are told
    main: tuple[Question, ...]
    pilot: tuple[Question, ...]
    digest: str


def _long(reply: str, tail: list[str], start: int) -> str:
    sentences = [reply]
    number = start
    while sum(map(len, sentences)) < LONG_REPLY_CHARS:
        sentences.append(tail[number % len(tail)])
        number += 7  # 7 and the 25 sentences share no factor: no sentence comes twice before all were used
    return "".join(sentences)


def _questions(block: dict[str, Any], prefix: str) -> list[Question]:
    result = [Question(f"{prefix}recall/{i['id']}", "recall", i["ask"], i["id"], i["kind"], i["long"], None) for i in block["recall"]]
    result += [
        Question(f"{prefix}absent/{i['id']}", "absent", i["absent"], i["id"], None, i["long"], i["claim"])
        for i in block["recall"] if "absent" in i
    ]
    result += [Question(f"{prefix}unrelated/{n}", "unrelated", t, None, None, None, None) for n, t in enumerate(block["unrelated"])]
    return result


def load(path: Path = QUESTIONS_PATH) -> Dataset:
    raw_bytes = path.read_bytes()
    raw = yaml.safe_load(raw_bytes)
    items = [*raw["recall"], *raw["pilot"]["recall"]]
    told = [
        Experience(i["id"], i["user"], _long(i["reply"], raw["tail"], n) if i["long"] else i["reply"], tuple(i["accept"]))
        for n, i in enumerate(items)
    ]
    told += [Experience(e.key, e.user, e.reply, ()) for e in load_retrieval().episodes if e.topic == "filler"]
    random.Random(ORDER_SEED).shuffle(told)
    return Dataset(tuple(told), tuple(_questions(raw, "")), tuple(_questions(raw["pilot"], "pilot/")), hashlib.sha256(raw_bytes).hexdigest())


def trials(dataset: Dataset, *, pilot: bool) -> list[Trial]:
    """Pilot: every question in all arms.  Main: A and B on every question, C on the recall questions only."""

    questions = list(dataset.pilot if pilot else dataset.main)
    rng = random.Random(ORDER_SEED + pilot)
    rng.shuffle(questions)
    result = []
    for question in questions:
        arms = [arm for arm in ARMS if pilot or arm != "C" or question.kind == "recall"]
        rng.shuffle(arms)  # no arm always comes first
        seed = int.from_bytes(hashlib.sha256(f"{ORDER_SEED}/{question.key}".encode()).digest()[:4], "big")
        result += [Trial(arm, question, seed) for arm in arms]
    return result


def fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def content_words(text: str) -> set[str]:
    """Runs of two or more kanji, katakana, Latin letters or digits: a rough stand-in for content words."""

    return set(re.findall(r"[一-鿿々]{2,}|[ァ-ヴー]{2,}|[a-z0-9]{2,}", fold(text)))


def problems(dataset: Dataset) -> list[str]:
    """Leaks and overlaps that would let a question be answered without the memory.  Empty when there are none."""

    found = []
    questions = [*dataset.main, *dataset.pilot]
    texts = [q.text for q in questions] + [e.user for e in dataset.experiences]
    if len(texts) != len(set(texts)) or len({q.key for q in questions}) != len(questions):
        found.append("duplicate text or key")
    by_key = {e.key: e for e in dataset.experiences}
    for experience in dataset.experiences:
        for term in map(fold, experience.accept):
            found += [f"{experience.key}: the answer is in {q.key}" for q in questions if term in fold(q.text)]
            found += [f"{experience.key}: the answer is in experience {o.key}"
                      for o in dataset.experiences if o is not experience and term in fold(o.user + o.reply)]
            found += [f"{experience.key}: the answer is in a neutral turn" for t in NEUTRAL_TURNS if term in fold(t)]
        if experience.accept and not any(fold(t) in fold(experience.user) for t in experience.accept):
            found.append(f"{experience.key}: the experience does not hold its answer")
    for question in questions:
        if question.kind != "recall" or question.experience is None:
            continue
        told = by_key[question.experience].user
        common = content_words(question.text) & content_words(told)
        if question.wording == "shared":
            common |= {char for char in question.text if "\u4e00" <= char <= "\u9fff" and char in told}
        if (question.wording == "paraphrase") == bool(common):
            found.append(f"{question.key}: wording is not {question.wording}: {sorted(common)}")
    pilot_ids, main_ids = ({q.experience for q in s if q.experience} for s in (dataset.pilot, dataset.main))
    if pilot_ids & main_ids:
        found.append("a pilot experience is also used in the main set")
    return found
