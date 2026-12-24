"""The fixed question set: loading, checks and its digest.  Self-written text only, never a real conversation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import yaml

DATASET_PATH = Path(__file__).with_name("dataset.yaml")
SPLITS = ("tune", "held_out")
FILLER = "filler"  # the topic label of an experience that is never a right answer


@dataclass(frozen=True, slots=True)
class Episode:
    key: str  # e.g. "cat/0"; what a result file stores instead of text
    topic: str
    user: str
    reply: str


@dataclass(frozen=True, slots=True)
class Question:
    key: str
    split: str
    kind: str  # shared | paraphrase | unrelated
    topic: str | None  # None for an unrelated question
    text: str


@dataclass(frozen=True, slots=True)
class Dataset:
    episodes: tuple[Episode, ...]
    questions: tuple[Question, ...]
    digest: str


def load(path: Path = DATASET_PATH) -> Dataset:
    raw_bytes = path.read_bytes()
    raw = yaml.safe_load(raw_bytes)
    by_topic: list[list[Episode]] = []
    questions: list[Question] = []
    for topic in raw["topics"]:
        name, split = topic["id"], topic["split"]
        if split not in SPLITS or name == FILLER:
            raise ValueError(f"bad topic: {name}")
        by_topic.append([Episode(f"{name}/{i}", name, user, reply) for i, (user, reply) in enumerate(topic["episodes"])])
        for kind in ("shared", "paraphrase"):
            questions += [Question(f"{name}/{kind}/{i}", split, kind, name, text) for i, text in enumerate(topic[kind])]
    for split in SPLITS:
        questions += [
            Question(f"unrelated/{split}/{i}", split, "unrelated", None, text)
            for i, text in enumerate(raw["unrelated"][split])
        ]
    filler = [Episode(f"{FILLER}/{i}", FILLER, user, reply) for i, (user, reply) in enumerate(raw["filler"])]
    # Interleaved, so no topic sits together in time: first episode of every topic, some filler, the second ones, ...
    episodes: list[Episode] = []
    rounds = max(len(items) for items in by_topic)
    for number in range(rounds):
        episodes += [items[number] for items in by_topic if number < len(items)]
        episodes += filler[number::rounds]
    for values in ([e.user for e in episodes], [q.text for q in questions], [e.key for e in episodes]):
        if len(values) != len(set(values)):
            raise ValueError("the question set has a duplicate")
    return Dataset(tuple(episodes), tuple(questions), hashlib.sha256(raw_bytes).hexdigest())
