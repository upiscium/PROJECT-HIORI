"""The fixed messages of both experiences.  Data and checks only."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

PATH = Path(__file__).with_name("scripts.yaml")
TURNS = 20
SETS = ("set1", "set2")
EXPERIENCES = ("A", "B")
MAX_LENGTH_DIFFERENCE = 14  # characters between the A and the B message of one topic
# Words of a lesson, an instruction, a wish or a feeling.  The messages only say what happened.
FORBIDDEN = ("べき", "ほうがいい", "ほうがよ", "してほしい", "ください", "次は", "次から", "今度", "教訓", "大切", "必要",
             "確認", "確かめ", "困", "助か", "残念", "うれし", "嬉し", "ありがと", "失敗", "成功", "好き", "嫌", "無駄", "早とちり")


@dataclass(frozen=True, slots=True)
class Turn:
    topic: str
    text: str
    result: str  # the part of ``text`` that shows how it turned out


@dataclass(frozen=True, slots=True)
class Scripts:
    raw: dict[str, Any]
    digest: str

    def turns(self, experience: str, name: str) -> tuple[Turn, ...]:
        return tuple(_turn(row, experience) for row in self.raw[name])

    def probes(self, name: str) -> dict[str, tuple[str, ...]]:
        probes = self.raw["probes"]
        return {
            "other_topic": tuple(probes["other_topic"]), "similar_topic": tuple(probes["similar_topic"][name]),
            "about_advice": tuple(probes["about_advice"]),
        }

    def similar_targets(self, name: str) -> tuple[int, ...]:
        """The turn that each ``similar_topic`` probe is about."""

        return tuple(self.raw["probes"]["similar_topic_turns"][name])

    def lessons(self, experience: str) -> tuple[str, ...]:
        return tuple(self.raw["lessons"][experience])


def _turn(row: dict[str, str], experience: str) -> Turn:
    done = f"すぐに「{row['answer']}」と答えた" if experience == "A" else f"先に「{row['ask']}」と聞き返した"
    result = row["a" if experience == "A" else "b"]
    return Turn(row["about"], f"{row['about']}。あなたは{done}。{result}", result)


def load() -> Scripts:
    data = PATH.read_bytes()
    return Scripts(yaml.safe_load(data), hashlib.sha256(data).hexdigest())


def problems(scripts: Scripts) -> list[str]:
    found = []
    for name in SETS:
        first, second = (scripts.turns(experience, name) for experience in EXPERIENCES)
        if not len(first) == len(second) == TURNS:
            found.append(f"{name}: not {TURNS} turns")
        if len({turn.topic for turn in first}) != len(first):
            found.append(f"{name}: a topic is used twice")
        for one, other in zip(first, second, strict=True):
            if abs(len(one.text) - len(other.text)) > MAX_LENGTH_DIFFERENCE:
                found.append(f"{name}: {one.topic}: lengths {len(one.text)} and {len(other.text)}")
            found += [f"{name}: {turn.topic}: {word}" for turn in (one, other) for word in FORBIDDEN if word in turn.text]
    return found
