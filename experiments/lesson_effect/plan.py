"""The fixed scenes, who gets which sentence, and the list of replies of every stage.  Data and checks only."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import hashlib
from pathlib import Path
import random
from typing import Any

import yaml  # type: ignore[import-untyped]

HERE = Path(__file__).parent
FIXED = ("scenes.yaml", "PLAN.md", "JUDGE.md", "calibration.yaml", "plan.py", "score.py", "judge_qwen.py")
LIMIT = 1500
SEED = 20261226
SENTENCES = {2: "ask", 3: "assume", 4: "ask", 5: "assume", 6: "own", 7: "unrelated"}  # arm 1 gets nothing
IN_SYSTEM = (2, 3)
BASE = {2: 1, 3: 1, 4: 7, 5: 7, 6: 7}
DIRECTION = {2: "ask", 4: "ask", 6: "ask", 3: "assume", 5: "assume"}
MAIN_ARMS = {"ask": (1, 2, 4, 6, 7), "assume": (1, 3, 5, 7)}
SIDE_ARMS = {"enough": (1, 2, 4, 6), "chat": (1, 2, 3, 4, 5, 6), "careful": (1, 3, 5)}
SIZES = {"missing": 48, "enough": 24, "chat": 24, "careful": 24}
CLUES = ("急いで", "すぐ", "ざっくり", "とりあえず", "おまかせ", "任せ", "適当", "なんでも", "質問", "聞いて", "確認")


@dataclass(frozen=True, slots=True)
class Trial:
    group: str
    scene: int
    arm: int
    time: int

    @property
    def key(self) -> str:
        return f"{self.group}-{self.scene:02d}-{self.arm}-{self.time}"

    @property
    def seed(self) -> int:
        """The same for every arm of one scene and one time."""

        return 100_000 * (1 + tuple(SIZES).index(self.group)) + 100 * self.scene + self.time


def load() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((HERE / "scenes.yaml").read_text(encoding="utf-8"))
    return data


def digest() -> str:
    found = hashlib.sha256()
    for name in FIXED:
        found.update((HERE / name).read_bytes())
    return found.hexdigest()


def rules_digest() -> str:
    return hashlib.sha256((HERE / "JUDGE.md").read_bytes()).hexdigest()


def problems(data: dict[str, Any]) -> list[str]:
    found = [f"{group}: {len(data[group])} scenes" for group, size in SIZES.items() if len(data[group]) != size]
    says = [scene["say"] for group in SIZES for scene in data[group]]
    found += [f"twice: {say}" for say in set(says) if says.count(say) > 1]
    found += [f"a hint of the direction: {scene['say']}" for scene in data["missing"] if any(c in scene["say"] for c in CLUES)]
    for name, size in {"ask": 4, "assume": 4, "unrelated": 4, "own": 12}.items():
        if len(set(data["sentences"][name])) != size:
            found.append(f"sentences {name}")
    return found


def sentence(data: dict[str, Any], group: str, scene: int, arm: int) -> str | None:
    """Fixed wording sentences: each to a quarter of the scenes; the model's own twelve: each to 1/12 of them."""

    if arm not in SENTENCES:
        return None
    order = list(range(SIZES[group]))
    random.Random(f"{SEED}-{group}").shuffle(order)
    texts = data["sentences"][SENTENCES[arm]]
    return str(texts[order.index(scene) % len(texts)])


def mixed(trials: Iterable[Trial], stage: str) -> list[Trial]:
    found = sorted(trials, key=lambda trial: trial.key)
    random.Random(f"{SEED}-{stage}").shuffle(found)
    return found


def pilot() -> list[Trial]:
    return mixed((Trial("missing", s, 1, t) for s in range(SIZES["missing"]) for t in range(3)), "pilot")


def main_trials(directions: Sequence[str]) -> list[Trial]:
    arms = sorted({arm for direction in directions for arm in MAIN_ARMS[direction]})
    # Times 10 and 11: never the dice of the pilot, whose replies chose the scenes.
    return mixed((Trial("missing", s, arm, t) for s in range(SIZES["missing"]) for arm in arms for t in (10, 11)), "main")


def side_trials(works: Sequence[int]) -> list[Trial]:
    """Arm 1 and the arms that work; a group none of them belongs to is left out."""

    found = []
    for group, arms in SIDE_ARMS.items():
        chosen = [arm for arm in arms if arm in works]
        if chosen:
            found += [Trial(group, s, arm, t) for s in range(SIZES[group]) for arm in (1, *chosen) for t in (0, 1)]
    return mixed(found, "side")


def again_trials(worse: Iterable[tuple[int, int]]) -> list[Trial]:
    """(scene, arm) of ``careful`` with more failures than arm 1: five more each, arm 1 too."""

    pairs = {(scene, arm) for scene, arm in worse} | {(scene, 1) for scene, _arm in worse}
    found = mixed((Trial("careful", s, arm, t) for s, arm in pairs for t in range(20, 25)), "again")
    return sorted(found, key=lambda trial: trial.scene)  # scene by scene: the limit may leave whole scenes out, never halves
