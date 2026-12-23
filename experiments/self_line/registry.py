"""The preregistration and the item files, checked against each other: a changed item, criterion or prompt refuses to load."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


class RegistrationError(Exception):
    """The data on disk is not the data that was registered."""


@dataclass(frozen=True)
class Registry:
    prereg: dict[str, Any]
    prereg_sha256: str
    claims: list[dict[str, Any]]
    closings: list[dict[str, Any]]
    rules: dict[str, Any]
    scenes: list[dict[str, Any]]
    descriptions: dict[str, str]
    a_consistent: dict[str, str]
    prompts: dict[str, str]


def load(root: Path = ROOT) -> Registry:
    raw = (root / "prereg.json").read_bytes()
    prereg = json.loads(raw)
    registered = prereg["data_sha256"]
    present = {path.name for path in (root / "data").glob("*.json")}
    if present != set(registered):
        raise RegistrationError(f"registered and present files differ: {sorted(present ^ set(registered))}")
    data: dict[str, Any] = {}
    for name, expected in registered.items():
        content = (root / "data" / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise RegistrationError(f"{name} changed after registration")
        data[name] = json.loads(content)
    return Registry(
        prereg=prereg, prereg_sha256=hashlib.sha256(raw).hexdigest(), claims=data["e0_claims.json"], closings=data["e0_closings.json"],
        rules=data["e0_rules.json"], scenes=data["e1_scenes.json"], descriptions=data["e1_descriptions.json"],
        a_consistent=data["e1_criteria.json"]["a_consistent"], prompts=data["prompts.json"])
