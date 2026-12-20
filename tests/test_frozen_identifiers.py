"""Frozen identifiers (the rename SUZKA -> HIORI, 2026-12-18).

The hash-domain tags below are mixed into the SHA-256 digests of persisted records.  They contain the OLD project name and stay in
that spelling PERMANENTLY (Human decision): changing one changes the digest of every record that uses it, and about 68 of them would
need a per-record "which generation" marker.  This test makes an accidental rename (a sed over the tree) fail loudly.  To add a NEW
tag: use the HIORI spelling and do not list it here; to change an existing one you need a migration design, not an edit of this list."""

from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FROZEN = (Path(__file__).parent / "frozen_hash_tags.txt").read_text(encoding="utf-8").split()
OLD_FORMS = re.compile(
    r"PROJECT-SUZKA:R[0-9]+:[A-Z0-9:_-]+|PROJECT-SUZKA:event-journal:v[0-9]+|(?<![A-Za-z-])SUZKA:R[0-9]+:[A-Z0-9:_-]+"
    r"|suzka-working-memory-item-v1|suzka\.r18\.target-facts\.v1")


def _tags_in_tree() -> set[str]:
    found: set[str] = set()
    for path in sorted((ROOT / "hiori").rglob("*.py")):
        found.update(m.group(0) for m in OLD_FORMS.finditer(path.read_text(encoding="utf-8")))
    return found


def test_the_hash_domain_tags_are_exactly_the_frozen_set() -> None:
    assert len(FROZEN) >= 170 and len(set(FROZEN)) == len(FROZEN)
    found = _tags_in_tree()
    assert found == set(FROZEN), (
        f"added: {sorted(found - set(FROZEN))[:5]}, missing: {sorted(set(FROZEN) - found)[:5]}. "
        "A hash-domain tag changed: that changes persisted digests.  See the module docstring.")


def test_no_new_spelling_of_a_frozen_tag_exists_except_the_dual_read_calibration_key() -> None:
    """``PROJECT-HIORI:R..`` appears once by design: the R10 calibration key's accepted NEW spelling (never written)."""

    hits: list[str] = []
    for path in sorted((ROOT / "hiori").rglob("*.py")):
        for m in re.finditer(r"PROJECT-HIORI:(?:R[0-9]+|event-journal)[A-Za-z0-9:_-]*|(?<![A-Za-z-])HIORI:R[0-9]+:", path.read_text(encoding="utf-8")):
            hits.append(f"{path.relative_to(ROOT).as_posix()}:{m.group(0)}")
    assert sorted(hits) == [
        "hiori/cognition/surprisal_calculator.py:PROJECT-HIORI:R10:CALIBRATION-MODEL:V1",
        "hiori/motivation/common.py:PROJECT-HIORI:R10:CALIBRATION-MODEL:V1",
    ]
