"""The unnamed comparison of two engines' replies: no model."""

from __future__ import annotations

import json
from typing import Any

import pytest

from experiments.response_mode import run, side

FINE = {"empty": 0, "cut": 0, "repeats": 0, "strange": 0}


@pytest.mark.parametrize(("reply", "found"), [
    ("コーヒー☕、いいね！(笑)\n「OK」です〜。１２３ﾃｽﾄ café 々〆ヶ", False), ("それは좋다ね", True), ("это だね", True), ("こわれた�", True), ("<|channel>考え", True)])
def test_strange_letters(reply: str, found: bool) -> None:
    assert side.strange(reply) is found


def world() -> list[dict[str, Any]]:
    return [{"id": n, "group": run.HARD if n % 2 else run.BASIC, "split": run.SCORED, "when": "", "context": [], "history": [], "memory": [],
             "utterance": f"話{n}", "kind": "種類の印", "label": "答える"} for n in range(60)]


def test_the_choice_leaves_out_what_was_seen_and_the_screen_has_no_names() -> None:
    before = list(range(20))
    pairs = side.chosen(world(), before)
    assert pairs == side.chosen(world(), before) and not {s["id"] for s, _ in pairs} & set(before)
    assert [sum(s["group"] == g for s, _ in pairs) for g in (run.BASIC, run.HARD)] == [10, 10] and {a for _, a in pairs} == {"now", "llama"}
    screen = side.shown(pairs, {of: {n: f"{of}{n}" for n in range(60)} for of in ("now", "llama")})
    assert all(row["a"].startswith(a) and not row["b"].startswith(a) for row, (_, a) in zip(screen, pairs, strict=True))
    plain = json.dumps([{k: v for k, v in row.items() if k not in "ab"} for row in screen], ensure_ascii=False)
    assert "now" not in plain and "llama" not in plain and "種類の印" not in plain and "答える" not in plain


@pytest.mark.parametrize(("now", "llama", "more", "verdict"), [
    (12, 8, 0, "no_large_difference_seen"), (12, 7, 0, "drop_llama"), (0, 20, 5, "no_large_difference_seen"), (0, 20, 6, "drop_llama")])
def test_the_lines(now: int, llama: int, more: int, verdict: str) -> None:
    key = ["now", "llama"] * 10
    wanted = ["now"] * now + ["llama"] * llama + ["same"] * (20 - now - llama)
    answers = ["S" if w == "same" else "A" if w == a else "B" for w, a in zip(wanted, key, strict=True)]
    found = side.judge(key, answers, FINE, {**FINE, "strange": more})
    assert found["preferred"] == {"now": now, "llama": llama, "same": 20 - now - llama} and found["verdict"] == verdict


def test_both_sides_are_shown_as_the_app_would_show_them() -> None:
    pairs = side.chosen(world(), [])
    screen = side.shown(pairs, {"now": {n: "<think>内緒</think>返事" for n in range(60)}, "llama": {n: "</think>返事" for n in range(60)}})
    assert {row[k] for row in screen for k in "ab"} == {"返事"}
