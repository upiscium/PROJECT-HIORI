"""The surprise trial: texts and counting, no model."""

from __future__ import annotations

from typing import Any

from experiments.surprise import again, less, run
from hiori.runtime.session_state import SessionState


def test_the_history_is_written_as_in_production() -> None:
    state = SessionState()
    state.add_turn("あ", "い")
    state.add_turn("う", "え")
    assert run.history(["あ", "い", "う", "え"]) == state.context_text()


def test_every_way_ends_with_the_line_and_scores_only_it() -> None:
    def template(messages: list[dict[str, Any]]) -> str:
        return "".join(f"<{m['role']}>{m['content'][0]['text']}</>" for m in messages)

    for way in run.WAYS:
        before, whole = run.texts(way, ["あ", "い"], "う", template)
        assert whole == before + "う"
    assert run.texts("now", ["あ", "い"], "う", template)[0].endswith("い")
    assert run.texts("joined", ["あ", "い"], "う", template)[0].endswith("い\nUser: ")
    assert run.texts("chat", ["あ", "い"], "う", template)[0].endswith("</><user>")


def test_the_questions_use_the_same_line_twice() -> None:
    made = run.items()
    asked = run.questions(made)
    assert len(made) == 24 and len(asked) == 60
    assert all(len(i["said"]) == 4 for i in made) and len({i["next"] for i in made}) == 24
    assert asked[0][3] == asked[1][3] and asked[0][2] != asked[1][2]


def test_the_mark_is_added_once_or_removed() -> None:
    assert run.with_mark([2, 5], 2, True) == run.with_mark([5], 2, True) == [2, 5]
    assert run.with_mark([2, 5], 2, False) == run.with_mark([5], 2, False) == [5]


def test_both_lines_are_needed() -> None:
    def rows(way: str, odd: float) -> list[dict[str, Any]]:
        return [{"kind": k, "number": n, "way": way, "mark": m, "loss": loss} for m in (True, False)
                for k, count, loss in (("own", 24, 1.0), ("swapped", 24, 2.0), ("odd", 12, odd)) for n in range(count)]

    found = run.judge(rows("now", 0.5) + rows("joined", 3.0) + rows("chat", 0.5))
    assert found["joined"]["tells_apart"] and not found["chat"]["tells_apart"]
    assert found["recommended"] == "joined"


def test_a_first_token_that_joined_the_space_is_scored() -> None:
    assert run.same_start([2, 7, 9], [2, 7, 30, 31]) == 2
    assert run.same_start([2, 7], [2, 7, 30]) == 2


def test_the_second_check_uses_only_fresh_lines() -> None:
    made = again.material()
    assert len(made["items"]) == 36 and len(made["odd"]) == 24 and all(len(i["said"]) == 4 for i in made["items"])
    fresh = [*made["odd"], *(i["next"] for i in made["items"]), *(s for i in made["items"] for s in i["said"][::2])]
    old = {*run.odd_lines(), *(i["next"] for i in run.items()), *(s for i in run.items() for s in i["said"])}
    assert len(set(fresh)) == len(fresh) and not old & set(fresh)
    assert len(again.questions()) == 96


def test_the_second_check_recommends_only_when_both_lines_are_reached() -> None:
    def rows(odd: float) -> list[dict[str, Any]]:
        return [{"kind": k, "number": n, "mark": m, "loss": loss + n / 1000} for m in (False, True)
                for k, count, loss in (("own", 36, 1.0), ("swapped", 36, 2.0), ("odd", 24, odd if m else 3.0)) for n in range(count)]

    assert again.judge(rows(2.0))["recommended"] is True
    assert again.judge(rows(0.5))["recommended"] is False


def test_the_third_check_uses_only_fresh_lines() -> None:
    made, before = less.material(), again.material()
    assert len(made["items"]) == len(made["odd"]) == 36 and len(made["short"]) == 12 and all(len(i["said"]) == 4 for i in made["items"])
    fresh = [*made["odd"], *made["short"], *(i["next"] for i in made["items"]), *(s for i in made["items"] for s in i["said"][::2])]
    old = {*run.odd_lines(), *before["odd"], *(t for i in (*run.items(), *before["items"]) for t in (i["next"], *i["said"]))}
    assert len(set(fresh)) == len(fresh) and not old & set(fresh)
    assert len(less.questions()) == 36 * 3 + 36 * 2 + 12 * 2


def test_what_is_easy_without_the_conversation_is_taken_off() -> None:
    def losses(odd: float) -> dict[tuple[str, int], float]:
        sizes = {"own": 5.0, "swapped": 7.0, "own_alone": 8.0, "odd": odd, "odd_alone": 4.0, "short": 3.0, "short_alone": 4.0}
        return {(k, n): v + n / 1000 for k, v in sizes.items() for n in range(12 if k.startswith("short") else 36)}

    found = less.judge(losses(4.5))  # an easy line: smaller than the fitting one, but the conversation did not help it
    assert found["passed"] and found["odd"] == 36 and found["without_taking_off"]["odd"] == 0 and found["short_above_own_median"] == 12
    assert not less.judge(losses(0.5))["passed"]
