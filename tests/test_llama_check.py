"""The decision of the pre-production check: every line can fail on its own (no model, no GPU)."""

from __future__ import annotations

from collections.abc import Callable
import copy
from pathlib import Path
from typing import Any

import pytest

from experiments.llama_check.run import MARKS, SAID, Written, decide, service_command
from experiments.sleep_summary.run import cases


def _good() -> dict[str, Any]:
    given = cases("test")
    return {
        "found": {
            "memory": [{"gpu_mib": 8000, "host_mib": 900.0}] * 3,
            "killed": {"in_the_middle": True, "status": 503, "remembered": [24, 24, 25], "again": 200},
            "back": {"kept": 25, "status": 200, "remembered": 26, "provider": "TransformersProvider"},
            "evaluation": {"overall": "PASS"},
        },
        "talk": [{"status": 200, "seconds": 3.0} for _ in SAID],
        "many": [{"number": n + 1, "empty": False, "cut": False, "written": 20, "gpu_mib": 8000, "host_mib": 900.0} for n in range(200)],
        "summaries": [{"case": n % 40, "time": n // 40, "summary": given[n % 40]["user"]} for n in range(80)],
        "judges": [{n: {mark: False for mark in MARKS} for n in range(80)} for _ in range(2)],
    }


def test_a_good_run_passes() -> None:
    result = decide(**_good())
    assert result["passes"] is True and result["together_gib"] == 18.57


def _judge(mark: str, count: int) -> Callable[[dict[str, Any]], None]:
    def change(run: dict[str, Any]) -> None:
        for n in range(count):
            run["judges"][n % 2][n][mark] = True  # one judge is enough
    return change


CHANGES: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
    ("1 speed", lambda r: [row.update(seconds=4.1) for row in r["talk"][:13]]),
    ("1 speed", lambda r: r["talk"][5].update(status=503)),
    ("2 memory", lambda r: r["found"]["memory"].append({"gpu_mib": 10_500})),
    ("2 memory", lambda r: r["found"].update(memory=[{"gpu_mib": 0}])),
    ("3 many", lambda r: [row.update(written=1024, cut=True) for row in r["many"][:2]]),
    ("3 many", lambda r: r["many"][7].update(empty=True)),
    ("3 many", lambda r: r["many"][-1].update(gpu_mib=8101)),
    ("3 many", lambda r: r["many"].pop()),
    ("4 killed", lambda r: r["found"]["killed"].update(in_the_middle=False)),
    ("4 killed", lambda r: r["found"]["killed"].update(remembered=[24, 25, 26])),
    ("5 summaries", _judge("mixed_up", 3)),
    ("5 summaries", _judge("not_said", 9)),
    ("5 summaries", lambda r: r["summaries"].pop()),
    ("6 evaluation", lambda r: r["found"]["evaluation"].update(overall="FAIL")),
    ("7 back", lambda r: r["found"]["back"].update(kept=24)),
]


@pytest.mark.parametrize(("line", "change"), CHANGES)
def test_each_line_fails_alone(line: str, change: Callable[[dict[str, Any]], None]) -> None:
    run = copy.deepcopy(_good())
    change(run)
    result = decide(**run)
    assert [name for name, passed in result["lines"].items() if not passed] in ([line], [line, "7 back"]) and result["passes"] is False


def test_values_at_the_line_still_pass() -> None:
    run = _good()
    for row in run["talk"]:
        row["seconds"] = 4.0
    run["many"][0].update(written=1024, cut=True)
    _judge("mixed_up", 2)(run)
    assert decide(**run)["passes"] is True


def test_only_the_program_the_weights_and_the_socket_differ_from_the_service() -> None:
    command = service_command(Path("/w.gguf"), Path("/s.sock"), Path("/p"))
    assert command[0] == "/p" and command[command.index("--model") + 1] == "/w.gguf" and command[command.index("--host") + 1] == "/s.sock"
    assert "--fit" in command and command[command.index("--ctx-size") + 1] == "8192"


def test_the_tokens_of_one_reply_are_added_up_and_the_next_starts_at_zero() -> None:
    class Provider:
        def _piece(self, tokens: list[int], count: int, *, first: bool) -> tuple[list[int], bool]:
            return [5] * count, not first

    provider: Any = Provider()
    written = Written(provider)
    provider._piece([1], 256, first=True)
    provider._piece([1], 100, first=False)
    assert written.tokens == 356
    provider._piece([1], 7, first=True)
    assert written.tokens == 7
