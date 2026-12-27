"""The trial of the response mode: scenes, the blind sheet and the lines.  No real model."""

import json
from pathlib import Path
from typing import Any

import pytest

from experiments.response_mode import run
from hiori.cognition.response_mode import MODES, NUMBERS, ORDERS, ResponseMode

OTHER = {mode: MODES[(MODES.index(mode) + 1) % 4] for mode in MODES}


def row(number: int, liked: ResponseMode, *, one_order_differs: bool = False) -> dict[str, Any]:
    found = [[0.94 if mode is liked else 0.02 for mode in order] for order in ORDERS]
    if one_order_differs:
        found[3] = [0.94 if mode is OTHER[liked] else 0.02 for mode in ORDERS[3]]
    return {"id": number, "readings": found, "reply": "", "asked_seconds": 0.5}


def scored(right: int, now: int, unstable: int = 0) -> dict[str, Any]:
    given = [{"id": n, "mode": MODES[n % 4].value} for n in range(100)]
    rows = [row(n, MODES[n % 4] if n < right else OTHER[MODES[n % 4]], one_order_differs=n < unstable) for n in range(100)]
    judge = {n: (MODES[n % 4] if n < now else OTHER[MODES[n % 4]]).value for n in range(100)}
    return run.score(given, rows, [judge, {n: OTHER[MODES[n % 4]].value for n in range(100)}])  # one judge is enough to count as right


@pytest.mark.parametrize(
    ("given", "verdict"),
    [((80, 70), "pass"), ((80, 71), "hold"), ((79, 60), "hold"), ((85, 81), "stop"), ((85, 80), "hold"), ((80, 60, 8), "pass"), ((80, 60, 9), "hold")],
)
def test_the_lines(given: tuple[int, ...], verdict: str) -> None:
    assert scored(*given)["verdict"] == verdict


def test_the_confirmed_scenes_never_show_the_right_mode() -> None:
    given = run.scenes("practice")
    assert len(given) == 12 and {s["mode"] for s in given} == {m.value for m in MODES}
    for scene in given:
        said = run.messages(scene)
        assert [m["role"] for m in said] == ["system", *["user", "assistant"] * len(scene.get("history", [])), "user"]
        whole = json.dumps(said, ensure_ascii=False)
        assert scene["mode"] not in whole and all(text in whole for text in scene.get("known", [])) and said[-1]["content"].endswith(scene["user"])


def test_a_dummy_goes_through_every_step(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cases = tmp_path / "cases.yaml"
    cases.write_text((run.HERE / "cases.yaml").read_text(encoding="utf-8").replace("part: practice", "part: test"), encoding="utf-8")
    how = ["--work", str(tmp_path / "work"), "--part", "test", "--cases", str(cases), "--dummy"]
    assert run.main(["make", *how]) == 0 and run.main(["make", *how]) == 0  # the second time there is nothing left to do
    assert "12 scenes, 12 replies" in capsys.readouterr().out
    run.main(["show", *how])
    sheet = json.loads((tmp_path / "work/sheet-test.json").read_text(encoding="utf-8"))
    assert set(sheet["rows"][0]) == {"n", "known", "history", "user", "reply"}
    for n in (1, 2):
        (tmp_path / f"work/judge-test-{n}.json").write_text(json.dumps([{"n": r["n"], "mode": "answer"} for r in sheet["rows"]]))
    run.main(["score", *how])
    assert json.loads((tmp_path / "work/decision-test.json").read_text())["now"] == pytest.approx(4 / 12)
    cases.write_text(cases.read_text(encoding="utf-8").replace("寒いね", "暑いね"), encoding="utf-8")
    with pytest.raises(SystemExit, match="other scenes"):
        run.main(["make", *how])


def test_the_delay_is_measured_on_a_model_with_a_window(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from hiori.config import load_settings
    from hiori.models.transformers_provider import TransformersProvider
    from tests.test_response_mode import CONFIG, Letters, tiny_model

    class Words(Letters):
        def __init__(self) -> None:
            super().__init__()
            words = super().tokenizer
            call = lambda text, **_: words(text)  # noqa: E731
            self.tokenizer = type("T", (), {"__call__": lambda _s, text, **_k: call(text), "decode": lambda _s, ids: "a" * len(ids)})()

        def __call__(self, text: str, return_tensors: str) -> Any:
            import torch

            return {"input_ids": torch.tensor([[1, *(ord(c) % 128 for c in text)]])}

    monkeypatch.setattr(run, "CONTEXTS", (50, 100))
    provider = TransformersProvider(load_settings(CONFIG), model=tiny_model(), processor=Words())
    rows = run.delay(SimpleNamespace(**{name: getattr(provider, name) for name in (
        "model", "processor", "_tokenize", "_chat_inputs", "_move_inputs_to_model_device", "answer_probabilities")}))
    assert [r["context_tokens"] > size for r, size in zip(rows, (49, 90), strict=True)] == [True, True] and len(NUMBERS) == 4
