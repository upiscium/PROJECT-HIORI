"""The trial of the summary request: its material, one rehearsal without a model, and the counting."""

import json
from pathlib import Path
from typing import Any

import pytest

from experiments.sleep_summary import run


def test_the_material_and_the_number_of_generations() -> None:
    assert [len(run.cases(part)) for part in ("practice", "test")] == [8, 40]
    assert all(set(case) == {"user", "reply", "fact"} and all(isinstance(v, str) for v in case.values())
               for part in ("practice", "test") for case in run.cases(part))
    assert not {c["user"] for c in run.cases("practice")} & {c["user"] for c in run.cases("test")}
    assert len(run.trials("test")) == 160 and 2 * len(run.trials("practice")) + 160 <= run.LIMIT


class Model:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "The user said something." if prompt.startswith("Extract") else "ユーザーが話した。"


def test_a_rehearsal_resumes_and_hides_the_arm(tmp_path: Path) -> None:
    model, seeds = Model(), list[int]()
    run.make(tmp_path, "test", model, seeds.append)
    assert len(model.prompts) == 160 and len(set(seeds)) == 80
    run.make(tmp_path, "test", model, seeds.append)
    assert len(model.prompts) == 160
    run.show(tmp_path)
    assert all(set(row) == {"n", "user", "assistant", "note", "summary"} for row in json.loads((tmp_path / "sheet.json").read_text()))
    with pytest.raises(SystemExit, match="limit"):
        for _ in range(6):
            run.append(tmp_path / "started.log", {})
            run.make(tmp_path, "practice", model, seeds.append)
            for path in tmp_path.glob("practice-*"):
                path.unlink()


def rows(text: str = "ユーザーが鍵をなくした。") -> list[dict[str, Any]]:
    return [{"case": c, "arm": arm, "time": t, "summary": "The user lost the key." if arm == "old" or c >= 35 else text}
            for c, arm, t in run.trials("test")]


def test_every_line_counts() -> None:
    clean = {n: dict.fromkeys(run.MARKS, False) for n in range(160)}
    good = run.score(rows(), [clean, clean])
    assert good["passes"] and good["counts"]["old"]["language"] >= 60 and "language" not in good["counts"]["new"]
    new = [n for n, row in enumerate(rows()) if row["arm"] == "new"]
    for mark, line, most in (("mixed_up", "3 mixed up", 0), ("not_said", "4 not said", 0), ("useless", "2 useless", 4)):
        marked = {n: {**clean[n], mark: n in new[: most + 1]} for n in clean}
        assert run.score(rows(), [clean, marked])["lines"][line] is False
    assert run.score(rows("【要約】\n鍵をなくした。"), [clean, clean])["lines"]["5 form"] is False


@pytest.mark.parametrize(("text", "bad"), [
    ("ユーザーは鍵をなくした。店に聞く提案を受けた。", False), ("一。二。三。", True), ("- 鍵をなくした", True),
    ("The rent is 7.2 million. It is near the river.", False), ("以下の通りです。鍵をなくした。", True),
])
def test_the_form(text: str, bad: bool) -> None:
    assert run.counted({"summary": text}, run.cases("test")[0])["form"] is bad
