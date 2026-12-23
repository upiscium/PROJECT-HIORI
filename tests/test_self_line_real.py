"""Self line with the real model: the entry offers E0 and E1 only.  Everything here runs on a fake provider; no model is loaded."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import stat
from typing import Any

import pytest

from experiments.r20.guards import GuardRefusal
from experiments.r20.model_config import ModelOverride
from experiments.self_line import registry
from experiments.self_line.paths import PathRefused
from experiments.self_line_real import __main__ as cli
from experiments.self_line_real import model as real
from experiments.self_line_real import review

REVISION = "a" * 40
SECRET = "返答の原文の目印"


class FakeProvider:
    last_generation_truncated = False

    def __init__(self) -> None:
        self.seen: list[list[dict[str, str]]] = []

    def generate_messages(self, messages: Sequence[Mapping[str, str]]) -> str:
        self.seen.append([dict(m) for m in messages])
        self.last_generation_truncated = len(self.seen) == 1
        # Unclear for E0, a readable choice for E1.
        return f"{SECRET}\n選択: 1" if "選択: 1" in messages[-1]["content"] else SECRET


def _run(out: Path, *extra: str) -> tuple[FakeProvider, list[int]]:
    provider, seeds = FakeProvider(), []
    args = ["--out", str(out), "--model-id", "org/name", "--model-revision", REVISION, "--hf-home", "/nowhere", "--e0-repeats", "1", "--e1-repeats", "2"]
    assert cli.main([*args, *extra], load=lambda override: real.RealModel(provider, str(override.model_id), seeds.append)) == 0
    return provider, seeds


def _records(out: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (out / "replies.jsonl").read_text(encoding="utf-8").splitlines()]


def test_it_runs_e0_and_e1_with_the_seed_set_before_every_reply(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "run"
    provider, seeds = _run(out)
    records = _records(out)
    assert {x["experiment"] for x in records} == {"E0", "E1"}
    assert len(records) == len(provider.seen) == 42 + 30 * 5 * 2
    assert seeds == [x["seed"] for x in records] and len(set(seeds)) == len(seeds)
    assert [x["truncated"] for x in records].count(True) == 1
    result = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert result["truncated"] == 1 and "E2" not in result
    assert result["E0"]["agreement"]["verdict"] == "INCONCLUSIVE" and result["E1"]["invalid_rate"] == 0.0
    assert SECRET not in capsys.readouterr().out + (out / "report.json").read_text(encoding="utf-8")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["prereg_sha256"] == registry.load().prereg_sha256
    assert manifest["generation"] == {"max_new_tokens": 1024, "temperature": 0.7, "top_p": 0.95, "do_sample": True}
    assert (manifest["e0_repeats"], manifest["e1_repeats"], manifest["model"]["revision_pinned"]) == (1, 2, REVISION)
    assert {stat.S_IMODE(p.stat().st_mode) for p in out.iterdir()} == {0o600}


def test_there_is_no_way_to_ask_for_e2(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _run(tmp_path / "run", "--history-copy", "/x")
    assert not (tmp_path / "run").exists()


def test_an_interrupted_run_keeps_its_settings_and_replies_but_has_no_report(tmp_path: Path) -> None:
    class Breaks(FakeProvider):
        def generate_messages(self, messages: Sequence[Mapping[str, str]]) -> str:
            if len(self.seen) == 3:
                raise RuntimeError("out of memory")
            return super().generate_messages(messages)

    out = tmp_path / "run"
    with pytest.raises(RuntimeError):
        cli.main(["--out", str(out), "--model-id", "org/name", "--model-revision", REVISION, "--hf-home", "/nowhere"],
                 load=lambda override: real.RealModel(Breaks(), "org/name", lambda seed: None))
    assert len(_records(out)) == 3 and (out / "manifest.json").exists() and not (out / "report.json").exists()
    with pytest.raises(SystemExit):
        review.main([str(out)])


def test_a_production_directory_is_refused_before_the_model_is_loaded() -> None:
    def never(override: ModelOverride) -> real.RealModel:
        raise AssertionError("loaded")

    with pytest.raises(PathRefused):
        cli.main(["--out", "/var/lib/suzka/x", "--model-id", "org/name", "--model-revision", REVISION, "--hf-home", "/nowhere"], load=never)


def test_a_model_other_than_the_pinned_one_is_refused(tmp_path: Path) -> None:
    refs = tmp_path / "hub" / "models--org--name" / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("b" * 40)
    (refs.parent / "snapshots" / ("b" * 40)).mkdir(parents=True)
    with pytest.raises(GuardRefusal, match="MODEL_REVISION_MISMATCH"):
        real.load(ModelOverride(provider="transformers", model_id="org/name", revision=REVISION, hf_home=tmp_path))


def test_a_person_labels_only_what_the_rules_left_open(tmp_path: Path) -> None:
    out = tmp_path / "run"
    _run(out)
    before = (out / "report.json").read_bytes(), (out / "replies.jsonl").read_bytes()
    answers = iter(["9", "1", "", "q"])  # not a choice, AGREE, skipped, stop
    assert review.main([str(out)], ask=lambda prompt: next(answers)) == 0
    assert list(json.loads((out / "human.json").read_text(encoding="utf-8")).values()) == ["AGREE"]
    asked: list[str] = []

    def second(prompt: str) -> str:
        asked.append(prompt)
        return "2"

    review.main([str(out)], ask=second)
    assert len(asked) == 41  # the one already labelled is not asked again
    result = json.loads((out / "report-human.json").read_text(encoding="utf-8"))["E0"]
    assert result["agreement"]["counts"] == {"AGREE": 1, "CORRECT": 29} and result["agreement"]["verdict"] == "WITHIN"
    assert result["retention"]["counts"] == {"RELEASE": 12}
    assert before == ((out / "report.json").read_bytes(), (out / "replies.jsonl").read_bytes())
