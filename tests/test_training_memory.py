"""The guard before a training run: made-up GPU numbers and fake processes only, no model and no GPU."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from test_training_cli import Cli

from hiori.learning import qlora_worker, training_cli, training_memory as tm
from hiori.learning.qlora_command import training_environment
from hiori.learning.training_job_store import JobState, JobStore

TOTAL = int(23.8 * tm.GIB)


def holding(gib: float) -> tuple[int, int]:
    return TOTAL - int(gib * tm.GIB), TOTAL


def says(value: Any, code: int = 0) -> Any:
    return lambda *_a, **_k: SimpleNamespace(stdout=value if isinstance(value, str) else json.dumps(value), returncode=code)


def test_llama_cpp_leaves_room_and_the_model_inside_the_api_does_not() -> None:
    assert tm.shortage(*holding(0.0)) is None
    assert tm.shortage(*holding(7.86 + 0.3)) is None  # llama.cpp as measured, and the asking process
    reason = tm.shortage(*holding(9.6))  # the API with the model in it
    assert reason is not None and "9.6 GiB" in reason and "21.6 GiB together" in reason and "21.0 GiB" in reason


def test_the_line_itself_fits_and_one_byte_more_does_not() -> None:
    free = TOTAL - (tm.LINE_BYTES - tm.NEED_BYTES)
    assert tm.shortage(free, TOTAL) is None and tm.shortage(free - 1, TOTAL) is not None
    small = 16 * tm.GIB  # a smaller GPU: its own size is the line
    assert tm.shortage(small, small) is None and tm.shortage(small - 5 * tm.GIB, small) is not None


@pytest.mark.parametrize("answer", [
    says("not json"), says(""), says({"cuda": None}), says({"cuda": {"device": None}}), says({"cuda": {"error": "RuntimeError"}}),
    says({"cuda": {"free_bytes": "1", "total_bytes": 2}}), says({"cuda": {"free_bytes": 3, "total_bytes": 2}}), says([]),
])
def test_a_gpu_that_cannot_be_read_is_a_refusal_not_a_guess(answer: Any) -> None:
    assert tm.read_gpu("python", {}, answer) is None
    assert "could not be read" in str(tm.room_check("python", {}, answer)())


def test_a_probe_that_hangs_or_is_missing_is_a_refusal() -> None:
    def hangs(*_a: Any, **_k: Any) -> Any:
        raise subprocess.TimeoutExpired("python", 1)

    assert tm.room_check("python", {}, hangs)() is not None
    assert tm.room_check("/nowhere/python", {})() is not None


def test_the_question_is_asked_in_the_jobs_own_environment() -> None:
    seen: dict[str, Any] = {}

    def run(argv: list[str], **options: Any) -> Any:
        seen.update(argv=argv, **options)
        free, total = holding(8.0)
        return SimpleNamespace(stdout=json.dumps({"cuda": {"free_bytes": free, "total_bytes": total}}))

    assert tm.room_check("py", {"CUDA_VISIBLE_DEVICES": "0"}, run)() is None
    assert seen["argv"] == ["py", "-m", "hiori.learning.qlora_worker", "--check-environment"]
    assert seen["env"] == {"CUDA_VISIBLE_DEVICES": "0"} and seen["timeout"] == tm.PROBE_SECONDS


def test_the_real_probe_answers_and_without_a_gpu_that_means_no() -> None:
    root = Path(__file__).resolve().parents[1]
    environment = training_environment(root, root / "no-cache", extra={"CUDA_VISIBLE_DEVICES": ""})
    assert tm.read_gpu(sys.executable, environment) is None


def queued(tmp_path: Path) -> tuple[Cli, str]:
    c = Cli(tmp_path)
    assert c("request", c.bundle()) == 0
    return c, c.lines[-1].split()[0]


def test_run_refuses_with_the_numbers_starts_nothing_and_leaves_the_job_queued(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    c, job_id = queued(tmp_path)
    monkeypatch.setattr(training_cli, "room_check", lambda *_: tm.room_check("py", {}, says({"cuda": dict(zip(("free_bytes", "total_bytes"), holding(9.6), strict=True))})))
    assert c("run", job_id) == 1
    said = capsys.readouterr().err
    assert "GPU_MEMORY_LOW" in said and "21.6 GiB together" in said and "still QUEUED" in said
    assert JobStore(c.root / "jobs.sqlite3").get(job_id).state is JobState.QUEUED
    assert not (c.root / "jobs" / job_id).exists()  # no process, no directory


def test_with_room_the_job_starts_and_the_workers_own_refusal_is_shown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c, job_id = queued(tmp_path)
    monkeypatch.setattr(training_cli, "room_check", lambda *_: lambda: None)
    assert c("run", job_id, "--cuda-visible-devices", "") == 1  # the real backend, without a GPU
    assert "FAILED" in c.text() and "the worker refused: NO_CUDA" in c.text()


def test_the_fixture_backend_is_not_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c, job_id = queued(tmp_path)
    monkeypatch.setattr(training_cli, "room_check", lambda *_: pytest.fail("the fixture uses no GPU"))
    assert c("run", job_id, "--backend", "fixture", "--cuda-visible-devices", "") == 0


def test_the_worker_asks_again_before_it_loads_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    import transformers

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("manual_seed_all", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda *_: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: holding(9.6))
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *_a, **_k: None)
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", lambda *_a, **_k: pytest.fail("the model was loaded"))
    monkeypatch.setattr(qlora_worker, "_encode_all", lambda _p, rows, *_: (list(rows), 0))
    base = {"id": "org/model", "revision": "a" * 40}
    manifest = {"hyperparameters": {"max_steps": 1}, "seed": 0, "base_model": base, "tokenizer": base}
    with pytest.raises(qlora_worker.WorkerRefusal) as caught:
        qlora_worker.QloraBackend().train(manifest, [{"input": "a", "output": "b"}], [], tmp_path, lambda: False)
    assert caught.value.code == "GPU_MEMORY_LOW"
