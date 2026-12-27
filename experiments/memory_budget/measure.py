"""``python -m experiments.memory_budget.measure reply|train|sum --work DIR``: the peak GPU memory of a reply and of a training job.

Rules: PLAN.md.  Every text is made up here.  Only numbers are kept.  ``--dummy`` runs the same path without a GPU.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

from experiments.r20 import gpu
from experiments.r20.model_config import ModelOverride, cache_dir_name, check_pinned_revision
from experiments.self_line.paths import new_run_dir

HERE = Path(__file__).parent
MODEL_ID = "google/gemma-4-12B-it"
CAP_GIB = 12.5  # of one process, while production is up: memory runs out here and not in production
SPARE_GIB = 1.5  # free memory needed above the cap before a process starts
TALK_CONTEXT = 4000  # the longest conversation counted in the sum; the loss reads the whole of it
TOGETHER_GIB = 21.0  # production and training at the same time; above it the model has to be unloaded first
CONTEXTS = (500, 1000, 2000, 4000, 8000)
LENGTHS = (512, 1024, 1536, 2048)  # tokens of one training example; 2048 is the limit of a job
SHORT_ANSWER = 256
TURNS, TURN_TOKENS = 200, 64
CHILD_SECONDS = 900.0
SENTENCE = "今日は朝から雨で、駅まで歩くのに時間がかかった。"


def out_of_memory(error: BaseException) -> bool:
    """Also when only the message about it failed: PyTorch asks NVML for it, which breaks when the driver versions differ."""

    import torch

    return isinstance(error, torch.cuda.OutOfMemoryError) or (isinstance(error, RuntimeError) and "nvml" in str(error).lower())


def end_only(item: Mapping[str, Any]) -> dict[str, Any]:
    """The same training example, with vocabulary scores from the token before the answer on.  The loss is the same number."""

    labels = item["labels"]
    keep = int(labels.shape[1] - (labels[0] != -100).nonzero()[0, 0]) + 1
    return {**item, "labels": labels[:, -keep:], "logits_to_keep": keep}


def example(count: Callable[[str], int], length: int, answer: int) -> dict[str, str]:
    """A made-up pair of ``length`` tokens, about ``answer`` of them the answer (its end is cut off by the worker)."""

    each = max(1, count(SENTENCE * 20) // 20)
    asked = max(1, (length - answer - 32) // each)
    return {"input": SENTENCE * asked, "output": SENTENCE * (length // each + 2)}


def cells() -> list[dict[str, Any]]:
    """Every length with a short answer, as the worker does it now and with end-only scores; then end-only with a long answer."""

    made = []
    for length in LENGTHS:
        made += [{"length": length, "answer": SHORT_ANSWER, "end_only": short} for short in (False, True)]
        if length // 2 > SHORT_ANSWER:
            made.append({"length": length, "answer": length // 2, "end_only": True})
    return made


def train_once(cell: Mapping[str, Any], revision: str, directory: Path, cap: float) -> dict[str, Any]:
    """In a process of its own: load, two short steps through the real training backend, and the peak."""

    import torch
    from transformers import AutoProcessor

    from hiori.learning import qlora_worker

    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap * gpu.GIB / total))
    if cell["end_only"]:
        qlora_worker._batch = lambda item: {k: v.to("cuda") if hasattr(v, "to") else v for k, v in end_only(item).items()}
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=revision, local_files_only=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    row = example(lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"]), cell["length"], cell["answer"])
    ids = qlora_worker._encode(processor, row, cell["length"])
    found: dict[str, Any] = {"tokens": int(ids["input_ids"].shape[1]), "answer_tokens": int((ids["labels"] != -100).sum())}
    manifest = {
        "hyperparameters": {"max_steps": 2, "max_seq_len": cell["length"], "gradient_accumulation_steps": 2}, "seed": 0,
        "base_model": {"id": MODEL_ID, "revision": revision}, "tokenizer": {"id": MODEL_ID, "revision": revision},
    }
    began = time.perf_counter()
    try:
        made = qlora_worker.QloraBackend().train(manifest, [row, row], [row], directory, lambda: False)
        found.update(first_loss=made.first_loss, last_loss=made.last_loss)
    except Exception as error:  # noqa: BLE001
        if not out_of_memory(error):
            raise
        found["out_of_memory"] = True
    reserved = torch.cuda.memory_reserved()
    outside = max(0, (free - torch.cuda.mem_get_info()[0]) - reserved)  # what PyTorch does not count: the CUDA context, paged state
    return {**found, "seconds": time.perf_counter() - began, "peak_allocated_gib": torch.cuda.max_memory_allocated() / gpu.GIB,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / gpu.GIB, "outside_gib": outside / gpu.GIB}


def train(run_child: Callable[[Mapping[str, Any]], dict[str, Any]], keep: Callable[[dict[str, Any]], None]) -> None:
    """A longer example is not tried once a shorter one of the same kind ran out of memory."""

    full: set[tuple[bool, bool]] = set()
    for cell in cells():
        kind = (cell["end_only"], cell["answer"] == SHORT_ANSWER)
        if kind in full:
            keep({**cell, "skipped": "a shorter one ran out of memory"})
            continue
        found = run_child(cell)
        if found.get("out_of_memory"):
            full.add(kind)
        keep({**cell, **found})


def child(args: argparse.Namespace) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    def run(cell: Mapping[str, Any]) -> dict[str, Any]:
        reading = gpu.check_free(int((args.cap_gib + SPARE_GIB) * gpu.GIB))
        with tempfile.TemporaryDirectory(dir=args.work) as directory:
            done = subprocess.run(
                [sys.executable, "-m", "experiments.memory_budget.measure", "child", "--work", directory, "--model-revision", args.model_revision,
                 "--cap-gib", str(args.cap_gib), "--cell", json.dumps(dict(cell))],
                env={**os.environ, "HF_HOME": str(args.hf_home), "HF_HUB_OFFLINE": "1"}, cwd=HERE.parents[1], timeout=CHILD_SECONDS,
                capture_output=True, text=True, check=False)
            answer = Path(directory) / "found.json"
            if done.returncode != 0 or not answer.exists():
                raise SystemExit(f"stop: the training process ended with {done.returncode}: {done.stderr.strip().splitlines()[-1:]}")
            found: dict[str, Any] = json.loads(answer.read_text(encoding="utf-8"))
        return {**found, "others_gib": (reading.total_bytes - reading.free_bytes) / gpu.GIB}

    return run


def reply(provider: Any, turns: int, keep: Callable[[dict[str, Any]], None]) -> None:
    """The peak of reading, writing and the loss at growing contexts, then many replies in a row."""

    import torch

    def peak(kind: str, size: int, work: Callable[[], Any]) -> None:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        row: dict[str, Any] = {"kind": kind, "context_tokens": size}
        try:
            work()
        except Exception as error:  # noqa: BLE001
            if not out_of_memory(error):
                raise
            row["out_of_memory"] = True
        keep({**row, "seconds": time.perf_counter() - began, "peak_allocated_gib": torch.cuda.max_memory_allocated() / gpu.GIB,
              "peak_reserved_gib": torch.cuda.max_memory_reserved() / gpu.GIB})

    each = provider._tokenize(SENTENCE)["input_ids"].shape[1]
    limit = provider.settings.generation.max_new_tokens
    for size in CONTEXTS:
        text = SENTENCE * (size // each)
        parts = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        new = limit if size == CONTEXTS[-1] else TURN_TOKENS
        peak("reply", size, lambda: _write(provider, parts, new))
        peak("loss_now", size, lambda: provider.calculate_loss(text, SENTENCE))
        peak("loss_end_only", size, lambda: _loss_end_only(provider, text, SENTENCE))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for turn in range(turns):
        size = CONTEXTS[turn % 4]
        began = time.perf_counter()
        _write(provider, [{"role": "user", "content": [{"type": "text", "text": f"{turn}。" + SENTENCE * (size // each)}]}], TURN_TOKENS)
        if (turn + 1) % 20 == 0:
            keep({"kind": "turns", "turn": turn + 1, "seconds": time.perf_counter() - began, "peak_reserved_gib": torch.cuda.max_memory_reserved() / gpu.GIB,
                  "allocated_gib": torch.cuda.memory_allocated() / gpu.GIB})


def _write(provider: Any, parts: list[dict[str, Any]], new: int) -> None:
    provider.model.generate(**provider._move_inputs_to_model_device(provider._chat_inputs(parts)), max_new_tokens=new, min_new_tokens=new, do_sample=False)


def _loss_end_only(provider: Any, context: str, target: str) -> float:
    import torch

    ids = provider._tokenize(context + target)["input_ids"]
    labels = ids.clone()
    labels[:, : provider._tokenize(context)["input_ids"].shape[1]] = -100
    with torch.no_grad():
        return float(provider.model(**provider._move_inputs_to_model_device(
            {k: v for k, v in end_only({"input_ids": ids, "labels": labels}).items() if k != "logits_to_keep"}),
            logits_to_keep=end_only({"input_ids": ids, "labels": labels})["logits_to_keep"]).loss)


def add_up(replies: Sequence[Mapping[str, Any]], trained: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Production's largest moment and each training cell together, against the 21 GiB.

    A part that ran out of memory has no known size, so its sum does not fit.  ``now``: the loss and the training as they are;
    ``end_only``: both with vocabulary scores for the answer only.
    """

    outside = max((t.get("outside_gib", 0.0) for t in trained), default=0.0)

    def talking(loss: str) -> float | None:
        counted = [r for r in replies if r["kind"] == "turns" or (r["kind"] in ("reply", loss) and r["context_tokens"] <= TALK_CONTEXT)]
        if any(r.get("out_of_memory") for r in counted):
            return None
        return float(max(r["peak_reserved_gib"] for r in counted)) + outside

    sides = {"now": talking("loss_now"), "end_only": talking("loss_end_only")}
    rows = []
    for cell in trained:
        talk = sides["end_only" if cell["end_only"] else "now"]
        known = talk is not None and "peak_reserved_gib" in cell and not cell.get("out_of_memory")
        together = talk + cell["peak_reserved_gib"] + cell["outside_gib"] if known and talk is not None else None
        rows.append({"length": cell["length"], "answer": cell["answer"], "end_only": cell["end_only"],
                     "together_gib": None if together is None else round(together, 2), "fits": together is not None and together <= TOGETHER_GIB})

    def needed(short: bool) -> bool:
        kind = [r["fits"] for r in rows if r["end_only"] is short]
        return not (kind and all(kind))

    return {"talking_gib": sides, "rows": rows, "unload_needed_now": needed(False), "unload_needed_with_end_only": needed(True)}


def load_real(args: argparse.Namespace) -> Any:
    revision = check_pinned_revision(ModelOverride(provider="transformers", model_id=MODEL_ID, revision=args.model_revision, hf_home=args.hf_home))
    reading = gpu.check_free(int((args.cap_gib + SPARE_GIB) * gpu.GIB))
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    from hiori.config import load_settings
    from hiori.models.transformers_provider import TransformersProvider

    torch.cuda.set_per_process_memory_fraction(min(1.0, args.cap_gib * gpu.GIB / reading.total_bytes))
    settings = load_settings(HERE.parents[1] / "config.yaml")
    path = str(args.hf_home / "hub" / cache_dir_name(MODEL_ID) / "snapshots" / revision)
    return TransformersProvider(settings.model_copy(update={
        "model": settings.model.model_copy(update={"primary_id": path, "provider": "transformers"}),
        "generation": settings.generation.model_copy(update={"max_new_tokens": 1024})}))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def append(path: Path) -> Callable[[dict[str, Any]], None]:
    def keep(row: dict[str, Any]) -> None:
        with os.fdopen(os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    return keep


def dummy_child(cell: Mapping[str, Any]) -> dict[str, Any]:
    gib = 9.0 + cell["length"] * (0.001 if cell["end_only"] else 0.003)
    return {"out_of_memory": True} if gib > CAP_GIB else {"peak_reserved_gib": gib, "outside_gib": 0.3}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.memory_budget.measure")
    parser.add_argument("command", choices=("reply", "train", "sum", "child"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--model-revision")
    parser.add_argument("--turns", type=int, default=TURNS)
    parser.add_argument("--cap-gib", type=float, default=CAP_GIB, help="above 12.5 only while production is stopped")
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--cell")
    args = parser.parse_args(argv)
    if args.command == "child":
        found = train_once(json.loads(args.cell), args.model_revision, args.work, args.cap_gib)
        (args.work / "found.json").write_text(json.dumps(found), encoding="utf-8")
        return 0
    if args.command == "sum":
        print(json.dumps(add_up(read_jsonl(args.work / "reply.jsonl"), read_jsonl(args.work / "train.jsonl")), indent=1))
        return 0
    if not args.dummy and subprocess.run(["git", "status", "--porcelain"], cwd=HERE, capture_output=True, text=True, check=True).stdout:
        raise SystemExit("refused: the work tree has uncommitted changes")
    if not args.work.exists():
        new_run_dir(args.work)
    out = args.work / f"{args.command}.jsonl"
    if out.exists():
        raise SystemExit("refused: this was measured already")
    keep = append(out)
    if args.command == "train":
        train(dummy_child if args.dummy else child(args), keep)
    elif args.dummy:
        for kind, gib in (("reply", 9.3), ("loss_now", 11.9), ("loss_end_only", 9.4)):
            keep({"kind": kind, "context_tokens": 500, "peak_reserved_gib": gib})
    else:
        reply(load_real(args), args.turns, keep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
