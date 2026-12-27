"""``python -m experiments.speed.bench --work DIR``: where one chat turn spends its time, and what would shorten it.

Rules: PLAN.md.  Without ``--hf-home`` nothing real is loaded and only the parts that need no model can be used (tests).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from contextlib import contextmanager
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from typing import Any

import yaml  # type: ignore[import-untyped]

from experiments.memory_retrieval.runner import _wait_until_indexed, apply_overrides
from experiments.r20 import gpu
from experiments.r20.factory import Profile, create_subject
from experiments.r20.model_config import ModelOverride, cache_dir_name, check_pinned_revision
from experiments.r20.tier1 import T1Runtime
from experiments.self_line.paths import new_run_dir
from hiori.learning.episode_selection import is_broken_text

HERE = Path(__file__).parent
MODEL_ID = "google/gemma-4-12B-it"
LIMIT, MINUTES, CAP_GIB = 200, 60.0, 12.5
INPUTS, SHORT, LONG = 12, 256, 1024
CONTEXTS = (500, 1000, 2000, 4000, 8000)
FASTER, SAME_MISSING, MORE_GIB, LOSS_GAP = 1.3, 2, 1.5, 0.01
PROFILE = Profile("SPEED", r15=False, driver=False, self_goal=False, r18=False, r19=False, plan_hold_receipts=False)
PRODUCTION: dict[str, Any] = {  # as production runs since 2026-12-24
    "prompt_composition.mode": "chat_roles_split", "prompt_composition.history_window": 20, "memory_index.enabled": True,
    "prompt_composition.evidence_selection": "turn_hits", "prompt_composition.quoted_text": "plain_json",
    "working_memory.projection_max_bytes": 4096,
}
SAID = (
    "おはよう。今日は少し寒いね。", "朝ごはんにおにぎりを作ったよ。", "駅前の新しいパン屋、もう行った人がいるらしい。", "洗濯物を外に干しても乾くかな。",
    "昨日の夜、長い夢を見た。", "本棚の整理を始めたら、昔の写真が出てきた。", "写真を整理するよい方法はあるかな。", "昼は何を食べようか迷ってる。",
    "カレーを二日続けて食べるのはありだと思う？", "散歩の途中で大きな犬に会ったよ。", "犬と猫、飼うならどっちが楽なんだろう。", "雨が降ってきた。",
    "傘を会社に忘れてきちゃった。", "最近、早起きが続いてる。", "早起きを続けるこつを三つ教えて。", "友達が来週遊びに来る。",
    "部屋を片付ける順番を考えたい。", "掃除機が壊れたかもしれない。音が大きい。", "修理と買い替え、どう決めたらいい？", "夕方になると目が疲れる。",
    "湯船に浸かる時間はどのくらいがいいかな。", "今日話したこと、何か覚えてる？", "明日は早く出かけるよ。", "おやすみ。",
)


class Stop(Exception):
    """A rule of PLAN.md ends the run here."""


class Clocked:
    """The time of the first new token and of the end.  Used as a streamer: the first ``put`` is the prompt."""

    def __init__(self, wait: Callable[[], None]) -> None:
        self._wait = wait
        self.puts = 0
        self.first = self.last = 0.0
        self.began = time.perf_counter()

    def put(self, _value: Any) -> None:
        self.puts += 1
        if self.puts == 2:
            self._wait()
            self.first = time.perf_counter()

    def end(self) -> None:
        self._wait()
        self.last = time.perf_counter()


class Bench:
    """The pinned model with a clock on it.  Every generation is counted, over all parts."""

    def __init__(self, provider: Any, assistant: Any | None) -> None:
        import torch

        self.torch, self.provider, self.assistant = torch, provider, assistant
        self.assistant_gib = 0.0
        self.generations = 0
        self.began = time.monotonic()
        self.seen: list[list[dict[str, str]]] = []
        self.turn: dict[str, Any] = {}

    def check(self) -> None:
        if self.generations >= LIMIT:
            raise Stop(f"the limit of {LIMIT} generations")
        if time.monotonic() - self.began > 60 * MINUTES:
            raise Stop(f"the limit of {MINUTES:g} minutes")

    def make(self, messages: list[dict[str, str]], method: str, limit: int, seed: int | None) -> dict[str, Any]:
        self.check()
        self.generations += 1
        torch, model = self.torch, self.provider.model
        how: dict[str, Any] = {"do_sample": False} if seed is None else {"do_sample": True, "temperature": 0.7, "top_p": 0.95}
        if method == "lookup":
            how["prompt_lookup_num_tokens"] = 3
        elif method == "assistant":
            how["assistant_model"] = self.assistant
        inputs = self.provider._chat_inputs([{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages])
        inputs = self.provider._move_inputs_to_model_device(inputs)
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(0 if seed is None else seed)
        torch.cuda.synchronize()
        clock = Clocked(torch.cuda.synchronize)
        made = model.generate(**inputs, max_new_tokens=limit, streamer=clock, **how)
        size = int(inputs["input_ids"].shape[-1])
        new = made[0][size:]
        count = int(new.shape[-1])
        after = clock.last - clock.first
        return {
            "method": method, "seed": seed, "input_tokens": size, "tokens": count, "first_seconds": clock.first - clock.began,
            "seconds": clock.last - clock.began, "per_second": count / (clock.last - clock.began),
            "per_second_after_first": (count - 1) / after if count > 1 and after > 0 else None,
            "peak_gib": torch.cuda.max_memory_allocated() / gpu.GIB, "ids": new.tolist(),
            "text": self.provider._decode_generated(new, chat=True),
        }

    # what the app calls (part A)

    last_generation_truncated = False

    def __getattr__(self, name: str) -> Any:
        if name == "release":  # the app must not drop the model
            raise AttributeError(name)
        return getattr(self.provider, name)

    def generate(self, prompt: str) -> str:
        raise Stop("a chat used another prompt form than production")

    generate_chat = generate

    def generate_messages(self, messages: list[dict[str, str]]) -> str:
        self.seen.append([dict(m) for m in messages])
        found = self.make(messages, "now", LONG, seed=self.generations)
        self.turn["generation"] = {k: v for k, v in found.items() if k != "ids"}
        return str(found["text"])

    def calculate_loss(self, context_text: str, target_text: str) -> float:
        began = time.perf_counter()
        try:
            return float(self.provider.calculate_loss(context_text, target_text))
        finally:
            self.torch.cuda.synchronize()
            self.turn["loss"] = {"seconds": time.perf_counter() - began, "context_chars": len(context_text)}


def loss_of_the_end(provider: Any, context_text: str, target_text: str) -> float:
    """``calculate_loss`` with the vocabulary scores of the target's positions only."""

    import torch

    full = provider._move_inputs_to_model_device(provider._tokenize(context_text + target_text))
    start = provider._tokenize(context_text)["input_ids"].shape[1] if context_text else 0
    ids = full["input_ids"]
    keep = ids.shape[1] - max(start, 1) + 1  # the position before the first target token predicts it
    with torch.no_grad():
        logits = provider.model(**full, logits_to_keep=keep).logits[0, :-1].float()
    return float(torch.nn.functional.cross_entropy(logits, ids[0, -logits.shape[0]:].to(logits.device)))


@contextmanager
def app(base: Path, model: Any) -> Any:
    subject = create_subject(PROFILE, base=base, deterministic=False, config_overrides={"prompt_composition.mode": "chat_roles_split"})
    raw = yaml.safe_load(subject.config_path.read_text(encoding="utf-8"))
    apply_overrides(raw, PRODUCTION)
    subject.config_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    runtime = T1Runtime(subject, model, executor=False, scheduler=False)
    runtime.start()
    try:
        yield runtime
    finally:
        runtime.stop()


def part_a(bench: Any, base: Path, said: Sequence[str] = SAID) -> list[dict[str, Any]]:
    rows = []
    with app(base, bench) as runtime:
        for text in said:
            _wait_until_indexed(runtime.state.memory_system)
            bench.turn = {}
            began = time.perf_counter()
            answer = runtime.client.post("/api/chat", json={"message": text, "client_session_id": "speed"})
            total = time.perf_counter() - began
            if answer.status_code != 200:
                raise Stop(f"the app answered {answer.status_code}")
            made, loss = bench.turn["generation"], bench.turn.get("loss", {"seconds": 0.0, "context_chars": 0})
            rows.append({"total": total, "loss": loss, "generation": made, "rest": total - made["seconds"] - loss["seconds"]})
    return rows


def part_b(bench: Bench, inputs: Sequence[list[dict[str, str]]], keep: Callable[[dict[str, Any]], None]) -> None:
    methods = ["now", "lookup", *(["assistant"] if bench.assistant is not None else [])]
    for number, messages in enumerate(inputs):
        turned = methods[number % len(methods):] + methods[: number % len(methods)]
        for method in turned:
            keep({"input": number, "kind": "greedy", **bench.make(messages, method, SHORT, None)})
        keep({"input": number, "kind": "greedy_again", **bench.make(messages, "now", SHORT, None)})
        for seed in (1, 2):
            for method in turned:
                keep({"input": number, "kind": "sampled", **bench.make(messages, method, LONG, seed)})


def part_c(bench: Bench) -> list[dict[str, Any]]:
    torch, provider = bench.torch, bench.provider
    line = "User: 今日は寒いね。\nAssistant: そうですね。温かい飲み物がほしくなります。\n"
    each = provider._tokenize(line)["input_ids"].shape[1]
    ways: dict[str, Callable[[str, str], float]] = {
        "now": provider.calculate_loss, "end_only": lambda context, target: loss_of_the_end(provider, context, target)}
    for warm in ways.values():
        warm(line, "はい。")
    rows = []
    for size in CONTEXTS:
        row: dict[str, Any] = {"context_tokens": size}
        for name, way in ways.items():
            bench.check()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            began = time.perf_counter()
            try:
                value: float | None = way(line * (size // each), "明日は早く出かけるよ。")
            except torch.cuda.OutOfMemoryError:
                value = None
            row[name] = {"value": value, "seconds": time.perf_counter() - began, "peak_gib": torch.cuda.max_memory_allocated() / gpu.GIB}
        rows.append(row)
    torch.cuda.empty_cache()
    return rows


def common_prefix(left: Sequence[int], right: Sequence[int]) -> int:
    for number, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return number
    return min(len(left), len(right))


def part_d(bench: Bench) -> list[dict[str, int]]:
    ids = [bench.provider._chat_inputs([{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages])
           ["input_ids"][0].tolist() for messages in bench.seen]
    return [{"tokens": len(b), "same_as_before": common_prefix(a, b)} for a, b in zip(ids, ids[1:], strict=False)]


def judge_b(rows: Sequence[dict[str, Any]], assistant_gib: float = 0.0) -> dict[str, Any]:
    """``assistant_gib``: the weights of the small model.  They are loaded all the time, so the peak of "now" holds them too."""

    def of(kind: str, method: str) -> dict[tuple[int, Any], dict[str, Any]]:
        return {(r["input"], r["seed"]): r for r in rows if r["kind"] == kind and r["method"] == method}

    now, greedy, again = of("sampled", "now"), of("greedy", "now"), of("greedy_again", "now")
    same_now = sum(greedy[k]["ids"] == again[k]["ids"] for k in greedy)
    broken_now = sum(is_broken_text(r["text"]) for r in now.values())
    found: dict[str, Any] = {"now": {
        "same": same_now, "broken": broken_now, "per_second": statistics.median(r["per_second"] for r in now.values()),
        "first_seconds": statistics.median(r["first_seconds"] for r in now.values()), "peak_gib": max(r["peak_gib"] for r in now.values())}}
    for method in sorted({r["method"] for r in rows} - {"now"}):
        mine, short = of("sampled", method), of("greedy", method)
        ratios = [statistics.fmean(mine[i, s]["per_second"] for s in (1, 2)) / statistics.fmean(now[i, s]["per_second"] for s in (1, 2))
                  for i in sorted({i for i, _ in mine})]
        one = {
            "ratio": statistics.median(ratios), "lowest_ratio": min(ratios), "same": sum(greedy[k]["ids"] == short[k]["ids"] for k in greedy),
            "broken": sum(is_broken_text(r["text"]) for r in mine.values()), "more_gib": max(r["peak_gib"] for r in mine.values()) - found["now"]["peak_gib"]
            + (assistant_gib if method == "assistant" else 0.0),
            "tokens": [statistics.median(r["tokens"] for r in each.values()) for each in (now, mine)],
        }
        one["usable"] = (one["ratio"] >= FASTER and one["same"] >= same_now - SAME_MISSING and one["broken"] <= broken_now
                         and one["more_gib"] <= MORE_GIB)
        found[method] = one
    return found


def judge_c(rows: Sequence[dict[str, Any]]) -> bool:
    pairs = [(r["now"]["value"], r["end_only"]["value"]) for r in rows if r["now"]["value"] is not None and r["end_only"]["value"] is not None]
    return bool(pairs) and all(abs(a - b) <= LOSS_GAP for a, b in pairs)


def write_new(path: Path, value: Any) -> None:
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=1) + "\n")


def load(where: ModelOverride, assistant_dir: Path | None) -> Bench:
    revision = check_pinned_revision(where)
    reading = gpu.check_free()
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    from hiori.config import load_settings
    from hiori.models.transformers_provider import TransformersProvider

    torch.cuda.set_per_process_memory_fraction(CAP_GIB * gpu.GIB / reading.total_bytes)
    assert where.hf_home is not None
    settings = load_settings(HERE.parents[1] / "config.yaml")
    path = str(where.hf_home / "hub" / cache_dir_name(MODEL_ID) / "snapshots" / revision)
    settings = settings.model_copy(update={"model": settings.model.model_copy(update={"primary_id": path, "provider": "transformers"})})
    assistant = None
    if assistant_dir is not None:
        from transformers import AutoModelForCausalLM

        assistant = AutoModelForCausalLM.from_pretrained(str(assistant_dir), dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)
    weights = torch.cuda.memory_allocated() / gpu.GIB
    bench = Bench(TransformersProvider(settings), assistant)
    bench.assistant_gib = weights
    return bench


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.speed.bench")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--hf-home", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--assistant", type=Path, help="the directory of the small model, if it was installed")
    args = parser.parse_args(argv)
    if subprocess.run(["git", "status", "--porcelain"], cwd=HERE, capture_output=True, text=True, check=True).stdout:
        raise SystemExit("refused: the work tree has uncommitted changes")
    work = new_run_dir(args.work)
    bench = load(ModelOverride(provider="transformers", model_id=MODEL_ID, revision=args.model_revision, hf_home=args.hf_home), args.assistant)
    rows: list[dict[str, Any]] = []
    done: dict[str, Any] = {"stop": None}
    try:
        done["a"] = part_a(bench, work / "app")
        done["d"] = part_d(bench)
        done["c"] = part_c(bench)
        step = max(1, len(bench.seen) // INPUTS)
        part_b(bench, bench.seen[step - 1 :: step][:INPUTS], rows.append)
        done["judged"] = {"b": judge_b(rows, bench.assistant_gib), "c": judge_c(done["c"])}
    except Exception as error:  # noqa: BLE001  what was measured before a stop is kept
        done["stop"] = f"{type(error).__name__}: {error}"
    done.update(b=rows, generations=bench.generations, minutes=(time.monotonic() - bench.began) / 60)
    write_new(work / "report.json", done)
    print(f"stop: {done['stop']}, {done['generations']} generations, {done['minutes']:.1f} minutes")
    return 0 if done["stop"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
