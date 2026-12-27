"""``python -m experiments.speed.engine inputs|now|compiled|judge|base|judge-llama --work DIR``: does compiling the step per token make replies faster?

Rules: ENGINE_PLAN.md.  ``inputs`` and ``judge`` need no model.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any

from experiments.r20 import gpu
from experiments.r20.model_config import ModelOverride
from experiments.self_line.paths import new_run_dir
from experiments.speed import bench

SCENES, REPLY_TOKENS, FORCED_TOKENS, CACHE_TOKENS = 12, 1024, 256, 8192
FAST, AGREE, AGREE_GAP, MORE_GIB, BUILD_SECONDS = 40.0, 0.99, 0.01, 1.0, 300.0
MODES = ("reduce-overhead", "default")
Messages = list[dict[str, str]]


class Recorder:
    """Takes the place of the model in the app: keeps what the model would have been given."""

    last_generation_truncated = False

    def __init__(self) -> None:
        self.seen: list[Messages] = []
        self.turn: dict[str, Any] = {}

    def generate(self, prompt: str) -> str:
        raise bench.Stop("a chat used another prompt form than production")

    generate_chat = generate

    def generate_messages(self, messages: Messages) -> str:
        self.seen.append([dict(m) for m in messages])
        self.turn["generation"] = {"seconds": 0.0}
        return "そうなんですね。" + "どんな様子だったか、もう少し聞かせてもらえるとうれしいです。" * 2

    def calculate_loss(self, _context_text: str, _target_text: str) -> float:
        return 3.0


def practice() -> list[Messages]:
    """Short texts of made-up lines: one stays below the 1,024 window, one crosses it while the reply is written."""

    line = "今日は朝から雨で、駅まで歩くのに時間がかかった。"
    return [[{"role": "user", "content": line * n + "\nこの日のことを、少し長めに話してください。"}] for n in (8, 55)]


def forced(reference: Sequence[int], first: list[int], gap: list[float]) -> Any:
    """Makes ``generate`` write ``reference``, and keeps what it would have chosen at each position."""

    def process(ids: Any, scores: Any) -> Any:
        at = len(first)
        top = scores[0].float().topk(2)
        first.append(int(top.indices[0]))
        gap.append(float(top.values[0] - top.values[1]))
        made = scores.new_full(scores.shape, float("-inf"))
        made[0, reference[at]] = 0.0
        return made

    return process


class Ticks:
    """The time of every token."""

    def __init__(self) -> None:
        self.at: list[float] = []

    def put(self, _value: Any) -> None:
        self.at.append(time.perf_counter())

    def end(self) -> None:
        pass


class Engine:
    def __init__(self, provider: Any, mode: str | None) -> None:
        import torch

        self.torch, self.provider, self.mode = torch, provider, mode
        self.cache: Any = None

    def builds(self) -> int:
        from torch._dynamo.utils import counters

        return int(counters["stats"].get("unique_graphs", 0))

    def _how(self) -> dict[str, Any]:
        if self.mode is None:
            return {}
        from transformers import CompileConfig, StaticCache

        if self.cache is None:
            model = self.provider.model
            type(model.hf_quantizer).is_compileable = True  # the library does not try it with bitsandbytes by itself
            self.cache = StaticCache(config=model.config.get_text_config(decoder=True), max_cache_len=CACHE_TOKENS)
        self.cache.reset()  # one cache for every reply: a new one would be recorded again
        if self.mode == "static":  # the same cache without compiling: which part changes an answer?
            return {"past_key_values": self.cache, "disable_compile": True}
        return {"past_key_values": self.cache, "compile_config": CompileConfig(mode=self.mode)}

    def write(self, messages: Messages, limit: int, seed: int | None = None, reference: Sequence[int] | None = None) -> dict[str, Any]:
        torch, model = self.torch, self.provider.model
        inputs = self.provider._move_inputs_to_model_device(self.provider._chat_inputs(
            [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]))
        how = self._how()
        first: list[int] = []
        gap: list[float] = []
        if reference is not None:
            from transformers import LogitsProcessorList

            limit = len(reference)
            how.update(do_sample=False, min_new_tokens=limit, logits_processor=LogitsProcessorList([forced(reference, first, gap)]))
        else:
            how.update(do_sample=True, temperature=0.7, top_p=0.95)
        torch.manual_seed(seed or 0)
        before, ticks = self.builds(), Ticks()
        torch.cuda.synchronize()
        began = time.perf_counter()
        made = model.generate(**inputs, max_new_tokens=limit, streamer=ticks, **how)
        torch.cuda.synchronize()
        ended = time.perf_counter()
        size = int(inputs["input_ids"].shape[-1])
        ids = made[0][size:].tolist()
        steps = [b - a for a, b in zip(ticks.at[1:], ticks.at[2:], strict=False)]
        return {
            "input_tokens": size, "tokens": len(ids), "seconds": ended - began, "first_seconds": ticks.at[1] - began if len(ticks.at) > 1 else None,
            "per_second": (len(ids) - 1) / (ended - ticks.at[1]) if len(ids) > 1 else None, "slowest_step": max(steps, default=0.0),
            "builds": self.builds() - before, "ids": ids, "first": first, "gap": gap,
            "text": self.provider._decode_generated(made[0][size:], chat=True) if reference is None else "",
        }


def add_random_lora(provider: Any, std: float = 2e-3) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    from hiori.learning.qlora_worker import _language_model_targets

    torch.manual_seed(7)
    provider.model = get_peft_model(provider.model, LoraConfig(
        r=16, lora_alpha=32, target_modules=_language_model_targets(provider.model), bias="none", task_type="CAUSAL_LM"))
    with torch.no_grad():
        for name, weight in provider.model.named_parameters():
            if "lora_B" in name:
                weight.normal_(std=std)
    provider.model.eval()


def agreement(left: Sequence[dict[str, Any]], right: Sequence[dict[str, Any]]) -> float:
    pairs = [(a, b) for one, two in zip(left, right, strict=True) for a, b in zip(one["first"], two["first"], strict=True)]
    return sum(a == b for a, b in pairs) / len(pairs)


def judge(now: dict[str, Any], compiled: dict[str, Any]) -> dict[str, Any]:
    def speed(run: dict[str, Any]) -> float:
        return statistics.median(r["per_second"] for r in run["replies"] if r["per_second"] is not None)

    def seconds(run: dict[str, Any]) -> float:
        return statistics.median(r["seconds"] for r in run["replies"])

    spread, same = agreement(now["forced"][0], now["forced"][1]), agreement(now["forced"][0], compiled["forced"][0])
    spread_lora = agreement(now["forced_lora"][0], now["forced_lora"][1])
    same_lora = agreement(now["forced_lora"][0], compiled["forced_lora"][0])
    found: dict[str, Any] = {
        "per_second": {"now": speed(now), "compiled": speed(compiled)}, "reply_seconds": {"now": seconds(now), "compiled": seconds(compiled)},
        "first_seconds": {n: statistics.median(r["first_seconds"] for r in run["replies"]) for n, run in (("now", now), ("compiled", compiled))},
        "agree": {"now_now": spread, "now_compiled": same, "lora_now_now": spread_lora, "lora_now_compiled": same_lora,
                  "lora_changes": 1 - agreement(now["forced"][0], now["forced_lora"][0])},
        "peak_gib": {"now": now["peak_reserved_gib"], "compiled": compiled["peak_reserved_gib"]},
        "build_seconds": compiled["build_seconds"], "builds_in_scenes": sum(r["builds"] for r in compiled["replies"]),
        "slowest_step": max(r["slowest_step"] for r in compiled["replies"]), "mode": compiled["mode"],
    }
    found["lines"] = {
        "fast": speed(compiled) >= FAST,
        "same": min(same, same_lora) >= AGREE and same >= spread - AGREE_GAP and same_lora >= spread_lora - AGREE_GAP,
        "memory": compiled["peak_reserved_gib"] - now["peak_reserved_gib"] <= MORE_GIB,
        "building": compiled["build_seconds"] <= BUILD_SECONDS and found["builds_in_scenes"] == 0,
    }
    found["passed"] = all(found["lines"].values())
    return found


# trial 2: llama.cpp


def loss_items() -> list[tuple[str, str]]:
    """Twelve made-up conversations, each with the next real line and with a line that does not belong there."""

    odd = ("量子化した行列の固有値を求めよ。", "本船はただいま赤道を通過した。", "被告人を懲役三年に処する。", "ペンギンの株価が三倍になった。",
           "この定理の証明は読者に任せる。", "The invoice was attached twice.", "将軍は橋を焼けと命じた。", "酸素の沸点はマイナス百八十三度である。",
           "右の歯車を左に四回まわす。", "月の裏側で会議が始まる。", "第七条を次のように改める。", "鯨が図書館の本を返しに来た。")
    made = []
    for number in range(12):
        said = bench.SAID[: number + 2]
        context = "\n".join(f"User: {line}\nAssistant: そうなんですね。もう少し聞かせてください。" for line in said)
        made += [(context, bench.SAID[number + 2]), (context, odd[number])]
    return made


def base(args: argparse.Namespace) -> dict[str, Any]:
    """Today's losses with and without a stronger random LoRA (which is saved), and the jobs for llama.cpp."""

    provider = bench.load(ModelOverride(provider="transformers", model_id=bench.MODEL_ID, revision=args.model_revision, hf_home=args.hf_home), None).provider
    items = loss_items()
    seen: list[Messages] = read(args.work / "inputs.json")
    replies = read(args.work / "now.json")["replies"]
    chats = [provider._chat_inputs([{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages])["input_ids"][0].tolist()
             for messages in seen[1::2][:SCENES]]

    def line(*parts: Any) -> str:
        return " ".join(str(p) for p in parts)

    speed = [line("S", 5, 60, len(chats[0]), *chats[0])]  # a warm-up, not counted
    speed += [line("S", seed, REPLY_TOKENS, len(ids), *ids) for seed in (1, 2) for ids in chats]
    same = [line("F", len(ids), len(ids) + len(r["ids"][:FORCED_TOKENS]), *ids, *r["ids"][:FORCED_TOKENS])
            for ids, r in zip(chats, replies[:SCENES], strict=True)]
    loss = []
    for context, target in items:
        full = provider._tokenize(context + target)["input_ids"][0].tolist()
        loss.append(line("L", provider._tokenize(context)["input_ids"].shape[1], len(full), *full))
    for name, lines in (("speed", speed), ("same", same), ("loss", loss)):
        with os.fdopen(os.open(args.work / f"{name}.jobs", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as handle:
            handle.write("\n".join(lines) + "\n")
    found = {"loss": [bench.loss_of_the_end(provider, *item) for item in items]}
    add_random_lora(provider, std=1e-2)
    provider.model.save_pretrained(str(args.work / "lora"))
    return {**found, "loss_lora": [bench.loss_of_the_end(provider, *item) for item in items]}


def pearson(left: Sequence[float], right: Sequence[float]) -> float:
    return statistics.correlation(left, right)


def spearman(left: Sequence[float], right: Sequence[float]) -> float:
    def ranks(values: Sequence[float]) -> list[float]:  # ``method="ranked"`` needs Python 3.12; CI runs 3.11
        return [sum(v < x for v in values) + (sum(v == x for v in values) + 1) / 2 for x in values]

    return pearson(ranks(left), ranks(right))


def judge_llama(today: dict[str, Any], speed: Sequence[dict[str, Any]], loss: Sequence[float], loss_lora: Sequence[float]) -> dict[str, Any]:
    fast = statistics.median(r["per_second"] for r in speed if r["per_second"] is not None)
    mine = [b - a for a, b in zip(today["loss"], today["loss_lora"], strict=True)]
    theirs = [b - a for a, b in zip(loss, loss_lora, strict=True)]
    clear = [(a, b) for a, b in zip(mine, theirs, strict=True) if abs(a) >= 0.05]
    way = sum((a > 0) == (b > 0) for a, b in clear) / len(clear) if clear else 0.0
    found: dict[str, Any] = {
        "per_second": fast, "reply_seconds": statistics.median(r["seconds"] for r in speed), "tokens": statistics.median(r["tokens"] for r in speed),
        "first_seconds": statistics.median(r["first_seconds"] for r in speed), "loss_rank": spearman(today["loss"], loss),
        "loss_shift": statistics.fmean(b - a for a, b in zip(today["loss"], loss, strict=True)),
        "lora_correlation": pearson(mine, theirs), "lora_same_way": way, "lora_clear": len(clear)}
    found["lines"] = {"fast": fast >= FAST, "loss": found["loss_rank"] >= 0.95, "lora": found["lora_correlation"] >= 0.9 and way >= 0.9}
    found["passed"] = all(found["lines"].values())
    return found


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def measure(args: argparse.Namespace, now: dict[str, Any] | None) -> dict[str, Any]:
    """``now`` is None for today's way; otherwise what it wrote, which the compiled way has to read."""

    seen: list[Messages] = read(args.work / "inputs.json")
    scenes, others = seen[1::2][:SCENES], seen[0::2]
    provider = bench.load(ModelOverride(provider="transformers", model_id=bench.MODEL_ID, revision=args.model_revision, hf_home=args.hf_home), None).provider
    import torch

    engine = Engine(provider, None if now is None else args.mode)
    done: dict[str, Any] = {"mode": engine.mode, "warm": [], "replies": [], "forced": [], "forced_lora": []}
    warm = [*practice(), others[0], others[-1]]

    def heat() -> float:
        began = time.perf_counter()
        for messages in warm:
            for _ in range(2):
                done["warm"].append(engine.write(messages, 150, seed=5))
                print("warm", {k: v for k, v in done["warm"][-1].items() if k not in ("ids", "first", "gap", "text")}, flush=True)
        return time.perf_counter() - began

    done["build_seconds"] = heat()
    if now is not None:  # on a practice text only: is this way of compiling right at all?
        plain, static, reference = Engine(provider, None), Engine(provider, "static"), done["warm"][1]["ids"]
        one = {name: each.write(warm[0], 0, reference=reference) for name, each in (("now", plain), ("compiled", engine), ("static", static))}
        done["practice"] = {name: {"first": row["first"], "gap": row["gap"]} for name, row in one.items()}
        done["practice_agree"] = {name: agreement([one["now"]], [one[name]]) for name in ("compiled", "static")}
        missed = [round(g, 3) for g, x, y in zip(one["now"]["gap"], one["now"]["first"], one["compiled"]["first"], strict=True) if x != y]
        print("practice agreement", done["practice_agree"], "gap where it differs", missed, flush=True)
        if done["practice_agree"]["compiled"] < AGREE and args.mode == MODES[0]:
            raise bench.Stop("this way of compiling gives other answers: the plan goes on with the other mode")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for seed in (1, 2):
        for messages in scenes:
            done["replies"].append(engine.write(messages, REPLY_TOKENS, seed=seed))
            print("reply", {k: v for k, v in done["replies"][-1].items() if k not in ("ids", "first", "gap", "text")}, flush=True)
    done["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / gpu.GIB
    done["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / gpu.GIB
    references = [r["ids"][:FORCED_TOKENS] for r in (done if now is None else now)["replies"][:SCENES]]
    times = 2 if now is None else 1
    for name in ("forced", "forced_lora"):
        if name == "forced_lora":
            add_random_lora(provider)
            if now is not None:
                done["build_seconds_lora"] = heat()
        for _ in range(times):
            done[name].append([engine.write(m, 0, reference=ids) for m, ids in zip(scenes, references, strict=True)])
        print(name, "done", flush=True)
    return done


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.speed.engine")
    parser.add_argument("command", choices=("inputs", "now", "compiled", "judge", "base", "judge-llama"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--model-revision")
    parser.add_argument("--mode", choices=MODES, default=MODES[0])
    args = parser.parse_args(argv)
    os.umask(0o077)
    if args.command == "inputs":
        work = new_run_dir(args.work)
        recorder = Recorder()
        bench.part_a(recorder, work / "app")
        bench.write_new(work / "inputs.json", recorder.seen)
        print(len(recorder.seen), "inputs")
    elif args.command == "base":
        bench.write_new(args.work / "base.json", base(args))
    elif args.command == "judge-llama":
        def rows(name: str) -> list[dict[str, Any]]:
            return [json.loads(line) for line in (args.work / f"llama-{name}.jsonl").read_text(encoding="utf-8").splitlines()]

        found = judge_llama(read(args.work / "base.json"), rows("speed")[1:], [r["loss"] for r in rows("loss")], [r["loss"] for r in rows("loss-lora")])
        found["same_first_choice"] = agreement(read(args.work / "now.json")["forced"][0], rows("same"))
        bench.write_new(args.work / "judged-llama.json", found)
        print(json.dumps(found, indent=1))
    elif args.command == "judge":
        found = judge(read(args.work / "now.json"), read(args.work / "compiled.json"))
        bench.write_new(args.work / "judged.json", found)
        print(json.dumps(found, indent=1))
    else:
        began = time.monotonic()
        out = args.work / f"{args.command}.json"
        if out.exists():
            raise SystemExit("refused: this was measured already")
        done = measure(args, read(args.work / "now.json") if args.command == "compiled" else None)
        bench.write_new(out, {**done, "minutes": (time.monotonic() - began) / 60})
        print(f"{(time.monotonic() - began) / 60:.1f} minutes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
