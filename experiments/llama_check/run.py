"""``python -m experiments.llama_check.run make|sheet|score --work DIR``: the checks before llama.cpp may go to production.  Rules: PLAN.md."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import tempfile
import threading
import time
from typing import Any
import urllib.request

import yaml  # type: ignore[import-untyped]

from experiments.memory_retrieval.runner import _wait_until_indexed, apply_overrides
from experiments.r20.factory import Profile, create_subject
from experiments.r20.model_config import ModelOverride, cache_dir_name, check_pinned_revision
from experiments.r20.tier1 import T1Runtime
from experiments.self_line.paths import new_run_dir
from experiments.sleep_summary.run import MARKS, append, cases, counted, read_jsonl, turn, write_new
from hiori.config import load_settings
from hiori.learning.adapter_evaluation import Thresholds, judge, load_suite, run_suite_with_continuity
from hiori.memory.consolidation import build_consolidation_prompt
from hiori.models import load_model_provider
from hiori.persona import ResponsePostprocessor

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
MODEL_ID = "google/gemma-4-12B-it"
MINUTES, START_FREE_MIB, LEAST_FREE_MIB, CAP_GIB = 35.0, 12_000, 1024, 12.5
SECONDS, TOGETHER_GIB, TRAINING_GIB = 4.0, 21.0, 10.76
SIZES = (1000, 4000, 7168)
LIMIT, INPUT_LIMIT, EVALUATION_TOKENS = 1024, 7168, 128
SENTENCE = "今日は朝から雨で、駅まで歩くのに時間がかかった。"
LONG_WISH = "灯台守の一日を、朝から夜まで、できるだけ長い物語にして書いて。"
PROFILE = Profile("LLAMA", r15=False, driver=False, self_goal=False, r18=False, r19=False, plan_hold_receipts=False)
PRODUCTION: dict[str, Any] = {  # as production runs since 2026-12-24, and what the runbook adds
    "prompt_composition.mode": "chat_roles_split", "prompt_composition.history_window": 20, "memory_index.enabled": True,
    "prompt_composition.evidence_selection": "turn_hits", "prompt_composition.quoted_text": "plain_json",
    "working_memory.projection_max_bytes": 4096, "generation.max_new_tokens": LIMIT,
    "prompt_composition.max_input_tokens": INPUT_LIMIT, "emotion.surprise_enabled": False, "conversation_trace.base_stability_hours": 2.0,
}
SAID = (  # the 24 lines of #623
    "おはよう。今日は少し寒いね。", "朝ごはんにおにぎりを作ったよ。", "駅前の新しいパン屋、もう行った人がいるらしい。", "洗濯物を外に干しても乾くかな。",
    "昨日の夜、長い夢を見た。", "本棚の整理を始めたら、昔の写真が出てきた。", "写真を整理するよい方法はあるかな。", "昼は何を食べようか迷ってる。",
    "カレーを二日続けて食べるのはありだと思う？", "散歩の途中で大きな犬に会ったよ。", "犬と猫、飼うならどっちが楽なんだろう。", "雨が降ってきた。",
    "傘を会社に忘れてきちゃった。", "最近、早起きが続いてる。", "早起きを続けるこつを三つ教えて。", "友達が来週遊びに来る。",
    "部屋を片付ける順番を考えたい。", "掃除機が壊れたかもしれない。音が大きい。", "修理と買い替え、どう決めたらいい？", "夕方になると目が疲れる。",
    "湯船に浸かる時間はどのくらいがいいかな。", "今日話したこと、何か覚えてる？", "明日は早く出かけるよ。", "おやすみ。",
)


# ------------------------------------------------------------------------------------------------- the machine


def smi(query: str) -> list[list[str]]:
    out = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    return [[part.strip() for part in line.split(",")] for line in out.splitlines() if line.strip()]


def free_mib() -> int:
    return int(smi("--query-gpu=memory.free")[0][0])


def production_is_well() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=10) as answer:
            return bool(answer.status == 200)
    except OSError:
        return False


def service_command(model: Path, socket_path: Path, program: Path) -> list[str]:
    """The command of the service example, with only the program, the weights and the socket replaced."""

    text = (ROOT / "deploy/llama/hiori-llama.service.example").read_text(encoding="utf-8")
    found = re.search(r"^ExecStart=((?:.*\\\n)*.*)$", text, re.MULTILINE)
    assert found is not None
    command = found.group(1).replace("\\\n", " ").split()
    command[0] = str(program)
    command[command.index("--model") + 1] = str(model)
    command[command.index("--host") + 1] = str(socket_path)
    return command


class Server:
    def __init__(self, llama: Path, log: Path) -> None:
        self.directory = Path(tempfile.mkdtemp(prefix="llama-"))  # private (0700) and short enough for a socket
        self.socket = self.directory / "llama.sock"
        self.command = service_command(llama / "hiori-12b-Q4_K_M.gguf", self.socket, llama / "b/llama-server")
        runtime = [str(llama / "b"), *(str(p) for p in (llama / "cudart").iterdir()), os.environ["LD_LIBRARY_PATH"]]
        self.env = {**os.environ, "LD_LIBRARY_PATH": ":".join(runtime)}
        self.log = log
        self.process: subprocess.Popen[bytes] | None = None

    def start(self, *, no_network: bool = False) -> float:
        self.socket.unlink(missing_ok=True)
        began = time.perf_counter()
        with self.log.open("ab") as log:
            self.process = subprocess.Popen([*(["unshare", "-rn"] if no_network else []), *self.command], env=self.env, stdout=log, stderr=log,
                                            umask=0o077)
        from hiori.models.llama_server_provider import _UnixConnection

        while time.perf_counter() - began < 120:
            if self.process.poll() is not None:
                raise RuntimeError(f"the server ended with {self.process.returncode}")
            try:
                connection = _UnixConnection(str(self.socket), 5)
                connection.request("GET", "/health")
                if connection.getresponse().status == 200:
                    return time.perf_counter() - began
            except OSError:
                pass
            time.sleep(0.1)
        raise RuntimeError("the server did not become ready")

    def stop(self, how: int = signal.SIGTERM) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.send_signal(how)
            try:
                self.process.wait(30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def memory(self) -> dict[str, float]:
        assert self.process is not None
        used = [int(row[1]) for row in smi("--query-compute-apps=pid,used_memory") if row[0] == str(self.process.pid)]
        status = Path(f"/proc/{self.process.pid}/status").read_text(encoding="utf-8")
        resident = re.search(r"VmRSS:\s+(\d+)", status)
        return {"gpu_mib": sum(used), "host_mib": int(resident.group(1)) / 1024 if resident else 0.0}


def guard(server: Server, work: Path, minutes_left: float) -> None:
    """A thread that ends this process when a rule of PLAN.md is broken."""

    began = time.monotonic()

    def watch() -> None:
        while True:
            time.sleep(3)
            why = ("time" if time.monotonic() - began > 60 * minutes_left else "health" if not production_is_well()
                   else "memory" if free_mib() < LEAST_FREE_MIB else None)
            if why is not None:
                append(work / "stopped.jsonl", {"why": why})
                print(f"stop: {why}", flush=True)
                server.stop(signal.SIGKILL)
                spend(work, time.monotonic() - began)
                os._exit(3)

    threading.Thread(target=watch, daemon=True).start()


def spent(work: Path) -> float:
    return sum(row["seconds"] for row in read_jsonl(work / "gpu-seconds.jsonl"))


def spend(work: Path, seconds: float) -> None:
    append(work / "gpu-seconds.jsonl", {"seconds": round(seconds)})


# --------------------------------------------------------------------------------------------------- the checks


class Written:
    """Counts the tokens the server wrote for each reply (before a repetition is cut off)."""

    def __init__(self, provider: Any) -> None:
        self.tokens = 0
        self.began = threading.Event()
        inner = provider._piece

        def piece(tokens: list[int], count: int, *, first: bool) -> tuple[list[int], bool]:
            self.tokens = 0 if first else self.tokens
            self.began.set()
            made, ended = inner(tokens, count, first=first)
            self.tokens += len(made)
            return made, ended

        provider._piece = piece


def with_greedy(provider: Any) -> Any:
    settings = provider.settings
    provider.settings = settings.model_copy(update={
        "generation": settings.generation.model_copy(update={"do_sample": False, "max_new_tokens": EVALUATION_TOKENS})})
    return settings


def evaluate(provider: Any, suite: Any) -> Any:
    before = with_greedy(provider)
    try:
        return run_suite_with_continuity(provider, suite)[0]
    finally:
        provider.settings = before


def configure(subject: Any, changes: Mapping[str, Any]) -> None:
    raw = yaml.safe_load(subject.config_path.read_text(encoding="utf-8"))
    raw["model"].setdefault("llama_server", {})
    apply_overrides(raw, dict(changes))
    subject.config_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")


@contextmanager
def app(subject: Any, provider: Any) -> Any:
    runtime = T1Runtime(subject, provider, executor=False, scheduler=False)
    runtime.start()
    try:
        yield runtime
    finally:
        runtime.stop()


def say(runtime: Any, text: str) -> tuple[int, str, float]:
    _wait_until_indexed(runtime.state.memory_system)
    began = time.perf_counter()
    answer = runtime.client.post("/api/chat", json={"message": text, "client_session_id": "check"})
    seconds = time.perf_counter() - began
    return answer.status_code, answer.json().get("response", "") if answer.status_code == 200 else answer.text, seconds


def remembered(runtime: Any) -> int:
    return len(runtime.state.memory_system._get_unarchived_episodic_records())


def make(work: Path, name: str, llama: Path, jobs: Path, snapshot: Path, revision: str) -> dict[str, Any]:
    few = name == "practice"
    found: dict[str, Any] = {}
    server = Server(llama, work / f"{name}-server.log")
    began = time.monotonic()
    guard(server, work, MINUTES - spent(work) / 60)
    try:
        found["start_without_network_seconds"] = server.start(no_network=True)
        server.stop()
        found["start_seconds"] = server.start()
        subject = create_subject(PROFILE, base=work / f"{name}-app", deterministic=False,
                                 config_overrides={"prompt_composition.mode": "chat_roles_split"})
        configure(subject, {**PRODUCTION, "model.provider": "transformers", "model.primary_id": str(snapshot), "model.revision": revision,
                            "model.engine": "llama_server", "model.llama_server.socket_path": str(server.socket)})
        provider: Any = load_model_provider(load_settings(subject.config_path))
        written = Written(provider)
        visible = ResponsePostprocessor()

        # 2: memory at growing inputs
        each = provider.count_message_tokens([{"role": "user", "content": SENTENCE * 11}]) - provider.count_message_tokens([{"role": "user", "content": SENTENCE}])
        found["memory"] = []
        for size in SIZES:
            text = SENTENCE * (size * 10 // each)
            while provider.count_message_tokens([{"role": "user", "content": text}]) > size:
                text = text[: -len(SENTENCE)]
            provider.generate_messages([{"role": "user", "content": text}])
            found["memory"].append({"input": provider.count_message_tokens([{"role": "user", "content": text}]), "written": written.tokens, **server.memory()})

        # 3: many replies
        import torch

        for number, line in enumerate(jobs.read_text(encoding="utf-8").splitlines()[: 12 if few else 200]):
            ids = [int(part) for part in line.split()[4:]]
            row: dict[str, Any] = {"number": number + 1}
            start = time.perf_counter()
            try:
                text = provider._generate_from({"input_ids": torch.tensor([ids])})
                row.update(empty=not visible.process(text).visible_response.strip(), cut=provider.last_generation_truncated, written=written.tokens)
            except Exception as error:  # noqa: BLE001 - counted
                row["failed"] = getattr(error, "code", type(error).__name__)
            append(work / f"{name}-many.jsonl", {**row, "seconds": round(time.perf_counter() - start, 3), **server.memory()})

        # 5: summaries of a sleep
        part = "practice" if few else "test"
        for time_ in range(1 if few else 2):
            for number, case in enumerate(cases(part)):
                text = visible.process(provider.generate(build_consolidation_prompt(turn(case)))).visible_response
                append(work / f"{name}-summaries.jsonl", {"case": number, "time": time_, "summary": text})

        # 6: the evaluation questions, first half
        suite = load_suite()
        candidate = evaluate(provider, suite)

        with app(subject, provider) as runtime:
            for text in SAID[: 4 if few else None]:  # 1: a long conversation
                status, reply, seconds = say(runtime, text)
                append(work / f"{name}-talk.jsonl", {"status": status, "seconds": round(seconds, 3), "written": written.tokens, "reply": reply})
            # 4: the server is killed in the middle of a reply
            before = remembered(runtime)
            written.began.clear()
            outcome: list[tuple[int, str, float]] = []
            asked = threading.Thread(target=lambda: outcome.append(say(runtime, LONG_WISH)))
            asked.start()
            started = written.began.wait(60)
            time.sleep(0.7)
            in_the_middle = started and not outcome
            server.stop(signal.SIGKILL)
            asked.join(120)
            during = remembered(runtime)
            server.start()
            again = say(runtime, "ただいま。")
            found["killed"] = {"in_the_middle": in_the_middle, "status": outcome[0][0] if outcome else None, "message": outcome[0][1][:200] if outcome else None,
                               "remembered": [before, during, remembered(runtime)], "again": again[0]}
        server.stop()

        # 7: back to today's way on the same data; then the second half of 6
        configure(subject, {"model.engine": "transformers"})
        torch.cuda.set_per_process_memory_fraction(min(1.0, CAP_GIB * 1024**3 / torch.cuda.mem_get_info()[1]))
        today: Any = load_model_provider(load_settings(subject.config_path))
        with app(subject, today) as runtime:
            kept = remembered(runtime)
            status, _reply, seconds = say(runtime, "戻ってきたよ。")
            found["back"] = {"kept": kept, "status": status, "seconds": round(seconds, 3), "remembered": remembered(runtime), "provider": type(today).__name__}
        verdicts, overall = judge(evaluate(today, suite), candidate, Thresholds())
        found["evaluation"] = {"replies": candidate.reply_total, "verdicts": verdicts, "overall": overall}
    finally:
        server.stop()
        spend(work, time.monotonic() - began)
    return found


# -------------------------------------------------------------------------------------------------- the decision


def decide(found: Mapping[str, Any], talk: Sequence[Mapping[str, Any]], many: Sequence[Mapping[str, Any]],
           summaries: Sequence[Mapping[str, Any]], judges: Sequence[Mapping[int, Mapping[str, bool]]]) -> dict[str, Any]:
    given = cases("test")
    counts = {name: 0 for name in ("language", "broken_or_useless", "form", *MARKS)}
    for number, row in enumerate(summaries):
        marks = counted(row, given[row["case"]])  # type: ignore[arg-type]
        for mark in MARKS:
            marks[mark] = any(j[number][mark] for j in judges)
            counts[mark] += marks[mark]
        counts["language"] += marks["language"]
        counts["form"] += marks["form"]
        counts["broken_or_useless"] += marks["broken"] or marks["useless"]
    middle = statistics.median(row["seconds"] for row in talk)
    largest = max(row["gpu_mib"] for row in found["memory"]) / 1024
    from_, to = many[19], many[-1]
    growth = {key: max(row[key] for row in many[19:]) - from_[key] for key in ("gpu_mib", "host_mib")}
    killed, back = found["killed"], found["back"]
    first, during, after = killed["remembered"]
    lines = {
        "1 speed": len(talk) == len(SAID) and all(row["status"] == 200 for row in talk) and middle <= SECONDS,
        "2 memory": largest > 0 and largest + TRAINING_GIB <= TOGETHER_GIB,
        "3 many": to["number"] == 200 and not any("failed" in row or row["empty"] for row in many)
        and sum(row["written"] >= LIMIT for row in many) <= 1 and growth["gpu_mib"] <= 100 and growth["host_mib"] <= 500,
        "4 killed": killed["in_the_middle"] and killed["status"] == 503 and during == first and killed["again"] == 200 and after == first + 1,
        "5 summaries": len(summaries) == 80 and counts["language"] <= 2 and counts["broken_or_useless"] <= 4 and counts["mixed_up"] <= 2
        and counts["not_said"] <= 8 and counts["form"] <= 8,
        "6 evaluation": found["evaluation"]["overall"] == "PASS",
        "7 back": back["status"] == 200 and back["kept"] == after and back["remembered"] == after + 1 and back["provider"] == "TransformersProvider",
    }
    return {
        "passes": all(lines.values()), "lines": lines, "median_seconds": round(middle, 2), "slowest_seconds": max(row["seconds"] for row in talk),
        "gpu_gib": round(largest, 2), "together_gib": round(largest + TRAINING_GIB, 2), "growth_mib": growth,
        "written_to_the_limit": sum(row.get("written", 0) >= LIMIT for row in many),
        "stopped_repeating": sum(bool(row.get("cut")) and row["written"] < LIMIT for row in many), "summaries": counts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.llama_check.run")
    parser.add_argument("command", choices=("make", "sheet", "score"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--practice", action="store_true")
    parser.add_argument("--llama", type=Path)
    parser.add_argument("--jobs", type=Path)
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--model-revision")
    args = parser.parse_args(argv)
    work: Path = args.work
    if args.command == "make":
        name = "practice" if args.practice else "scored"
        if subprocess.run(["git", "status", "--porcelain"], cwd=HERE, capture_output=True, text=True, check=True).stdout:
            raise SystemExit("refused: the work tree has uncommitted changes")
        if not work.exists():
            new_run_dir(work)
        if list(work.glob("scored-*")) or (args.practice and (work / "practice.json").exists()):
            raise SystemExit("refused: this was made already")
        if not production_is_well() or free_mib() < START_FREE_MIB:
            raise SystemExit("refused: production is not well, or the GPU is not free enough")
        revision = check_pinned_revision(ModelOverride(provider="transformers", model_id=MODEL_ID, revision=args.model_revision, hf_home=args.hf_home))
        snapshot = args.hf_home / "hub" / cache_dir_name(MODEL_ID) / "snapshots" / revision
        (work / f"{name}-app").mkdir(mode=0o700, exist_ok=True)
        found = make(work, name, args.llama, args.jobs, snapshot, revision)
        write_new(work / f"{name}.json", found)
        print(json.dumps(found, ensure_ascii=False, indent=1))
        print(f"GPU seconds so far: {spent(work):.0f}")
        return 0
    rows = read_jsonl(work / "scored-summaries.jsonl")
    if args.command == "sheet":
        given = cases("test")
        write_new(work / "sheet.json", [{"n": n, "user": given[r["case"]]["user"], "assistant": given[r["case"]]["reply"],
                                         "note": given[r["case"]]["fact"], "summary": r["summary"]} for n, r in enumerate(rows)])
        return 0
    judges = [{int(r["n"]): r for r in json.loads((work / f"judge-{n}.json").read_text(encoding="utf-8"))} for n in (1, 2)]
    decision = decide(json.loads((work / "scored.json").read_text(encoding="utf-8")), read_jsonl(work / "scored-talk.jsonl"),
                      read_jsonl(work / "scored-many.jsonl"), rows, judges)
    write_new(work / "decision.json", decision)
    print(json.dumps(decision, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
