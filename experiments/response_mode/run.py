"""``python -m experiments.response_mode.run make|tune|sheets|check|human|score|time --work DIR --cases FILE``.  Rules: PLAN.md.

``--dummy`` uses a stand-in that knows nothing (no model, no GPU).  Everything stays in ``--work``, outside every git work tree.
The scenes are not in the repository: ``--cases`` is the file whose sha256 is ``CASES_SHA256``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
from typing import Any
import urllib.request

from experiments.r20 import gpu
from experiments.r20.model_config import ModelOverride, cache_dir_name, check_pinned_revision
from experiments.response_mode import simple
from experiments.self_line.paths import new_run_dir
from hiori.cognition import response_mode as rule
from hiori.cognition.response_mode import MODES, NUMBERS, ORDERS, ResponseMode
from hiori.persona.chat_composition import CompositionInput, HistoryExchange, StateSection, compose
from hiori.persona.prompt_builder import PROMPT_HEADER

HERE = Path(__file__).parent
MODEL_ID = "google/gemma-4-12B-it"
CASES_SHA256 = "73cb735396a1b6239eaaf9676c86376e36dc1e068e506fdbbdf7442f295e3cf9"
LIMIT, CAP_GIB, MINUTES, FREE_GIB, FIRST = 271, 12.5, 60.0, 1.0, 10
CONTEXTS = (500, 1000, 2000, 4000)
BASIC, HARD, PRACTICE, SCORED = "基本", "難しい", "練習", "採点"
LABELS = {"答える": ResponseMode.ANSWER, "聞き返す": ResponseMode.ASK_BACK, "覚えていないと言う": ResponseMode.NOT_REMEMBERED,
          "今は決めない": ResponseMode.LEAVE_OPEN}
SHOWN = ("when", "context", "history", "memory", "utterance")  # all that the model, the judges and the person may see of a scene
SPLIT_CHECKS, AGREED_CHECKS, AGREED_NEEDED = 8, 12, 10
CHECKS_PER_MODE = 3
# the lines, from spec.txt (2nd edition): percent, scenes of 13, scenes of 57, and two gains in points
ENOUGH_BASIC, ENOUGH_RARE, ENOUGH_ANSWERS, NO_GAIN, GAIN_HARD = 90, 11, 51, 5, 17
Scene = dict[str, Any]
Limits = tuple[float, float, float, int]  # mass, probability, margin, agreeing orders: as in the rule of #624
DEFAULT_LIMITS: Limits = (rule.MIN_MASS, rule.MIN_PROBABILITY, rule.MIN_MARGIN, rule.MIN_AGREEING)
GRID = ((0.0, 0.25, 0.5, 0.75), (0.0, 0.3, 0.4, 0.5, 0.6, 0.7), (0.0, 0.05, 0.1, 0.2, 0.3, 0.4), (0, 2, 3, 4))


class Stopped(Exception):
    """A stopping rule of PLAN.md."""


def scenes(path: Path, *, expected: str | None = CASES_SHA256) -> list[Scene]:
    raw = path.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise SystemExit("refused: these are not the agreed scenes (sha256 differs)")
    found: list[Scene] = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if len({s["id"] for s in found}) != len(found):
        raise ValueError("two scenes have the same id")
    for scene in found:
        said_by = [who for who, _ in scene["history"]]
        if scene["label"] not in LABELS or scene["split"] not in (PRACTICE, SCORED) or scene["group"] not in (BASIC, HARD) or not scene["utterance"].strip():
            raise ValueError(f"scene {scene['id']} is not complete")
        if said_by != ["相手", "灯織"] * (len(said_by) // 2):
            raise ValueError(f"scene {scene['id']}: the history does not go back and forth")
    return found


def right_mode(scene: Scene) -> ResponseMode:
    return LABELS[scene["label"]]


def seen(scene: Scene) -> Scene:
    """The scene without its id, its kind, its group and the right mode."""

    return {key: scene[key] for key in SHOWN}


def told(scene: Scene) -> str:
    return "\n".join([*scene["context"], *(text for _, text in scene["history"])])


def messages(scene: Scene) -> list[dict[str, str]]:
    """The model input in production's form.  Production has no section for the time or for what was said earlier in short: they are
    given as quoted data, like the memories."""

    def quoted(key: str, texts: Sequence[str]) -> list[str]:
        return [json.dumps({key: text}, ensure_ascii=False) for text in texts]

    scene = seen(scene)
    memories = [json.dumps({"source_kind": "semantic", "text": text}, ensure_ascii=False) for text in scene["memory"]]
    sections = [StateSection("memory", "\n".join(["Retrieved Memory:", *(memories or ["- none"])]), "stored")]
    if scene["context"]:
        sections.insert(0, StateSection("earlier", "\n".join(["Earlier in this conversation (in short):", *quoted("text", scene["context"])]), "stored"))
    if scene["when"]:
        sections.insert(0, StateSection("time", "\n".join(["Current time:", *quoted("time", [scene["when"]])]), "stored"))
    turns = [text for _, text in scene["history"]]
    history = tuple(HistoryExchange(a, b) for a, b in zip(turns[::2], turns[1::2], strict=True))
    made = compose("chat_roles_split", CompositionInput("\n".join(PROMPT_HEADER), tuple(sections), history, scene["utterance"]))
    return [{"role": m.role, "content": m.content} for m in made]


def missing(scene: Scene, said: Sequence[dict[str, str]]) -> list[str]:
    """The parts of the scene that did not reach the input."""

    whole = "\n".join(m["content"] for m in said)
    parts = [scene["when"], *scene["context"], *(text for _, text in scene["history"]), *scene["memory"], scene["utterance"]]
    return [p for p in parts if p not in whole and json.dumps(p, ensure_ascii=False)[1:-1] not in whole]


class Dummy:
    """Knows nothing: its numbers come from the text alone."""

    last_generation_truncated = False

    def answer_probabilities(self, said: Sequence[Any], endings: Sequence[str], answers: Sequence[str]) -> list[list[float]]:
        found = []
        for ending in endings:
            chance = random.Random(said[-1]["content"] + ending)
            raw = [chance.random() for _ in answers]
            found.append([p / sum(raw) for p in raw])
        return found

    def generate_messages(self, said: Sequence[Any]) -> str:
        return "ダミーの返事です。"


def load_real(where: ModelOverride) -> tuple[Any, Callable[[int], None]]:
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
    settings = settings.model_copy(update={
        "model": settings.model.model_copy(update={"primary_id": path, "provider": "transformers"}),
        "generation": settings.generation.model_copy(update={"max_new_tokens": 1024})})

    def seed(number: int) -> None:
        torch.manual_seed(number)

    return TransformersProvider(settings), seed


def fingerprint(cases: Path) -> str:
    files = [cases, *(HERE / name for name in ("PLAN.md", "JUDGE.md", "run.py", "simple.py")), Path(rule.__file__)]
    return hashlib.sha256(b"\0".join(p.read_bytes() for p in files)).hexdigest()[:8]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def append(path: Path, row: Any) -> None:
    with os.fdopen(os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_text(path: Path, text: str) -> None:
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8") as handle:
        handle.write(text)


def write_new(path: Path, value: Any) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=1) + "\n")


def production_is_well(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=10) as answer:  # noqa: S310  the operator gives the address
            return bool(answer.status == 200)
    except OSError:
        return False


def gpu_free_gib() -> float:
    import torch

    return float(torch.cuda.mem_get_info()[0] / gpu.GIB)


def make(work: Path, given: Sequence[Scene], mark: str, model: Any, seed: Callable[[int], None], *, resume: bool = False,
         well: Callable[[], bool] = lambda: True, free: Callable[[], float] = lambda: 99.0, clock: Callable[[], float] = time.monotonic) -> None:
    """The practice scenes first, then the scored ones.  What was made before a stop is kept; it goes on only with ``resume``."""

    out, began = work / f"made-{mark}.jsonl", clock()
    if any(p != out for p in work.glob("made-*.jsonl")):
        raise SystemExit("refused: this was begun with other scenes, rules or wording")
    done = {row["id"] for row in read_jsonl(out)}
    if done and len(done) < len(given) and not resume:
        raise SystemExit("refused: an unfinished run goes on only when asked to (--resume)")
    for scene in sorted(given, key=lambda s: (s["split"] != PRACTICE, s["id"])):
        if scene["id"] in done:
            continue
        if clock() - began > 60 * MINUTES:
            raise Stopped(f"{MINUTES:g} minutes")
        if free() < FREE_GIB:
            raise Stopped(f"less than {FREE_GIB:g} GiB of the GPU is free")
        if not well():
            raise Stopped("production does not answer /health")
        said = messages(scene)
        if missing(scene, said):
            raise Stopped("a part of a scene did not reach the input")
        try:
            start = time.perf_counter()
            readings = model.answer_probabilities(said, [rule.question(order) for order in ORDERS], NUMBERS)
            asked = time.perf_counter()
            seed(scene["id"])
            reply = model.generate_messages(said)
            ended = time.perf_counter()
        except Exception as error:
            if type(error).__name__ == "OutOfMemoryError" or "nvml" in str(error).lower():
                raise Stopped("out of memory") from error
            raise
        append(out, {"id": scene["id"], "readings": readings, "reply": reply, "asked_seconds": round(asked - start, 3),
                     "reply_seconds": round(ended - asked, 3), "cut": bool(getattr(model, "last_generation_truncated", False))})
        done.add(scene["id"])
        if not reply.strip() and len(done) <= FIRST:
            raise Stopped(f"an empty reply among the first {FIRST}")
    print(f"{len(done)} of {len(given)} scenes")


def results(work: Path, given: Sequence[Scene], mark: str) -> dict[int, dict[str, Any]]:
    rows = {row["id"]: row for row in read_jsonl(work / f"made-{mark}.jsonl")}
    if set(rows) != {s["id"] for s in given}:
        raise SystemExit("refused: not every scene was made with these scenes, rules and wording")
    return rows


def decide(readings: Sequence[Sequence[float]], limits: Limits) -> ResponseMode:
    """``rule.choose`` with other limits."""

    mass, probability, margin, agreeing = limits
    each = [rule.by_mode(order, found) for order, found in zip(ORDERS, readings, strict=True)]
    mean = [sum(column) / len(each) for column in zip(*each, strict=True)]
    first, second = sorted(mean, reverse=True)[:2]
    mode = rule.best(mean)
    clear = (min(sum(found) for found in readings) >= mass and first >= probability and first - second >= margin
             and sum(rule.best(found) is mode for found in each) >= agreeing)
    return mode if clear else ResponseMode.ANSWER


def tune(given: Sequence[Scene], rows: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """The limits with the most right practice scenes; of equal ones, the nearest to the defaults.  The scored scenes are not read."""

    practice = [s for s in given if s["split"] == PRACTICE]

    def right(limits: Limits) -> int:
        return sum(decide(rows[s["id"]]["readings"], limits) is right_mode(s) for s in practice)

    def far(limits: Limits) -> float:
        return sum(abs(a - b) for a, b in zip(limits[:3], DEFAULT_LIMITS[:3], strict=True)) + abs(limits[3] - DEFAULT_LIMITS[3]) / 4

    chosen: Limits = max(itertools.product(*GRID), key=lambda limits: (right(limits), -far(limits)))
    return {"limits": chosen, "right": right(chosen), "right_with_defaults": right(DEFAULT_LIMITS), "practice": len(practice),
            "simple_right": sum(by_rule(s) is right_mode(s) for s in practice)}


def by_rule(scene: Scene) -> ResponseMode:
    return simple.choose(scene["utterance"], told(scene), scene["memory"])


def sheets(work: Path, given: Sequence[Scene], rows: dict[int, dict[str, Any]]) -> None:
    """One sheet for each judge, in another order: the scene and the reply, nothing else."""

    modes = {mode.value: name for name, mode in LABELS.items()}
    for judge in (1, 2):
        order = [s for s in given if s["split"] == SCORED]
        random.Random(f"judge {judge}").shuffle(order)
        write_new(work / f"sheet-{judge}.json", {"modes": modes, "rows": [{"n": n, **seen(s), "reply": rows[s["id"]]["reply"]} for n, s in enumerate(order)]})
        write_new(work / f"sheet-{judge}-key.json", [s["id"] for s in order])


def judged(work: Path) -> list[dict[int, dict[str, Any]]]:
    """``judge-N.json``: a list of {n, mode, invented, off}."""

    found = []
    for judge in (1, 2):
        key = json.loads((work / f"sheet-{judge}-key.json").read_text(encoding="utf-8"))
        rows = json.loads((work / f"judge-{judge}.json").read_text(encoding="utf-8"))
        if sorted(row["n"] for row in rows) != list(range(len(key))):
            raise SystemExit(f"refused: judge {judge} did not label every reply once")
        found.append({key[row["n"]]: {"mode": ResponseMode(row["mode"]), "invented": bool(row["invented"]), "off": bool(row["off"])} for row in rows})
    return found


def to_check(judges: Sequence[dict[int, dict[str, Any]]]) -> tuple[list[int], list[int]]:
    """Up to eight replies the judges split on, and twelve they agree on: three of each mode, the rest at random."""

    chance = random.Random("person")
    split = sorted(i for i in judges[0] if judges[0][i]["mode"] is not judges[1][i]["mode"])
    agreed = sorted(set(judges[0]) - set(split))
    taken: list[int] = []
    for mode in MODES:
        of_mode = [i for i in agreed if judges[0][i]["mode"] is mode]
        taken += chance.sample(of_mode, min(CHECKS_PER_MODE, len(of_mode)))
    rest = [i for i in agreed if i not in taken]
    taken += chance.sample(rest, min(AGREED_CHECKS - len(taken), len(rest)))
    return chance.sample(split, min(SPLIT_CHECKS, len(split))), taken


def check(work: Path, given: Sequence[Scene], rows: dict[int, dict[str, Any]]) -> None:
    """The list for the person, to read (person.md) and to fill in (person.json).  It does not say what the judges chose, or that they split."""

    of = {s["id"]: s for s in given}
    ids = sorted(itertools.chain(*to_check(judged(work))))
    random.Random("person order").shuffle(ids)
    text = ["# 返事の分け方の確認", "", "場面と返事を読み、返事の主な働きを1つ選んで `person.json` の `mode` に書く。", ""]
    text += [f"- `{mode.value}`: {name}" for name, mode in LABELS.items()]
    for n, i in enumerate(ids, 1):
        scene = of[i]
        text += ["", f"## {n}", *([f"- 日時: {scene['when']}"] if scene["when"] else []), *(f"- それまでの話: {t}" for t in scene["context"]),
                 *(f"- {who}: {t}" for who, t in scene["history"]), *(f"- 記憶: {t}" for t in scene["memory"]),
                 f"- **相手: {scene['utterance']}**", "", "返事:", "", *(f"> {line}" for line in rows[i]["reply"].splitlines())]
    write_text(work / "person.md", "\n".join(text) + "\n")
    write_new(work / "person.json", [{"n": n, "mode": ""} for n in range(1, len(ids) + 1)])
    write_new(work / "person-key.json", ids)


def person(work: Path, judges: Sequence[dict[int, dict[str, Any]]]) -> tuple[dict[int, ResponseMode], int]:
    """What the person chose, and how many of the agreed ones match.  Read before the right modes are."""

    key = json.loads((work / "person-key.json").read_text(encoding="utf-8"))
    rows = json.loads((work / "person.json").read_text(encoding="utf-8"))
    if [row["n"] for row in rows] != list(range(1, len(key) + 1)) or any(not row["mode"] for row in rows):
        raise SystemExit("refused: the person has not filled in every reply")
    found = {i: ResponseMode(row["mode"]) for i, row in zip(key, rows, strict=True)}
    return found, sum(found[i] is judges[0][i]["mode"] for i in to_check(judges)[1])


def points(right: int, of: int) -> float:
    return round(100 * right / of, 9) if of else 0.0


def score(given: Sequence[Scene], rows: dict[int, dict[str, Any]], judges: Sequence[dict[int, dict[str, Any]]], by_person: dict[int, ResponseMode],
          limits: Limits) -> dict[str, Any]:
    """The lines of PLAN.md, from the top; the first that holds is the verdict.  Where the judges split and no person looked, today's
    reply is counted twice over: in its favour ("now") and against it ("now_at_least"); a line holds only if it holds both times."""

    scored = [s for s in given if s["split"] == SCORED]
    right = {s["id"]: right_mode(s) for s in scored}
    asked = {s["id"]: decide(rows[s["id"]]["readings"], limits) for s in scored}
    plain = {s["id"]: by_rule(s) for s in scored}

    def modes_now(i: int) -> set[ResponseMode]:  # more than one where the judges split and no person looked
        return {by_person[i]} if i in by_person else {judge[i]["mode"] for judge in judges}

    good = {"asked": {i for i in right if asked[i] is right[i]}, "simple": {i for i in right if plain[i] is right[i]},
            "now": {i for i in right if right[i] in modes_now(i)}, "now_at_least": {i for i in right if modes_now(i) == {right[i]}},
            "always_answer": {i for i in right if right[i] is ResponseMode.ANSWER}}
    basic = [s["id"] for s in scored if s["group"] == BASIC]
    hard = [s["id"] for s in scored if s["group"] == HARD and right[s["id"]] is not ResponseMode.ASK_BACK]
    rare = [i for i in hard if right[i] is not ResponseMode.ANSWER]
    plain_answers = [i for i in hard if right[i] is ResponseMode.ANSWER]

    def balanced(ids: set[int]) -> float:
        return (points(len(ids & set(rare)), len(rare)) + points(len(ids & set(plain_answers)), len(plain_answers))) / 2

    share = {"basic": {who: points(len(ids & set(basic)), len(basic)) for who, ids in good.items()}, "hard": {who: balanced(ids) for who, ids in good.items()}}
    kindest, kindest_limits = max(((balanced({i for i in hard if decide(rows[i]["readings"], found) is right[i]}), found)
                                   for found in (limits, *itertools.product(*GRID))), key=lambda pair: pair[0])
    answers = [i for i in right if right[i] is ResponseMode.ANSWER]
    held_back = {ResponseMode.ASK_BACK, ResponseMode.LEAVE_OPEN}
    needless = {"asked": sum(asked[i] in held_back for i in answers), "simple": sum(plain[i] in held_back for i in answers),
                "now": sum(modes_now(i) <= held_back for i in answers), "now_at_least": sum(bool(modes_now(i) & held_back) for i in answers)}
    lines: dict[str, dict[str, Any]] = {}
    for now in ("now", "now_at_least"):
        rival = max(share["hard"][who] for who in (now, "simple", "always_answer"))
        gain = {"basic": share["basic"]["asked"] - share["basic"][now], "hard": share["hard"]["asked"] - rival, "hard_kindest": kindest - rival}
        lines[now] = {
            "gain": gain,
            "now_is_enough": (share["basic"][now] >= ENOUGH_BASIC and len(good[now] & set(rare)) >= ENOUGH_RARE
                              and len(good[now] & set(plain_answers)) >= ENOUGH_ANSWERS),
            "no_gain": all(value < NO_GAIN for value in gain.values()),
            "large_gain": gain["hard"] >= GAIN_HARD and gain["basic"] >= 0 and needless["asked"] <= needless[now],
            "only_the_limits_missed": gain["hard"] < GAIN_HARD <= gain["hard_kindest"],
        }
    both = list(lines.values())
    first = [i for i in right if rule.best(rule.by_mode(ORDERS[0], rows[i]["readings"][0])) is right[i]]
    return {
        "verdict": ("not_needed" if all(one["now_is_enough"] or one["no_gain"] for one in both)
                    else "confirm_with_more_scenes" if all(one["large_gain"] for one in both) else "undecided"),
        "lines": lines, "share": share, "hard_kindest": {"share": kindest, "limits": kindest_limits},
        "hard_rare_right": {who: len(ids & set(rare)) for who, ids in good.items()}, "hard_rare": len(rare),
        "hard_answers_right": {who: len(ids & set(plain_answers)) for who, ids in good.items()}, "hard_answers": len(plain_answers),
        "needless": needless, "answers": len(answers), "limits": limits,
        "by_mode": {part: {m.value: {"scenes": sum(right[i] is m for i in members), **{who: sum(right[i] is m for i in ids & set(members)) for who, ids in good.items()}}
                           for m in MODES} for part, members in (("basic", basic), ("hard", [s["id"] for s in scored if s["group"] == HARD]))},
        "kept_in_every_order": points(sum(len({rule.best(rule.by_mode(o, f)) for o, f in zip(ORDERS, rows[i]["readings"], strict=True)}) == 1 for i in first), len(first)),
        "judges_agree": points(sum(judges[0][i]["mode"] is judges[1][i]["mode"] for i in right), len(right)),
        "split_not_seen": sum(len(modes_now(i)) > 1 for i in right),
        "invented": [sum(judge[i]["invented"] for i in right) for judge in judges], "off": [sum(judge[i]["off"] for i in right) for judge in judges],
        "cut_replies": sum(rows[i]["cut"] for i in right),
        "asked_seconds": statistics.median(rows[i]["asked_seconds"] for i in right), "reply_seconds": statistics.median(rows[i]["reply_seconds"] for i in right),
    }


def delay(provider: Any) -> list[dict[str, float]]:
    """What the question adds, with and without going on from the same reading.  No text is generated."""

    import torch

    from hiori.models.transformers_provider import fork_cache

    model, tokens = provider.model, provider._tokenize("今日は寒いね。")["input_ids"][:, 1:]

    def clock(work: Callable[[], Any]) -> float:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        began = time.perf_counter()
        work()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter() - began

    rows = []
    for size in (CONTEXTS[0], *CONTEXTS):  # the first one only warms up
        text = provider.processor.tokenizer.decode(tokens.repeat(1, size // tokens.shape[1])[0])
        said = [{"role": "user", "content": text}]
        endings = [rule.question(order) for order in ORDERS]
        ids = provider._move_inputs_to_model_device({"input_ids": provider._chat_inputs(
            [{"role": "user", "content": [{"type": "text", "text": text}]}])["input_ids"]})["input_ids"]
        with torch.no_grad():
            held = model(input_ids=ids[:, :-8], use_cache=True, logits_to_keep=1).past_key_values
            rows.append({
                "context_tokens": float(ids.shape[1]), "read_seconds": clock(lambda: model(input_ids=ids, use_cache=True, logits_to_keep=1)),
                "asked_seconds": clock(lambda: provider.answer_probabilities(said, endings, NUMBERS)),
                "rest_seconds": clock(lambda: model(input_ids=ids[:, -8:], past_key_values=fork_cache(held), use_cache=True, logits_to_keep=1)),
            })
        rows[-1]["added_when_reused"] = rows[-1]["asked_seconds"] + rows[-1]["rest_seconds"] - rows[-1]["read_seconds"]
    return rows[1:]


def main(argv: list[str] | None = None, *, expected: str | None = CASES_SHA256) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.response_mode.run")
    parser.add_argument("command", choices=("make", "tune", "sheets", "check", "human", "score", "time"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--resume", action="store_true", help="go on with a run that stopped; only after the person said so")
    parser.add_argument("--health-url", help="production's /health; needed for a real run")
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--model-revision")
    args = parser.parse_args(argv)
    work: Path = args.work
    if args.command in ("make", "time"):
        if not args.dummy and subprocess.run(["git", "status", "--porcelain"], cwd=HERE, capture_output=True, text=True, check=True).stdout:
            raise SystemExit("refused: the work tree has uncommitted changes")
        if not args.dummy and args.command == "make" and not args.health_url:
            raise SystemExit("refused: a real run needs --health-url")
    if args.command != "time":
        if args.cases is None:
            raise SystemExit("refused: --cases is needed")
        given, mark = scenes(args.cases, expected=expected), fingerprint(args.cases)
    if args.command in ("make", "time"):
        if not work.exists():
            new_run_dir(work)
        model, seed = (Dummy(), lambda _: None) if args.dummy else load_real(
            ModelOverride(provider="transformers", model_id=MODEL_ID, revision=args.model_revision, hf_home=args.hf_home))
        if args.command == "time":
            write_new(work / "time.json", delay(model))
            return 0
        real: dict[str, Any] = {} if args.dummy else {"well": lambda: production_is_well(args.health_url), "free": gpu_free_gib}
        try:
            make(work, given, mark, model, seed, resume=args.resume, **real)
        except Stopped as reason:
            print(f"stopped: {reason}")
            return 1
        return 0
    rows = results(work, given, mark)
    if args.command == "tune":
        found = tune(given, rows)
        write_new(work / "limits.json", found)
        print(json.dumps(found))
    elif args.command == "sheets":
        sheets(work, given, rows)
    elif args.command == "check":
        check(work, given, rows)
    else:
        judges = judged(work)
        by_person, matching = person(work, judges)
        wanted = min(AGREED_NEEDED, len(to_check(judges)[1]))
        print(f"the person agrees with the judges on {matching} of {len(to_check(judges)[1])}")
        if matching < wanted:
            raise SystemExit("stop: the labels are not used")  # the right modes were not compared
        if args.command == "score":
            limits = json.loads((work / "limits.json").read_text(encoding="utf-8"))["limits"]
            found = score(given, rows, judges, by_person, tuple(limits))
            write_new(work / "decision.json", found)
            print(json.dumps(found, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
