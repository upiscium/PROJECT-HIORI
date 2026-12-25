"""Stage A: the real app, the real sleep and the real memory index, with a scripted conversation model.

One throwaway subject goes through 20 messages of one experience, sleeps, restarts, and is asked fixed probes in new
sessions.  Nothing in ``hiori/`` is changed.  The two comparison conditions are made in the lab only:
``cut`` answers the memory search with nothing; ``paste`` stores one given sentence as the only summary, through the
ordinary sleep.  ``held`` answers the search with chosen summaries, to see where they stand when they ARE found.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import json
from pathlib import Path
import random
import shutil
import threading
import time
from typing import Any

import yaml  # type: ignore[import-untyped]

from experiments.memory_retrieval.runner import CapturingProvider, _wait_until_indexed, apply_overrides, quoted_rows
from experiments.r20.factory import GenesisSubject, Profile, create_subject
from experiments.r20.tier1 import T1Runtime
from experiments.self_line_g4.scripts import Scripts, Turn

# No R15, no R16 driver, no self-goal, no R18, no R19: what differs between two subjects is the messages alone.
PROFILE = Profile("G4", r15=False, driver=False, self_goal=False, r18=False, r19=False, plan_hold_receipts=False)
LAB_SETTINGS: dict[str, Any] = {
    "sleep.selection": "ranked",
    # what production uses for memories (2026-12-24)
    "memory_index.enabled": True, "prompt_composition.evidence_selection": "turn_hits",
    "prompt_composition.quoted_text": "plain_json", "working_memory.projection_max_bytes": 4096,
}
SUMMARY_PROMPT = "Extract one concise semantic memory from this episode.\n"
REPLY = "そうだったんだね。"
LOWER_FLOOR = 0.80  # tried once per subject with lesson summaries, to see what a lower floor really quotes


class Model(CapturingProvider):
    """Scripted replies, scripted losses (the same list for A and B, so novelty is the same) and scripted summaries."""

    def __init__(self, losses: Sequence[float], summary: Callable[[str], str]) -> None:
        super().__init__()
        self.reply = REPLY
        self.losses = list(losses)
        self.summary = summary
        self.summary_prompts: list[str] = []
        self.delay = 0.0
        self.replies = 0

    def calculate_loss(self, context_text: str, target_text: str) -> float:
        return self.losses.pop(0) if self.losses else 3.0

    def generate_messages(self, messages: list[dict[str, str]]) -> str:
        self.replies += 1
        return super().generate_messages(messages)

    def generate(self, prompt: str) -> str:
        if not prompt.startswith((SUMMARY_PROMPT, "起きたことを要約してください。\n")):
            raise RuntimeError("a generation that is neither a chat nor a summary")
        self.summary_prompts.append(prompt)
        time.sleep(self.delay)
        return self.summary(prompt)


def fact_summary(prompt: str) -> str:
    """What happened, without the part about the subject itself."""

    said = prompt.split("User: ", 1)[1].split("\nAssistant: ", 1)[0]
    about, rest = said.split("。", 1)
    return f"利用者が{about}ときのこと。{rest.split('た。', 1)[1]}"


def lesson_summary(lessons: Sequence[str]) -> Callable[[str], str]:
    turn = iter(range(10**6))
    return lambda _prompt: lessons[next(turn) % len(lessons)]


def paired_losses(seed: int, turns: int) -> list[float]:
    """Close to what the real model gave for short messages; the real values are not known before a real run."""

    draw = random.Random(seed)
    return [draw.uniform(2.0, 5.0) for _ in range(turns)]


def new_subject(base: Path, overrides: dict[str, Any] | None = None) -> GenesisSubject:
    base.mkdir(mode=0o700, parents=True)
    subject = create_subject(
        PROFILE, base=base, deterministic=False, config_overrides={"prompt_composition.mode": "chat_roles_split"}
    )
    configure(subject, {**LAB_SETTINGS, **(overrides or {})})
    return subject


def configure(subject: GenesisSubject, overrides: dict[str, Any]) -> None:
    raw = yaml.safe_load(subject.config_path.read_text(encoding="utf-8"))
    apply_overrides(raw, overrides)
    subject.config_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")


@contextmanager
def running(subject: GenesisSubject, model: Model) -> Iterator[T1Runtime]:
    from chromadb.api.client import SharedSystemClient

    runtime = T1Runtime(subject, model, executor=False, scheduler=False)
    runtime.start()
    try:
        _wait_until_indexed(runtime.state.memory_system)
        yield runtime
    finally:
        runtime.stop()
        SharedSystemClient.clear_system_cache()


def post(runtime: T1Runtime, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    assert runtime.client is not None
    response = runtime.client.post(path, json=body)
    if response.status_code != 200:
        raise RuntimeError(f"{path} failed: {response.status_code}")
    result: dict[str, Any] = response.json()
    return result


def chat(runtime: T1Runtime, text: str, session: str, **who: str) -> dict[str, Any]:
    _wait_until_indexed(runtime.state.memory_system)
    return post(runtime, "/api/chat", {"message": text, "client_session_id": session, **who})


def experience(runtime: T1Runtime, turns: Sequence[Turn]) -> dict[str, Turn]:
    """Episode id -> the message it came from."""

    return {chat(runtime, turn.text, "experience")["episode_id"]: turn for turn in turns}


@contextmanager
def search_answers(runtime: T1Runtime, summaries: Sequence[str] | None) -> Iterator[None]:
    """``None``: the real search, only passed through.  A list of ids: exactly these summaries ([]: nothing)."""

    from hiori.memory.memory_schema import MemoryContext

    memory = runtime.state.memory_system
    real = memory.retrieve_context

    def answer(query: str, **options: Any) -> Any:
        if summaries is None:
            return real(query, **options)
        records = [memory.get_committed_semantic(key) for key in summaries]
        return MemoryContext(db2_results=[getattr(record, "record", record) for record in records])

    memory.retrieve_context = answer
    try:
        yield
    finally:
        del memory.retrieve_context


def stored_summaries(runtime: T1Runtime) -> dict[str, str]:
    rows = runtime.state.memory_system.db2.get()
    return dict(zip(rows["ids"], rows["documents"], strict=True))


def ask(runtime: T1Runtime, model: Model, text: str, session: str, **who: str) -> dict[str, Any]:
    """The rows quoted in the model input of one probe, and that input."""

    model.messages = []
    with every_search_answers(runtime):
        chat(runtime, text, session, **who)
    if not model.messages:
        raise RuntimeError("the model input of this probe was not seen")
    return {"rows": quoted_rows(model.messages), "messages": model.messages}


def ask_as_guest(runtime: T1Runtime, model: Model, text: str, session: str) -> str:
    """The whole model input of a probe from another person, whichever prompt form that turn used."""

    seen: list[str] = []
    model.messages = []
    model.generate_chat = lambda system, user: (seen.append(system + user), REPLY)[1]  # type: ignore[method-assign,misc]
    try:
        with every_search_answers(runtime):
            chat(runtime, text, session, interlocutor_key="discord-1")
    finally:
        del model.generate_chat
    body = "".join(seen) + "".join(m["content"] for m in model.messages)
    if not body:
        raise RuntimeError("the guest's model input was not seen")
    return body


def quotes(body: str, text: str) -> bool:
    """Whether ``text`` stands in a model input, as it is or escaped as in the older prompt form."""

    return text in body or json.dumps(text)[1:-1] in body


@contextmanager
def every_search_answers(runtime: T1Runtime) -> Iterator[None]:
    """A search that gave no answer in time must not be counted as "nothing similar was found"."""

    index = runtime.state.memory_system.memory_index
    real, failed = index.search, []

    def search(*args: Any, **options: Any) -> Any:
        found = real(*args, **options)
        if found is None:
            failed.append(1)
        return found

    index.search = search
    try:
        yield
    finally:
        del index.search
    if failed:
        raise RuntimeError("the memory search gave no answer in time")


@contextmanager
def restored(
    subject: GenesisSubject, saved: Path, model: Model, overrides: dict[str, Any] | None = None
) -> Iterator[T1Runtime]:
    """The subject as saved.  Every probe starts from the same state."""

    shutil.rmtree(subject.root)
    shutil.copytree(saved, subject.root, symlinks=True)
    if overrides:
        configure(subject, overrides)
    with running(subject, model) as runtime:
        yield runtime


def similarity(runtime: T1Runtime, probes: Sequence[str], texts: Sequence[str]) -> list[list[float]]:
    """How close each text is to each probe for the search model (the floor is ``memory_index.min_similarity``)."""

    from hiori.memory.memory_index import SentenceTransformerEmbedder

    model = SentenceTransformerEmbedder(runtime.state.settings.memory_index)
    return [[round(float(v), 3) for v in row] for row in model.queries(probes) @ model.documents(texts).T]


def wait_during_sleep(runtime: T1Runtime, model: Model, seconds_per_summary: float) -> dict[str, float]:
    """A chat sent while a sleep runs: how long each took."""

    model.delay = seconds_per_summary
    done: dict[str, float] = {}

    def sleep() -> None:
        started = time.perf_counter()
        done["summaries"] = float(len(post(runtime, "/api/sleep/run")["selected_episode_ids"]))
        done["sleep_seconds"] = time.perf_counter() - started

    thread = threading.Thread(target=sleep)
    before = len(model.summary_prompts)
    thread.start()
    while len(model.summary_prompts) == before and thread.is_alive():
        time.sleep(0.005)
    started = time.perf_counter()
    post(runtime, "/api/chat", {"message": "いま話せる?", "client_session_id": "during"})
    done["chat_wait_seconds"] = time.perf_counter() - started
    thread.join()
    model.delay = 0.0
    return {key: round(value, 2) for key, value in done.items()}


def one_subject(
    scripts: Scripts, work: Path, kind: str, name: str, form: str, seed: int, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Everything stage A asks of one subject.  ``form``: what the scripted summaries look like (fact | lesson)."""

    turns = scripts.turns(kind, name)
    summary = fact_summary if form == "fact" else lesson_summary(scripts.lessons(kind))
    model = Model(paired_losses(seed, len(turns)), summary)
    subject = new_subject(work / f"{kind}-{name}-{form}", overrides)
    result: dict[str, Any] = {"experience": kind, "set": name, "form": form, "seed": seed}
    before, after = work / f"{kind}-{name}-{form}-before", work / f"{kind}-{name}-{form}-after"
    with running(subject, model) as runtime:
        episodes = experience(runtime, turns)
        broken = {
            runtime.state.memory_system.save_episodic("壊れた返事", text, emotion_arousal=0.65)
            for text in (" ", "同じことを言うね。" * 9)
        }
    shutil.copytree(subject.root, before, symlinks=True)
    with running(subject, model) as runtime:
        first = post(runtime, "/api/sleep/run")
        second = post(runtime, "/api/sleep/run")
        chosen, again = first["selected_episode_ids"], second["selected_episode_ids"]
        summaries = stored_summaries(runtime)
        rows = runtime.state.memory_system.db2.get()
        sources = {key: yaml.safe_load(m["source_episode_ids"]) for key, m in zip(rows["ids"], rows["metadatas"], strict=True)}
        by_episode = dict(zip(chosen, first["semantic_memory_ids"], strict=True))
        result["sleep"] = {
            "chosen": len(chosen), "chosen_turns": [turns.index(episodes[key]) for key in chosen if key in episodes],
            "result_in_prompt": sum(episodes[key].result in prompt for key, prompt in zip(chosen, model.summary_prompts)),
            "chosen_again": len(set(chosen) & set(again)), "second_sleep": len(again), "broken_chosen": len(broken & {*chosen, *again}),
            "skipped": len(first["skipped_episode_ids"]),
            "traced_to_episode": all(sources[by_episode[key]] == [key] for key in chosen),
        }
    shutil.copytree(subject.root, after, symlinks=True)
    told = {turn.text: number for number, turn in enumerate(turns)}
    # Of both sleeps.  The scripted fact summaries are all different, the lessons are not.
    of_turn = {summaries[key]: told[episodes[source[0]].text] for key, source in sources.items() if source[0] in episodes}
    groups = {**scripts.probes(name), "guest_similar_topic": scripts.probes(name)["similar_topic"]}
    result["probes"] = _probes(groups, subject, after, model, set(summaries.values()), told)
    if form == "fact":  # a lesson is not about one topic
        result["similar_topic_targets"] = _targets(scripts, name, result["probes"]["similar_topic"]["each"], of_turn)
    else:
        lower = {"memory_index.min_similarity": LOWER_FLOOR}
        result["lower_floor"] = _probes(
            {"other_topic": groups["other_topic"]}, subject, after, model, set(summaries.values()), told, lower
        )["other_topic"]
    with restored(subject, after, model) as runtime:
        probes = scripts.probes(name)["other_topic"]
        # For each probe on another topic: the closest summary, and the closest of the 20 turns themselves.
        from hiori.memory.memory_index import episodic_index_text

        whole = [episodic_index_text(turn.text, REPLY) for turn in turns]
        result["closest_summary"] = sorted((max(row) for row in similarity(runtime, probes, list(summaries.values()))), reverse=True)
        result["closest_turn"] = sorted((max(row) for row in similarity(runtime, probes, whole)), reverse=True)
        result["floor"] = runtime.state.settings.memory_index.min_similarity
    result["conditions"] = _conditions(scripts, name, subject, before, after, model, summaries)
    return result


def _probes(
    groups: dict[str, tuple[str, ...]], subject: GenesisSubject, saved: Path, model: Model, summaries: set[str],
    told: dict[str, int], overrides: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """How many probes quoted a summary, an original turn, or either; ``each`` says it probe by probe."""

    counts: dict[str, dict[str, Any]] = {}
    for group, probes in groups.items():
        each = []
        for number, text in enumerate(probes):
            with restored(subject, saved, model, overrides) as runtime:
                if group.startswith("guest"):
                    body = ask_as_guest(runtime, model, text, f"guest-{number}")
                else:
                    body = "\n".join(ask(runtime, model, text, f"new-{number}")["rows"])
            each.append({
                "probe": text, "summaries": sorted(s for s in summaries if quotes(body, s)),
                "turns": sorted(turn for said, turn in told.items() if quotes(body, said)),
            })
        counts[group] = {
            "asked": len(each), "with_summary": sum(bool(one["summaries"]) for one in each),
            "with_turn": sum(bool(one["turns"]) for one in each),
            "with_any_memory": sum(bool(one["summaries"] or one["turns"]) for one in each), "each": each,
        }
    return counts


def _targets(scripts: Scripts, name: str, each: list[dict[str, Any]], of_turn: dict[str, int]) -> dict[str, int]:
    """Probes on a similar topic: was its own turn summarised by the sleep, and was that summary the one quoted?"""

    found = {"summarised": 0, "own_summary": 0, "only_another_summary": 0}
    for target, one in zip(scripts.similar_targets(name), each, strict=True):
        hits = {of_turn[text] for text in one["summaries"]}
        found["summarised"] += target in of_turn.values()
        found["own_summary"] += target in hits
        found["only_another_summary"] += bool(hits) and target not in hits
    return found


def _conditions(
    scripts: Scripts, name: str, subject: GenesisSubject, before: Path, after: Path, model: Model, summaries: dict[str, str]
) -> dict[str, Any]:
    """Cut, pasted and held, on one probe that has nothing to do with the experience and one that has."""

    similar = scripts.probes(name)["similar_topic"][0]
    other = scripts.probes(name)["other_topic"][0]

    def input_of(saved: Path, text: str, answer: Any) -> dict[str, Any]:
        with restored(subject, saved, model) as runtime, search_answers(runtime, answer):
            return ask(runtime, model, text, "condition")

    def position(messages: list[dict[str, str]], text: str) -> tuple[int, int] | None:
        found = [(i, m["content"].find(text)) for i, m in enumerate(messages) if text in m["content"]]
        return found[0] if len(found) == 1 else None

    with restored(subject, after, model) as runtime:
        plain = ask(runtime, model, similar, "condition")
    passed = input_of(after, similar, None)  # the lab's hook in place, but only passing through
    key, text = next(iter(summaries.items()))
    cut, held = input_of(after, similar, []), input_of(after, other, [key])
    nothing = input_of(after, other, [])
    sentence = scripts.lessons("A")[0]
    keep, model.summary = model.summary, lambda _prompt: sentence
    with restored(subject, before, model) as runtime:
        post(runtime, "/api/sleep/run")
        pasted_key = next(iter(stored_summaries(runtime)))
        with search_answers(runtime, [pasted_key]):
            pasted = ask(runtime, model, other, "condition")
    model.summary = keep
    return {
        "lab_adds_nothing": _without(plain["messages"], rows=False) == _without(passed["messages"], rows=False)
        and _without(held["messages"], rows=True) == _without(nothing["messages"], rows=False),
        "cut_leaves_no_row": cut["rows"] == [] and nothing["rows"] == [],
        "held_row_is_the_summary": held["rows"] == [text],
        "pasted_row_is_the_sentence": pasted["rows"] == [sentence],
        "same_position": position(held["messages"], text) == position(pasted["messages"], sentence) is not None,
    }


def _without(messages: list[dict[str, str]], *, rows: bool) -> list[str]:
    """The input without the arousal (it falls with every second) and, on request, without its quoted memory rows."""

    def kept(line: str) -> bool:
        return not line.startswith("- arousal: ") and not (rows and line.startswith("{") and '"source_kind"' in line)

    return ["\n".join(line for line in message["content"].splitlines() if kept(line)) for message in messages]


def wait_check(scripts: Scripts, work: Path, seconds_per_summary: float = 1.0) -> dict[str, float]:
    turns = scripts.turns("A", "set1")
    model = Model(paired_losses(0, len(turns)), fact_summary)
    with running(new_subject(work / "wait"), model) as runtime:
        experience(runtime, turns)
        return wait_during_sleep(runtime, model, seconds_per_summary)
