"""R24 stage 1 (#323): the manifest of a copy, and the refusal BEFORE the first start.  Made-up talk, dummy model."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from typing import Any

import pytest

from hiori.backup import bundle
from hiori.backup.__main__ import main
from hiori.backup.counts import _records
from hiori.backup.manifest import MANIFEST_NAME, BackupRefused, Manifest, digest_of
from hiori.runtime.event_journal import EventJournalLease, EventJournalLoadError

CHILD = Path(__file__).resolve().parent / "backup_child.py"
ROOT = CHILD.parents[1]
PARTS = ("chroma", "experience", "private/state_wal", "private/chat_log", "private/chat_turns", "event_journal.jsonl", "agent_state.json", "")
EXAMPLES = {"discord_bridge.yaml": "discord_bridge.yaml.example", "hiori-llama.service": "llama/hiori-llama.service.example"}
COMMIT = ("0123456789abcdef0123456789abcdef01234567", False)
KEY = "private/r18/obligation.key"
KEY_BYTES = b"made-up-key-made-up-key-made-up!"


def command(root: Path, turns: int, mode: str = "") -> list[str]:
    return [sys.executable, str(CHILD), str(root), str(turns), *([mode] if mode else [])]


ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}


def run(root: Path, turns: int, mode: str = "") -> dict[str, Any]:
    done = subprocess.run(command(root, turns, mode), capture_output=True, text=True, timeout=300, env=ENV, check=False)
    if mode in ("finalize", "idle"):
        assert done.returncode == -signal.SIGKILL, done.stderr[-2000:]
        return {}
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.splitlines()[-1])  # type: ignore[no-any-return]


def content(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def outside(root: Path) -> dict[str, Path]:
    return {name: root / "config.yaml" if name == "config.yaml" else root / "elsewhere" / Path(name).name for name in bundle.OUTSIDE}


def create(root: Path, target: Path) -> Manifest:
    models = [bundle.ModelEntry(name="model.gguf", sha256="a" * 64, source="recorded")]
    return bundle.create(root, outside(root), target, commit=COMMIT, models=models)


def refused(code: str, call: Callable[[], object]) -> str:
    with pytest.raises(BackupRefused) as caught:
        call()
    assert caught.value.code == code, str(caught.value)
    return str(caught.value)


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """live/ (stopped after 6 turns), copy/ (its copy), old/ (the copy after the first 3 turns)."""

    base = tmp_path_factory.mktemp("backup")
    live = base / "live"
    (live / "elsewhere").mkdir(parents=True)
    text = (ROOT / "config.yaml").read_text(encoding="utf-8")
    assert text.count("chat_turns:\n  enabled: false") == 1
    (live / "config.yaml").write_text(text.replace("chat_turns:\n  enabled: false", "chat_turns:\n  enabled: true"), encoding="utf-8")
    for name in bundle.OUTSIDE[1:]:
        example = EXAMPLES.get(Path(name).name)  # the repository's own examples: they must not look like secrets
        text = (ROOT / "deploy" / example).read_text(encoding="utf-8") if example else f"# made up: {name}\n"
        (live / "elsewhere" / Path(name).name).write_text(text, encoding="utf-8")
    run(live, 3)
    create(live, base / "old")
    run(live, 3)
    before = content(live)
    create(live, base / "copy")
    assert content(live) == before  # the source is never written
    return base


@pytest.fixture
def copy(made: Path, tmp_path: Path) -> Path:
    shutil.copytree(made / "copy", tmp_path / "copy")
    return tmp_path / "copy"


@pytest.fixture
def live(made: Path, tmp_path: Path) -> Path:
    shutil.copytree(made / "live", tmp_path / "live")
    return tmp_path / "live"


def test_a_true_copy_is_restored_starts_and_holds_the_same(made: Path, tmp_path: Path) -> None:
    manifest = bundle.verify(made / "copy")
    counts = manifest.counts
    assert counts.chroma["hippocampus"] == counts.experiences == counts.journal_last_sequence == counts.agent_state_last_sequence == 6
    assert counts.sqlite["private/chat_log/chat_log.sqlite3"]["chat_turns"] > 0
    assert counts.sqlite["private/chat_turns/chat_turns.sqlite3"]["turns"] == 6
    assert "private/subject_history/subject_history.sqlite3" in counts.sqlite
    paths = {entry.path for entry in manifest.files}
    assert set(bundle.OUTSIDE) <= paths and not any(path.endswith(".lock") for path in paths)

    before = content(made / "copy")
    there = tmp_path / "another" / "place"
    there.parent.mkdir()
    assert bundle.restore(made / "copy", there) == manifest
    assert content(there) == content(made / "copy") == before
    assert all(not path.stat().st_mode & 0o077 for path in [there, *there.rglob("*")])
    assert os.listdir(there.parent) == ["place"]  # no working directory is left

    assert run(there, 0) == {"episodes": 6, "experiences": 6, "sequence": 6}
    after = bundle.after_start(there)
    assert after.counts == () and after.open_work == () and after.files.missing == () and after.files.extra == ()
    # what a start writes: Chroma's own files and the WAL's boot anchor, nothing of the Journal or the other stores
    assert all(name.startswith(".suzka/chroma/") or name == ".suzka/private/state_wal/boot_anchor.json" for name in after.files.changed)
    refused("FILE_EXTRA", lambda: bundle.verify(there))  # the lock file: this check is for BEFORE the first start

    assert run(there, 1)["episodes"] == 7
    assert any(line.startswith("journal_last_sequence: 6 -> 7") for line in bundle.after_start(there).counts)


def test_one_changed_bit_in_any_file_is_refused(copy: Path, tmp_path: Path) -> None:
    names = [name for name in content(copy) if name != MANIFEST_NAME and (copy / name).stat().st_size]
    assert len(names) > 20
    for name in names:
        path = copy / name
        raw = path.read_bytes()
        path.write_bytes(raw[: len(raw) // 2] + bytes([raw[len(raw) // 2] ^ 1]) + raw[len(raw) // 2 + 1 :])
        assert name in refused("FILE_CHANGED", lambda: bundle.verify(copy))
        path.write_bytes(raw)
    bundle.verify(copy)


def test_any_missing_file_is_refused(copy: Path) -> None:
    for name in content(copy):
        away = copy.parent / "away"
        (copy / name).rename(away)
        refused("MANIFEST_MISSING" if name == MANIFEST_NAME else "FILE_MISSING", lambda: bundle.verify(copy))
        away.rename(copy / name)
    bundle.verify(copy)


# made-up talk writes no Decision, so an older SubjectHistory is the same file: only "missing" can be tried
@pytest.mark.parametrize(("how", "part"), [("missing", part) for part in (*PARTS, "private/subject_history")] + [("older", part) for part in PARTS])
def test_a_part_that_is_missing_or_older_is_refused_and_nothing_is_put_there(made: Path, copy: Path, tmp_path: Path, part: str, how: str) -> None:
    path = copy / ".suzka" / part
    shutil.rmtree(path) if path.is_dir() else path.unlink()
    if how == "older":
        source = made / "old" / ".suzka" / part
        shutil.copytree(source, path) if source.is_dir() else shutil.copy2(source, path)
    with pytest.raises(BackupRefused, match="^FILE_"):
        bundle.restore(copy, tmp_path / "there")
    assert sorted(os.listdir(tmp_path)) == ["copy"]


def test_a_whole_older_copy_passes_and_shows_its_time_and_number(made: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # it cannot be refused: the person reads the first two lines
    assert main(["verify", str(made / "old")]) == 0
    shown = capsys.readouterr().out
    assert f"写した日時: {bundle.load(made / 'old').copied_at}" in shown and "最後の番号: 3(Journal)、3(状態)" in shown
    assert "作り話" not in shown


def test_extra_files_and_links_are_refused(copy: Path) -> None:
    extra = copy / ".suzka" / "chroma" / "extra"
    extra.write_text("x")
    refused("FILE_EXTRA", lambda: bundle.verify(copy))
    extra.unlink()
    extra.symlink_to("/dev/null")
    refused("STRANGE_FILE", lambda: bundle.verify(copy))
    extra.unlink()
    (copy / ".suzka" / ".event_journal.jsonl.lock").touch()
    refused("FILE_EXTRA", lambda: bundle.verify(copy))


def rewrite(copy: Path, change: Callable[[dict[str, Any]], object]) -> None:
    """A manifest that is well formed and agrees with itself, but says something else."""

    body = json.loads((copy / MANIFEST_NAME).read_text(encoding="utf-8"))
    change(body)
    body["digest"] = digest_of(body)
    (copy / MANIFEST_NAME).write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")


COUNT_CHANGES: list[tuple[str, Callable[[dict[str, Any]], object]]] = [
    (name, lambda counts, name=name: counts.update({name: counts[name] + 1}))  # type: ignore[misc]
    for name in ("journal_last_sequence", "journal_live_records", "journal_archive_alerts", "agent_state_last_sequence", "experiences", "semantic")
] + [
    ("journal_last_record_hash", lambda counts: counts.update(journal_last_record_hash="0" * 64)),
    ("chroma", lambda counts: counts["chroma"].update(hippocampus=5)),
    ("sqlite", lambda counts: counts["sqlite"]["private/chat_turns/chat_turns.sqlite3"].update(turns=5)),
]


@pytest.mark.parametrize(("name", "change"), COUNT_CHANGES, ids=[name for name, _ in COUNT_CHANGES])
def test_a_count_or_last_number_that_differs_is_refused(copy: Path, name: str, change: Callable[[dict[str, Any]], object]) -> None:
    rewrite(copy, lambda body: change(body["counts"]))
    assert name in refused("COUNT_DIFFERS", lambda: bundle.verify(copy))


def test_records_are_counted_by_id_not_by_file(tmp_path: Path) -> None:
    # the dummy talk makes no Semantic record, so the counter itself is tried here
    for name in ("a/0.json", "a/1.json", "b/0.json", "empty/note.txt"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("{}")
    assert _records(tmp_path) == 2 and _records(tmp_path / "none") == 0


def test_a_missing_damaged_or_unknown_manifest_is_refused(copy: Path, tmp_path: Path) -> None:
    path = copy / MANIFEST_NAME
    raw = path.read_bytes()
    for damaged in (b"", b"[]", raw[:-20], raw.replace(b'"experiences": 6', b'"experiences": 7'), raw.replace(b'"semantic": 0', b'"semantic": 0, "semantic": 0')):
        assert damaged != raw
        path.write_bytes(damaged)
        refused("MANIFEST_DAMAGED", lambda: bundle.restore(copy, tmp_path / "there"))
    path.write_bytes(raw)
    rewrite(copy, lambda body: body.update(format="hiori.backup-manifest/v2"))
    refused("MANIFEST_UNKNOWN_VERSION", lambda: bundle.restore(copy, tmp_path / "there"))
    path.write_bytes(raw)
    rewrite(copy, lambda body: body["files"].append({"path": "zz/../../out", "sha256": "0" * 64, "size": 0}))
    refused("MANIFEST_DAMAGED", lambda: bundle.verify(copy))
    path.unlink()
    refused("MANIFEST_MISSING", lambda: bundle.restore(copy, tmp_path / "there"))
    assert os.listdir(tmp_path) == ["copy"]


def test_a_place_that_is_not_empty_is_refused_and_kept(made: Path, tmp_path: Path) -> None:
    there = tmp_path / "there"
    there.mkdir()
    (there / "mine").write_text("keep")
    refused("TARGET_NOT_EMPTY", lambda: bundle.restore(made / "copy", there))
    refused("TARGET_NOT_EMPTY", lambda: create(made / "live", there))
    assert content(tmp_path) == {"there/mine": hashlib.sha256(b"keep").hexdigest()}
    (there / "mine").unlink()
    bundle.restore(made / "copy", there)  # an empty directory is fine


def test_no_copy_while_the_api_runs(live: Path, tmp_path: Path) -> None:
    child = subprocess.Popen(command(live, 0, "wait"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=ENV)
    try:
        assert child.stdout is not None and child.stdout.readline() == "UP\n"
        refused("RUNNING", lambda: create(live, tmp_path / "out"))
        assert not (tmp_path / "out").exists()
        child.communicate(timeout=60)
    finally:
        child.kill()
        child.wait()
    create(live, tmp_path / "out")


def test_no_api_can_start_during_the_copy_and_another_writer_is_noticed(live: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real, tried = bundle._copy_tree, []

    def busy(source: Path, target: Path, names: Any) -> dict[str, str]:
        with pytest.raises(EventJournalLoadError):
            EventJournalLease(live / ".suzka" / "event_journal.jsonl")
        tried.append(source)
        done = real(source, target, names)
        (live / ".suzka" / "agent_state.json").touch()
        return done

    monkeypatch.setattr(bundle, "_copy_tree", busy)
    refused("CHANGED_WHILE_COPYING", lambda: create(live, tmp_path / "out"))
    assert tried and sorted(os.listdir(tmp_path)) == ["live"]


def test_after_a_kill_in_a_turn_no_copy_until_one_normal_start_and_stop(live: Path, tmp_path: Path) -> None:
    run(live, 1, "finalize")
    assert "transactions" in refused("UNFINISHED_WORK", lambda: create(live, tmp_path / "out"))
    seen = run(live, 0)  # the start finishes the turn
    counts = create(live, tmp_path / "out").counts
    assert (counts.chroma["hippocampus"], counts.experiences, counts.agent_state_last_sequence) == (seen["episodes"], seen["experiences"], seen["sequence"]) == (7, 7, 7)


def test_a_kill_between_turns_leaves_a_state_that_can_be_copied_and_started(live: Path, tmp_path: Path) -> None:
    run(live, 1, "idle")
    assert create(live, tmp_path / "out").counts.experiences == 7
    bundle.restore(tmp_path / "out", tmp_path / "there")
    assert run(tmp_path / "there", 0) == {"episodes": 7, "experiences": 7, "sequence": 7}
    assert bundle.after_start(tmp_path / "there").counts == ()


@pytest.mark.parametrize("part", ["chroma", "experience", "event_journal.jsonl", "agent_state.json", "private/state_wal", "private/subject_history", ".event_journal.jsonl.lock"])
def test_a_source_without_a_needed_part_is_not_copied(live: Path, tmp_path: Path, part: str) -> None:
    path = live / ".suzka" / part
    shutil.rmtree(path) if path.is_dir() else path.unlink()
    refused("NOT_A_STATE" if part.endswith(".lock") else "STATE_INCOMPLETE", lambda: create(live, tmp_path / "out"))


def test_the_obligation_key_is_named_and_left_out(live: Path, tmp_path: Path) -> None:
    (live / ".suzka" / KEY).parent.mkdir(mode=0o700)
    (live / ".suzka" / KEY).write_bytes(KEY_BYTES)
    manifest = create(live, tmp_path / "out")
    assert manifest.set_aside == (f".suzka/{KEY}",)
    assert not list((tmp_path / "out").rglob("obligation.key"))
    assert not any(KEY_BYTES in path.read_bytes() for path in (tmp_path / "out").rglob("*") if path.is_file())


@pytest.mark.parametrize("line", ["HF_TOKEN=made-up", "Environment=DISCORD_TOKEN=made-up", 'token: "made-up"', "x: hf_" + "a" * 30])
def test_a_secret_in_an_outside_file_is_refused_without_showing_it(live: Path, tmp_path: Path, line: str) -> None:
    path = outside(live)["units/hiori-llama.service"]
    path.write_text(f"[Service]\n{line}\n", encoding="utf-8")
    text = refused("SECRET_IN_FILE", lambda: create(live, tmp_path / "out"))
    assert "line 2" in text and "made-up" not in text and "aaaa" not in text


def test_the_outside_files_are_exactly_the_closed_list(live: Path, tmp_path: Path) -> None:
    models = [bundle.ModelEntry(name="m", sha256="a" * 64, source="recorded")]
    for files in ({**outside(live), "discord/discord.token": live / "config.yaml"}, {"config.yaml": live / "config.yaml"}):
        refused("OUTSIDE_FILES", lambda: bundle.create(live, files, tmp_path / "out", commit=COMMIT, models=models))
    outside(live)["discord/discord_bridge.yaml"].unlink()
    refused("OUTSIDE_FILES", lambda: create(live, tmp_path / "out"))


@pytest.mark.parametrize("path", ["/somewhere/agent_state.json", "other/agent_state.json", ".suzka/../agent_state.json"])
def test_a_store_outside_the_state_directory_is_refused(live: Path, tmp_path: Path, path: str) -> None:
    config = live / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace(".suzka/agent_state.json", path), encoding="utf-8")
    assert "agent_state.path" in refused("STATE_ELSEWHERE", lambda: create(live, tmp_path / "out"))


def test_a_target_inside_the_state_is_refused(live: Path) -> None:
    refused("TARGET_IN_STATE", lambda: create(live, live / ".suzka" / "out"))


def test_the_command_line(live: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    files = outside(live)
    git = ["git", "-C", str(live), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "init", "-q", str(live)], check=True)
    subprocess.run([*git, "add", "config.yaml"], check=True)
    subprocess.run([*git, "-c", "commit.gpgsign=false", "commit", "-qm", "x"], check=True)
    model, sums = tmp_path / "small.gguf", tmp_path / "SHA256SUMS"
    model.write_bytes(b"weights")
    sums.write_text(f"{'b' * 64}  /opt/x/model.gguf\n")
    units = [part for name, path in files.items() if name.startswith("units/") for part in ("--unit", str(path))]
    args = ["create", "--root", str(live), "--config", str(files["config.yaml"]), "--discord-config", str(files["discord/discord_bridge.yaml"]),
            "--discord-state", str(files["discord/discord_bridge_state.json"]), *units, "--model-file", str(model), "--model-sums", str(sums)]
    assert main([*args, str(tmp_path / "out")]) == 0, capsys.readouterr().err
    assert "まだ暗号化されていません" in capsys.readouterr().out
    manifest = bundle.load(tmp_path / "out")
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert (manifest.code_commit, manifest.code_modified) == (head, False)
    assert [(m.name, m.sha256, m.source) for m in manifest.models] == [
        ("small.gguf", hashlib.sha256(b"weights").hexdigest(), "computed"), ("model.gguf", "b" * 64, "recorded")]

    assert main(["restore", str(tmp_path / "out"), str(tmp_path / "there")]) == 0
    run(tmp_path / "there", 0)
    assert main(["after-start", str(tmp_path / "there")]) == 0
    assert "件数と最後の番号は写しと同じです" in capsys.readouterr().out
    assert main(["restore", str(tmp_path / "out"), str(tmp_path / "there")]) == 1
    assert "拒否しました: TARGET_NOT_EMPTY" in capsys.readouterr().err
