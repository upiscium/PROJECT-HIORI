"""R24 stage 2 (#323): the two encrypted bundles, from the stopped subject to a start somewhere else.

Made-up talk, dummy model, keys made here and thrown away.  Needs ``age``, ``age-keygen`` and a private mount namespace.  Where they
are missing these tests FAIL: they are never skipped, because a skipped test would look like a proof."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from typing import NamedTuple

import pytest

from hiori.backup import bundle, sealed
from hiori.backup.manifest import BackupRefused
from hiori.r18.target_init import initialize
from test_backup import ENV, ROOT, content, outside, refused, run

R18 = ".suzka/private/r18"
# what must never be found outside the source, the bundles' insides and the restored place
PLAIN = ("作り話".encode(), json.dumps("作り話").encode()[1:-1], b"SQLite format 3", b"journal_last_sequence")


def age_tool(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        pytest.fail(f"{name} is needed to prove the encryption (nix shell nixpkgs#age, or apt-get install age)")
    return found


class Key(NamedTuple):
    private: str
    public: Path


def new_key(directory: Path, name: str) -> Key:
    made = subprocess.run([age_tool("age-keygen")], capture_output=True, text=True, check=True).stdout
    private = next(line for line in made.splitlines() if line.startswith("AGE-SECRET-KEY-"))
    public = directory / f"{name}.pub"
    public.write_text(next(line.split(": ")[1] for line in made.splitlines() if "public key" in line) + "\n")
    return Key(private, public)


class World(NamedTuple):
    base: Path
    live: Path  # stopped; semantic record, Decisions, similarity index; no obligation.key (production today)
    out: Path  # its bundles
    memory: Key
    secret: Key

    @property
    def keys(self) -> str:
        return f"{self.memory.private}\n{self.secret.private}\n"


def cli(args: list[str], *, keys: str = "", tmp: Path) -> subprocess.CompletedProcess[str]:
    tmp.mkdir(exist_ok=True)
    return subprocess.run([sys.executable, "-m", "hiori.backup", *args], input=keys, capture_output=True, text=True, timeout=300, cwd=ROOT, env={**ENV, "TMPDIR": str(tmp)}, check=False)


def create_args(live: Path, memory: Path, secret: Path, out: Path) -> list[str]:
    files = outside(live)
    units = [part for name, path in files.items() if name.startswith("units/") for part in ("--unit", str(path))]
    return ["create", "--root", str(live), "--config", str(files["config.yaml"]), "--discord-config", str(files["discord/discord_bridge.yaml"]),
            "--discord-state", str(files["discord/discord_bridge_state.json"]), *units, "--code", str(live), "--model-sums", str(live / "SHA256SUMS"),
            "--memory-key", str(memory), "--secret-key", str(secret), str(out)]


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    age_tool("age")
    base = tmp_path_factory.mktemp("sealed")
    live = base / "live"
    (live / "elsewhere").mkdir(parents=True)
    text = (ROOT / "config.yaml").read_text(encoding="utf-8")
    for section in ("chat_turns", "memory_index", "r19"):  # on in production, like SubjectHistory; R18 is off
        assert text.count(f"{section}:\n  enabled: false") == 1
        text = text.replace(f"{section}:\n  enabled: false", f"{section}:\n  enabled: true")
    (live / "config.yaml").write_text(text, encoding="utf-8")
    for name in bundle.OUTSIDE[1:]:
        (live / "elsewhere" / Path(name).name).write_text("# made up\n", encoding="utf-8")
    (live / "elsewhere" / "discord.token").write_text("made-up-discord-token")
    (live / "SHA256SUMS").write_text(f"{'b' * 64}  /opt/x/model.gguf\n")
    git = ["git", "-C", str(live), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", "init", "-q", str(live)], check=True)
    subprocess.run([*git, "add", "config.yaml"], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)
    run(live, 2, "rich")
    memory, secret = new_key(base, "memory"), new_key(base, "secret")
    before = content(live)
    done = cli(create_args(live, memory.public, secret.public, base / "out"), tmp=base / "tmp")
    assert done.returncode == 0, done.stderr
    assert content(live) == before
    return World(base, live, base / "out", memory, secret)


def unseal(world: World, out: Path, keys: str | None = None) -> bundle.Manifest:
    """In this process, for the many refusals; the command line does the same in its private place."""

    work = out.parent / "unseal"
    work.mkdir()
    try:
        return sealed.unseal(out, work, age=age_tool("age"), keys=sealed.read_keys(world.keys if keys is None else keys))[1]
    finally:
        shutil.rmtree(work)


@pytest.fixture
def out(world: World, tmp_path: Path) -> Path:
    shutil.copytree(world.out, tmp_path / "out")
    return tmp_path / "out"


def reindex(out: Path) -> None:
    """Make the index agree with changed bundles, so that only age can notice."""

    body = json.loads((out / "index.json").read_text())
    for entry in body["bundles"]:
        raw = (out / entry["name"]).read_bytes()
        entry.update(sha256=hashlib.sha256(raw).hexdigest(), size=len(raw))
    (out / "index.json").write_text(json.dumps(body))


def plain_files(root: Path) -> list[str]:
    return [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and any(mark in p.read_bytes() for mark in PLAIN)]


def test_from_the_stopped_subject_to_a_start_elsewhere(world: World, tmp_path: Path) -> None:
    there, tmp = tmp_path / "there", tmp_path / "tmp"
    checked = cli(["check", str(world.out)], keys=world.keys, tmp=tmp)
    assert checked.returncode == 0 and "照合が通りました" in checked.stdout, checked.stderr
    assert sorted(os.listdir(tmp_path)) == ["tmp"] and os.listdir(tmp) == []  # nothing is left, not even the mount point
    done = cli(["restore", str(world.out), str(there)], keys=world.keys, tmp=tmp)
    assert done.returncode == 0, done.stderr
    assert "秘密の束の中身: なし(空の束)" in done.stdout and "写した日時: " in done.stdout and "最後の番号: " in done.stdout
    counts = bundle.load(there).counts
    history = counts.sqlite["private/subject_history/subject_history.sqlite3"]
    assert counts.semantic >= 1 and history["history_decisions"] >= 1 and counts.chroma["cortex"] >= 1
    assert counts.sqlite["private/memory_index/memory_index.sqlite3"]["vectors"] >= 4
    source = {name: digest for name, digest in content(world.live).items() if name.startswith(".suzka/") and name != ".suzka/.event_journal.jsonl.lock"}
    assert {name: digest for name, digest in content(there).items() if name.startswith(".suzka/")} == source
    assert not any(b"made-up-discord-token" in path.read_bytes() for path in there.rglob("*") if path.is_file())
    run(there, 0)
    after = cli(["after-start", str(there)], tmp=tmp)
    assert after.returncode == 0, after.stdout + after.stderr
    changed = {line.strip() for line in after.stdout.splitlines() if line.startswith("  ")}
    # with production's settings the Scheduler and the driver go on by themselves: new Journal events, but no memory changes
    assert "進んだもの: journal_last_sequence" in after.stdout and "写しのものは全部あります" in after.stdout
    assert not any(line.startswith(("進んだもの: chroma", "進んだもの: experiences", "進んだもの: semantic")) for line in after.stdout.splitlines())
    assert not any(name.startswith((".suzka/experience/records/", ".suzka/semantic/records/", ".suzka/private/chat_log/")) for name in changed), changed
    assert os.listdir(tmp) == [] and sorted(os.listdir(tmp_path)) == ["there", "tmp"]


def test_outside_the_bundles_only_names_sizes_hashes_and_the_time_are_said(world: World, tmp_path: Path) -> None:
    assert sorted(os.listdir(world.out)) == ["index.json", "memory.age", "secrets.age"]
    body = json.loads((world.out / "index.json").read_text())
    assert set(body) == {"format", "copied_at", "bundles"} and all(set(entry) == {"name", "sha256", "size"} for entry in body["bundles"])
    assert plain_files(world.out) == []
    assert all(path.stat().st_mode & 0o077 == 0 for path in world.out.iterdir())
    said = cli(["inspect", str(world.out)], tmp=tmp_path / "tmp")
    assert said.returncode == 0 and "件数" not in said.stdout and "番号" not in said.stdout
    # and what `create` prints: production's screen
    again = cli(create_args(world.live, world.memory.public, world.secret.public, tmp_path / "out"), tmp=tmp_path / "tmp")
    assert again.returncode == 0 and "件数" not in again.stdout and "番号" not in again.stdout and "API を止めておく必要があったのは" in again.stdout


def test_the_obligation_key_travels_only_in_its_own_bundle(world: World, tmp_path: Path) -> None:
    live = tmp_path / "live"
    shutil.copytree(world.live, live)
    config = live / "config.yaml"
    text = config.read_text(encoding="utf-8")
    assert text.count("r18:\n  enabled: false") == 1
    config.write_text(text.replace("r18:\n  enabled: false", "r18:\n  enabled: true"), encoding="utf-8")
    (live / R18).mkdir(mode=0o700)
    initialize(live / R18 / "target.sqlite3")
    key = (live / R18 / "obligation.key").read_bytes()
    run(live, 1)
    done = cli(create_args(live, world.memory.public, world.secret.public, tmp_path / "out"), tmp=tmp_path / "tmp")
    assert done.returncode == 0, done.stderr
    # outside, nobody can tell from its size whether the key is in it
    assert (tmp_path / "out" / "secrets.age").stat().st_size == (world.out / "secrets.age").stat().st_size
    identity = tmp_path / "identity"
    identity.write_text(world.memory.private)
    memory = subprocess.run([age_tool("age"), "-d", "-i", str(identity), str(tmp_path / "out" / "memory.age")], capture_output=True, check=True).stdout
    assert key not in memory and b"target.sqlite3" in memory
    # the memory key does not open the secrets
    assert subprocess.run([age_tool("age"), "-d", "-i", str(identity), str(tmp_path / "out" / "secrets.age")], capture_output=True, check=False).returncode != 0
    done = cli(["restore", str(tmp_path / "out"), str(tmp_path / "there")], keys=world.keys, tmp=tmp_path / "tmp")
    assert done.returncode == 0 and "秘密の束の中身: .suzka/private/r18/obligation.key" in done.stdout, done.stderr
    back = tmp_path / "there" / R18 / "obligation.key"
    assert back.read_bytes() == key and back.stat().st_mode & 0o777 == 0o600
    run(tmp_path / "there", 0)  # R18 is on: it starts with this key and this target
    assert cli(["after-start", str(tmp_path / "there")], tmp=tmp_path / "tmp").returncode == 0


def test_a_wrong_missing_or_unreadable_key_is_refused(world: World, out: Path) -> None:
    other = new_key(out.parent, "other")
    for keys in (other.private, world.secret.private, world.memory.private):  # neither, only one, only the other one
        refused("WRONG_KEY", lambda: unseal(world, out, keys))
    refused("KEY_MISSING", lambda: unseal(world, out, "not a key"))
    text = refused("KEY_UNREADABLE", lambda: unseal(world, out, world.memory.private[:-3] + "QQQ"))
    assert world.memory.private[20:40] not in text
    unseal(world, out)


@pytest.mark.parametrize("name", ["memory.age", "secrets.age"])
def test_a_cut_or_changed_bundle_is_refused(world: World, out: Path, name: str) -> None:
    path = out / name
    raw = path.read_bytes()
    size = len(raw)
    places = sorted({0, 30, size // 3, size // 2, size - 17, size - 1})
    for damaged in [raw[:at] for at in places] + [raw[:at] + bytes([raw[at] ^ 1]) + raw[at + 1 :] for at in places] + [raw + b"\0", raw[: size - size % 65536]]:
        if damaged == raw:
            continue
        path.write_bytes(damaged)
        refused("BUNDLE_CHANGED", lambda: unseal(world, out))
        reindex(out)  # and when the index was changed to agree: age itself
        with pytest.raises(BackupRefused) as caught:
            unseal(world, out)
        assert caught.value.code in ("BUNDLE_DAMAGED", "WRONG_KEY"), caught.value  # WRONG_KEY: the damage hit the part that names the key
        shutil.copy2(world.out / "index.json", out / "index.json")
    path.write_bytes(raw)
    unseal(world, out)


def test_plain_text_from_an_age_that_failed_is_not_used(world: World, out: Path) -> None:
    # damage in the padding at the very end: all files came out, and only age's exit code says that something is wrong
    failing = out.parent / "failing-age"
    failing.write_text(f'#!/bin/sh\n"{age_tool("age")}" "$@"\nexit 1\n')
    failing.chmod(0o700)
    (out.parent / "work").mkdir()
    refused("BUNDLE_DAMAGED", lambda: sealed.unseal(out, out.parent / "work", age=str(failing), keys=sealed.read_keys(world.keys)))


def test_bundles_of_different_runs_or_a_missing_one_are_refused(world: World, out: Path, tmp_path: Path) -> None:
    second = tmp_path / "second"
    assert cli(create_args(world.live, world.memory.public, world.secret.public, second), tmp=tmp_path / "tmp").returncode == 0
    shutil.copy2(second / "secrets.age", out / "secrets.age")
    refused("BUNDLE_CHANGED", lambda: unseal(world, out))
    reindex(out)
    refused("PAIR_DIFFERS", lambda: unseal(world, out))
    (out / "secrets.age").unlink()
    refused("BUNDLE_MISSING", lambda: unseal(world, out))
    (out / "index.json").write_text("{}")
    refused("INDEX_DAMAGED", lambda: unseal(world, out))
    (out / "index.json").unlink()
    refused("INDEX_MISSING", lambda: unseal(world, out))


def test_a_refused_restore_puts_nothing_anywhere(world: World, out: Path, tmp_path: Path) -> None:
    done = cli(["restore", str(out), str(tmp_path / "there")], keys=new_key(tmp_path, "other").private, tmp=tmp_path / "tmp")
    assert done.returncode == 1 and "拒否しました: WRONG_KEY" in done.stderr
    assert sorted(os.listdir(tmp_path)) == ["other.pub", "out", "tmp"] and os.listdir(tmp_path / "tmp") == []
    (tmp_path / "there").mkdir()
    (tmp_path / "there" / "mine").write_text("keep")
    done = cli(["restore", str(out), str(tmp_path / "there")], keys=world.keys, tmp=tmp_path / "tmp")
    assert done.returncode == 1 and "TARGET_NOT_EMPTY" in done.stderr and os.listdir(tmp_path / "there") == ["mine"]


def test_no_key_or_place_of_a_key_is_shown(world: World, tmp_path: Path) -> None:
    for keys in (world.keys, new_key(tmp_path, "other").private, world.memory.private[:-3] + "QQQ"):
        done = cli(["check", str(world.out)], keys=keys, tmp=tmp_path / "tmp")
        assert "SECRET-KEY" not in (done.stdout + done.stderr).upper() and keys.strip()[20:40] not in done.stdout + done.stderr


def test_the_encrypting_side_takes_two_different_public_keys_only(world: World, tmp_path: Path) -> None:
    private = tmp_path / "private"
    private.write_text(world.memory.private)
    nonsense = tmp_path / "nonsense"
    nonsense.write_text("ssh-ed25519 AAAA\n")
    broken = tmp_path / "broken"
    broken.write_text("age1madeup\n")
    for memory, code in ((private, "PRIVATE_KEY_HERE"), (nonsense, "PUBLIC_KEY_UNREADABLE"), (world.secret.public, "KEYS_NOT_SEPARATE"), (broken, "AGE_FAILED")):
        done = cli(create_args(world.live, memory, world.secret.public, tmp_path / "out"), tmp=tmp_path / "tmp")
        assert done.returncode == 1 and code in done.stderr, done.stderr
        assert not list(tmp_path.glob("*out*")) and os.listdir(tmp_path / "tmp") == []


def test_without_age_it_says_so(world: World, tmp_path: Path) -> None:
    done = cli(["--age", str(tmp_path / "none"), "check", str(world.out)], keys=world.keys, tmp=tmp_path / "tmp")
    assert done.returncode == 1 and "AGE_MISSING" in done.stderr


@pytest.mark.parametrize("what", ["create", "restore"])
@pytest.mark.parametrize("how", [signal.SIGKILL, signal.SIGTERM])
def test_a_kill_in_the_middle_leaves_no_plain_text(world: World, tmp_path: Path, what: str, how: signal.Signals) -> None:
    # an age that has done its work and then does not end: at this moment the plain text is in the working place
    slow, reached = tmp_path / "slow-age", tmp_path / "reached"
    slow.write_text(f'#!/bin/sh\n"{age_tool("age")}" "$@"\ntouch "{reached}"\nexec sleep 300\n')
    slow.chmod(0o700)
    args = create_args(world.live, world.memory.public, world.secret.public, tmp_path / "out") if what == "create" else ["restore", str(world.out), str(tmp_path / "there")]
    (tmp_path / "tmp").mkdir()
    child = subprocess.Popen([sys.executable, "-m", "hiori.backup", "--age", str(slow), *args], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             cwd=ROOT, env={**ENV, "TMPDIR": str(tmp_path / "tmp")}, start_new_session=True, text=True)
    try:
        assert child.stdin is not None
        child.stdin.write(world.keys)
        child.stdin.close()
        end = time.monotonic() + 120
        while not reached.exists():
            assert time.monotonic() < end and child.poll() is None
            time.sleep(0.02)
        inside = [line.split()[4] for line in Path(f"/proc/{child.pid}/mountinfo").read_text().splitlines() if str(tmp_path / "tmp") in line]
        assert len(inside) == 1 and plain_files(Path(f"/proc/{child.pid}/root{inside[0]}"))  # it really was there
        assert plain_files(tmp_path) == []  # and nowhere on the disk, even now
        child.send_signal(how)
        child.wait(timeout=60)
    finally:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    assert plain_files(tmp_path) == []
    left = sorted(p.name for p in tmp_path.iterdir() if "partial" in p.name)
    empty = list((tmp_path / "tmp").iterdir())
    if how is signal.SIGTERM:
        assert left == [] and empty == []
    else:
        assert all(directory.is_dir() and not os.listdir(directory) for directory in empty)  # the empty mount point
        assert len(left) == (1 if what == "create" else 0)  # half of the ENCRYPTED bundles


def test_what_a_kill_during_the_last_copy_leaves_is_named_until_it_is_removed(world: World, tmp_path: Path) -> None:
    left = tmp_path / ".there.partial-abc"
    left.mkdir()
    done = cli(["restore", str(world.out), str(tmp_path / "there")], keys=world.keys, tmp=tmp_path / "tmp")
    assert done.returncode == 1 and f"LEFTOVER: a killed run left this, remove it first: {left}" in done.stderr
    left.rmdir()
    assert cli(["restore", str(world.out), str(tmp_path / "there")], keys=world.keys, tmp=tmp_path / "tmp").returncode == 0


def _hostile(name: str, kind: bytes) -> Callable[[tarfile.TarFile], None]:
    def add(archive: tarfile.TarFile) -> None:
        item = tarfile.TarInfo(name)
        item.type, item.linkname = kind, "/etc/passwd"
        archive.addfile(item, io.BytesIO())
    return add


@pytest.mark.parametrize(("name", "kind"), [("../out-of-here", tarfile.REGTYPE), ("/out-of-here", tarfile.REGTYPE), ("link", tarfile.SYMTYPE), ("link", tarfile.LNKTYPE), ("pipe", tarfile.FIFOTYPE)])
def test_a_bundle_that_reaches_outside_is_refused(world: World, out: Path, name: str, kind: bytes) -> None:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:
        _hostile(name, kind)(archive)
    key = world.memory.public.read_text().strip()
    (out / "memory.age").write_bytes(subprocess.run([age_tool("age"), "-r", key], input=raw.getvalue(), capture_output=True, check=True).stdout)
    reindex(out)
    refused("BUNDLE_DAMAGED", lambda: unseal(world, out))
    assert not (out.parent / "out-of-here").exists()
