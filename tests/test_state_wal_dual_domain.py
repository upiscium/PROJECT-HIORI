"""Dual-read hash-domain tests for the StateWAL (SUZKA -> HIORI rename prep).

Writing keeps the legacy ``suzka`` prefix; verification accepts ``suzka`` and
``hiori`` and nothing else.  A single constant (``_WRITE_PREFIX``) flips writes.
"""

import json
from pathlib import Path
from uuid import uuid4

import pytest

import suzka.runtime.state_wal as sw
from suzka.runtime.state_wal import StateWAL, StateWALIntegrityError

from tests.test_state_wal import append, bootstrap


def _gen_path(wal: StateWAL, manifest) -> Path:
    return wal.root / "generations" / f"{manifest.active_generation_id}.jsonl"


def _anchor(wal: StateWAL, manifest) -> None:
    wal.publish_boot_anchor(
        snapshot_sequence=10,
        snapshot_hash=wal.inspect().records[0].baseline_snapshot_hash,
        generation_id=manifest.active_generation_id,
        anchored_record_id=manifest.active_baseline_record_id,
        anchored_record_hash=manifest.active_baseline_record_hash,
        journal_processing_high_water=10,
        journal_tail_record_id=uuid4(),
        journal_tail_record_hash="a" * 64,
        journal_lineage_id=uuid4(),
    )


def _rehash_line(line: str, prefix: str) -> str:
    raw = json.loads(line)
    unsigned = {k: v for k, v in raw.items() if k != "record_hash"}
    raw["record_hash"] = sw._domain_hash(
        f"{prefix}.state-wal.{raw['record_type']}", unsigned
    )
    return json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _rehash_manifest(wal: StateWAL, prefix: str) -> None:
    path = wal.root / "manifest.json"
    raw = json.loads(path.read_text())
    raw["manifest_hash"] = sw._domain_hash(
        f"{prefix}.state-wal.manifest",
        {k: v for k, v in raw.items() if k != "manifest_hash"},
    )
    path.write_text(json.dumps(raw))


def test_constants_and_domain_strings() -> None:
    assert sw._WRITE_PREFIX == "suzka"
    assert sw._ACCEPTED_PREFIXES == ("suzka", "hiori")
    assert sw._wal_domain("hiori", "boot-anchor") == "hiori.state-wal.boot-anchor"


def test_legacy_wal_written_with_old_prefix(tmp_path: Path) -> None:
    wal, manifest = bootstrap(tmp_path)
    append(wal, 10, 12)
    _anchor(wal, manifest)
    for line in _gen_path(wal, manifest).read_text().splitlines():
        assert json.loads(_rehash_line(line, "suzka")) == json.loads(line)
    mraw = json.loads((wal.root / "manifest.json").read_text())
    assert mraw["manifest_hash"] == sw._domain_hash(
        "suzka.state-wal.manifest",
        {k: v for k, v in mraw.items() if k != "manifest_hash"},
    )
    araw = json.loads((wal.root / "boot_anchor.json").read_text())
    assert araw["anchor_hash"] == sw._domain_hash(
        "suzka.state-wal.boot-anchor",
        {k: v for k, v in araw.items() if k != "anchor_hash"},
    )
    fresh = StateWAL(wal.root)
    assert fresh.inspect().latest_snapshot_sequence == 12
    fresh.inspect_boot_anchor()


def test_forward_full_wal_under_new_prefix(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sw, "_WRITE_PREFIX", "hiori")
    wal, manifest = bootstrap(tmp_path)
    append(wal, 10, 12)
    _anchor(wal, manifest)
    for line in _gen_path(wal, manifest).read_text().splitlines():
        assert json.loads(_rehash_line(line, "hiori")) == json.loads(line)
        assert json.loads(_rehash_line(line, "suzka")) != json.loads(line)
    monkeypatch.undo()  # verification must not depend on the write prefix
    fresh = StateWAL(wal.root)
    assert fresh.inspect().latest_snapshot_sequence == 12
    fresh.inspect_boot_anchor()
    _, snap = fresh.inspect_anchored_prefix()
    assert snap.last_processed_event_sequence == 10


def test_mixed_chain_verifies_and_recovers(tmp_path: Path, monkeypatch) -> None:
    wal, manifest = bootstrap(tmp_path)
    append(wal, 10, 12)
    monkeypatch.setattr(sw, "_WRITE_PREFIX", "hiori")
    append(wal, 12, 14)
    transition = append(wal, 14, 16)
    _anchor(wal, manifest)
    monkeypatch.undo()
    append(wal, 16, 18)  # back to legacy writes on a mixed chain
    fresh = StateWAL(wal.root)
    inspection = fresh.inspect()
    assert inspection.latest_snapshot_sequence == 18
    assert len(inspection.record_hashes) == 5
    got = fresh.inspect_bound_prefix(
        generation_id=manifest.active_generation_id,
        record_id=transition.record_id,
        record_hash=transition.record_hash,
        snapshot_sequence=16,
        snapshot_hash=transition.candidate_snapshot_hash,
    )
    assert got == transition.candidate_snapshot
    fresh.inspect_boot_anchor()


@pytest.mark.parametrize("index", [0, 1])
def test_third_domain_record_is_rejected(tmp_path: Path, index: int) -> None:
    wal, manifest = bootstrap(tmp_path)
    append(wal, 10, 12)
    path = _gen_path(wal, manifest)
    lines = path.read_text().splitlines()
    lines[index] = _rehash_line(lines[index], "evil")
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(StateWALIntegrityError):
        StateWAL(wal.root).inspect()


def test_third_domain_manifest_and_anchor_are_rejected(tmp_path: Path) -> None:
    wal, manifest = bootstrap(tmp_path)
    _anchor(wal, manifest)
    apath = wal.root / "boot_anchor.json"
    raw = json.loads(apath.read_text())
    raw["anchor_hash"] = sw._domain_hash(
        "evil.state-wal.boot-anchor",
        {k: v for k, v in raw.items() if k != "anchor_hash"},
    )
    apath.write_text(json.dumps(raw))
    with pytest.raises(StateWALIntegrityError):
        StateWAL(wal.root).inspect_boot_anchor()
    _rehash_manifest(wal, "evil")
    with pytest.raises(StateWALIntegrityError):
        StateWAL(wal.root).inspect()


def test_kind_cannot_cross_domains(tmp_path: Path) -> None:
    """A transition hashed under the baseline kind is not accepted."""
    wal, manifest = bootstrap(tmp_path)
    append(wal, 10, 12)
    path = _gen_path(wal, manifest)
    lines = path.read_text().splitlines()
    raw = json.loads(lines[1])
    raw["record_hash"] = sw._domain_hash(
        "suzka.state-wal.baseline",
        {k: v for k, v in raw.items() if k != "record_hash"},
    )
    lines[1] = json.dumps(raw, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(StateWALIntegrityError):
        StateWAL(wal.root).inspect()


@pytest.mark.parametrize("prefix", ["suzka", "hiori"])
def test_tampered_records_rejected_under_either_prefix(
    tmp_path: Path, monkeypatch, prefix: str
) -> None:
    monkeypatch.setattr(sw, "_WRITE_PREFIX", prefix)
    wal, manifest = bootstrap(tmp_path)
    append(wal, 10, 12)
    _anchor(wal, manifest)
    monkeypatch.undo()
    path = _gen_path(wal, manifest)
    original = path.read_text()
    lines = original.splitlines()
    cand = json.loads(lines[1])
    cand["candidate_snapshot"]["emotion_state"]["valence"] = 0.9
    lines[1] = json.dumps(cand, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(StateWALIntegrityError):
        StateWAL(wal.root).inspect()
    path.write_text(original)
    StateWAL(wal.root).inspect()
    mpath = wal.root / "manifest.json"
    mraw = json.loads(mpath.read_text())
    mraw["external_reconciliation_required"] = not mraw[
        "external_reconciliation_required"
    ]
    mpath.write_text(json.dumps(mraw))
    with pytest.raises(StateWALIntegrityError):
        StateWAL(wal.root).inspect()
    apath = wal.root / "boot_anchor.json"
    araw = json.loads(apath.read_text())
    araw["journal_processing_high_water"] = 11
    apath.write_text(json.dumps(araw))
    with pytest.raises(StateWALIntegrityError):
        StateWAL(wal.root).inspect_boot_anchor()
