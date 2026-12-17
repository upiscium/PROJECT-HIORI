"""Dual-read rename phase: old and new identity domains both verify.

Writing still uses the old domains; every verification path accepts the new
spelling too, per record, and never a third domain.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from hiori.cognition import surprisal_calculator as calc
from hiori.identity import origin as origin_mod
from hiori.identity import value_system as vs
from hiori.identity.origin import (
    IdentityOrigin,
    OriginActor,
    OriginDomainMismatch,
    OriginInputKind,
    ValueAdmissionStatus,
    build_origin_matching,
    origin_id_matches,
    recompute_origin_id,
    validate_origin_id,
)
from hiori.identity.value_system import (
    RecordDomainMismatch,
    ValueDomainError,
    ValueMutationEvidence,
    ValueRevisionHistory,
    ValueRevisionOperation,
    ValueRevisionRecord,
    ValueScope,
    ValueSeedDeclaration,
    ValueSelfAdmission,
    ValueState,
    ValueSystem,
    build_revision_record_matching,
    evidence_ledger_digest,
    evidence_ledger_digest_matches,
    recompute_seed_contract_digest,
    seed_contract_digest_matches,
    validate_revision_record_digest,
    validate_seed_contract_digest,
    value_state_digest,
    value_state_digest_matches,
)
from hiori.motivation import common as r13

OLD = {
    "seed": "suzka.identity.value-seed/v1",
    "state": "suzka.identity.value-state/v1",
    "record": "suzka.identity.value-revision/v1",
    "genesis": "suzka.identity.value-genesis/v1",
    "ledger": "suzka.identity.value-evidence-ledger/v1",
    "origin": "suzka.identity.origin/v1",
}
NEW = {k: v.replace("hiori.", "hiori.", 1) for k, v in OLD.items()}
THIRD = {k: v.replace("hiori.", "other.", 1) for k, v in OLD.items()}


def _write(monkeypatch: pytest.MonkeyPatch, names: dict[str, str]) -> None:
    monkeypatch.setattr(vs, "_SEED_DOMAIN", names["seed"])
    monkeypatch.setattr(vs, "_STATE_DOMAIN", names["state"])
    monkeypatch.setattr(vs, "_RECORD_DOMAIN", names["record"])
    monkeypatch.setattr(vs, "_GENESIS_DOMAIN", names["genesis"])
    monkeypatch.setattr(vs, "_LEDGER_DOMAIN", names["ledger"])
    monkeypatch.setattr(origin_mod, "_ORIGIN_DOMAIN", names["origin"])


def _self_origin(index: int) -> IdentityOrigin:
    return IdentityOrigin(
        OriginActor.SELF,
        OriginInputKind.INTERNAL_STATE,
        ValueAdmissionStatus.SELF_ENDORSED,
        event_id=f"event-{index}",
        event_sequence=index,
    )


def _state() -> ValueState:
    return ValueState(
        value_id="value-1",
        revision=0,
        name="care",
        concept="Protect the wellbeing of the subject.",
        scope=ValueScope.SUBJECT,
        context_ids=(),
        polarity=1,
        strength=0.8,
        confidence=1.0,
        stability=0.0,
        protectedness=0.0,
        negotiability=1.0,
        allowed_update_rate=0.1,
        frozen=False,
        origin=_self_origin(0),
        evidence_refs=("seed-value-1",),
    )


def _event(index: int) -> ValueMutationEvidence:
    return ValueMutationEvidence(
        event_id=f"event-{index}",
        event_sequence=index,
        recorded_at=datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=index),
    )


def _update(system: ValueSystem, index: int) -> None:
    system.apply_update(
        ValueSelfAdmission(
            target_value_id="value-1",
            subject_origin=_self_origin(index),
            evidence_refs=(f"update-{index}",),
            requested_delta=1.0,
            confidence=1.0,
            reason=vs.ValueMutationReason.ADMITTED_UPDATE,
        ),
        _event(index),
    )


def _seed() -> ValueSeedDeclaration:
    return ValueSeedDeclaration(
        value_id="value-1",
        name="care",
        concept="Protect the wellbeing of the subject.",
        scope=ValueScope.SUBJECT,
        context_ids=(),
        polarity=1,
        initial_strength=0.8,
        confidence=0.9,
        stability=0.7,
        protectedness=0.6,
        negotiability=0.2,
        allowed_update_rate=0.1,
    )


def _restore_kwargs(system: ValueSystem) -> dict[str, object]:
    return {
        "values": system.value_map,
        "conflicts": system.conflicts,
        "histories": dict(system.histories),
        "evidence_ledgers": dict(system.evidence_ledgers),
        "evidence_ledger_digests": system.evidence_ledger_digests,
    }


def _roundtrip(system: ValueSystem) -> ValueSystem:
    return ValueSystem.restore(**_restore_kwargs(system))  # type: ignore[arg-type]


def _record_domains(system: ValueSystem) -> list[str | None]:
    return [r.record_domain for r in system.histories["value-1"].records]


def _clone_record(record: ValueRevisionRecord, **overrides: object) -> ValueRevisionRecord:
    clone = object.__new__(ValueRevisionRecord)
    for name in ValueRevisionRecord.__slots__:  # type: ignore[attr-defined]
        object.__setattr__(clone, name, getattr(record, name))
    for name, value in overrides.items():
        object.__setattr__(clone, name, value)
    return clone


def _record_fields(record: ValueRevisionRecord) -> dict[str, object]:
    return {
        "value_id": record.value_id,
        "from_revision": record.from_revision,
        "to_revision": record.to_revision,
        "before_digest": record.before_digest,
        "after_state_projection": record.after_state_projection,
        "after_digest": record.after_digest,
        "operation": record.operation,
        "origin_id": record.origin_id,
        "evidence_refs": record.evidence_refs,
        "event_id": record.event_id,
        "event_sequence": record.event_sequence,
        "recorded_at": record.recorded_at,
        "previous_record_digest": record.previous_record_digest,
        "target_revision": record.target_revision,
    }


def test_write_side_is_still_the_old_identifier() -> None:
    assert vs._SEED_DOMAIN == OLD["seed"]
    assert vs._STATE_DOMAIN == OLD["state"]
    assert vs._RECORD_DOMAIN == OLD["record"]
    assert vs._GENESIS_DOMAIN == OLD["genesis"]
    assert vs._LEDGER_DOMAIN == OLD["ledger"]
    assert origin_mod._ORIGIN_DOMAIN == OLD["origin"]
    assert calc.MODEL_KEY_DOMAIN == b"PROJECT-SUZKA:R10:CALIBRATION-MODEL:V1\0"
    assert r13.R13_MODEL_KEY_DOMAIN == calc.MODEL_KEY_DOMAIN
    assert vs._STATE_DOMAINS == (OLD["state"], NEW["state"])
    assert origin_mod._ORIGIN_DOMAINS == (OLD["origin"], NEW["origin"])


def test_legacy_fixture_digests_are_unchanged_and_verify() -> None:
    origin = _self_origin(0)
    state = _state()
    assert recompute_origin_id(origin) == recompute_origin_id(origin, OLD["origin"])
    assert value_state_digest(state) == value_state_digest(state, OLD["state"])
    assert value_state_digest(state) != value_state_digest(state, NEW["state"])
    seed = _seed()
    digest = recompute_seed_contract_digest(seed)
    assert digest == recompute_seed_contract_digest(seed, OLD["seed"])
    assert validate_seed_contract_digest(seed, digest) == digest
    system = ValueSystem((_state(),))
    _update(system, 1)
    _update(system, 2)
    assert set(_record_domains(system)) == {OLD["record"]}
    system.validate()
    assert _roundtrip(system).histories == system.histories


def test_new_domain_digests_verify_and_third_is_rejected() -> None:
    seed = _seed()
    old_digest = recompute_seed_contract_digest(seed)
    new_digest = recompute_seed_contract_digest(seed, NEW["seed"])
    third_digest = recompute_seed_contract_digest(seed, THIRD["seed"])
    assert old_digest != new_digest
    assert seed_contract_digest_matches(seed, old_digest)
    assert seed_contract_digest_matches(seed, new_digest)
    assert validate_seed_contract_digest(seed, new_digest) == new_digest
    assert not seed_contract_digest_matches(seed, third_digest)
    with pytest.raises(ValueError):
        validate_seed_contract_digest(seed, third_digest)

    state = _state()
    assert value_state_digest_matches(state, value_state_digest(state, NEW["state"]))
    assert not value_state_digest_matches(state, value_state_digest(state, THIRD["state"]))
    refs = ("a", "b")
    for domain in (OLD["ledger"], NEW["ledger"]):
        assert evidence_ledger_digest_matches(
            "value-1", refs, evidence_ledger_digest("value-1", refs, domain)
        )
    assert not evidence_ledger_digest_matches(
        "value-1", refs, evidence_ledger_digest("value-1", refs, THIRD["ledger"])
    )


def test_system_written_under_new_domains_verifies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write(monkeypatch, NEW)
    origin = _self_origin(0)
    assert origin.origin_domain == NEW["origin"]
    assert validate_origin_id(origin) == origin.origin_id
    system = ValueSystem((_state(),))
    _update(system, 1)
    assert set(_record_domains(system)) == {NEW["record"]}
    system.validate()
    assert _roundtrip(system).histories == system.histories


def test_legacy_system_still_verifies_after_write_flip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = ValueSystem((_state(),))
    _update(legacy, 1)
    _update(legacy, 2)
    _write(monkeypatch, NEW)
    legacy.validate()
    assert _roundtrip(legacy).histories == legacy.histories


def test_mixed_chain_verifies_per_record(monkeypatch: pytest.MonkeyPatch) -> None:
    system = ValueSystem((_state(),))
    _update(system, 1)
    _update(system, 2)
    _write(monkeypatch, NEW)
    _update(system, 3)
    _update(system, 4)
    assert _record_domains(system) == [
        OLD["record"],
        OLD["record"],
        NEW["record"],
        NEW["record"],
    ]
    system.validate()
    restored = _roundtrip(system)
    assert restored.histories == system.histories
    # flipping back keeps working as well
    _write(monkeypatch, OLD)
    _update(restored, 5)
    restored.validate()
    assert _record_domains(restored)[-1] == OLD["record"]


def test_snapshot_codec_round_trip_for_mixed_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hiori.runtime import agent_state as ags

    system = ValueSystem((_state(),))
    _update(system, 1)
    _write(monkeypatch, NEW)
    _update(system, 2)
    for build in (ags._value_state_snapshot_v7, ags._value_state_snapshot):
        restored = ags._domain_value_system(build(system))
        assert restored.histories == system.histories
        assert restored.value_map == system.value_map


def test_origin_decoder_accepts_both_and_rejects_third() -> None:
    origin_old = _self_origin(0)
    args = (
        OriginActor.SELF,
        OriginInputKind.INTERNAL_STATE,
        ValueAdmissionStatus.SELF_ENDORSED,
    )
    kwargs: dict[str, Any] = {"event_id": "event-0", "event_sequence": 0}
    built = build_origin_matching(origin_old.origin_id, *args, **kwargs)
    assert built.origin_domain == OLD["origin"]
    new_id = recompute_origin_id(origin_old, NEW["origin"])
    built_new = build_origin_matching(new_id, *args, **kwargs)
    assert built_new.origin_domain == NEW["origin"]
    assert built_new.origin_id == new_id != origin_old.origin_id
    assert origin_id_matches(origin_old, new_id)
    third = recompute_origin_id(origin_old, THIRD["origin"])
    with pytest.raises(OriginDomainMismatch):
        build_origin_matching(third, *args, **kwargs)
    assert not origin_id_matches(origin_old, third)
    with pytest.raises(ValueError):
        IdentityOrigin(*args, origin_domain=THIRD["origin"], **kwargs)  # type: ignore[arg-type]


def test_record_decoder_per_record_domain_and_third_rejected() -> None:
    system = ValueSystem((_state(),))
    _update(system, 1)
    old = system.histories["value-1"].records[-1]
    fields = _record_fields(old)
    new = ValueRevisionRecord(record_domain=NEW["record"], **fields)  # type: ignore[arg-type]
    assert new.record_digest != old.record_digest
    assert validate_revision_record_digest(new) == new.record_digest
    assert build_revision_record_matching(old.record_digest, **fields).record_domain == OLD["record"]
    assert build_revision_record_matching(new.record_digest, **fields).record_domain == NEW["record"]
    with pytest.raises(RecordDomainMismatch):
        build_revision_record_matching("f" * 64, **fields)
    with pytest.raises(ValueError):
        ValueRevisionRecord(record_domain=THIRD["record"], **fields)  # type: ignore[arg-type]
    forged = _clone_record(
        old, record_digest=vs.recompute_revision_record_digest(old, THIRD["record"])
    )
    with pytest.raises(ValueError):
        validate_revision_record_digest(forged)


def test_third_domain_after_digest_is_rejected() -> None:
    system = ValueSystem((_state(),))
    _update(system, 1)
    fields = _record_fields(system.histories["value-1"].records[-1])
    projection = fields["after_state_projection"]
    assert isinstance(projection, ValueState)
    fields["after_digest"] = value_state_digest(projection, THIRD["state"])
    with pytest.raises(ValueError):
        ValueRevisionRecord(**fields)  # type: ignore[arg-type]
    fields["after_digest"] = value_state_digest(projection, NEW["state"])
    ValueRevisionRecord(**fields)  # type: ignore[arg-type]


def test_genesis_domains() -> None:
    state = _state()
    base: dict[str, object] = {
        "value_id": "value-1",
        "from_revision": -1,
        "to_revision": 0,
        "after_state_projection": state,
        "after_digest": value_state_digest(state),
        "operation": ValueRevisionOperation.ADMISSION,
        "origin_id": state.origin.origin_id,
        "evidence_refs": (),
        "event_id": "event-0",
        "event_sequence": 0,
        "recorded_at": _event(0).recorded_at,
    }
    for domain in (OLD["genesis"], NEW["genesis"]):
        before = vs._genesis_digest("value-1", domain)
        ValueRevisionRecord(before_digest=before, **base)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        before = vs._genesis_digest("value-1", THIRD["genesis"])
        ValueRevisionRecord(before_digest=before, **base)  # type: ignore[arg-type]


def test_tampering_is_still_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    system = ValueSystem((_state(),))
    _update(system, 1)
    _write(monkeypatch, NEW)
    _update(system, 2)
    records = system.histories["value-1"].records
    forged = _clone_record(records[0], event_id="forged-event")
    with pytest.raises(ValueError):
        validate_revision_record_digest(forged)
    with pytest.raises(ValueError):
        ValueRevisionHistory("value-1", records=(records[1],))
    kwargs = _restore_kwargs(system)
    ledger = system.evidence_ledgers["value-1"]
    for bad in (
        "0" * 64,
        evidence_ledger_digest("value-1", ledger, THIRD["ledger"]),
    ):
        kwargs["evidence_ledger_digests"] = {"value-1": bad}
        with pytest.raises(ValueDomainError):
            ValueSystem.restore(**kwargs)  # type: ignore[arg-type]


def test_ledger_digest_in_other_accepted_domain_restores() -> None:
    system = ValueSystem((_state(),))
    _update(system, 1)
    kwargs = _restore_kwargs(system)
    ledger = system.evidence_ledgers["value-1"]
    kwargs["evidence_ledger_digests"] = {
        "value-1": evidence_ledger_digest("value-1", ledger, NEW["ledger"])
    }
    ValueSystem.restore(**kwargs).validate()  # type: ignore[arg-type]


def test_calibration_and_r13_model_key_aliases() -> None:
    old_key = calc.model_key("p", "m")
    new_key = calc.model_key("p", "m", b"PROJECT-HIORI:R10:CALIBRATION-MODEL:V1\0")
    assert old_key != new_key
    assert calc.model_key_aliases("p", "m") == (old_key, new_key)
    assert r13.model_identity_key("p", "m") == old_key
    assert r13.model_identity_key_aliases("p", "m") == (old_key, new_key)
    assert r13.R13_MODEL_KEY_DOMAINS == calc.MODEL_KEY_DOMAINS

    cal = calc.LossCalibration(
        (old_key,),
        initial_baseline=1.0,
        initial_scale=1.0,
        minimum_scale=0.1,
        restorable_keys=(new_key,),
    )
    assert cal.approved_keys == (old_key,)
    entries = sorted(
        (calc.CalibrationEntry(k, 1, 1.0, 0.0) for k in (old_key, new_key)),
        key=lambda entry: entry.model_key,
    )
    cal.restore_exact(tuple(entries))
    third = calc.model_key("p", "m", b"PROJECT-OTHER:R10:CALIBRATION-MODEL:V1\0")
    with pytest.raises(ValueError):
        cal.restore_exact((calc.CalibrationEntry(third, 1, 1.0, 0.0),))
    with pytest.raises(ValueError):
        cal.sample(new_key, 1.0)
