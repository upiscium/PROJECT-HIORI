"""Rename dual-read phase: protocol identifiers that embed the old project name.

Writing stays the legacy spelling; reading accepts legacy AND new; a third value
is rejected like corruption.  A later PR flips each write constant.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from hiori.config.schema import R18Settings
from hiori.r15.contracts import (
    SELF_IDENTITY_ACCEPTED,
    ClaimMeaning,
    PropositionPolarity,
    SemanticCode,
    SemanticReferentKind,
)
from hiori.r18.approval_api import (
    DATA_HEADER,
    DATA_HEADERS_ACCEPTED,
    GuardConfig,
    Refusal,
    check_request,
)
from hiori.r19.contracts import (
    INBOX_ASSURANCE,
    INBOX_ASSURANCES_ACCEPTED,
    AckStatus,
    InboxAckV1,
    InboxReplyV1,
    PolicyRef,
)
from hiori.runtime import degraded_continuation as dc

OLD_MANIFEST = "suzka.dc.manifest.v1"
NEW_MANIFEST = "hiori.dc.manifest.v1"
H = "a" * 64
EVENT_T = "00000000-0000-4000-8000-000000000004"
CREATED = "2026-11-16T00:00:00Z"


# -- 1. DC manifest ---------------------------------------------------------


def _manifest() -> Any:
    return dc.QuarantineManifest(
        epoch_id="e1",
        state=dc.ManifestState.MOVED,
        created_at="t",
        participant_id="memory.experience",
        verdict="DIVERGED",
        reason="r",
        journal_lineage_id=None,
        journal_last_record_hash=None,
        runtime_instance_id=None,
        artifacts=(),
    )


def test_manifest_write_side_is_unchanged() -> None:
    assert dc.MANIFEST_SCHEMA == OLD_MANIFEST
    assert dc.MANIFEST_SCHEMAS_ACCEPTED == (OLD_MANIFEST, NEW_MANIFEST)
    assert _manifest().to_json()["schema"] == OLD_MANIFEST


@pytest.mark.parametrize("schema", [OLD_MANIFEST, NEW_MANIFEST])
def test_manifest_reads_both_and_keeps_the_spelling(schema: str) -> None:
    raw = {**_manifest().to_json(), "schema": schema}
    manifest = dc.QuarantineManifest.from_json(json.loads(json.dumps(raw)))
    assert manifest.schema == schema
    assert manifest.to_json() == raw


@pytest.mark.parametrize("bad", ["hiori.dc.manifest.v2", "hiori.dc.manifest.v2", "", None, 1])
def test_manifest_rejects_a_third_schema(bad: object) -> None:
    raw = {**_manifest().to_json(), "schema": bad}
    with pytest.raises(dc.ManifestError):
        dc.QuarantineManifest.from_json(raw)


# -- 2. R15 semantic code ---------------------------------------------------


def test_self_identity_write_value_is_legacy_and_both_parse() -> None:
    assert SemanticCode.SELF_IDENTITY_HIORI.value == "subject_identity_suzka"
    assert SELF_IDENTITY_ACCEPTED == ("subject_identity_suzka", "subject_identity_hiori")
    assert SemanticCode("subject_identity_suzka") is SemanticCode.SELF_IDENTITY_HIORI
    assert SemanticCode("subject_identity_hiori") is SemanticCode.SELF_IDENTITY_HIORI
    assert len(list(SemanticCode)) == len({m.value for m in SemanticCode})


def _claim(code_value: str) -> ClaimMeaning:
    return ClaimMeaning.from_value(
        {
            "code": code_value,
            "referent_kind": SemanticReferentKind.EPISODE.value,
            "referent": H,
            "polarity": PropositionPolarity.AFFIRMS.value,
        }
    )


def test_claim_meaning_reads_both_spellings_and_writes_legacy() -> None:
    old = _claim("subject_identity_suzka")
    new = _claim("subject_identity_hiori")
    assert old == new and old.code is SemanticCode.SELF_IDENTITY_HIORI
    assert old.code.value == "subject_identity_suzka"


@pytest.mark.parametrize(
    "bad", ["subject_identity_other", "SUBJECT_IDENTITY_HIORI", "", " subject_identity_hiori"]
)
def test_semantic_code_rejects_a_third_value(bad: str) -> None:
    with pytest.raises(ValueError):
        _claim(bad)


# -- 3. R19 inbox assurance -------------------------------------------------


def _ack(**kw: str) -> InboxAckV1:
    return InboxAckV1(
        "outbox-" + H, "context-1", "session-1", AckStatus.ACKNOWLEDGED, EVENT_T, 40, CREATED, **kw
    )


def _reply(**kw: str) -> InboxReplyV1:
    return InboxReplyV1(
        "outbox-" + H, "context-1", "session-1", EVENT_T, 40, PolicyRef("observation", "obs-1", 1, H), **kw
    )


def test_inbox_assurance_write_side_is_unchanged() -> None:
    assert INBOX_ASSURANCE == "SUZKA_API_CLIENT_V1"
    assert INBOX_ASSURANCES_ACCEPTED == ("SUZKA_API_CLIENT_V1", "HIORI_API_CLIENT_V1")
    for record in (_ack(), _reply()):
        assert record.inbox_assurance == INBOX_ASSURANCE
        assert b'"inbox_assurance":"SUZKA_API_CLIENT_V1"' in record.canonical_bytes()


@pytest.mark.parametrize("make", [_ack, _reply])
@pytest.mark.parametrize("assurance", ["SUZKA_API_CLIENT_V1", "HIORI_API_CLIENT_V1"])
def test_inbox_records_round_trip_both_spellings(make: Any, assurance: str) -> None:
    record = make(inbox_assurance=assurance)
    payload = record.canonical_bytes()
    assert type(record).from_json(payload) == record
    assert type(record).from_json(payload).canonical_bytes() == payload


def test_inbox_legacy_and_new_records_differ_in_digest() -> None:
    assert _ack().ack_digest != _ack(inbox_assurance="HIORI_API_CLIENT_V1").ack_digest


@pytest.mark.parametrize("make", [_ack, _reply])
def test_inbox_rejects_a_third_assurance(make: Any) -> None:
    with pytest.raises(ValueError):
        make(inbox_assurance="OTHER_API_CLIENT_V1")
    payload = make().canonical_bytes().replace(b"SUZKA_API_CLIENT_V1", b"OTHER_API_CLIENT_V1")
    with pytest.raises(ValueError):
        type(make()).from_json(payload)


def test_inbox_new_spelling_cannot_be_swapped_in_without_the_digest() -> None:
    payload = _ack().canonical_bytes().replace(b"SUZKA_API_CLIENT_V1", b"HIORI_API_CLIENT_V1")
    with pytest.raises(ValueError):  # the digest covers the legacy spelling
        InboxAckV1.from_json(payload)


# -- 4. R18 approval header -------------------------------------------------

LOCAL = "http://localhost:8000"


def _config() -> GuardConfig:
    return GuardConfig.from_settings(
        R18Settings(approval_origins=[LOCAL], approval_trusted_networks=[])
    )


def _check(*headers: tuple[str, str]) -> Refusal | None:
    raw = [(b"host", b"localhost:8000")] + [(k.encode(), v.encode()) for k, v in headers]
    return check_request(_config(), "GET", "/api/r18/approvals", raw)


def test_data_header_constants() -> None:
    assert DATA_HEADER == "x-suzka-r18"
    assert DATA_HEADERS_ACCEPTED == ("x-suzka-r18", "x-hiori-r18")


@pytest.mark.parametrize("name", ["x-suzka-r18", "x-hiori-r18", "X-HIORI-R18", "X-HIORI-R18"])
def test_either_header_name_is_accepted(name: str) -> None:
    assert _check((name, "1")) is None


@pytest.mark.parametrize("value", ["0", "", "true", "1 "])
@pytest.mark.parametrize("name", ["x-suzka-r18", "x-hiori-r18"])
def test_bad_value_is_refused_under_both_names(name: str, value: str) -> None:
    assert _check((name, value)) is Refusal.DATA_HEADER


def test_missing_header_is_refused() -> None:
    assert _check() is Refusal.DATA_HEADER


@pytest.mark.parametrize(
    "pair",
    [
        (("x-suzka-r18", "1"), ("x-hiori-r18", "0")),
        (("x-suzka-r18", "0"), ("x-hiori-r18", "1")),
        (("x-hiori-r18", "1"), ("x-suzka-r18", "1")),
        (("x-hiori-r18", "1"), ("x-hiori-r18", "1")),
    ],
)
def test_pair_or_repeat_is_refused(pair: tuple[tuple[str, str], ...]) -> None:
    assert _check(*pair) is Refusal.DATA_HEADER
