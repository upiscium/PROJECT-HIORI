"""Immutable, content-addressed provenance for identity inputs."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import ClassVar, Final, TypeVar, cast

from suzka.identifiers import validate_identifier
from suzka.limits import MAX_PERSISTED_EVENT_SEQUENCE


class _ClosedStrEnum(str, Enum):
    """String enum base which does not accept values outside its members."""


class OriginActor(_ClosedStrEnum):
    SELF = "self"
    USER = "user"
    OPERATOR = "operator"
    SYSTEM = "system"
    EXTERNAL_SOURCE = "external_source"
    MODEL_INFERENCE = "model_inference"
    INHERITED = "inherited"
    UNKNOWN = "unknown"


class OriginInputKind(_ClosedStrEnum):
    INTERNAL_STATE = "internal_state"
    REQUEST = "request"
    SUGGESTION = "suggestion"
    CONSTRAINT = "constraint"
    FEEDBACK = "feedback"
    EVIDENCE = "evidence"
    CONFIG_SEED = "config_seed"
    LEGACY = "legacy"


class ValueAdmissionStatus(_ClosedStrEnum):
    PENDING = "pending"
    SELF_ENDORSED = "self_endorsed"
    SYSTEM_AUTHORIZED = "system_authorized"
    REJECTED = "rejected"
    UNCERTAIN = "uncertain"


# Dual-read rename phase: ``_ORIGIN_DOMAIN`` is the single WRITE constant (the
# domain new origin ids are derived under).  ``_ORIGIN_DOMAINS`` lists every
# domain verification accepts; it is deliberately independent of the write
# constant so flipping the write side never narrows what can be read.
_ORIGIN_DOMAIN: Final = "suzka.identity.origin/v1"
_ORIGIN_DOMAINS: Final[tuple[str, ...]] = (
    "suzka.identity.origin/v1",
    "hiori.identity.origin/v1",
)
ORIGIN_MAX_EVENT_SEQUENCE: Final[int] = MAX_PERSISTED_EVENT_SEQUENCE
_ACTIVE: Final = frozenset(
    {ValueAdmissionStatus.SELF_ENDORSED, ValueAdmissionStatus.SYSTEM_AUTHORIZED}
)


_OriginEnum = TypeVar("_OriginEnum", bound=_ClosedStrEnum)


def _enum(
    value: object, enum_type: type[_OriginEnum], name: str
) -> _OriginEnum:
    if type(value) is not enum_type:
        raise TypeError(f"{name} must be a {enum_type.__name__}")
    return cast(_OriginEnum, value)


def _bounded_event_sequence(value: object) -> int:
    if type(value) is not int:
        raise TypeError("event_sequence must be an exact integer")
    if not 0 <= value <= ORIGIN_MAX_EVENT_SEQUENCE:
        raise ValueError(
            f"event_sequence must be between 0 and {ORIGIN_MAX_EVENT_SEQUENCE}"
        )
    return value


def accepted_origin_domains() -> tuple[str, ...]:
    """Return every origin-id domain verification accepts (never a third)."""

    return _ORIGIN_DOMAINS


def _canonical_provenance_fields(origin: IdentityOrigin) -> bytes:
    # Domain-free canonical provenance bytes; shared by every accepted domain.
    # Admission is deliberately absent: changing a decision cannot create a new
    # provenance identity. JSON is used only as a deterministic byte encoding.
    fields = {
        "actor": origin.actor.value,
        "input_kind": origin.input_kind.value,
        "source_ref": origin.source_ref,
        "event_id": origin.event_id,
        "context_id": origin.context_id,
        "event_sequence": origin.event_sequence,
        "confidence": origin.confidence.hex(),
    }
    return json.dumps(
        fields, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("ascii")


def _canonical_provenance(origin: IdentityOrigin, domain: str | None = None) -> bytes:
    chosen = _ORIGIN_DOMAIN if domain is None else domain
    return chosen.encode("ascii") + b"\0" + _canonical_provenance_fields(origin)


def provenance_basis(origin: IdentityOrigin) -> bytes:
    """Domain-independent provenance bytes (equal across accepted domains)."""

    if not isinstance(origin, IdentityOrigin):
        raise TypeError("origin must be an IdentityOrigin")
    return _canonical_provenance_fields(origin)


def recompute_origin_id(origin: IdentityOrigin, domain: str | None = None) -> str:
    """Recompute the content address from an origin's immutable provenance.

    ``domain`` defaults to the origin's own domain, else the write domain.
    """

    if not isinstance(origin, IdentityOrigin):
        raise TypeError("origin must be an IdentityOrigin")
    if domain is None:
        domain = origin.origin_domain
    return hashlib.sha256(_canonical_provenance(origin, domain)).hexdigest()


def origin_id_matches(origin: IdentityOrigin, origin_id: str) -> bool:
    """True when ``origin_id`` is the provenance digest under ANY accepted domain."""

    if not isinstance(origin, IdentityOrigin):
        raise TypeError("origin must be an IdentityOrigin")
    return any(
        recompute_origin_id(origin, domain) == origin_id for domain in _ORIGIN_DOMAINS
    )


def validate_origin_id(origin: IdentityOrigin) -> str:
    """Validate and return an origin's stored content address."""

    if not isinstance(origin, IdentityOrigin):
        raise TypeError("origin must be an IdentityOrigin")
    if not origin_id_matches(origin, origin.origin_id):
        raise ValueError("origin_id does not match immutable provenance")
    return origin.origin_id


class OriginDomainMismatch(ValueError):
    """The stored origin id matches no accepted origin domain."""


def build_origin_matching(
    origin_id: str,
    actor: OriginActor,
    input_kind: OriginInputKind,
    admission: ValueAdmissionStatus,
    *,
    source_ref: str | None = None,
    event_id: str | None = None,
    context_id: str | None = None,
    event_sequence: int | None = None,
    confidence: float = 1.0,
) -> IdentityOrigin:
    """Build an origin whose id equals ``origin_id`` under some accepted domain.

    For decoders: a persisted origin id carries no domain marker, so each
    accepted domain is tried per record.  A third domain is rejected.
    """

    for domain in _ORIGIN_DOMAINS:
        candidate = IdentityOrigin(
            actor,
            input_kind,
            admission,
            source_ref=source_ref,
            event_id=event_id,
            context_id=context_id,
            event_sequence=event_sequence,
            confidence=confidence,
            origin_domain=domain,
        )
        if candidate.origin_id == origin_id:
            return candidate
    raise OriginDomainMismatch("origin_id does not match immutable provenance")


@dataclass(frozen=True, slots=True)
class IdentityOrigin:
    """Strict immutable provenance record with a deterministic origin identity."""

    MAX_EVENT_SEQUENCE: ClassVar[int] = ORIGIN_MAX_EVENT_SEQUENCE

    actor: OriginActor
    input_kind: OriginInputKind
    admission: ValueAdmissionStatus
    source_ref: str | None = None
    event_id: str | None = None
    context_id: str | None = None
    event_sequence: int | None = None
    confidence: float = 1.0
    origin_domain: str | None = field(default=None, repr=False, compare=False)
    origin_id: str = field(init=False)

    def __post_init__(self) -> None:
        actor = _enum(self.actor, OriginActor, "actor")
        input_kind = _enum(self.input_kind, OriginInputKind, "input_kind")
        admission = _enum(self.admission, ValueAdmissionStatus, "admission")
        object.__setattr__(self, "actor", actor)
        object.__setattr__(self, "input_kind", input_kind)
        object.__setattr__(self, "admission", admission)

        for name in ("source_ref", "event_id", "context_id"):
            value = getattr(self, name)
            if value is not None:
                validate_identifier(value)
        if self.event_sequence is not None:
            _bounded_event_sequence(self.event_sequence)
        if type(self.confidence) is not float or not math.isfinite(self.confidence):
            raise TypeError("confidence must be a finite float")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")

        self._validate_admission(
            actor, input_kind, admission, self.event_id, self.event_sequence
        )
        domain = _ORIGIN_DOMAIN if self.origin_domain is None else self.origin_domain
        if domain not in _ORIGIN_DOMAINS:
            raise ValueError("origin_domain is not an accepted origin domain")
        object.__setattr__(self, "origin_domain", domain)
        object.__setattr__(self, "origin_id", recompute_origin_id(self, domain))

    @staticmethod
    def _validate_admission(
        actor: OriginActor,
        input_kind: OriginInputKind,
        admission: ValueAdmissionStatus,
        event_id: str | None,
        event_sequence: int | None,
    ) -> None:
        self_endorsed_evidence = (
            actor is OriginActor.SELF
            and input_kind is OriginInputKind.INTERNAL_STATE
            and event_id is not None
            and event_sequence is not None
        )
        system_authorized_evidence = (
            actor is OriginActor.SYSTEM
            and input_kind is OriginInputKind.CONFIG_SEED
        )
        if (
            admission is ValueAdmissionStatus.SELF_ENDORSED
            and not self_endorsed_evidence
        ):
            raise ValueError("self_endorsed requires self/internal_state provenance")
        if (
            admission is ValueAdmissionStatus.SYSTEM_AUTHORIZED
            and not system_authorized_evidence
        ):
            raise ValueError("system_authorized requires system/config_seed provenance")
        if actor in (OriginActor.INHERITED, OriginActor.UNKNOWN) and admission in _ACTIVE:
            raise ValueError("inherited and unknown origins cannot be active")
        if input_kind is OriginInputKind.CONSTRAINT and actor in (
            OriginActor.SYSTEM,
            OriginActor.OPERATOR,
        ) and admission in _ACTIVE:
            raise ValueError("system/operator constraints cannot be active")
