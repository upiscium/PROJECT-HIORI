"""Delegation X0 (#430 D6, off-host SubAgent): the lease contract a worker on ANOTHER host uses.  Pure; no transport.

Owns: the three worker-side verbs ``claim``, ``heartbeat`` and ``submit`` over the SubAgent store.  HIORI enqueues jobs in
its own ledger (the Human, or later a governed path); a worker pulls.  HIORI holds no outbound connection and no key.
May: read and write the SubAgent store through the runner it is given.
Must not: open a socket, a subprocess or any network/model/runtime module (a transport is a later, separately approved
slice, X1); let a worker list, cancel, submit or read anything but the one job it holds; run anything.

Contract (all compare-and-set inside ``BEGIN IMMEDIATE``):
- ``claim`` leases the oldest QUEUED job whose kind the worker serves.  ``egress = external`` jobs go only to a worker that
  says so explicitly.  A job is leased once (a trigger forbids a second lease id).  The lease id is unguessable and is
  the only bearer proof; it is compared in constant time.
- ``heartbeat`` extends the lease, never past the job's own wall-clock timeout (counted from the claim), and tells the
  worker whether the Human cancelled the job.
- ``submit`` turns LEASED/RUNNING into SUCCEEDED once and stores a CANDIDATE with mandatory provenance (worker, model,
  lease id), text only, bounded on a UTF-8 boundary.  Wrong or foreign lease id, expired lease, cancelled/finished job,
  duplicate: refused and nothing is written.  The job's expiry itself is applied by ``SubAgentRunner.tick``.
The result stays status CANDIDATE: data, never acted on.  Read-only: this module has no verb that changes the world.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import hashlib
import hmac
import secrets
import sqlite3

from hiori.delegation.contracts import ContractRefusal
from hiori.delegation.subagent import (
    EGRESS, MAX_LEASE_S, MIN_LEASE_S, NAME_OK, TERMINAL, Candidate, SubAgentRunner, _fmt, _parse, bound_output,
)

MAX_MODEL: int = 100


@dataclass(frozen=True, slots=True)
class Lease:
    job_id: str
    lease_id: str  # the worker's only proof; never logged, never shown by the Human CLI
    kind: str
    egress: str
    task: str
    lease_until: str
    timeout_s: int


@dataclass(frozen=True, slots=True)
class HeartbeatReply:
    cancelled: bool  # the Human cancelled the job: stop and do not submit
    lease_until: str


def _seconds(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not MIN_LEASE_S <= value <= MAX_LEASE_S:
        raise ContractRefusal("LEASE_INVALID", f"{name} must be an integer from {MIN_LEASE_S} to {MAX_LEASE_S} seconds")
    return value


class WorkerPort:
    """What a remote worker may do.  Hand this (behind a future transport), never the runner."""

    def __init__(self, runner: SubAgentRunner) -> None:
        self._runner = runner

    def claim(self, worker: str, kinds: tuple[str, ...] | list[str], lease_seconds: int, *,
              accepts_external: bool = False) -> Lease | None:
        if not isinstance(worker, str) or not NAME_OK.match(worker):
            raise ContractRefusal("LEASE_INVALID", "worker must be a short name of letters, digits, . _ -")
        if (not isinstance(kinds, (tuple, list)) or not kinds or len(kinds) > 8
                or not all(isinstance(k, str) and NAME_OK.match(k) for k in kinds)):
            raise ContractRefusal("LEASE_INVALID", "kinds must be 1 to 8 worker-class names")
        seconds = _seconds(lease_seconds, "lease_seconds")
        if not isinstance(accepts_external, bool):
            raise ContractRefusal("LEASE_INVALID", "accepts_external must be true or false")
        allowed_egress = EGRESS if accepts_external else ("lan",)
        marks = lambda items: ",".join("?" * len(items))  # noqa: E731 - placeholders only, never values
        with self._runner._write() as connection:
            now = self._runner._now()
            row = connection.execute(
                f"SELECT * FROM jobs WHERE state = 'QUEUED' AND kind IN ({marks(kinds)}) AND egress IN ({marks(allowed_egress)}) "
                "ORDER BY rowid LIMIT 1", (*kinds, *allowed_egress)).fetchone()
            if row is None:
                return None
            lease_id = "lease-" + secrets.token_hex(24)
            until = min(now + timedelta(seconds=seconds), now + timedelta(seconds=row["timeout_s"]))
            changed = connection.execute(
                "UPDATE jobs SET state = 'LEASED', lease_id = ?, worker = ?, lease_until = ?, started_utc = ? "
                "WHERE job_id = ? AND state = 'QUEUED' AND lease_id IS NULL",
                (lease_id, worker, _fmt(until), _fmt(now), row["job_id"])).rowcount
            if changed != 1:
                return None
            return Lease(row["job_id"], lease_id, row["kind"], row["egress"], row["task"], _fmt(until), row["timeout_s"])

    def _held(self, connection: sqlite3.Connection, job_id: str, lease_id: str) -> sqlite3.Row:
        if not isinstance(job_id, str) or not isinstance(lease_id, str):
            raise ContractRefusal("LEASE_INVALID", "job_id and lease_id must be text")
        row = connection.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        stored = row["lease_id"] if row is not None else None
        # one answer for "no such job", "never leased" and "someone else's lease": a worker learns nothing about other jobs
        if stored is None or not hmac.compare_digest(stored.encode(), lease_id.encode()):
            raise ContractRefusal("LEASE_DENIED", "no such lease")
        return row

    def heartbeat(self, job_id: str, lease_id: str, extend_seconds: int) -> HeartbeatReply:
        seconds = _seconds(extend_seconds, "extend_seconds")
        with self._runner._write() as connection:
            row = self._held(connection, job_id, lease_id)
            if row["state"] == "CANCELLED":
                return HeartbeatReply(True, row["lease_until"])
            if row["state"] in TERMINAL:
                raise ContractRefusal("LEASE_FINAL", f"the job is already {row['state']}")
            now = self._runner._now()
            current = _parse(row["lease_until"])
            if now >= current:
                raise ContractRefusal("LEASE_EXPIRED", "the lease has expired")
            cap = _parse(row["started_utc"]) + timedelta(seconds=row["timeout_s"])
            until = max(current, min(now + timedelta(seconds=seconds), cap))
            connection.execute("UPDATE jobs SET lease_until = ? WHERE job_id = ? AND state IN ('LEASED', 'RUNNING')",
                               (_fmt(until), job_id))
            return HeartbeatReply(False, _fmt(until))

    def submit(self, job_id: str, lease_id: str, output: str, model: str) -> Candidate:
        if not isinstance(output, str):
            raise ContractRefusal("LEASE_INVALID", "the result must be text")
        if (not isinstance(model, str) or not 1 <= len(model) <= MAX_MODEL or not model.isprintable()):
            raise ContractRefusal("LEASE_INVALID", f"model must be printable text of 1 to {MAX_MODEL} characters")
        bounded = bound_output(output, self._runner._limits.max_output_bytes)
        assert bounded is not None  # str checked above
        text, truncated = bounded
        with self._runner._write() as connection:
            row = self._held(connection, job_id, lease_id)
            if row["state"] not in ("LEASED", "RUNNING"):
                raise ContractRefusal("LEASE_FINAL", f"the job is already {row['state']}; the result is discarded")
            now = self._runner._now()
            if now >= _parse(row["lease_until"]):
                raise ContractRefusal("LEASE_EXPIRED", "the lease has expired; the result is discarded")
            changed = connection.execute(
                "UPDATE jobs SET state = 'SUCCEEDED', finished_utc = ? WHERE job_id = ? AND lease_id = ? "
                "AND state IN ('LEASED', 'RUNNING')", (_fmt(now), job_id, lease_id)).rowcount
            if changed != 1:
                raise ContractRefusal("LEASE_FINAL", "the result is discarded")
            connection.execute(
                "INSERT INTO candidates (job_id, executor, status, output, output_sha256, truncated, created_utc, worker, model, lease_id) "
                "VALUES (?, ?, 'CANDIDATE', ?, ?, ?, ?, ?, ?, ?)",
                (job_id, row["kind"], text, hashlib.sha256(text.encode("utf-8")).hexdigest(), int(truncated), _fmt(now),
                 row["worker"], model, lease_id))
        return self._runner.get_candidate(job_id)


__all__ = ["HeartbeatReply", "Lease", "WorkerPort"]
