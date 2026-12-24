"""The Discord bridge's logic (library-free): who may talk, how a Discord message becomes a chat turn, how the reply is cut.

Pure client of the HIORI HTTP API (``POST /api/chat``, or the durable ``/api/chat/turns`` when ``mode: turns``).  It reads
nothing of HIORI's state and writes nothing but chat turns.  Never logs message or reply text (ids and closed reasons only).

Who: only user ids in ``allowed``, only in a DM (a guild message is ignored silently).  The ``owner`` uses the WebUI's default
context (no selector), so Discord and the WebUI are one continuing conversation; a ``guest`` gets ``interlocutor_key =
discord-<id>``, for which the API keeps a conversation of its own and quotes only that conversation.  Both are saved to one
transcript session titled ``Discord`` (display only; the WebUI lists it).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import os
import time
from typing import Any, Final

import httpx

from hiori.discord_bridge.settings import MAX_DISCORD_MESSAGE, BridgeSettings

_LOG = logging.getLogger(__name__)
NOTICE_BUSY: Final = "いま別の返答を待っています。少し待ってください。"
NOTICE_ERROR: Final = "うまく返せませんでした。あとでもう一度送ってください。"
NOTICE_TEXT_ONLY: Final = "いまはテキストだけ読めます。"
NOTICE_CANCELLED: Final = "(取り消されました)"
NOTICE_TRUNCATED: Final = "(長さの上限で、ここまでで切れています)"
MAX_INPUT_CHARS: Final = 4000


class ApiError(Exception):
    """A closed reason (never the server's text)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class Incoming:
    user_id: int
    is_dm: bool
    message_id: int
    text: str
    has_attachments: bool = False
    is_bot: bool = False


def split_message(text: str, limit: int = MAX_DISCORD_MESSAGE) -> list[str]:
    """Cut a reply to Discord's size, preferring a blank line, then a newline, then a space; never an empty chunk."""

    out: list[str] = []
    rest = text.strip()
    while rest:
        if len(rest) <= limit:
            out.append(rest)
            break
        window = rest[:limit]
        cut = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind("。") + 1 if window.rfind("。") > limit // 2 else -1, window.rfind(" "))
        cut = cut if cut > limit // 3 else limit
        out.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    return [chunk for chunk in out if chunk]


class ChatApi:
    def __init__(self, settings: BridgeSettings, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._s = settings
        self._http = httpx.AsyncClient(base_url=settings.api_base, timeout=settings.request_timeout_s, transport=transport)
        self._session_id: str | None = None

    async def aclose(self) -> None:
        await self._http.aclose()

    def _read_state(self) -> str | None:
        try:
            value = json.loads(self._s.state_path.read_text(encoding="utf-8")).get("chat_session_id")
        except (OSError, ValueError, AttributeError):
            return None
        return value if isinstance(value, str) else None

    def _write_state(self, session_id: str) -> None:
        self._s.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._s.state_path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"chat_session_id": session_id}, handle)
        os.replace(tmp, self._s.state_path)

    async def session_id(self) -> str | None:
        """The transcript session (display only).  Best effort: a failure means the turn simply runs unsaved."""

        if self._session_id is not None:
            return self._session_id
        known = self._read_state()
        try:
            if known is not None:
                response = await self._http.get(f"/api/chat/sessions/{known}")
                if response.status_code == 200:
                    self._session_id = known
                    return known
            response = await self._http.post("/api/chat/sessions", json={"title": self._s.session_title})
            if response.status_code == 201:
                self._session_id = str(response.json()["session_id"])
                self._write_state(self._session_id)
                return self._session_id
        except (httpx.HTTPError, KeyError, ValueError, OSError):
            _LOG.warning("discord bridge: transcript session unavailable; turns run unsaved")
        return None

    async def reply(self, text: str, *, interlocutor_key: str | None, request_id: str) -> str:
        body: dict[str, Any] = {"message": text}
        if interlocutor_key is not None:
            body["interlocutor_key"] = interlocutor_key
        session = await self.session_id()
        if session is not None:
            body["chat_session_id"] = session
        try:
            if self._s.mode == "turns":
                return await self._turn(body, request_id)
            response = await self._http.post("/api/chat", json=body)
        except httpx.TimeoutException as error:
            raise ApiError("timeout") from error
        except httpx.HTTPError as error:
            raise ApiError("unreachable") from error
        if response.status_code != 200:
            raise ApiError(f"http_{response.status_code}")
        try:
            data = response.json()
            reply = str(data["response"])
            # the API says the generation hit its length limit: say so instead of ending silently mid-sentence
            return f"{reply}\n{NOTICE_TRUNCATED}" if data.get("truncated") is True else reply
        except (KeyError, ValueError, AttributeError) as error:
            raise ApiError("bad_response") from error

    async def _turn(self, body: dict[str, Any], request_id: str) -> str:
        submit = await self._http.post("/api/chat/turns", json={**body, "request_id": request_id})
        if submit.status_code == 404:
            raise ApiError("turns_disabled")
        if submit.status_code not in (200, 202):
            raise ApiError(f"http_{submit.status_code}")
        deadline = time.monotonic() + self._s.turn_wait_s
        data = submit.json()
        while True:
            state = data.get("state")
            if state == "COMPLETED":
                result = data.get("result") or {}
                if "response" not in result:
                    raise ApiError("result_unavailable")
                return str(result["response"])
            if state in ("FAILED",):
                raise ApiError("turn_failed")
            if state == "CANCELLED":
                return NOTICE_CANCELLED
            if time.monotonic() > deadline:
                raise ApiError("timeout")
            await asyncio.sleep(self._s.poll_interval_s)
            poll = await self._http.get(f"/api/chat/turns/{request_id}")
            if poll.status_code != 200:
                raise ApiError(f"http_{poll.status_code}")
            data = poll.json()


class Bridge:
    def __init__(self, settings: BridgeSettings, api: ChatApi) -> None:
        self._s = settings
        self._api = api
        self._busy: dict[int, asyncio.Lock] = {}

    async def respond(self, incoming: Incoming) -> list[str]:
        """The chunks to send back, or [] to stay silent (not allowed, not a DM, a bot, or an empty message)."""

        if incoming.is_bot or not incoming.is_dm:
            return []
        role = self._s.role_of(incoming.user_id)
        if role is None:
            _LOG.info("discord bridge: ignored a message from a user that is not allowed")  # no id, no text
            return []
        text = incoming.text.strip()
        if not text:
            return [NOTICE_TEXT_ONLY] if incoming.has_attachments else []
        lock = self._busy.setdefault(incoming.user_id, asyncio.Lock())
        if lock.locked():
            return [NOTICE_BUSY]
        async with lock:
            try:
                reply = await self._api.reply(
                    text[:MAX_INPUT_CHARS], interlocutor_key=None if role == "owner" else f"discord-{incoming.user_id}",
                    request_id=f"discord-{incoming.message_id}")
            except ApiError as error:
                _LOG.warning("discord bridge: turn failed (%s)", error.reason)
                return [NOTICE_ERROR]
            except Exception as error:  # never leak text; class name only
                _LOG.warning("discord bridge: unexpected failure (%s)", type(error).__name__)
                return [NOTICE_ERROR]
        return split_message(reply) or [NOTICE_ERROR]


__all__ = ["ApiError", "Bridge", "ChatApi", "Incoming", "split_message"]
