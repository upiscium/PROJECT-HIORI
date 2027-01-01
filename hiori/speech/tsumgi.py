"""Asks TSUMGI, the owner's model server, for its voices and for a few sentences as sound.

Owns: the form of the two requests, their limits, and the key that goes with them.
May: connect to the one address in ``read_aloud.url``.
Must not: store or log the words, the sound, the address or the key; follow a redirect; or put what TSUMGI answers into an error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import http.client
import json
import os
from pathlib import Path
import socket
import stat
from typing import Any, Final
from urllib.parse import urlsplit

MAX_CHARS: Final = 200  # of one request; the screen sends a long reply in pieces
MAX_NAME: Final = 200
_MAX_SOUND: Final = 20_000_000
_MAX_LIST: Final = 200_000
_CONNECT_SECONDS: Final = 3.0


class Reason(StrEnum):
    """Why there is no sound.  The value is what the API answers."""

    DOWN = "SPEECH_DOWN"  # TSUMGI, or the machine behind it, is not there
    SLOW = "SPEECH_SLOW"
    REFUSED = "SPEECH_REFUSED"  # it does not take this voice, these words or the key
    FAILED = "SPEECH_FAILED"


class SpeechError(Exception):
    def __init__(self, reason: Reason) -> None:
        super().__init__(reason.value)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class Voice:
    model: str
    name: str
    credit: str | None  # who must be named when this voice is used


@dataclass(slots=True)
class Call:
    """One request.  ``close`` may come from another thread: TSUMGI then stops the work as well."""

    url: str = field(repr=False)
    token_file: Path | None = field(repr=False)
    seconds: float
    _connection: http.client.HTTPConnection | None = field(default=None, repr=False)
    _closed: bool = False

    def voices(self) -> list[Voice]:
        body = self._send("GET", "/v1/audio/voices", None, _MAX_LIST)
        try:
            return [
                Voice(row["model"], row["alias"], _credit(row.get("attribution")))
                for row in json.loads(body)["data"]
                if all(isinstance(row[key], str) and 0 < len(row[key]) <= MAX_NAME for key in ("model", "alias"))
            ]
        except (ValueError, KeyError, TypeError, AttributeError):
            raise SpeechError(Reason.FAILED) from None

    def sound(self, model: str, voice: str, text: str) -> bytes:
        wanted = {"model": model, "voice": voice, "input": text, "response_format": "wav"}
        body = self._send("POST", "/v1/audio/speech", wanted, _MAX_SOUND)
        if body[:4] != b"RIFF" or body[8:12] != b"WAVE":
            raise SpeechError(Reason.FAILED)
        return body

    def close(self) -> None:
        self._closed = True
        sock = getattr(self._connection, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)  # wakes the thread that reads; ``_send`` closes it
            except OSError:
                pass

    def _send(self, method: str, path: str, data: dict[str, str] | None, most: int) -> bytes:
        parts = urlsplit(self.url)
        headers = {"X-TSUMGI-Client": "hiori", "Accept": "*/*"} | self._key()
        kind = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        assert parts.hostname is not None  # checked by the settings
        connection = self._connection = kind(parts.hostname, parts.port, timeout=min(_CONNECT_SECONDS, self.seconds))
        try:
            connection.connect()
            connection.sock.settimeout(self.seconds)
            if self._closed:
                raise SpeechError(Reason.FAILED)
            if data is not None:
                headers["Content-Type"] = "application/json"
            connection.request(method, parts.path.rstrip("/") + path, None if data is None else json.dumps(data).encode(), headers)
            answer = connection.getresponse()
            if answer.status != 200:
                raise SpeechError(Reason.DOWN if answer.status in (502, 503, 504) else Reason.REFUSED if answer.status < 500 else Reason.FAILED)
            body = answer.read(most + 1)
            if len(body) > most:
                raise SpeechError(Reason.FAILED)
            return body
        except TimeoutError:
            raise SpeechError(Reason.DOWN if getattr(connection, "sock", None) is None else Reason.SLOW) from None
        except (OSError, http.client.HTTPException):
            raise SpeechError(Reason.DOWN) from None
        finally:
            connection.close()

    def _key(self) -> dict[str, str]:
        if self.token_file is None:
            return {}
        try:
            if os.stat(self.token_file).st_mode & (stat.S_IRWXG | stat.S_IRWXO):
                raise SpeechError(Reason.REFUSED)
            token = self.token_file.read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            raise SpeechError(Reason.REFUSED) from None
        if not token or not token.isprintable():
            raise SpeechError(Reason.REFUSED)
        return {"Authorization": f"Bearer {token}"}


def _credit(value: Any) -> str | None:
    return value[:MAX_NAME] if isinstance(value, str) and value.strip() else None


__all__ = ["MAX_CHARS", "MAX_NAME", "Call", "Reason", "SpeechError", "Voice"]
