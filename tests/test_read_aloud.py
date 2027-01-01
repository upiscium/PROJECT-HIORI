"""``read_aloud``: the voices of TSUMGI, with a stand-in for TSUMGI on this machine."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from hiori.api.routes import speech
from hiori.config import Settings, load_settings
from hiori.config.schema import ReadAloudSettings
from hiori.speech.tsumgi import MAX_CHARS

from test_fastapi_backend import _client, _settings

ROOT = Path(__file__).resolve().parents[1]
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 40
WORDS = "ひみつの返事の文です。"
KEY = "kagi-no-atai-123"
BODY = {"model": "voicevox-x", "voice": "x-normal", "text": WORDS}


class Tsumgi:
    """What it was asked, and how it is to answer."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, dict[str, str], Any]] = []
        self.status, self.sound, self.wait = 200, WAV, 0.0
        self.voices: Any = {"data": [{"alias": "x-normal", "model": "voicevox-x", "attribution": "VOICEVOX:見本"}, {"alias": "y", "model": "m", "attribution": None}]}
        self.hung_up = threading.Event()
        self.now = self.most = 0
        lock = threading.Lock()
        tsumgi = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None:
                pass

            def _answer(self, body: bytes, kind: str) -> None:
                self.send_response(tsumgi.status)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                tsumgi.asked.append((self.path, {k.lower(): v for k, v in self.headers.items()}, None))
                self._answer(json.dumps(tsumgi.voices).encode(), "application/json")

            def do_POST(self) -> None:
                data = json.loads(self.rfile.read(int(self.headers["content-length"])))
                tsumgi.asked.append((self.path, {k.lower(): v for k, v in self.headers.items()}, data))
                with lock:
                    tsumgi.now += 1
                    tsumgi.most = max(tsumgi.most, tsumgi.now)
                try:
                    self.connection.settimeout(0.02)
                    end = time.monotonic() + tsumgi.wait
                    while time.monotonic() < end:
                        try:
                            if self.connection.recv(1, socket.MSG_PEEK) == b"":
                                tsumgi.hung_up.set()
                                return
                        except TimeoutError:
                            pass
                    self.connection.settimeout(5)
                    self._answer(tsumgi.sound, "audio/wav")
                finally:
                    with lock:
                        tsumgi.now -= 1

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def tsumgi() -> Iterator[Tsumgi]:
    made = Tsumgi()
    yield made
    made.server.shutdown()
    made.server.server_close()


def _with(tmp_path: Path, **values: Any) -> Settings:
    return _settings(tmp_path).model_copy(update={"read_aloud": ReadAloudSettings(**{"enabled": True, **values})})


def test_the_voices_and_a_sentence(tmp_path: Path, tsumgi: Tsumgi, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    key = tmp_path / "tsumgi.key"
    key.write_text(KEY + "\n")
    key.chmod(0o600)
    with _client(tmp_path, settings=_with(tmp_path, url=tsumgi.url + "/", token_file=key)) as client:
        assert client.get("/api/speech/voices").json() == {
            "enabled": True,
            "voices": [{"model": "voicevox-x", "name": "x-normal", "credit": "VOICEVOX:見本"}, {"model": "m", "name": "y", "credit": None}],
        }
        answer = client.post("/api/speech", json=BODY)
    assert (answer.status_code, answer.content, answer.headers["content-type"], answer.headers["cache-control"]) == (200, WAV, "audio/wav", "no-store")
    path, headers, data = tsumgi.asked[1]
    assert path == "/v1/audio/speech" and data == {"model": "voicevox-x", "voice": "x-normal", "input": WORDS, "response_format": "wav"}
    assert headers["authorization"] == f"Bearer {KEY}" and headers["x-tsumgi-client"] == "hiori"
    # Nothing of it stays, and the key goes nowhere else.
    assert KEY not in caplog.text and WORDS not in caplog.text and tsumgi.url not in caplog.text
    files = [p for p in tmp_path.rglob("*") if p.is_file() and p != key]
    assert files and not [p for p in files if any(n in p.read_bytes() for n in (KEY.encode(), WORDS.encode(), WAV))]


def test_off_asks_nobody(tmp_path: Path, tsumgi: Tsumgi) -> None:
    with _client(tmp_path, settings=_with(tmp_path, enabled=False, url=tsumgi.url)) as client:
        assert client.get("/api/speech/voices").json() == {"enabled": False, "voices": []}
        assert client.post("/api/speech", json=BODY).status_code == 404
    assert tsumgi.asked == []


@pytest.mark.parametrize("more", [{"text": " \n"}, {"text": "あ" * (MAX_CHARS + 1)}, {"model": ""}, {"voice": "v" * 300}, {"interlocutor_key": "guest"}])
def test_what_is_not_passed_on(tmp_path: Path, tsumgi: Tsumgi, more: dict[str, str]) -> None:
    with _client(tmp_path, settings=_with(tmp_path, url=tsumgi.url)) as client:
        assert client.post("/api/speech", json={**BODY, **more}).status_code == 422
    assert tsumgi.asked == []


@pytest.mark.parametrize(
    ("change", "status", "code"),
    [
        ({"status": 503}, 503, "SPEECH_DOWN"),
        ({"status": 401}, 502, "SPEECH_REFUSED"),
        ({"status": 302}, 502, "SPEECH_REFUSED"),
        ({"status": 500}, 502, "SPEECH_FAILED"),
        ({"sound": b"<html>himitsu</html>"}, 502, "SPEECH_FAILED"),
        ({"wait": 30.0}, 504, "SPEECH_SLOW"),
    ],
)
def test_why_there_is_no_sound(tmp_path: Path, tsumgi: Tsumgi, change: dict[str, Any], status: int, code: str) -> None:
    for name, value in change.items():
        setattr(tsumgi, name, value)
    with _client(tmp_path, settings=_with(tmp_path, url=tsumgi.url, timeout_seconds=1)) as client:
        started = time.monotonic()
        answer = client.post("/api/speech", json=BODY)
        assert (answer.status_code, answer.json()) == (status, {"detail": code}) and time.monotonic() - started < 4
    assert len(tsumgi.asked) == 1


def test_a_sound_without_end_is_not_taken(tmp_path: Path, tsumgi: Tsumgi, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("hiori.speech.tsumgi._MAX_SOUND", 1000)
    tsumgi.sound = WAV + b"\x00" * 1000
    with _client(tmp_path, settings=_with(tmp_path, url=tsumgi.url)) as client:
        assert client.post("/api/speech", json=BODY).json() == {"detail": "SPEECH_FAILED"}


def test_without_tsumgi_there_are_no_voices_but_the_screen_still_opens(tmp_path: Path, tsumgi: Tsumgi) -> None:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{free.getsockname()[1]}"
    with _client(tmp_path, settings=_with(tmp_path, url=url)) as client:
        assert client.get("/api/speech/voices").json() == {"enabled": True, "voices": []}
        assert client.post("/api/speech", json=BODY).json() == {"detail": "SPEECH_DOWN"}
    for odd in ([], {"data": [{"alias": 3, "model": "m"}]}, {"data": [{}]}):
        tsumgi.voices = odd
        with _client(tmp_path / str(len(tsumgi.asked)), settings=_with(tmp_path, url=tsumgi.url)) as client:
            assert client.get("/api/speech/voices").json() == {"enabled": True, "voices": []}


def test_a_key_that_others_can_read_is_not_used(tmp_path: Path, tsumgi: Tsumgi) -> None:
    key = tmp_path / "tsumgi.key"
    key.write_text(KEY)
    key.chmod(0o644)
    with _client(tmp_path, settings=_with(tmp_path, url=tsumgi.url, token_file=key)) as client:
        assert client.post("/api/speech", json=BODY).json() == {"detail": "SPEECH_REFUSED"}
    assert tsumgi.asked == []


def _asking(tsumgi: Tsumgi, count: int, hang_up_after: float | None) -> list[Any]:
    """``count`` requests at once to the route itself, whose screen hangs up after a while (or never)."""

    state = SimpleNamespace(settings=SimpleNamespace(read_aloud=ReadAloudSettings(enabled=True, url=tsumgi.url, timeout_seconds=10)))

    async def run() -> list[Any]:
        async def receive() -> dict[str, str]:
            await asyncio.sleep(3600 if hang_up_after is None else hang_up_after)
            return {"type": "http.disconnect"}

        http: Any = SimpleNamespace(app=SimpleNamespace(state=state), receive=receive)
        request = speech.SpeechRequest(**BODY)
        return await asyncio.gather(*(speech.speech(request, http) for _ in range(count)), return_exceptions=True)

    return asyncio.run(run())


def test_when_the_screen_hangs_up_tsumgi_stops_too(tsumgi: Tsumgi) -> None:
    tsumgi.wait = 8.0
    threads = threading.active_count()
    started = time.monotonic()
    _asking(tsumgi, 3, hang_up_after=0.3)
    assert time.monotonic() - started < 3 and tsumgi.hung_up.wait(2) and len(tsumgi.asked) == 2  # the third never went out
    for _ in range(100):
        if threading.active_count() <= threads:
            break
        time.sleep(0.02)
    assert threading.active_count() <= threads


def test_no_more_than_two_at_once(tsumgi: Tsumgi) -> None:
    tsumgi.wait = 0.15
    answers = _asking(tsumgi, 5, hang_up_after=None)
    assert [answer.body for answer in answers] == [WAV] * 5 and tsumgi.most == speech.AT_ONCE


def test_the_settings() -> None:
    settings = load_settings(ROOT / "config.yaml")
    assert settings.read_aloud == ReadAloudSettings() and settings.read_aloud.enabled is False
    for url in ("http://tsumgi.example:9000", "https://tsumgi.example/base"):
        assert ReadAloudSettings(enabled=True, url=url).url == url
    for bad in (None, "", "tsumgi.example", "file:///etc", "http://me:pw@tsumgi.example", "http://x/?key=1", "http://x:99999", "http://x/a b"):
        with pytest.raises(ValueError, match="read_aloud"):
            ReadAloudSettings(enabled=True, url=bad)
