from __future__ import annotations

import ast
import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest

from hiori.discord_bridge.bridge import ApiError, Bridge, ChatApi, Incoming, split_message
from hiori.discord_bridge.settings import Allowed, BridgeConfigError, BridgeSettings, load_settings, read_token

OWNER, GUEST, STRANGER = 111, 222, 333


def settings(tmp_path: Path, mode: str = "sync", **kw) -> BridgeSettings:
    return BridgeSettings(
        mode=mode, state_path=tmp_path / "state.json", allowed=(Allowed(OWNER, "owner"), Allowed(GUEST, "guest")),
        poll_interval_s=0.001, turn_wait_s=0.5, **kw)


class FakeServer:
    """A stand-in for the HIORI API: records bodies, answers like the real routes."""

    def __init__(self, replies=None, turn_states=("COMPLETED",)) -> None:
        self.chat_bodies: list[dict] = []
        self.turn_bodies: list[dict] = []
        self.session_creates = 0
        self.replies = list(replies or ["こんにちは"])
        self.turn_states = list(turn_states)
        self.turns_enabled = True
        self.chat_extra: dict = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        if path == "/api/chat/sessions" and method == "POST":
            self.session_creates += 1
            return httpx.Response(201, json={"session_id": "chs-discord", "title": "Discord"})
        if path.startswith("/api/chat/sessions/") and method == "GET":
            return httpx.Response(200 if self.session_creates else 404, json={})
        if path == "/api/chat" and method == "POST":
            self.chat_bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"response": self.replies[0], "episode_id": "e1", **self.chat_extra})
        if path == "/api/chat/turns" and method == "POST":
            if not self.turns_enabled:
                return httpx.Response(404, json={})
            self.turn_bodies.append(json.loads(request.content))
            return httpx.Response(202, json={"request_id": "r", "state": "QUEUED"})
        if path.startswith("/api/chat/turns/") and method == "GET":
            state = self.turn_states.pop(0) if len(self.turn_states) > 1 else self.turn_states[0]
            body = {"request_id": "r", "state": state}
            if state == "COMPLETED":
                body["result"] = {"response": self.replies[0]}
            return httpx.Response(200, json=body)
        return httpx.Response(404, json={})


def make(tmp_path: Path, server: FakeServer, mode: str = "sync"):
    cfg = settings(tmp_path, mode)
    api = ChatApi(cfg, transport=httpx.MockTransport(server))
    return Bridge(cfg, api), api


def dm(user: int, text: str = "やあ", mid: int = 1, **kw) -> Incoming:
    return Incoming(user_id=user, is_dm=True, message_id=mid, text=text, **kw)


def run(coro):
    return asyncio.run(coro)


def test_owner_uses_the_default_context_and_the_discord_transcript_session(tmp_path: Path) -> None:
    server = FakeServer(["こんにちは!"])
    bridge, api = make(tmp_path, server)
    assert run(bridge.respond(dm(OWNER))) == ["こんにちは!"]
    body = server.chat_bodies[0]
    assert body == {"message": "やあ", "chat_session_id": "chs-discord"}  # no selector: the WebUI's default context
    assert json.loads((tmp_path / "state.json").read_text())["chat_session_id"] == "chs-discord"
    assert oct((tmp_path / "state.json").stat().st_mode & 0o777) == "0o600"


def test_a_guest_gets_its_own_participant_key(tmp_path: Path) -> None:
    server = FakeServer()
    bridge, _ = make(tmp_path, server)
    run(bridge.respond(dm(GUEST)))
    assert server.chat_bodies[0]["interlocutor_key"] == f"discord-{GUEST}"


@pytest.mark.parametrize("incoming", [
    Incoming(STRANGER, True, 1, "hello"),  # not allowed
    Incoming(OWNER, False, 1, "hello"),  # a guild message, not a DM
    Incoming(OWNER, True, 1, "hello", is_bot=True),  # a bot
    Incoming(OWNER, True, 1, "   "),  # empty
])
def test_everything_else_is_ignored_silently_and_never_reaches_the_api(tmp_path: Path, incoming: Incoming) -> None:
    server = FakeServer()
    bridge, _ = make(tmp_path, server)
    assert run(bridge.respond(incoming)) == []
    assert not server.chat_bodies and server.session_creates == 0


def test_attachment_only_message_gets_a_short_notice(tmp_path: Path) -> None:
    bridge, _ = make(tmp_path, FakeServer())
    assert run(bridge.respond(dm(OWNER, text="", has_attachments=True))) == ["いまはテキストだけ読めます。"]


def test_a_second_message_while_one_is_pending_is_told_to_wait(tmp_path: Path) -> None:
    gate = asyncio.Event()
    server = FakeServer()
    cfg = settings(tmp_path)

    async def scenario():
        class Slow(ChatApi):
            async def reply(self, text, **kw):
                await gate.wait()
                return "ok"

        bridge = Bridge(cfg, Slow(cfg, transport=httpx.MockTransport(server)))
        first = asyncio.create_task(bridge.respond(dm(OWNER, mid=1)))
        await asyncio.sleep(0.01)
        second = await bridge.respond(dm(OWNER, mid=2))
        gate.set()
        return second, await first

    second, first = run(scenario())
    assert second == ["いま別の返答を待っています。少し待ってください。"] and first == ["ok"]


def test_api_errors_become_one_notice_and_no_text_is_logged(tmp_path: Path, caplog) -> None:
    def broken(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="SECRET-SERVER-TEXT") if request.url.path == "/api/chat" else httpx.Response(404)

    cfg = settings(tmp_path)
    bridge = Bridge(cfg, ChatApi(cfg, transport=httpx.MockTransport(broken)))
    with caplog.at_level("INFO"):
        out = run(bridge.respond(dm(OWNER, text="PRIVATE-USER-TEXT")))
    assert out == ["うまく返せませんでした。あとでもう一度送ってください。"]
    assert "PRIVATE-USER-TEXT" not in caplog.text and "SECRET-SERVER-TEXT" not in caplog.text and "http_500" in caplog.text


def test_unreachable_api_is_a_closed_reason(tmp_path: Path) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    cfg = settings(tmp_path)
    api = ChatApi(cfg, transport=httpx.MockTransport(down))
    with pytest.raises(ApiError) as caught:
        run(api.reply("x", interlocutor_key=None, request_id="discord-1"))
    assert caught.value.reason == "unreachable"


def test_turns_mode_uses_the_message_id_as_the_idempotent_request_id_and_polls(tmp_path: Path) -> None:
    server = FakeServer(["おはよう"], turn_states=("QUEUED", "RUNNING", "COMPLETED"))
    bridge, _ = make(tmp_path, server, mode="turns")
    assert run(bridge.respond(dm(OWNER, mid=987))) == ["おはよう"]
    assert server.turn_bodies[0]["request_id"] == "discord-987" and not server.chat_bodies


def test_turns_mode_failed_cancelled_and_disabled(tmp_path: Path) -> None:
    for states, expected in ((("FAILED",), "うまく返せませんでした。あとでもう一度送ってください。"), (("CANCELLED",), "(取り消されました)")):
        bridge, _ = make(tmp_path, FakeServer(turn_states=states), mode="turns")
        assert run(bridge.respond(dm(OWNER))) == [expected]
    server = FakeServer()
    server.turns_enabled = False
    bridge, _ = make(tmp_path, server, mode="turns")
    assert run(bridge.respond(dm(OWNER))) == ["うまく返せませんでした。あとでもう一度送ってください。"]


def test_a_missing_transcript_session_never_blocks_the_turn(tmp_path: Path) -> None:
    def partial(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            assert "chat_session_id" not in json.loads(request.content)
            return httpx.Response(200, json={"response": "ok"})
        return httpx.Response(500)

    cfg = settings(tmp_path)
    bridge = Bridge(cfg, ChatApi(cfg, transport=httpx.MockTransport(partial)))
    assert run(bridge.respond(dm(OWNER))) == ["ok"]


def test_a_reply_cut_at_the_length_limit_says_so_and_an_ordinary_reply_does_not(tmp_path: Path) -> None:
    from hiori.discord_bridge.bridge import NOTICE_TRUNCATED

    server = FakeServer(replies=["途中まで書いた文の"])
    bridge, _ = make(tmp_path, server)
    assert run(bridge.respond(dm(OWNER))) == ["途中まで書いた文の"]
    server.chat_extra = {"truncated": False}
    assert run(bridge.respond(dm(OWNER, mid=2))) == ["途中まで書いた文の"]
    server.chat_extra = {"truncated": True}
    assert run(bridge.respond(dm(OWNER, mid=3))) == ["途中まで書いた文の\n" + NOTICE_TRUNCATED]


def test_split_message_respects_the_limit_and_loses_nothing() -> None:
    text = "".join(f"文{i}。" for i in range(900))
    chunks = split_message(text, 2000)
    assert all(0 < len(c) <= 2000 for c in chunks) and len(chunks) > 1
    assert "".join(chunks).replace("\n", "") == text
    assert split_message("a" * 4500, 2000) == ["a" * 2000, "a" * 2000, "a" * 500]
    assert split_message("   ") == []


def test_config_validation(tmp_path: Path) -> None:
    def write(body: str) -> Path:
        path = tmp_path / "c.yaml"
        path.write_text(body)
        return path

    ok = load_settings(write("allowed:\n  - {user_id: 5, role: owner}\nmode: turns\n"))
    assert ok.mode == "turns" and ok.role_of(5) == "owner" and ok.role_of(6) is None
    for bad in ("allowed: []\n", "allowed:\n  - {user_id: 5, role: owner}\n  - {user_id: 6, role: owner}\n",
                "allowed:\n  - {user_id: '5'}\n", "allowed:\n  - {user_id: 5, role: root}\n",
                "allowed:\n  - {user_id: 5}\nmode: push\n", "allowed:\n  - {user_id: 5}\napi_base: http://10.0.0.5:8000\n"):
        with pytest.raises(BridgeConfigError):
            load_settings(write(bad))
    assert load_settings(write("allowed:\n  - {user_id: 5}\napi_base: http://10.0.0.5:8000\nallow_remote_api: true\n")).api_base


def test_the_token_file_must_be_private(tmp_path: Path) -> None:
    token = tmp_path / "t"
    token.write_text("abc\n")
    os.chmod(token, 0o644)
    with pytest.raises(BridgeConfigError):
        read_token(token)
    os.chmod(token, 0o600)
    assert read_token(token) == "abc"
    token.write_text("")
    with pytest.raises(BridgeConfigError):
        read_token(token)


# -- architecture ---------------------------------------------------------------------------------------------------

PKG = Path(__file__).resolve().parents[1] / "hiori" / "discord_bridge"


def _imports(path: Path) -> set[str]:
    """Full dotted module names for hiori imports, top-level names for everything else."""
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else []
        out.update(n if n.startswith("hiori") else n.split(".")[0] for n in names)
    return out


def test_the_bridge_is_a_pure_api_client_and_the_app_never_imports_it() -> None:
    for path in PKG.glob("*.py"):
        imported = _imports(path)
        assert not {m for m in imported if m.startswith("hiori") and not m.startswith("hiori.discord_bridge")}, path.name
        assert not {"torch", "transformers", "sqlite3", "subprocess", "socket", "pickle"} & imported, path.name
    assert "discord" not in _imports(PKG / "bridge.py") | _imports(PKG / "settings.py")  # only bot.py (lazily) touches the library
    root = PKG.parents[1]
    for path in (root / "hiori").rglob("*.py"):
        if "discord_bridge" in path.parts:
            continue
        assert "hiori.discord_bridge" not in path.read_text(encoding="utf-8"), path


def test_discord_is_imported_lazily_inside_run() -> None:
    tree = ast.parse((PKG / "bot.py").read_text(encoding="utf-8"))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not any(getattr(n, "module", None) == "discord" or any(a.name == "discord" for a in getattr(n, "names", [])) for n in top)
