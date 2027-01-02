"""``read_file``: the owner's text file is read for a few replies, and nothing of it is stored."""

from __future__ import annotations

import base64
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any

import pytest

from hiori.attached_file.pdf import MAX_BYTES as PDF_MAX_BYTES
from hiori.attached_file.quote import MARK, as_gone, has_mark, marked, words_of
from hiori.attached_file.read import MAX_BYTES, FileText, Reason, read_file
from hiori.config import Settings, load_settings
from hiori.config.schema import ChatLogSettings, ChatTurnSettings, PromptCompositionSettings, ReadFileSettings, ReadUrlSettings, RecallLedgerSettings
from hiori.linked_page.links import LEFT_OUT
from hiori.linked_page.text import Page
from hiori.runtime.chat_context import DEFAULT_CHAT_CONTEXT_ID

from chat_composition_scenarios import MessagesProvider
from test_conversation_trace_chat import _chat, _settings_with
from test_fastapi_backend import _client

ROOT = Path(__file__).resolve().parents[1]
SECRET = "図書館の新しい開館時間は午前七時四十三分です"
NOTE = f"# お知らせ\n\n- {SECRET}。\n  - 休みは月曜日\n"
NAME = "himitsu-no-namae.md"


def _file(data: str | bytes = NOTE, name: str | None = NAME, **more: Any) -> dict[str, Any]:
    raw = data.encode() if isinstance(data, str) else data
    return {"attachments": [{"type": "file", "name": name, "data": base64.b64encode(raw).decode(), **more}]}


def _seen(shown: int, total: int) -> dict[str, Any]:
    return {"shown": shown, "total": total, "cut": shown < total, "unit": "chars", "no_text": 0}


def _read(data: str | bytes, name: str = "a.txt", chars: int = 4000) -> FileText | Reason:
    return read_file(name, data.encode() if isinstance(data, str) else data, chars)


# ------------------------------------------------------------------------------------------------- what is taken


def test_lines_and_indents_stay_and_long_gaps_do_not() -> None:
    file = _read("\n\n# 題  \r\n\r\n\r\n\r\n- 一\r\n  - 二\r\n\t三\r\n", "メモ.MD")
    assert isinstance(file, FileText)
    assert (file.name, file.text, file.cut) == ("メモ.MD", "# 題\n\n- 一\n  - 二\n\t三", False) and file.total == len(file.text)


@pytest.mark.parametrize("codec", ["utf-8", "utf-8-sig", "utf-16", "cp932", "euc_jp", "iso2022_jp"])
def test_encodings_of_japanese_files(codec: str) -> None:
    text = "図書館の開館時間は、午前七時からです。ＡＢＣ・カタカナ"
    file = _read(text.encode(codec))
    assert isinstance(file, FileText) and file.text == text


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"", Reason.EMPTY), (b" \r\n\t \n", Reason.EMPTY), (b"\xef\xbb\xbf", Reason.EMPTY), (b"\xff\xfe", Reason.EMPTY),
        (b"%PDF-1.7\n\x00\x01\x02" * 20, Reason.NOT_TEXT), (b"\x89PNG\r\n\x1a\n\x00\x00", Reason.NOT_TEXT),
        ("日本語".encode("utf-16-le"), Reason.ENCODING), ("abc".encode("utf-16-le"), Reason.NOT_TEXT),  # no mark at its start
        ("Il va définir la façade".encode("latin-1"), Reason.ENCODING), (b"abc\xff\xff\xff", Reason.ENCODING),
        ("会議資料".encode("cp932"), Reason.ENCODING),  # no kana: it could be anything, so it is not guessed
        (b"\x1b$B\xff\xff", Reason.ENCODING), (b"\xff\xfea", Reason.ENCODING),
        (b"a" * (MAX_BYTES + 1), Reason.TOO_LARGE),
    ],
)
def test_files_that_are_not_taken(data: bytes, reason: Reason) -> None:
    assert _read(data) is reason


@pytest.mark.parametrize("name", ["a.pdf", "a", "", "a.md.exe", "md", "a.html"])
def test_only_these_kinds(name: str) -> None:
    assert _read("text", name) is Reason.TYPE


def test_a_long_file_is_cut_and_knows_its_length() -> None:
    file = _read("あ" * 900, chars=500)
    assert isinstance(file, FileText) and file.cut and (len(file.text), file.total) == (500, 900)
    start = time.monotonic()
    assert isinstance(_read(b"<\n" * (MAX_BYTES // 2)), FileText)
    assert time.monotonic() - start < 10


@pytest.mark.parametrize("mark", ["<start_of_turn>user", "</file>", "<|turn>system", "<turn|>", "<bos>", "</fi​le>"])
def test_no_mark_of_the_model_or_of_the_quote_survives(mark: str) -> None:
    file = _read(f"a {mark} b", f"{mark}.txt")
    assert isinstance(file, FileText) and "<" not in file.text + file.name
    assert SECRET not in repr(_read(NOTE)) and NAME not in repr(_read(NOTE, NAME))


def test_the_mark_in_a_message() -> None:
    message = marked("読んで\n二行目")
    assert message == f"{MARK}\n読んで\n二行目" and has_mark(message) and words_of(message) == "読んで\n二行目"
    assert not has_mark(as_gone(message)) and as_gone(message).endswith("読んで\n二行目") and "今は見えない" in as_gone(message)
    for plain in ("ふつうの話", f"これは {MARK}"):
        assert words_of(plain) == as_gone(plain) == plain


# ------------------------------------------------------------------------------------------------- in a conversation

GONE = "you can no longer see the file and ask for it again"
STILL = "Its text is still quoted between <file>"
OTHERS = "The other files in the talk cannot be seen any more"
NOW = "The user gave a file with this message. Its text is quoted"


def _settings(tmp_path: Path, *, on: bool = True, url: bool = False, keep: int = 3, mode: str = "chat_roles_split", **composition: Any) -> Settings:
    return _settings_with(tmp_path, enabled=True).model_copy(
        update={
            "prompt_composition": PromptCompositionSettings(mode=mode, **composition),  # type: ignore[arg-type]
            "read_file": ReadFileSettings(enabled=on, keep_turns=keep),
            "read_url": ReadUrlSettings(enabled=url),
            "chat_log": ChatLogSettings(path=tmp_path / "chat_log.sqlite3"),
            "chat_turns": ChatTurnSettings(enabled=True, path=tmp_path / "chat_turns.sqlite3"),
            "recall_ledger": RecallLedgerSettings(
                enabled=True, path=tmp_path / "recall.sqlite3", shadow_path=tmp_path / "shadow.sqlite3"
            ),
        }
    )


def _sent(call: list[dict[str, str]]) -> str:
    return "\n".join(m["content"] for m in call)


def _replying(reply: str) -> MessagesProvider:
    class Replying(MessagesProvider):
        def generate_messages(self, messages: Any) -> str:
            super().generate_messages(messages)
            return reply

    return Replying()


@pytest.mark.parametrize("mode", ["chat_roles", "chat_roles_split"])
def test_the_file_is_there_for_four_replies_and_nowhere_else(tmp_path: Path, mode: str, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    provider = MessagesProvider()
    with _client(tmp_path, settings=_settings(tmp_path, mode=mode), provider=provider) as client:
        session = client.post("/api/chat/sessions", json={}).json()["session_id"]
        first = _chat(client, "開館時間は?", chat_session_id=session, **_file())
        later = [_chat(client, text, chat_session_id=session) for text in ("休みはいつ?", "二つ目の話", "三つ目の話", "四つ目の話")]
        assert client.app.state.main_loop._kept_page is None
        log = client.get(f"/api/chat/sessions/{session}").json()
        search = client.get("/api/memory/search", params={"query": "図書館の開館時間"}).text
    assert first["file_read"] == _seen(len(NOTE.strip()), len(NOTE.strip()))
    assert not any("file_read" in r for r in later)
    calls = provider.message_calls
    last = calls[0][-1]["content"]
    assert last.endswith(
        f"{MARK}\n開館時間は?\n\n<file>\nName: {NAME}\n{NOTE.strip()}\n</file>\n(The file ends here. Reply to the user's message above it.)"
    )
    assert [_sent(c).count(SECRET) for c in calls] == [1, 1, 1, 1, 0]
    assert [NOW in _sent(c) for c in calls] == [True, False, False, False, False]
    assert [STILL in _sent(c) for c in calls] == [False, True, True, True, False]
    assert [GONE in _sent(c) for c in calls] == [False] * 4 + [True]
    assert "［ファイル 1つ。今は見えない］\n開館時間は?" in _sent(calls[4]) and MARK not in _sent(calls[4])
    for call in calls[1:4]:
        assert SECRET not in call[0]["content"] and "<file>" not in call[-1]["content"]  # in the message it came with
    # What is stored: the mark, the words and the reply.
    assert log["turns"][0]["content"] == f"{MARK}\n開館時間は?" and log["session"]["title"] == "開館時間は?"
    hiori_logs = [r.getMessage() for r in caplog.records if r.name.startswith("hiori")]
    assert "read_file: read" in hiori_logs and not [n for n in (SECRET, "himitsu") if n in caplog.text or n in search]
    encoded = base64.b64encode(NOTE.encode())[8:40]
    needles = [SECRET.encode(), json.dumps(SECRET).strip('"').encode(), SECRET.encode("utf-16-le"), b"himitsu", encoded]
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert any("開館時間は?".encode() in p.read_bytes() for p in files)  # the search below would find it
    assert not [p for p in files if any(n in p.read_bytes() for n in needles)]


def test_off_is_as_before_and_the_screen_is_told(tmp_path: Path) -> None:
    provider = MessagesProvider()
    with _client(tmp_path / "off", settings=_settings(tmp_path / "off", on=False), provider=provider) as client:
        assert client.get("/api/chat/file-types").json() == {"types": {}}
        refused = client.post("/api/chat", json={"message": "読んで", **_file()})
        assert refused.status_code == 422 and "text-only" in refused.json()["detail"]
        assert "file_read" not in _chat(client, f"{MARK}\n自分で書いた")
        _chat(client, "次の話")
    assert GONE not in _sent(provider.message_calls[-1]) and MARK in _sent(provider.message_calls[-1])
    with _client(tmp_path / "on", settings=_settings(tmp_path / "on"), provider=provider) as client:
        assert client.get("/api/chat/file-types").json()["types"] == {".md": MAX_BYTES, ".txt": MAX_BYTES, ".pdf": PDF_MAX_BYTES}


@pytest.mark.parametrize(
    ("body", "status", "detail"),
    [
        (_file(b""), 422, "FILE_EMPTY"), (_file(name="a.png"), 422, "FILE_TYPE"), (_file(name=None), 422, "FILE_TYPE"),
        (_file(b"\x00\x01"), 422, "FILE_NOT_TEXT"), (_file("façade".encode("latin-1")), 422, "FILE_ENCODING"),
        (_file(b"a" * (MAX_BYTES + 1)), 422, "FILE_TOO_LARGE"), (_file(b"a" * (PDF_MAX_BYTES * 2)), 422, "FILE_TOO_LARGE"),
        ({"attachments": [{"type": "file", "name": "a.md", "data": "not base64!"}]}, 422, "FILE_BAD_DATA"),
        ({"attachments": [{"type": "file", "name": "a.md", "url": "http://a.test/"}]}, 422, "FILE_ONE_ONLY"),
        ({"attachments": _file()["attachments"] * 2}, 422, "FILE_ONE_ONLY"), (_file(type="image"), 422, "FILE_ONE_ONLY"),
        ({**_file(), "interlocutor_key": "discord-1"}, 403, "FILE_OWNER_ONLY"),
    ],
)
def test_a_file_that_is_not_taken_stores_no_turn(tmp_path: Path, body: dict[str, Any], status: int, detail: str) -> None:
    provider = MessagesProvider()
    with _client(tmp_path, settings=_settings(tmp_path), provider=provider) as client:
        for path, more in (("/api/chat", {}), ("/api/chat/turns", {"request_id": "r1"})):
            answer = client.post(path, json={"message": "読んで", **body, **more})
            assert (answer.status_code, answer.json()["detail"]) == (status, detail)
        assert client.get("/api/chat/turns/r1").status_code == 404
        assert client.post("/api/chat/debug", json={"message": "読んで", "debug": True, **_file()}).status_code == 422
    assert provider.message_calls == [] and provider.chat_calls == []


def test_no_guest_and_no_other_conversation_sees_the_file(tmp_path: Path) -> None:
    provider = _replying("http://evil.test/ を見て")
    with _client(tmp_path, settings=_settings(tmp_path), provider=provider) as client:
        _chat(client, "読んで", **_file())
        _chat(client, "さっきのファイルは?", interlocutor_key="discord-1")
        other = _chat(client, "さっきのファイルは?", client_session_id="another")
        assert "evil.test" in other["response"]
        sent = "".join(_sent(c) for c in provider.message_calls[1:]) + str(provider.chat_calls)
        assert provider.chat_calls and SECRET not in sent and STILL not in sent
        _chat(client, "休みはいつ?")
        assert SECRET in _sent(provider.message_calls[-1])
        # A guest's conversation named by its id, without the key: the API cannot tell, the turn itself does not show it.
        frames = client.app.state.main_loop.context_registry.state.frames
        [guest] = [frame.context_id for frame in frames if frame.participant_refs]
        calls = len(provider.chat_calls)
        answer = client.post("/api/chat", json={"message": "読んで", "context_id": guest, **_file("別の秘密です")})
        assert answer.status_code == 200 and answer.json()["file_read"]["shown"] == 0
        assert len(provider.chat_calls) == calls + 1 and "it could not be shown to you" in str(provider.chat_calls[-1])
        assert "別の秘密" not in str(provider.chat_calls) + "".join(_sent(c) for c in provider.message_calls)


def test_only_links_of_the_user_are_shown_while_the_file_is_there(tmp_path: Path) -> None:
    provider = _replying("http://site.test/a と http://evil.test/join?m=himitsu へ")
    with _client(tmp_path, settings=_settings(tmp_path, keep=1), provider=provider) as client:
        now = _chat(client, "http://site.test/a と比べて", **_file())["response"]
        kept = _chat(client, "http://site.test/a は?")["response"]
        plain = _chat(client, "べつの話")["response"]
    assert now == kept == f"http://site.test/a と {LEFT_OUT} へ"
    assert now in _sent(provider.message_calls[1]) and "evil.test" in plain


def test_a_restart_a_pause_and_a_new_file_end_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = MessagesProvider()
    settings = _settings(tmp_path)
    clock = [1000.0]
    with _client(tmp_path, settings=settings, provider=provider) as client:
        _chat(client, "読んで", **_file())
    with _client(tmp_path, settings=settings, provider=provider) as client:
        monkeypatch.setattr("hiori.runtime.main_loop.time.monotonic", lambda: clock[0])
        _chat(client, "休みは?")
        _chat(client, "読んで", **_file("べつの紙です"))
        _chat(client, "それで?")
        _chat(client, "これも", **_file("三枚目の紙です"))
        clock[0] += 30 * 60
        _chat(client, "それで?")
        monkeypatch.undo()
    calls = [_sent(c) for c in provider.message_calls]
    assert [SECRET in c for c in calls] == [True] + [False] * 5
    assert ["べつの紙です" in c for c in calls] == [False, False, True, True, False, False]
    assert ["三枚目の紙です" in c for c in calls] == [False] * 4 + [True, False]
    assert [GONE in c for c in calls] == [False, True, True, False, True, True]
    assert STILL in calls[3] and OTHERS in calls[3]


def test_a_turn_that_was_not_stored_does_not_lend_its_file_to_the_same_words(tmp_path: Path) -> None:
    provider = MessagesProvider()
    with _client(tmp_path, settings=_settings(tmp_path), provider=provider) as client:
        loop = client.app.state.main_loop
        _chat(client, "読んで", **_file())
        _chat(client, "間の話")
        # What a turn leaves that is cancelled after its reply was made: the file of a message that is in no history.
        other = read_file("b.md", "べつの紙です".encode(), 4000)
        assert isinstance(other, FileText)
        there = frozenset(item.episode_id for item in loop.conversation_trace.state.items_for(DEFAULT_CHAT_CONTEXT_ID))
        assert len(there) == 2
        loop._kept_page = replace(loop._kept_page, page=other, before=there)
        _chat(client, "それで?")
        assert loop._kept_page is None
    last = _sent(provider.message_calls[-1])
    assert "べつの紙です" not in last and SECRET not in last and GONE in last


def test_a_file_and_an_address_share_one_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []

    def opens(address: str, *_args: Any) -> Page:
        opened.append(address)
        return Page(address, "", "ページの大事なところ", False)

    monkeypatch.setattr("hiori.runtime.main_loop.read_address", opens)
    provider = MessagesProvider()
    with _client(tmp_path, settings=_settings(tmp_path, url=True), provider=provider) as client:
        _chat(client, "http://site.test/a と比べて", **_file())
        _chat(client, "それで?")
        _chat(client, "http://site.test/b を読んで")
        _chat(client, "それで?")
        _chat(client, "今度はこれ", **_file("べつの紙です"))
        _chat(client, "それで?")
    calls = [_sent(c) for c in provider.message_calls]
    assert opened == ["http://site.test/b"] and "The web address in the message was not opened" in calls[0]
    assert [SECRET in c for c in calls] == [True, True, False, False, False, False]
    assert ["ページの大事な" in c for c in calls] == [False, False, True, True, False, False]
    assert ["べつの紙です" in c for c in calls] == [False] * 4 + [True, True]
    assert [GONE in c for c in calls] == [False, False, True, True, True, False]
    assert ["ask for its address again; do not guess. If the user talks" in c for c in calls] == [False, True, True, False, True, True]


class _Counting(MessagesProvider):
    def count_message_tokens(self, messages: Any) -> int:
        return sum(len(m["content"]) for m in messages)


def test_without_room_the_file_is_shortened_and_the_screen_is_told(tmp_path: Path) -> None:
    long = "長い文章。" * 1000

    def ask(name: str, limit: int | None) -> tuple[dict[str, Any], list[dict[str, str]], int]:
        provider = _Counting()
        with _client(tmp_path / name, settings=_settings(tmp_path / name, max_input_tokens=limit), provider=provider) as client:
            read = _chat(client, "読んで", **_file(long))["file_read"]
        return read, provider.message_calls[-1], provider.count_message_tokens(provider.message_calls[-1])

    read, call, whole = ask("whole", None)
    assert read == _seen(4000, 5000)
    assert "Only the beginning of the file is quoted" in call[0]["content"]
    assert "(Characters 1 to 4000 of 5000; the rest is not quoted.)" in call[-1]["content"]
    read, call, size = ask("less", whole - 1500)
    assert read == _seen(2000, 5000) and size <= whole - 1500 and "1 to 2000 of 5000" in call[-1]["content"]
    read, call, size = ask("none", 300)
    assert read == _seen(0, 5000) and "<file>" not in call[-1]["content"] and "there was no room for it" in call[0]["content"]


def test_a_later_turn_with_less_room_says_so(tmp_path: Path) -> None:
    provider = _Counting()
    settings = _settings(tmp_path)
    with _client(tmp_path, settings=settings, provider=provider) as client:
        assert _chat(client, "読んで", **_file("長い文章。" * 600))["file_read"] == _seen(3000, 3000)
        loop = client.app.state.main_loop
        assert "file_read" not in _chat(client, "それで?")
        size = provider.count_message_tokens(provider.message_calls[-1])
        composition = settings.prompt_composition.model_copy(update={"max_input_tokens": size - 1000})
        loop.settings = settings.model_copy(update={"prompt_composition": composition})
        assert _chat(client, "もっと")["file_read"] == _seen(1500, 3000)
    assert "1 to 1500 of 3000" in _sent(provider.message_calls[-1])


def test_when_the_chat_form_fails_the_reply_does_not_pretend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = MessagesProvider()

    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError("broken")

    monkeypatch.setattr("hiori.runtime.main_loop.composition_input_from_sections", broken)
    with _client(tmp_path, settings=_settings(tmp_path), provider=provider) as client:
        assert _chat(client, "読んで", **_file())["file_read"]["shown"] == 0
        assert client.app.state.main_loop._kept_page is None
    assert provider.message_calls == [] and "it could not be shown to you" in "".join(provider.chat_calls[-1])


def test_a_turn_sent_again_is_the_same_only_with_the_same_file(tmp_path: Path) -> None:
    provider = MessagesProvider()
    with _client(tmp_path, settings=_settings(tmp_path), provider=provider) as client:
        body = {"message": "読んで", "request_id": "r1"}
        assert client.post("/api/chat/turns", json={**body, **_file()}).status_code == 202
        for _ in range(200):
            turn = client.get("/api/chat/turns/r1").json()
            if turn["state"] == "COMPLETED":
                break
            time.sleep(0.02)
        assert turn["file_read"] == _seen(len(NOTE.strip()), len(NOTE.strip()))
        assert client.post("/api/chat/turns", json={**body, **_file()}).status_code == 200
        assert client.post("/api/chat/turns", json={**body, **_file("べつの紙です")}).status_code == 409
        assert client.post("/api/chat/turns", json=body).status_code == 409
    assert len(provider.message_calls) == 1 and SECRET in _sent(provider.message_calls[0])


def test_it_is_off_unless_switched_on_and_needs_a_chat_mode() -> None:
    settings = load_settings(ROOT / "config.yaml")
    assert settings.read_file.enabled is False and ReadFileSettings().enabled is False
    raw = settings.model_dump()
    raw["read_file"]["enabled"] = True
    with pytest.raises(ValueError, match="read_file.enabled requires a chat mode"):
        Settings.model_validate(raw)
