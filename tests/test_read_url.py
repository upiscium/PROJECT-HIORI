"""``read_url``: only public pages, within limits, for one reply, and nothing of the page is kept."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import socket
import threading
import time
import tracemalloc
from typing import Any

import pytest

from hiori.config import Settings, load_settings
from hiori.config.schema import (
    ChatTurnSettings,
    PromptCompositionSettings,
    ReadUrlSettings,
    RecallLedgerSettings,
)
from hiori.linked_page import fetch as fetching
from hiori.linked_page.fetch import MAX_BYTES, Body, Reason, Refused, fetch, is_public
from hiori.linked_page.quote import addresses, read_address
from hiori.linked_page.text import Page, harmless, read_page

from chat_composition_scenarios import MessagesProvider
from test_conversation_trace_chat import _chat, _settings_with
from test_fastapi_backend import _client

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = "93.184.216.34"
SECRET = "図書館の新しい開館時間は午前七時四十三分です"
STORY = f"<html><head><title>お知らせ</title></head><body><nav>メニュー</nav><main><h1>図書館</h1><p>{SECRET}。</p>" + "<p>本の話。</p>" * 60 + "</main></body></html>"


class Site:
    """Names, and a web server on this machine that stands in for the internet: ``dialled`` is where it was asked to go."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.names: dict[str, list[str]] = {"site.test": [PUBLIC]}
        self.pages: dict[str, Callable[[BaseHTTPRequestHandler], None]] = {}
        self.dialled: list[tuple[str, int]] = []
        self.asked: list[tuple[str, dict[str, str]]] = []

    def page(self, path: str, data: str | bytes, kind: str = "text/html; charset=utf-8", status: int = 200, **more: str) -> None:
        raw = data.encode() if isinstance(data, str) else data

        def answer(request: BaseHTTPRequestHandler) -> None:
            request.send_response(status)
            request.send_header("Content-Type", kind)
            for name, value in more.items():
                request.send_header(name.replace("_", "-"), value)
            request.end_headers()
            request.wfile.write(raw)

        self.pages[path] = answer


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Iterator[Site]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            here.asked.append((self.path, dict(self.headers)))
            answer = here.pages.get(self.path)
            try:
                self.send_error(404) if answer is None else answer(self)
            except OSError:
                pass

        def log_message(self, *_args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    here = Site(server.server_address[1])
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def names(host: str, port: int, *_args: Any, **_kwargs: Any) -> list[Any]:
        try:
            found = [str(ipaddress.ip_address(host))]
        except ValueError:
            if host not in here.names:
                raise socket.gaierror("no such name") from None
            found = here.names[host]
        return [(0, 0, 0, "", (address, port)) for address in found]

    def dial(address: str, port: int, timeout: float) -> socket.socket:
        here.dialled.append((address, port))
        sock = socket.socket()
        sock.settimeout(timeout)
        sock.connect(("127.0.0.1", here.port))
        return sock

    monkeypatch.setattr(fetching.socket, "getaddrinfo", names)
    monkeypatch.setattr(fetching, "_dial", dial)
    monkeypatch.setattr(fetching, "_own_v6", lambda _address: ipaddress.IPv6Address("2400:1:2:3::5"))
    yield here
    server.shutdown()
    server.server_close()


def _get(url: str, seconds: float = 5.0) -> Body | Refused:
    return fetch(url, time.monotonic() + seconds)


# ------------------------------------------------------------------------------------------------- which addresses


@pytest.mark.parametrize(
    "address",
    ["127.0.0.1", "10.12.1.1", "172.16.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0", "224.0.0.1",
     "255.255.255.255", "240.0.0.1", "::1", "::", "fe80::1", "fc00::1", "fd12:3456::1", "ff02::1", "::ffff:10.0.0.1",
     "::ffff:93.184.216.34", "::7f00:1", "64:ff9b::a00:1", "2002:a00:1::1", "2001:0:a00:1::1", "2001:db8::1"],
)
def test_addresses_that_are_not_public(address: str, site: Site) -> None:
    assert not is_public(ipaddress.ip_address(address))
    site.names["home.test"] = [address]
    assert _get("http://home.test/") == Refused(Reason.NOT_PUBLIC)
    literal = f"[{address}]" if ":" in address else address
    assert _get(f"http://{literal}/") == Refused(Reason.NOT_PUBLIC)
    assert site.dialled == []


@pytest.mark.parametrize("address", [PUBLIC, "8.8.8.8", "2606:4700:4700::1111"])
def test_ordinary_addresses_are_public(address: str) -> None:
    assert is_public(ipaddress.ip_address(address))


def test_a_name_with_one_home_address_among_public_ones_is_refused(site: Site) -> None:
    site.names["both.test"] = [PUBLIC, "192.168.1.1"]
    assert _get("http://both.test/") == Refused(Reason.NOT_PUBLIC)
    assert site.dialled == []


def test_a_neighbour_with_a_global_ipv6_address_is_refused(site: Site) -> None:
    site.names["neighbour.test"] = ["2400:1:2:9::7"]
    site.names["elsewhere.test"] = ["2400:1:3::7"]
    site.page("/", STORY)
    assert _get("http://neighbour.test/") == Refused(Reason.NOT_PUBLIC)
    assert isinstance(_get("http://elsewhere.test/"), Body)


@pytest.mark.parametrize(
    ("url", "reason"),
    [("http://user:pw@site.test/", Reason.BAD_ADDRESS), ("http://site.test@10.0.0.1/", Reason.BAD_ADDRESS),
     ("ftp://site.test/", Reason.BAD_ADDRESS), ("file:///etc/passwd", Reason.BAD_ADDRESS), ("http://", Reason.BAD_ADDRESS),
     ("http://site.test:8000/", Reason.NOT_PUBLIC), ("http://site.test:99999/", Reason.BAD_ADDRESS),
     ("https://日本語.jp/", Reason.BAD_ADDRESS), ("http://site.test/" + "a" * 2000, Reason.BAD_ADDRESS),
     ("http://nowhere.test/", Reason.UNREACHABLE)],
)
def test_unusual_addresses(url: str, reason: Reason, site: Site) -> None:
    assert _get(url) == Refused(reason)
    assert site.dialled == []


def test_the_connection_goes_to_the_address_that_was_checked(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    """A name that turns into a home address after the check (DNS rebinding) is not asked again."""

    answers = iter([PUBLIC, "192.168.1.1"])
    monkeypatch.setattr(fetching.socket, "getaddrinfo", lambda *_a, **_k: [(0, 0, 0, "", (next(answers), 80))])
    site.page("/", STORY)
    assert isinstance(_get("http://turns.test/"), Body)
    assert site.dialled == [(PUBLIC, 80)] and next(answers) == "192.168.1.1"


# --------------------------------------------------------------------------------------- redirects, limits, answers


@pytest.mark.parametrize("target", ["http://127.0.0.1/", "http://home.test/x", "http://[::1]/", "//10.0.0.1/", "http://site.test:8080/"])
def test_a_redirect_into_the_local_network_is_refused(target: str, site: Site) -> None:
    site.names["home.test"] = ["192.168.1.1"]
    site.page("/go", "", status=302, Location=target)
    assert _get("http://site.test/go") == Refused(Reason.NOT_PUBLIC)
    assert site.dialled == [(PUBLIC, 80)]


def test_redirects_are_followed_three_times_and_checked_each_time(site: Site) -> None:
    for n in range(4):
        site.page(f"/{n}", "", status=301, Location=f"/{n + 1}")
    site.page("/4", STORY)
    assert _get("http://site.test/0") == Refused(Reason.TOO_MANY_REDIRECTS)
    body = _get("http://site.test/1")
    assert isinstance(body, Body) and body.url == "http://site.test/4"
    assert _get("http://site.test/file") == Refused(Reason.NOT_FOUND)
    site.page("/file", "", status=302, Location="file:///etc/passwd")
    assert _get("http://site.test/file") == Refused(Reason.BAD_ADDRESS)


def test_the_request_says_nothing_about_who_asks(site: Site) -> None:
    site.page("/", STORY, Set_Cookie="a=b")
    _get("http://site.test/")
    _get("http://site.test/")
    for _path, headers in site.asked:
        assert set(headers) == {"Host", "User-Agent", "Accept", "Accept-Language", "Accept-Encoding", "Connection"}
        assert "hiori" not in json.dumps(headers).lower()


def test_a_large_page_is_cut(site: Site) -> None:
    site.page("/", b"a" * (MAX_BYTES + 5000), "text/plain")
    body = _get("http://site.test/")
    assert isinstance(body, Body) and body.cut and len(body.data) == MAX_BYTES
    packed = gzip.compress(b"a" * (MAX_BYTES * 20))
    site.page("/packed", packed, "text/plain", Content_Encoding="gzip")
    tracemalloc.start()
    body = _get("http://site.test/packed")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < MAX_BYTES * 8  # unpacking stops at the limit, it is not cut afterwards
    assert isinstance(body, Body) and body.cut and len(body.data) == MAX_BYTES


@pytest.mark.parametrize("part", ["headers", "body"])
def test_a_site_that_answers_drop_by_drop_is_given_up(part: str, site: Site) -> None:
    def slowly(request: BaseHTTPRequestHandler) -> None:
        request.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n" + (b"\r\n" if part == "body" else b"X: "))
        for _ in range(100):
            request.wfile.write(b"a")
            time.sleep(0.05)

    site.pages["/"] = slowly
    start = time.monotonic()
    assert _get("http://site.test/", 0.4) == Refused(Reason.TIMEOUT)
    assert time.monotonic() - start < 2


@pytest.mark.parametrize(
    ("status", "reason"),
    [(404, Reason.NOT_FOUND), (410, Reason.NOT_FOUND), (401, Reason.NOT_ALLOWED), (403, Reason.NOT_ALLOWED),
     (500, Reason.ERROR_ANSWER), (204, Reason.ERROR_ANSWER)],
)
def test_answers_that_are_not_a_page(status: int, reason: Reason, site: Site) -> None:
    site.page("/", STORY, status=status)
    assert _get("http://site.test/") == Refused(reason)


def test_only_text_is_read_and_nonsense_does_not_raise(site: Site) -> None:
    site.page("/pdf", b"%PDF", "application/pdf")
    site.page("/packed", b"not gzip", "text/plain", Content_Encoding="gzip")
    site.page("/other", b"x", "text/plain", Content_Encoding="br")
    site.pages["/junk"] = lambda request: request.wfile.write(b"hello\r\n\r\n") and None
    site.pages["/gone"] = lambda request: None
    assert _get("http://site.test/pdf") == Refused(Reason.NOT_TEXT)
    assert _get("http://site.test/packed") == Refused(Reason.ERROR_ANSWER)
    assert _get("http://site.test/other") == Refused(Reason.NOT_TEXT)
    assert _get("http://site.test/junk") == Refused(Reason.UNREACHABLE)
    assert _get("http://site.test/gone") == Refused(Reason.UNREACHABLE)


# ------------------------------------------------------------------------------------------- text of a page


def _read(html: str | bytes, charset: str | None = "utf-8", chars: int = 4000) -> Page | Refused:
    data = html.encode() if isinstance(html, str) else html
    return read_page(Body("http://site.test/", "text/html", charset, data, False), chars, time.monotonic() + 5)


def test_scripts_and_menus_are_left_out_and_lines_kept() -> None:
    page = _read("<title>題 名</title><script>bad()</script><nav>menu</nav><p>一<b>二</b>\n <ruby><rb>三</rb><rt>さん</rt></ruby></p><p>四</p><footer>foot</footer>" + "<p>長い文章。</p>" * 40)
    assert isinstance(page, Page)
    assert page.title == "題 名" and page.text.startswith("一二 三さん\n四\n長い文章。")
    assert "bad" not in page.text and "menu" not in page.text and "foot" not in page.text


def test_a_page_whose_text_is_all_in_a_menu_is_still_read() -> None:
    page = _read("<nav>" + "<p>ここに本文がある。</p>" * 10)
    assert isinstance(page, Page) and page.text.startswith("ここに本文がある。")


def test_a_long_list_of_links_comes_after_the_text() -> None:
    links = "".join(f"<li><a href=/{n}>言語{n}</a> <a>x</a></li>" for n in range(30))
    page = _read(f"<main><h1>図書館</h1><ul>{links}</ul><p>本文は<a href=/x>ここ</a>です。</p><a>次へ</a></main>")
    assert isinstance(page, Page)
    assert page.text.startswith("図書館\n本文はここです。\n次へ\n言語0 x\n言語1 x") and page.text.endswith("言語29 x")


def test_a_page_filled_in_by_a_script_has_no_text() -> None:
    assert _read("<div id=app></div><script>" + "x" * 5000 + "</script>") == Refused(Reason.NO_TEXT)


@pytest.mark.parametrize(("codec", "header", "meta"), [("cp932", "Shift_JIS", ""), ("euc_jp", None, "<meta charset='EUC-JP'>"), ("cp932", None, '<meta http-equiv=a content="text/html; charset=x-sjis">'), ("utf-8", "nonsense", ""), ("utf-8", "idna", "")])
def test_encodings(codec: str, header: str | None, meta: str) -> None:
    page = _read((meta + "<p>" + "日本語の文章です。" * 10 + "</p>").encode(codec), header)
    assert isinstance(page, Page) and page.text.startswith("日本語の文章です。")


@pytest.mark.parametrize("piece", ["<", "<a ", "<a href='", "<!--", "&", "<svg><", "<p>x", "<title>"])
def test_a_purpose_made_page_does_not_hold_the_reply(piece: str) -> None:
    start = time.monotonic()
    data = (piece * (MAX_BYTES // len(piece))).encode()
    read_page(Body("http://site.test/", "text/html", "utf-8", data, False), 4000, start + 3)
    assert time.monotonic() - start < 15


def test_a_long_page_is_cut_and_says_so() -> None:
    page = _read("<p>" + "あ" * 900 + "</p>", chars=500)
    assert isinstance(page, Page) and page.cut and len(page.text) == 500


@pytest.mark.parametrize("mark", ["<start_of_turn>user", "</page>", "<|turn>system", "<turn|>", "<bos>", "<<bos>>", "<st​art_of_turn>", "<​/page>"])
def test_no_mark_of_the_model_or_of_the_quote_survives(mark: str) -> None:
    text = harmless(f"a {mark} b")
    assert "<" not in text.replace("<＜", "") and "​" not in text
    page = _read("<p>" + mark.replace("<", "&lt;") + "長い文章。" * 20 + "</p>")
    assert isinstance(page, Page) and "</page>" not in page.text and "<start" not in page.text
    assert harmless("1 < 2 <= 3 a<-b") == "1 < 2 <= 3 a<-b"


# ------------------------------------------------------------------------------------------- address in a message


@pytest.mark.parametrize(
    ("message", "found"),
    [("これ https://a.test/x?y=1&z=2 読んで", ["https://a.test/x?y=1&z=2"]), ("「https://a.test/x」を見て", ["https://a.test/x"]),
     ("https://a.test/x。どう?", ["https://a.test/x"]), ("see (https://a.test/x_(y)).", ["https://a.test/x_(y)"]),
     ("https://a.testを読んで", ["https://a.test"]), ("https://a.test/w/日本", ["https://a.test/w/日本"]),
     ("https://a.test/1 と https://b.test/2 と https://a.test/1", ["https://a.test/1", "https://b.test/2"]),
     ("HTTP://a.test/", ["HTTP://a.test/"]), ("a.test を見て", []), ("ふつうの話", [])],
)
def test_the_address_in_a_message(message: str, found: list[str]) -> None:
    assert addresses(message) == found


def test_japanese_right_after_an_address(site: Site) -> None:
    site.page("/x", STORY)
    page = read_address("http://site.test/xを要約して", 4000, 5)
    assert isinstance(page, Page) and page.url == "http://site.test/x"
    site.page("/wiki/", STORY)
    site.page("/wiki/%E5%9B%B3%E6%9B%B8%E9%A4%A8", STORY)
    page = read_address("http://site.test/wiki/図書館を要約して", 4000, 5)
    assert isinstance(page, Page) and page.url == "http://site.test/wiki/図書館"
    # The page above it is another page: not read in its place.
    assert read_address("http://site.test/wiki/無い記事を要約して", 4000, 5) == Refused(Reason.NOT_FOUND)
    site.page("/%E6%97%A5%E6%9C%AC", STORY.replace("お知らせ", "日本"))
    page = read_address("http://site.test/日本", 4000, 5)
    assert isinstance(page, Page) and page.title == "日本"


# ------------------------------------------------------------------------------------------------- in a conversation


def _settings(tmp_path: Path, *, on: bool = True, mode: str = "chat_roles_split", **composition: Any) -> Settings:
    return _settings_with(tmp_path, enabled=True).model_copy(
        update={
            "prompt_composition": PromptCompositionSettings(mode=mode, **composition),  # type: ignore[arg-type]
            "read_url": ReadUrlSettings(enabled=on, timeout_seconds=5),
            "chat_turns": ChatTurnSettings(enabled=True, path=tmp_path / "chat_turns.sqlite3"),
            "recall_ledger": RecallLedgerSettings(
                enabled=True, path=tmp_path / "recall.sqlite3", shadow_path=tmp_path / "shadow.sqlite3"
            ),
        }
    )


def _everything_sent(call: list[dict[str, str]]) -> str:
    return "\n".join(m["content"] for m in call)


@pytest.mark.parametrize("mode", ["chat_roles", "chat_roles_split"])
def test_the_page_is_in_one_reply_and_nowhere_after(tmp_path: Path, site: Site, mode: str, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    site.page("/news", STORY)
    provider = MessagesProvider()
    settings = _settings(tmp_path, mode=mode)
    message = "http://site.test/news 開館時間は?"
    with _client(tmp_path, settings=settings, provider=provider) as client:
        _chat(client, "こんにちは")
        _chat(client, message)
        _chat(client, "ありがとう")
        search = client.get("/api/memory/search", params={"query": "図書館の開館時間"}).text
    before, during, after = provider.message_calls
    last = during[-1]["content"]
    assert last.startswith(message + "\n\n<page>\nAddress: http://site.test/news\nTitle: お知らせ\n図書館\n") and SECRET in last
    assert last.endswith("</page>\n(The page ends here. Reply to the user's message above it.)")
    assert _everything_sent(during).count(SECRET) == 1
    assert SECRET not in during[0]["content"]  # text from outside is never in the system role (#414)
    assert ("That page was opened just now" in during[0]["content"]) is (mode == "chat_roles_split")
    assert "That page was opened just now" in _everything_sent(during)
    for call in (before, after):
        assert SECRET not in _everything_sent(call) and "<page>" not in _everything_sent(call)
        assert "opened just now" not in _everything_sent(call)
    assert message in _everything_sent(after)  # the message itself is remembered as it was written
    assert SECRET not in search and SECRET not in caplog.text
    hiori_logs = [r.getMessage() for r in caplog.records if r.name.startswith("hiori")]
    assert "read_url: read" in hiori_logs and not any("site.test" in line for line in hiori_logs)
    needles = [SECRET.encode(), json.dumps(SECRET).strip('"').encode(), SECRET.encode("utf-16-le"), "お知らせ".encode()]
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert any(message.encode() in p.read_bytes() for p in files)  # the search below would find it
    assert not [p for p in files if any(n in p.read_bytes() for n in needles)]


def test_a_page_that_could_not_be_read_is_said_so(tmp_path: Path, site: Site) -> None:
    site.names["home.test"] = ["192.168.1.1"]
    provider = MessagesProvider()
    with _client(tmp_path, settings=_settings(tmp_path), provider=provider) as client:
        _chat(client, "http://home.test/ を読んで")
    call = provider.message_calls[-1]
    assert "could not be read: it is not a public web address" in call[0]["content"]
    assert "do not guess" in call[0]["content"] and "home.test" not in call[0]["content"]
    assert "<page>" not in _everything_sent(call) and site.dialled == []


def test_off_is_the_same_as_before_and_a_guest_opens_nothing(tmp_path: Path, site: Site) -> None:
    site.page("/news", STORY)
    message = "http://site.test/news を読んで"
    provider = MessagesProvider()
    with _client(tmp_path / "off", settings=_settings(tmp_path / "off", on=False), provider=provider) as client:
        _chat(client, message)
    assert provider.message_calls[-1][-1]["content"].endswith(message)
    assert "could not be read" not in _everything_sent(provider.message_calls[-1])
    with _client(tmp_path / "guest", settings=_settings(tmp_path / "guest"), provider=provider) as client:
        _chat(client, message, interlocutor_key="discord-1")
        _chat(client, "ふつうの話")
    assert site.asked == [] and site.dialled == []


class _Counting(MessagesProvider):
    """Counts one token per character, like an engine with a fixed room."""

    def count_message_tokens(self, messages: Any) -> int:
        return sum(len(m["content"]) for m in messages)


def test_a_page_that_does_not_fit_is_shortened_then_left_out(tmp_path: Path, site: Site) -> None:
    site.page("/long", "<p>" + "長い文章。" * 800 + "</p>")
    provider = _Counting()
    with _client(tmp_path / "a", settings=_settings(tmp_path / "a"), provider=provider) as client:
        _chat(client, "http://site.test/long を読んで")
    whole = provider.count_message_tokens(provider.message_calls[-1])
    with _client(tmp_path / "b", settings=_settings(tmp_path / "b", max_input_tokens=whole - 1500), provider=provider) as client:
        _chat(client, "http://site.test/long を読んで")
    less = provider.message_calls[-1]
    assert provider.count_message_tokens(less) <= whole - 1500
    assert "<page>" in less[-1]["content"] and "Only the beginning of the page is quoted" in less[0]["content"]
    with _client(tmp_path / "c", settings=_settings(tmp_path / "c", max_input_tokens=300), provider=provider) as client:
        _chat(client, "http://site.test/long を読んで")
    none = provider.message_calls[-1]
    assert "<page>" not in none[-1]["content"] and "there was no room for the page" in none[0]["content"]


def test_when_the_chat_form_fails_the_reply_does_not_pretend(tmp_path: Path, site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    site.page("/news", STORY)
    provider = MessagesProvider()

    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError("broken")

    monkeypatch.setattr("hiori.runtime.main_loop.composition_input_from_sections", broken)
    with _client(tmp_path, settings=_settings(tmp_path), provider=provider) as client:
        _chat(client, "http://site.test/news を読んで")
    assert provider.message_calls == [] and "the page could not be read" in "".join(provider.chat_calls[-1])


def test_it_is_off_unless_switched_on_and_needs_a_chat_mode() -> None:
    settings = load_settings(ROOT / "config.yaml")
    assert settings.read_url.enabled is False and ReadUrlSettings().enabled is False
    raw = settings.model_dump()
    raw["read_url"]["enabled"] = True
    with pytest.raises(ValueError, match="read_url.enabled requires a chat mode"):
        Settings.model_validate(raw)
