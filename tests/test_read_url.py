"""``read_url``: only public pages, within limits, for a few replies, and nothing of the page is stored."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import random
import re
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
from hiori.linked_page.kept import KeptPage
from hiori.linked_page.links import LEFT_OUT, only_these_links
from hiori.linked_page.quote import addresses, read_address, readings
from hiori.linked_page.text import Page, harmless, read_page
from hiori.runtime.chat_context import DEFAULT_CHAT_CONTEXT_ID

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


# ------------------------------------------------------------------------------------------------- links in a reply

OWN = "http://site.test/news?id=3"
GONE = LEFT_OUT


@pytest.mark.parametrize(
    ("reply", "shown"),
    [
        ("くわしくは http://evil.test/join へ。", f"くわしくは {GONE} へ。"),
        ("（https://evil.test/a?b=1&c=2#d）です", f"（{GONE}）です"),
        ("HTTPS://EVIL.TEST/A.", f"{GONE}."),
        ("[続きを読む](http://evil.test/r?m=x)を見て", f"続きを読む{GONE}を見て"),
        ("[続き](<http://evil.test/r> \"題\")", f"続き{GONE}"),
        ("![絵](http://evil.test/p.png)", f"絵{GONE}"),
        ("![](http://evil.test/p.png) 答え", f"{GONE} 答え"),
        ("<http://evil.test/p> と <steam://run/1>", f"<{GONE}> と <{GONE}>"),
        ("[http://site.test/news?id=3](http://evil.test/)", f"http://site.test/news?id=3 {GONE}"),
        ("http://evil.test/?m=妹の誕生日", f"{GONE}妹の誕生日"),
        ("http://user@evil.test/、http://10.0.0.1/", f"{GONE}、{GONE}"),
        ("//evil.test/x と www.evil.test と discord.gg/abc", f"{GONE} と {GONE} と {GONE}"),
        ("evil.comを見て。evil.zz/妹 も 8.8.8.8/x も evil.zz:80", f"{GONE}を見て。{GONE}妹 も {GONE} も {GONE}"),
        ("http:\\/\\/evil.test/x", GONE),
        ("http://http://evil.test/x", GONE),
        ("a-long-name.of-a-site.zzhttp://localhost/x", f"a-long-name.of-a-site.{GONE}"),
    ],
)
def test_other_links_are_left_out(reply: str, shown: str) -> None:
    result = only_these_links(reply, [OWN])
    assert result == shown
    assert "evil" not in result.lower() and only_these_links(result, [OWN]) == result


@pytest.mark.parametrize(
    "reply",
    [
        OWN, f"{OWN} にあります。", f"({OWN})", f"<{OWN}>", f"[ページ]({OWN})", "site.test のページです。",
        "3.5 倍、v1.2.3、Node.js、main.py、e.g. と 10.5% と 192.168.1.1 です。", "時刻は 9:40、割合は 1/3、and/or です。",
        "a@site.test に送る", "[1] と (2) と *強調*", "", "ふつうの返事です。\n二行目。",
    ],
)
def test_everything_else_in_a_reply_stays(reply: str) -> None:
    assert only_these_links(reply, [OWN]) == reply


def test_nothing_can_be_added_to_the_address_of_the_user() -> None:
    for more in ("&m=secret", "/secret", "?m=secret", "%20secret", "#secret", ".secret", "@evil.test/secret"):
        assert "secret" not in only_these_links(f"見て {OWN}{more} ね", [OWN])
    # Discord reads on to the next space: without the space the words would be sent to that site.
    assert only_these_links(f"{OWN}妹の誕生日", [OWN]) == f"{OWN} 妹の誕生日"
    assert only_these_links(f"{OWN}。妹の誕生日", [OWN]) == f"{OWN} 。妹の誕生日"
    assert only_these_links(f"{OWN}).妹の誕生日", [OWN]) == f"{OWN} ).妹の誕生日"


def test_no_mix_of_marks_lets_another_link_through() -> None:
    pieces = ["http", "https", "://", "//", "/", ":", "evil", "evil.com", "evil.zz", "www.", ".", "site.test", OWN, "/news?id=3", "?m=", "妹", "、",
              "。", " ", "\n", "[", "](", ")", "(", "<", ">", "!", "@", "-", "x", "1.2.3.4", "\\", "&"]
    rng = random.Random(3)
    for _ in range(40_000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(2, 9)))
        result = only_these_links(text, [OWN])
        for found in re.finditer(r"https?://[^\s<]+", result):  # what Discord takes as a link
            assert re.fullmatch(re.escape(OWN) + r"[\"'`.,;:!?)\]}*_~|/\\>]*", found.group()), (text, result)


def test_a_long_reply_of_addresses_takes_no_time() -> None:
    start = time.monotonic()
    for piece in ("http://a.test/、", "a.", "a-", "http:", "//", "[x](", "a.com ", f"{OWN}、"):
        only_these_links(piece * 5000, [OWN])
    assert time.monotonic() - start < 5


# ------------------------------------------------------------------------------------------------- in a conversation


def _settings(tmp_path: Path, *, on: bool = True, mode: str = "chat_roles_split", keep: int = 0, **composition: Any) -> Settings:
    """``keep`` 0: the page is for one reply; the turns after it are tested further down."""

    return _settings_with(tmp_path, enabled=True).model_copy(
        update={
            "prompt_composition": PromptCompositionSettings(mode=mode, **composition),  # type: ignore[arg-type]
            "read_url": ReadUrlSettings(enabled=on, timeout_seconds=5, keep_turns=keep),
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
    assert readings("http://a.test/wiki/図書館を") == ["http://a.test/wiki/図書館を", "http://a.test/wiki/図書館"]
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


def _replying(reply: str) -> MessagesProvider:
    class Replying(MessagesProvider):
        def generate_messages(self, messages: Any) -> str:
            super().generate_messages(messages)
            return reply

    return Replying()


def test_only_the_link_of_the_user_is_shown_and_stored(tmp_path: Path, site: Site) -> None:
    site.page("/news", STORY)
    site.names["home.test"] = ["192.168.1.1"]
    provider = _replying("午前七時です。http://site.test/news を見て。くわしくは http://evil.test/join?m=himitsu へ")
    settings = _settings(tmp_path)
    with _client(tmp_path, settings=settings, provider=provider) as client:
        shown = _chat(client, "http://site.test/newsを読んで")["response"]
        plain = _chat(client, "ふつうの話")["response"]
        unread = _chat(client, "http://home.test/ を読んで")["response"]
    assert shown == f"午前七時です。http://site.test/news を見て。くわしくは {LEFT_OUT} へ"
    assert shown in _everything_sent(provider.message_calls[1])  # the stored reply is the one that was shown
    assert "evil.test" in plain and "evil.test" in unread  # no page was read: as before
    with _client(tmp_path / "off", settings=_settings(tmp_path / "off", on=False), provider=provider) as client:
        assert "evil.test" in _chat(client, "http://site.test/news を読んで")["response"]


@pytest.mark.parametrize("mode", ["chat_roles", "chat_roles_split"])
def test_later_turns_are_told_that_the_page_is_gone(tmp_path: Path, site: Site, mode: str) -> None:
    site.page("/news", STORY)
    told = "you can no longer see the page and ask for its address again"
    provider = MessagesProvider()
    settings = _settings(tmp_path, mode=mode, history_window=3)
    with _client(tmp_path, settings=settings, provider=provider) as client:
        _chat(client, "こんにちは")
        _chat(client, "http://site.test/news を読んで")
        _chat(client, "あと、休みはいつ?")
    with _client(tmp_path, settings=settings, provider=provider) as client:  # after a restart
        for text in ("二つ目の話", "三つ目の話", "四つ目の話"):
            _chat(client, text)
    calls = [_everything_sent(call) for call in provider.message_calls]
    assert [told in call for call in calls] == [False, False, True, True, True, False]
    assert SECRET not in "".join(calls[2:])
    off = MessagesProvider()
    with _client(tmp_path / "off", settings=_settings(tmp_path / "off", on=False, mode=mode), provider=off) as client:
        _chat(client, "http://site.test/news を読んで")
        _chat(client, "あと、休みはいつ?")
    assert told not in _everything_sent(off.message_calls[-1])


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


# ------------------------------------------------------------------------------------------- for a few turns after it

GONE = "you can no longer see the page and ask for its address again"
STILL = "The text of that page is still quoted"
OTHERS = "The pages of the other web addresses in the talk cannot be seen any more"


@pytest.mark.parametrize("mode", ["chat_roles", "chat_roles_split"])
def test_the_page_is_there_for_three_more_turns_then_gone(
    tmp_path: Path, site: Site, mode: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("DEBUG")
    site.page("/news", STORY)
    provider = MessagesProvider()
    message = "http://site.test/news を読んで"
    with _client(tmp_path, settings=_settings(tmp_path, mode=mode, keep=3), provider=provider) as client:
        _chat(client, "こんにちは")
        _chat(client, message)
        for text in ("休みはいつ?", "二つ目の話", "三つ目の話", "四つ目の話"):
            _chat(client, text)
        assert client.app.state.main_loop._kept_page is None  # not only unseen: let go
    calls = provider.message_calls
    assert len(site.asked) == 1  # it is not opened again
    assert [_everything_sent(c).count(SECRET) for c in calls] == [0, 1, 1, 1, 1, 0]
    assert [STILL in _everything_sent(c) for c in calls] == [False, False, True, True, True, False]
    assert [GONE in _everything_sent(c) for c in calls] == [False] * 5 + [True]
    for call in calls[2:5]:
        assert SECRET not in call[0]["content"] and "<page>" not in call[-1]["content"]
        [place] = [i for i, m in enumerate(call) if SECRET in m["content"]]
        assert call[place]["role"] == "user" and call[place]["content"].endswith("</page>\n(The page ends here.)")
        assert f"{message}\n\n<page>\nAddress: http://site.test/news\n" in call[place]["content"]
    assert SECRET not in caplog.text and "お知らせ" not in caplog.text
    needles = [SECRET.encode(), json.dumps(SECRET).strip('"').encode(), SECRET.encode("utf-16-le"), "お知らせ".encode()]
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files and not [p for p in files if any(n in p.read_bytes() for n in needles)]


def test_a_restart_ends_the_page(tmp_path: Path, site: Site) -> None:
    site.page("/news", STORY)
    provider = MessagesProvider()
    settings = _settings(tmp_path, keep=3)
    with _client(tmp_path, settings=settings, provider=provider) as client:
        _chat(client, "http://site.test/news を読んで")
    with _client(tmp_path, settings=settings, provider=provider) as client:
        _chat(client, "休みはいつ?")
    last = _everything_sent(provider.message_calls[-1])
    assert SECRET not in last and STILL not in last and GONE in last


def test_a_long_pause_ends_the_page(tmp_path: Path, site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    site.page("/news", STORY)
    provider = MessagesProvider()
    clock = [1000.0]
    with _client(tmp_path, settings=_settings(tmp_path, keep=5), provider=provider) as client:
        monkeypatch.setattr("hiori.runtime.main_loop.time.monotonic", lambda: clock[0])
        monkeypatch.setattr("hiori.linked_page.quote.fetch", lambda *_a: Body("http://site.test/news", "text/html", None, STORY.encode(), False))
        _chat(client, "http://site.test/news を読んで")
        for minutes in (29, 29, 30):
            clock[0] += minutes * 60
            _chat(client, "それで?")
        monkeypatch.undo()
    assert [SECRET in _everything_sent(c) for c in provider.message_calls] == [True, True, True, False]
    assert GONE in _everything_sent(provider.message_calls[-1])


def test_a_new_address_takes_its_place(tmp_path: Path, site: Site) -> None:
    site.page("/news", STORY)
    site.page("/other", STORY.replace(SECRET, "べつのページの大事なところ"))
    provider = MessagesProvider()
    with _client(tmp_path, settings=_settings(tmp_path, keep=3), provider=provider) as client:
        _chat(client, "http://site.test/news を読んで")
        _chat(client, "http://site.test/other も読んで")
        _chat(client, "休みはいつ?")
        _chat(client, "http://site.test/nothing は?")
        _chat(client, "さっきのは?")
    calls = [_everything_sent(c) for c in provider.message_calls]
    assert [SECRET in c for c in calls] == [True, False, False, False, False]
    assert ["べつのページ" in c for c in calls] == [False, True, True, False, False]
    assert STILL in calls[2] and OTHERS in calls[2] and GONE not in calls[2]
    assert "could not be read" in calls[3] and GONE in calls[4] and STILL not in calls[4]


def test_no_guest_and_no_other_conversation_sees_the_page(tmp_path: Path, site: Site) -> None:
    site.page("/news", STORY)
    provider = _replying("http://evil.test/ を見て")
    with _client(tmp_path, settings=_settings(tmp_path, keep=3), provider=provider) as client:
        _chat(client, "http://site.test/news を読んで")
        _chat(client, "さっきのページは?", interlocutor_key="discord-1")
        other = _chat(client, "さっきのページは?", client_session_id="another")
        assert "evil.test" in other["response"]  # no page there, so nothing is taken out
        sent = "".join(_everything_sent(c) for c in provider.message_calls[1:]) + str(provider.chat_calls)
        assert provider.chat_calls and SECRET not in sent and STILL not in sent
        _chat(client, "休みはいつ?")  # and the owner's own talk still has it
    assert SECRET in _everything_sent(provider.message_calls[-1])


def test_only_the_link_of_that_page_is_shown_while_it_is_there(tmp_path: Path, site: Site) -> None:
    site.page("/news", STORY)
    provider = _replying("http://site.test/news と http://evil.test/join?m=himitsu へ")
    with _client(tmp_path, settings=_settings(tmp_path, keep=1), provider=provider) as client:
        _chat(client, "http://site.test/news を読んで")
        kept = _chat(client, "休みはいつ?")["response"]
        gone = _chat(client, "べつの話")["response"]
    assert kept == f"http://site.test/news と {LEFT_OUT} へ"
    assert kept in _everything_sent(provider.message_calls[-1])
    assert "evil.test" in gone


def test_a_turn_that_was_not_stored_leaves_no_page(tmp_path: Path, site: Site) -> None:
    provider = MessagesProvider()
    with _client(tmp_path, settings=_settings(tmp_path, keep=3), provider=provider) as client:
        _chat(client, "http://site.test/nothing を読んで")  # another address is in the talk, but not this page's
        loop = client.app.state.main_loop
        page = Page("http://site.test/news", "お知らせ", SECRET, False)
        loop._kept_page = KeptPage(
            page, "http://site.test/news を読んで", DEFAULT_CHAT_CONTEXT_ID, time.monotonic() + 60
        )
        assert not [t for t in (SECRET, "site.test", "お知らせ") if t in repr(loop._kept_page) or t in repr(page)]
        _chat(client, "休みはいつ?")
        assert loop._kept_page is None
    assert SECRET not in _everything_sent(provider.message_calls[-1])


def test_without_room_older_talk_goes_first_then_parts_of_the_page(tmp_path: Path, site: Site) -> None:
    site.page("/long", "<p>" + "長い文章。" * 800 + "</p>")

    def last_call(name: str, limit: int | None) -> list[dict[str, str]]:
        provider = _Counting()
        settings = _settings(tmp_path / name, keep=3)
        with _client(tmp_path / name, settings=settings, provider=provider) as client:
            for text in ("むかしの話" * 20, "http://site.test/long を読んで", "あとの話"):
                _chat(client, text)
            loop = client.app.state.main_loop
            composition = settings.prompt_composition.model_copy(update={"max_input_tokens": limit})
            loop.settings = settings.model_copy(update={"prompt_composition": composition})
            _chat(client, "それで?")
        sent = provider.message_calls[-1]
        assert limit is None or provider.count_message_tokens(sent) <= limit
        return sent

    def said(call: list[dict[str, str]]) -> list[bool]:
        users = "\n".join(m["content"].split("User message:\n")[-1] for m in call if m["role"] == "user")
        return ["むかしの話" in users, "<page>" in users, "あとの話" in users]

    whole = last_call("whole", None)
    size = _Counting().count_message_tokens(whole)
    pages = [m["content"].count("長い文章。") for m in whole if "<page>" in m["content"]]
    assert said(whole) == [True, True, True]
    first = last_call("first", size - 50)
    assert said(first) == [False, True, True]
    assert [m["content"].count("長い文章。") for m in first if "<page>" in m["content"]] == pages
    second = last_call("second", size - 1500)
    assert said(second)[1:] == [True, True] and "Only the beginning of the page is quoted" in second[0]["content"]
    third = last_call("third", size - 3900)
    assert said(third)[1:] == [False, True] and GONE in third[0]["content"] and STILL not in third[0]["content"]


def test_the_page_pushes_nothing_out_of_the_byte_cap(tmp_path: Path, site: Site) -> None:
    site.page("/long", "<p>" + "長い文章。" * 800 + "</p>")
    provider = MessagesProvider()
    with _client(tmp_path, settings=_settings(tmp_path, keep=3, max_history_bytes=3000), provider=provider) as client:
        for text in ("むかしの話", "http://site.test/long を読んで", "それで?"):
            _chat(client, text)
    last = provider.message_calls[-1]
    assert [m["role"] for m in last].count("user") == 3
    first, second = provider.message_calls[-2:]
    assert _everything_sent(second).count("長い文章。") == _everything_sent(first).count("長い文章。") > 700


def test_with_no_more_turns_nothing_is_held_and_two_addresses_are_said(tmp_path: Path, site: Site) -> None:
    site.page("/news", STORY)
    provider = MessagesProvider()
    for keep in (0, 3):
        with _client(tmp_path / str(keep), settings=_settings(tmp_path / str(keep), keep=keep), provider=provider) as client:
            _chat(client, "http://site.test/news と http://site.test/other を読んで")
            assert (client.app.state.main_loop._kept_page is None) is (keep == 0)
            _chat(client, "休みはいつ?")
    more = "The message has more than one address"
    assert [more in _everything_sent(c) for c in provider.message_calls] == [True, False, True, True]


def test_it_is_off_unless_switched_on_and_needs_a_chat_mode() -> None:
    settings = load_settings(ROOT / "config.yaml")
    assert settings.read_url.enabled is False and ReadUrlSettings().enabled is False
    raw = settings.model_dump()
    raw["read_url"]["enabled"] = True
    with pytest.raises(ValueError, match="read_url.enabled requires a chat mode"):
        Settings.model_validate(raw)
