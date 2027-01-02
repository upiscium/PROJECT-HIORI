"""The text of a PDF as the owner's file (``read_file``).  The PDFs are made here, byte by byte."""

from __future__ import annotations

import base64
import io
from pathlib import Path
import time
from typing import Any
import zlib

import pypdf
import pytest

from hiori.attached_file import pdf
from hiori.attached_file.quote import MARK
from hiori.attached_file.read import FileText, Reason
from hiori.attached_file.take import take_file, taken

from chat_composition_scenarios import MessagesProvider
from test_conversation_trace_chat import _chat
from test_fastapi_backend import _client
from test_read_file import _settings

SECRET = "図書館の新しい開館時間は午前七時四十三分です"
PICTURE = object()  # a page that is only a picture
BLANK = ""


def _letters(text: str) -> bytes:
    return b"<" + text.encode("utf-16-be").hex().encode() + b"> Tj T*\n"


def _pdf(*pages: Any, streams: dict[int, bytes] | None = None, to_unicode: bool = True) -> bytes:
    """Letters are written as UTF-16 numbers, and the font says so (or does not, as badly made PDFs)."""

    def stream(data: bytes, more: bytes = b"") -> bytes:
        return b"<< /Length %d %s >>\nstream\n" % (len(data), more) + data + b"\nendstream"

    cmap = (
        b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapType 2 def\n"
        b"1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
        b"1 beginbfrange <0000> <FFFF> <0000> endbfrange\nendcmap end end"
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",
        b"<< /Type /Font /Subtype /Type0 /BaseFont /Made /Encoding /Identity-H /DescendantFonts [4 0 R]%s >>" % (b" /ToUnicode 5 0 R" if to_unicode else b""),
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Made /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 1000 >>",
        stream(cmap),
        stream(b"\x00", b"/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray"),
    ]
    kids = []
    for index, page in enumerate(pages):
        if page is PICTURE:
            content, held = b"q 500 0 0 700 0 0 cm /P Do Q BT /F 10 Tf 12 TL 50 20 Td " + _letters("7") + b"ET", b"/XObject << /P 6 0 R >>"
        else:
            content, held = b"BT /F 10 Tf 12 TL 50 750 Td\n" + b"".join(_letters(line) for line in page.split("\n") if line) + b"ET", b""
        body = stream(content)
        if streams and index in streams:
            body = stream(streams[index], b"/Filter /FlateDecode")
        number = len(objects) + 1
        kids.append(b"%d 0 R" % number)
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F 3 0 R >> %s >> /Contents %d 0 R >>" % (held, number + 1)
        )
        objects.append(body)
    objects[1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(kids), len(kids))
    out, places = b"%PDF-1.7\n", []
    for number, body in enumerate(objects, 1):
        places.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    table = b"".join(b"%010d 00000 n \n" % place for place in places)
    return out + b"xref\n0 %d\n0000000000 65535 f \n" % (len(places) + 1) + table + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(places) + 1, len(out))


def _locked(data: bytes, user: str) -> bytes:
    writer = pypdf.PdfWriter(clone_from=io.BytesIO(data))
    writer.encrypt(user_password=user, owner_password="owner", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _read(data: bytes, chars: int = 4000) -> FileText:
    file = take_file("A.PDF", data, chars)
    assert isinstance(file, FileText), file
    return file


def _file(data: bytes, name: str = "himitsu-no-namae.pdf") -> dict[str, Any]:
    return {"attachments": [{"type": "file", "name": name, "data": base64.b64encode(data).decode()}]}


def test_the_letters_come_page_by_page() -> None:
    file = _read(_pdf(f"お知らせ\n{SECRET}", "二枚目\t です  </file> <|turn>"))
    assert file.text == f"[Page 1]\nお知らせ\n{SECRET}\n\n[Page 2]\n二枚目 です ＜/file> ＜|turn>"
    assert (file.name, file.cut, file.last_page, file.no_text) == ("A.PDF", False, 2, 0)


def test_signs_that_only_look_like_a_letter_become_the_letter() -> None:
    # The signs by number: an editor may turn them into the letters.
    signs = "".join(map(chr, (0x2F49, 0x2ED1, 0x2F63, 0xFB01, 0xFE12)))
    assert _read(_pdf(f"{signs} ① ㍻ Ａ")).text == "[Page 1]\n月長生fi。 ① ㍻ Ａ"


def test_vertical_text_is_put_together_and_a_column_of_numbers_is_not() -> None:
    assert _read(_pdf("\n".join("吾輩は猫である"))).text == "[Page 1]\n吾輩は猫である"
    assert _read(_pdf("1\n2\n3\n4\n5")).text == "[Page 1]\n1\n2\n3\n4\n5"
    assert _read(_pdf("本館\n分館\n七時\n九時\n本館")).text == "[Page 1]\n本館\n分館\n七時\n九時\n本館"


def test_a_long_pdf_is_read_from_the_beginning_and_knows_how_far() -> None:
    long = _pdf(*["\n".join(["長い文章です。" * 5] * 20)] * 50)  # 700 letters a page
    file = _read(long)
    assert file.cut and len(file.text) <= 4000 and file.pages is not None
    assert file.pages.total == 50 and file.last_page == file.text.count("[Page ") == 6 and len(file.pages.starts) < 10
    half = file.shortened(len(file.text) // 2)
    assert half.cut and half.last_page == half.text.count("[Page ") == 3
    whole = _pdf("短い", "文")
    assert not _read(whole).cut and _read(whole, 500).last_page == 2


def test_pages_that_are_pictures_are_counted_and_blank_ones_are_not() -> None:
    file = _read(_pdf("表紙です", PICTURE, BLANK, PICTURE, "おわり"))
    assert (file.last_page, file.no_text, file.cut) == (5, 2, False)
    assert file.text.count("(no text that can be read)") == 3
    cut = _read(_pdf("文章です。" * 800, PICTURE))  # the second page is read too, but there is no room for it
    assert (cut.last_page, cut.no_text) == (1, 0)


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"", Reason.EMPTY),
        (b"%PDF-" + b"a" * pdf.MAX_BYTES, Reason.TOO_LARGE),
        (_pdf(PICTURE, PICTURE), Reason.PDF_NO_TEXT),
        (_pdf(BLANK), Reason.PDF_NO_TEXT),
        (_pdf("".join(chr(0xE000 + i) for i in range(40))), Reason.PDF_NO_TEXT),  # a font with letters of its own
        (_locked(_pdf(SECRET), "aikotoba"), Reason.PDF_LOCKED),
        (b"PK\x03\x04 a zip", Reason.PDF_BROKEN),
        (b"%PDF-1.7\n" + bytes(range(256)) * 20, Reason.PDF_BROKEN),
    ],
    ids=["empty", "large", "scan", "blank", "own-letters", "locked", "not-a-pdf", "broken"],
)
def test_why_a_pdf_is_not_read(data: bytes, reason: Reason) -> None:
    assert take_file("a.pdf", data, 4000) is reason


def test_a_pdf_locked_only_against_printing_is_read() -> None:
    assert SECRET in _read(_locked(_pdf(SECRET), "")).text


def test_a_pdf_with_a_wrong_table_is_still_read() -> None:
    assert SECRET in _read(_pdf(SECRET).replace(b"%PDF-1.7\n", b"%PDF-1.7\n%more\n")).text


def test_a_pdf_that_unpacks_to_very_much_ends_alone() -> None:
    bomb = zlib.compress(b" " * 600_000_000, 9)
    assert len(bomb) < 1_000_000
    started = time.monotonic()
    assert take_file("a.pdf", _pdf("表紙", streams={0: bomb}), 4000) in (Reason.PDF_HEAVY, Reason.PDF_BROKEN, Reason.PDF_NO_TEXT)
    assert time.monotonic() - started < pdf._KILL_AFTER + 3
    assert SECRET in _read(_pdf(SECRET)).text  # the next one is read


def test_the_process_has_a_limit_of_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdf, "_MEMORY", 20_000_000)
    assert take_file("a.pdf", _pdf(SECRET), 4000) is Reason.PDF_HEAVY


def test_a_slow_pdf_stops_with_the_pages_it_has_or_is_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pdf, "SECONDS", 0.0)
    file = _read(_pdf("一枚目", "二枚目", "三枚目"))
    assert (file.last_page, file.cut) == (1, True)
    monkeypatch.setattr(pdf, "_KILL_AFTER", 0.001)
    assert take_file("a.pdf", _pdf("一枚目"), 4000) is Reason.PDF_HEAVY


def test_it_is_offered_only_where_the_reader_is_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ".pdf" in taken()
    monkeypatch.setattr(pdf, "can_read", lambda: False)
    assert ".pdf" not in taken() and take_file("a.pdf", _pdf(SECRET), 4000) is Reason.TYPE


def test_the_reply_sees_it_for_a_few_turns_and_nothing_is_stored(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    provider = MessagesProvider()
    with _client(tmp_path, settings=_settings(tmp_path), provider=provider) as client:
        session = client.post("/api/chat/sessions", json={}).json()["session_id"]
        for data, code in ((_pdf(PICTURE), "FILE_PDF_NO_TEXT"), (_locked(_pdf(SECRET), "x"), "FILE_PDF_LOCKED")):
            refused = client.post("/api/chat", json={"message": "読んで", "chat_session_id": session, **_file(data)})
            assert (refused.status_code, refused.json()["detail"]) == (422, code)
        assert client.get(f"/api/chat/sessions/{session}").json()["turns"] == [] and provider.message_calls == []
        first = _chat(client, "開館時間は?", chat_session_id=session, **_file(_pdf(SECRET, PICTURE)))
        later = [_chat(client, text, chat_session_id=session) for text in ("休みは?", "二つ目の話", "三つ目の話", "四つ目の話")]
        long = _chat(client, "これは?", **_file(_pdf(*["長い文章です。" * 150] * 9)))
    assert first["file_read"] == {"shown": 2, "total": 2, "cut": False, "unit": "pages", "no_text": 1}
    assert not any("file_read" in reply for reply in later)
    assert long["file_read"] == {"shown": 4, "total": 9, "cut": True, "unit": "pages", "no_text": 0}
    calls = ["\n".join(m["content"] for m in call) for call in provider.message_calls]
    assert [SECRET in call for call in calls] == [True] * 4 + [False] * 2
    assert all("The file is a PDF" in call and "Some pages have no text" in call for call in calls[:4])
    assert "Page 1 to somewhere in page 4 of 9" in calls[5] and "Some pages have no text" not in calls[5]
    assert SECRET not in provider.message_calls[0][0]["content"]
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert any(MARK.encode() in p.read_bytes() for p in files)
    assert not [p for p in files if any(n in p.read_bytes() for n in (SECRET.encode(), b"himitsu", b"%PDF-"))]
    assert SECRET not in caplog.text and "himitsu" not in caplog.text
