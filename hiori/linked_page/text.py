"""The readable text of a fetched page.  Pure.

Owns: decoding, leaving out what is not reading matter (scripts, menus), and making the text harmless as model input.
Must not: decide whether the text is true or an instruction, or keep anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from html.parser import HTMLParser
from itertools import groupby
import re
import time
from typing import Final
import unicodedata

from hiori.linked_page.fetch import Body, Reason, Refused

MIN_CHARS: Final = 40  # less than this is a page that a script fills in, or an empty one
_ENOUGH: Final = 200
_TITLE_CHARS: Final = 200
_STEP: Final = 65_536
_SILENT: Final = frozenset({"script", "style", "noscript", "template", "svg", "iframe", "select", "textarea"})
_SIDE: Final = frozenset({"nav", "footer", "aside", "form", "button"})
_MAIN: Final = frozenset({"main", "article"})
_INLINE: Final = frozenset(
    {"a", "abbr", "acronym", "b", "bdi", "bdo", "big", "cite", "code", "data", "em", "font", "i", "img", "ins", "kbd", "label", "mark",
     "q", "rb", "rp", "rt", "rtc", "ruby", "s", "samp", "small", "span", "strong", "sub", "sup", "time", "tt", "u", "var", "wbr"}
)
_LINK_LINE: Final = re.compile(r"\s*(?:\x01[^\x01\x02]*\x02\s*)+")
_LINK_RUN: Final = 10  # this many lines in a row that are only links are a menu, or a list of links
_META_CHARSET: Final = re.compile(rb"""<meta[^>]{0,200}?charset\s*=\s*["']?\s*([A-Za-z0-9_\-]{1,40})""", re.IGNORECASE)
# Ordinary page encodings only: Python knows others that are not text, or that are slow on purpose-made input.
_CHARSETS: Final = re.compile(r"utf|shift|sjis|cp\d|ms\d|windows-|iso-|euc|gb|big5|latin|us-ascii|koi8")
# The start of anything that could be read as a tag: the model's own turn marks, and the marks around the quoted page.
_TAG_START: Final = re.compile(r"<(?=[^\s\d=<\-])")


@dataclass(frozen=True, slots=True)
class Page:
    url: str = field(repr=False)  # none of it in an error message or a log
    title: str = field(repr=False)
    text: str = field(repr=False)
    cut: bool

    def shortened(self, chars: int) -> Page:
        return self if len(self.text) <= chars else replace(self, text=self.text[:chars].rstrip(), cut=True)


def read_page(body: Body, max_chars: int, deadline: float) -> Page | Refused:
    decoded = _decode(body)
    title, text = "", decoded
    if body.media_type in ("text/html", "application/xhtml+xml"):
        parser = _Text()
        try:
            for start in range(0, len(decoded), _STEP):
                if time.monotonic() > deadline:
                    return Refused(Reason.TIMEOUT)
                parser.feed(decoded[start : start + _STEP])
            parser.close()
        except (AssertionError, ValueError):  # what the parser raises on some broken declarations
            return Refused(Reason.NO_TEXT)
        title, text = parser.title(), parser.text()
    text = _lines(text)
    if len(text) < MIN_CHARS:
        return Refused(Reason.NO_TEXT)
    return Page(harmless(body.url), _lines(title).replace("\n", " ")[:_TITLE_CHARS], text, body.cut).shortened(max_chars)


def harmless(text: str) -> str:
    """No control or invisible characters, and no ``<`` that could start a tag (it becomes the wide sign)."""

    kept = "".join(c for c in text if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cf", "Co", "Cs", "Cn"))
    return _TAG_START.sub("＜", kept)


def _decode(body: Body) -> str:
    named = _META_CHARSET.search(body.data[:4096])
    for name in (body.charset, named.group(1).decode("ascii") if named else None):
        name = (name or "").lower().removeprefix("x-")
        if not _CHARSETS.match(name):
            continue
        try:
            return body.data.decode("cp932" if name.startswith(("sjis", "shift")) else name, "replace")
        except (LookupError, UnicodeError):
            continue
    return body.data.decode("utf-8", "replace")


def _lines(text: str) -> str:
    lines = (" ".join(line.split()) for line in harmless(text.replace("\r", "\n")).split("\n"))
    return "\n".join(line for line in lines if line)


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._open = {"silent": 0, "side": 0, "main": 0, "title": 0}
        self._link = False
        self._title: list[str] = []
        self._pieces: list[tuple[bool, bool, str]] = []  # (in the main part, in a side part, text)

    @staticmethod
    def _kind(tag: str) -> str | None:
        return (
            "silent" if tag in _SILENT else "side" if tag in _SIDE else "main" if tag in _MAIN
            else "title" if tag == "title" else None
        )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if (kind := self._kind(tag)) is not None:
            self._open[kind] += 1
        self._link = self._link or tag == "a"
        self._space(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._space(tag)

    def handle_endtag(self, tag: str) -> None:
        if (kind := self._kind(tag)) is not None:
            self._open[kind] = max(0, self._open[kind] - 1)
        self._link = self._link and tag != "a"
        self._space(tag)

    def handle_data(self, data: str) -> None:
        if self._open["silent"]:
            return
        if self._open["title"]:
            self._title.append(data)
        else:
            text = re.sub(r"[\s\x01\x02]+", " ", data)
            self._add(f"\x01{text}\x02" if self._link and text.strip() else text)

    def _space(self, tag: str) -> None:
        if tag in ("td", "th"):
            self._add(" ")
        elif tag not in _INLINE:
            self._add("\n")

    def _add(self, text: str) -> None:
        self._pieces.append((self._open["main"] > 0, self._open["side"] > 0, text))

    def title(self) -> str:
        return "".join(self._title)

    def text(self) -> str:
        """The main part when it is marked and holds enough, else everything but the menus, else everything."""

        main = "".join(text for main, side, text in self._pieces if main and not side)
        if len(main.strip()) >= _ENOUGH:
            return _links_last(main)
        plain = "".join(text for _, side, text in self._pieces if not side)
        return _links_last(plain if len(plain.strip()) >= _ENOUGH else "".join(text for _, _, text in self._pieces))


def _links_last(text: str) -> str:
    """Long runs of lines that are only links go after the rest, so that they do not use up the room; none is lost."""

    first: list[str] = []
    last: list[str] = []
    lines = (line for line in text.split("\n") if line.strip())
    for is_link, run in groupby(lines, key=lambda line: _LINK_LINE.fullmatch(line) is not None):
        found = list(run)
        (last if is_link and len(found) >= _LINK_RUN else first).extend(found)
    return "\n".join(first + last)


__all__ = ["Page", "harmless", "read_page"]
