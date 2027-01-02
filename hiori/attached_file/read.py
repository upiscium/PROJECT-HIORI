"""The text of a file that the owner gave.  Pure.

Owns: what a file that was read is, the encoding of a text file, and making the text harmless as model input.
Must not: decide whether the text is true or an instruction, guess at an encoding it cannot tell, or keep anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
import re
from typing import Final

from hiori.linked_page.text import harmless

TYPES: Final = (".md", ".txt")
MAX_BYTES: Final = 1_000_000
_NAME_CHARS: Final = 200
_KANA: Final = re.compile(r"[ぁ-ゖァ-ヺ]")
_CONTROL: Final = bytes(b for b in range(32) if b not in b"\t\n\f\r\x1b")


class Reason(StrEnum):
    """Why a file is not taken.  The value is what the API answers; the screen has the words for it."""

    TYPE = "FILE_TYPE"
    TOO_LARGE = "FILE_TOO_LARGE"
    EMPTY = "FILE_EMPTY"
    NOT_TEXT = "FILE_NOT_TEXT"
    ENCODING = "FILE_ENCODING"
    PDF_NO_TEXT = "FILE_PDF_NO_TEXT"
    PDF_LOCKED = "FILE_PDF_LOCKED"
    PDF_BROKEN = "FILE_PDF_BROKEN"
    PDF_HEAVY = "FILE_PDF_HEAVY"


@dataclass(frozen=True, slots=True)
class Pages:
    """The pages of a PDF."""

    total: int
    starts: tuple[int, ...]  # where the words of each page that was read begin in the text
    pictures: tuple[int, ...]  # numbers of those without text that can be read


@dataclass(frozen=True, slots=True)
class FileText:
    name: str = field(repr=False)  # none of it in an error message or a log
    text: str = field(repr=False)
    total: int  # characters of the whole file; for a PDF, of what was taken out of it
    pages: Pages | None = None

    @property
    def cut(self) -> bool:
        return len(self.text) < self.total or self.pages is not None and len(self.pages.starts) < self.pages.total

    @property
    def last_page(self) -> int:
        """The page in which the text ends."""

        return 0 if self.pages is None else sum(start < len(self.text) for start in self.pages.starts)

    @property
    def no_text(self) -> int:
        """How many of the pages in the text have no words that can be read."""

        return 0 if self.pages is None else sum(number <= self.last_page for number in self.pages.pictures)

    def shortened(self, chars: int) -> FileText:
        return self if len(self.text) <= chars else replace(self, text=self.text[:chars].rstrip())


def read_file(name: str, data: bytes, max_chars: int) -> FileText | Reason:
    if not name.lower().endswith(TYPES):
        return Reason.TYPE
    if len(data) > MAX_BYTES:
        return Reason.TOO_LARGE
    decoded = _decode(data)
    if isinstance(decoded, Reason):
        return decoded
    text = tidy(decoded)
    if not text:
        return Reason.EMPTY
    return FileText(clean_name(name), text, len(text)).shortened(max_chars)


def _decode(data: bytes) -> str | Reason:
    for mark, codec in ((b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16")):
        if data.startswith(mark):
            return _as(data, codec) or (Reason.EMPTY if data == mark else Reason.ENCODING)
    if sum(data.count(b) for b in _CONTROL) > len(data) // 1000:
        return Reason.NOT_TEXT
    if b"\x1b$" in data:
        return _as(data, "iso2022_jp") or Reason.ENCODING
    if (text := _as(data, "utf-8")) is not None:
        return text
    # Old Japanese files.  Both may fit the same bytes, and so may a file in a European encoding: only real kana decide, and
    # without any the file is refused, because wrong characters would look like something the file says.
    readings = [text for codec in ("cp932", "euc_jp") if (text := _as(data, codec)) is not None]
    best = max(readings, key=lambda text: len(_KANA.findall(text)), default="")
    return best if _KANA.search(best) else Reason.ENCODING


def _as(data: bytes, codec: str) -> str | None:
    try:
        return data.decode(codec)
    except UnicodeError:
        return None


def clean_name(name: str) -> str:
    return " ".join(harmless(name).split())[:_NAME_CHARS]


def tidy(text: str) -> str:
    """Lines and their indents stay (Markdown needs them); spaces at the ends and long gaps do not."""

    lines = harmless(re.sub(r"\r\n?|\f", "\n", text)).split("\n")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line.rstrip() for line in lines)).strip("\n")


__all__ = ["MAX_BYTES", "TYPES", "FileText", "Pages", "Reason", "clean_name", "read_file", "tidy"]
