"""Which files are taken, and the reader of each."""

from __future__ import annotations

from hiori.attached_file import pdf, read
from hiori.attached_file.read import FileText, Reason


def taken() -> dict[str, int]:
    """Endings of the files that can be read here, with the bytes that each may have."""

    texts = dict.fromkeys(read.TYPES, read.MAX_BYTES)
    return texts | {".pdf": pdf.MAX_BYTES} if pdf.can_read() else texts


def take_file(name: str, data: bytes, max_chars: int) -> FileText | Reason:
    if name.lower().endswith(".pdf") and pdf.can_read():
        return pdf.read_pdf(name, data, max_chars)
    return read.read_file(name, data, max_chars)


__all__ = ["take_file", "taken"]
