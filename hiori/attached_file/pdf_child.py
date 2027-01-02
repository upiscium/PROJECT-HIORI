"""Takes the text out of one PDF, in a process of its own (``pdf.py`` starts it by its path, without the rest of hiori).

Owns: limits on this process, reading pages until there is enough text, and telling a page without text.
Must not: import hiori, run anything in the PDF, open a file or a connection, or write anything but one JSON object to stdout.

stdin: the bytes.  argv: characters wanted, seconds after which it stops with what it has, bytes of memory.
stdout: ``{"pages", "texts", "pictures"}`` or ``{"reason"}``: a name of ``read.Reason``.
"""

from __future__ import annotations

import io
import json
import logging
import resource
import sys
import time
from typing import Any, Final
import unicodedata

MAX_PAGES: Final = 200  # read, not in the PDF: a long book is taken, and its beginning is read
_FEW: Final = 10  # a picture with no more than this beside it (a page number) is a page without text


def main() -> dict[str, Any]:
    wanted, seconds, memory = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    started = time.monotonic()
    for kind, limit in (
        (resource.RLIMIT_AS, memory),
        (resource.RLIMIT_CPU, int(seconds) + 10),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_CORE, 0),
    ):
        resource.setrlimit(kind, (limit, limit))
    data = sys.stdin.buffer.read()
    if b"%PDF-" not in data[:1024]:
        return {"reason": "PDF_BROKEN"}
    import pypdf
    from pypdf.errors import DependencyError, FileNotDecryptedError, LimitReachedError

    logging.disable(logging.CRITICAL)
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        # Many PDFs are locked only against printing: they open with an empty password, as in any viewer.
        if reader.is_encrypted and not reader.decrypt(""):
            return {"reason": "PDF_LOCKED"}
        pages = len(reader.pages)
        texts: list[str] = []
        pictures: list[int] = []  # numbers of the pages without text
        chars = 0
        for page in reader.pages:
            if chars > wanted or len(texts) == MAX_PAGES or (texts and time.monotonic() - started > seconds):
                break
            text = page.extract_text()
            size = sum(not c.isspace() for c in text)
            # A font that does not say which letters it has gives marks without a meaning.
            strange = sum(c == "\ufffd" or unicodedata.category(c) in ("Co", "Cn", "Cs", "Cc") and not c.isspace() for c in text)
            if strange * 5 > size or (size <= _FEW and _has_picture(page)):
                text, size = "", 0
                pictures.append(len(texts) + 1)
            texts.append(text)
            chars += size
    except (DependencyError, FileNotDecryptedError):
        return {"reason": "PDF_LOCKED"}
    except (MemoryError, LimitReachedError, RecursionError):
        return {"reason": "PDF_HEAVY"}
    except Exception:  # noqa: BLE001 - whatever a broken PDF makes the parser do; its words may hold some of the PDF
        return {"reason": "PDF_BROKEN"}
    if not chars:
        return {"reason": "PDF_NO_TEXT"}
    return {"pages": pages, "texts": texts, "pictures": pictures}


def _has_picture(page: Any) -> bool:
    resources = page.get("/Resources")
    return bool(resources) and "/XObject" in resources.get_object()


if __name__ == "__main__":
    sys.stdout.write(json.dumps(main()))
