"""The text of a PDF that the owner gave.

Owns: the process that reads it, its limits, and putting its pages together.
Must not: read the PDF in this process (one made to hurt would take the conversation down with it), keep anything, or log what the
reader says.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Final
import unicodedata

from hiori.attached_file.read import FileText, Pages, Reason, clean_name, tidy

MAX_BYTES: Final = 7_000_000  # as base64 it stays under the 10 MB that the web server in front lets through
SECONDS: Final = 8.0  # then it stops with the pages it has
_KILL_AFTER: Final = 12.0
_MEMORY: Final = 512 * 1024 * 1024
_CHILD: Final = Path(__file__).with_name("pdf_child.py")
_ONE: Final = threading.Lock()  # one at a time, so the limits above are limits for all

# Fonts often name a letter by a sign that only looks like it: ⽉ for 月, ﬁ for fi, ︒ for 。 in vertical text.
_LOOKS: Final = re.compile("[\u2f00-\u2fdf\ufb00-\ufb06\ufe10-\ufe19\ufe30-\ufe4f]")
_RADICALS: Final = str.maketrans("⺟⺠⻁⻄⻆⻑⻘⻝⻤⻨⻩⻫⻭⻯⻲", "母民虎西角長青食鬼麦黄斉歯竜亀")
# Vertical text comes with one letter on each line.
_LETTER: Final = r"[、。」』）]?[^\x00-\u2fff]"
_VERTICAL: Final = re.compile(rf"^(?:{_LETTER}\n){{3,}}{_LETTER}$", re.MULTILINE)


def can_read() -> bool:
    return importlib.util.find_spec("pypdf") is not None


def read_pdf(name: str, data: bytes, max_chars: int) -> FileText | Reason:
    if not data:
        return Reason.EMPTY
    if len(data) > MAX_BYTES:
        return Reason.TOO_LARGE
    with _ONE:
        try:
            done = subprocess.run(  # noqa: S603 - our own file, no shell; -I: no paths from the environment or the current folder
                [sys.executable, "-I", "-B", str(_CHILD), str(max_chars), str(SECONDS), str(_MEMORY)],
                input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env={}, timeout=_KILL_AFTER, check=False,
            )
        except subprocess.TimeoutExpired:
            return Reason.PDF_HEAVY
    try:
        found = json.loads(done.stdout) if done.returncode == 0 else {"reason": "PDF_HEAVY"}  # stopped by a limit
    except ValueError:
        return Reason.PDF_HEAVY
    if "reason" in found:
        return Reason[found["reason"]]
    text, starts = "", []
    for number, page in enumerate(found["texts"], 1):
        text += f"[Page {number}]\n"
        starts.append(len(text))
        text += f"{_plain(page) or '(no text that can be read)'}\n\n"
    text = text.rstrip()
    pages = Pages(found["pages"], tuple(starts), tuple(found["pictures"]))
    return FileText(clean_name(name), text, len(text), pages).shortened(max_chars)


def _plain(page: str) -> str:
    text = _LOOKS.sub(lambda sign: unicodedata.normalize("NFKC", sign[0]), page).translate(_RADICALS)
    text = tidy("\n".join(" ".join(line.split()) for line in text.splitlines()))
    return _VERTICAL.sub(lambda run: run[0].replace("\n", ""), text)


__all__ = ["MAX_BYTES", "can_read", "read_pdf"]
