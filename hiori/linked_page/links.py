"""Which links a reply may show after a page was read.  Pure.

Owns: removing every address from such a reply except those the user wrote in the message.
Must not: judge the rest of the text, or be used for a reply to a message whose page was not read.

A page can ask for a link, and a link can carry what was said before to a stranger's server: Discord opens a link to show
a preview, without a click.  So the rule is not "no address from the page" but "only the user's own, letter by letter".
"""

from __future__ import annotations

from collections.abc import Collection
import re
from typing import Final
from urllib.parse import urlsplit

LEFT_OUT: Final = "（リンク省略）"
# With a scheme, or a name / IPv4 address without one.  A name is taken as an address when something follows it
# (a path, a query, a port), when it starts with "www.", or when it ends like a common site name.
_START: Final = re.compile(
    r"(?P<scheme>[a-z][a-z0-9+.\-]{0,20}:\\?/\\?/)"
    r"|(?<![a-z0-9@._\-/])(?://)?(?P<name>(?:[a-z0-9][a-z0-9\-]{0,62}\.){1,8}(?P<last>[a-z]{2,24}|\d{1,3}))(?![a-z0-9\-])(?P<more>:\d|[/?#])?",
    re.IGNORECASE | re.ASCII,
)
_SITES: Final = frozenset(
    "com net org info biz edu gov jp us uk eu de fr cn kr tw ru io co me tv cc ly gg ai app dev xyz site online shop store "
    "link click top club live page web cloud tech blog news example".split()
)
_RUN: Final = re.compile(r"(?:(?!\]\()[!-;=?-~])*")  # ASCII without spaces and angle brackets, up to the "](" of Markdown
_ENDING: Final = "\"'`.,;:!?)]}*_~|/\\"
_MASKED: Final = re.compile(rf"!?\[([^\]\n]*)\]\(\s*<?{LEFT_OUT}[^)\n]*\)")


def only_these_links(reply: str, allowed: Collection[str]) -> str:
    """``reply`` with every address that is not one of ``allowed`` replaced by a short mark."""

    own = sorted({a for address in allowed for a in _forms(address)}, key=len, reverse=True)
    out: list[str] = []
    at = 0
    while (found := _START.search(reply, at)) is not None:
        start = found.start()
        out.append(reply[at:start])
        kept = next((a for a in own if reply.startswith(a, start) and _ends(reply, start + len(a))), None)
        if kept is not None:
            at = start + len(kept)
            out.append(kept + (" " if "://" in kept and _runs_on(reply, start, at) else ""))
            continue
        if found["scheme"] is None and not _is_address(found):
            at = found.start("last")  # an address may still begin in the last part
            out.append(reply[start:at])
            continue
        run = _RUN.match(reply, start)
        assert run is not None
        at = max(found.end(), start + len(run.group().rstrip(_ENDING.replace("/", ""))))
        out.append(LEFT_OUT)
    out.append(reply[at:])
    return _MASKED.sub(_unmasked, "".join(out))


def _unmasked(found: re.Match[str]) -> str:
    label = found.group(1).rstrip()
    return label + (" " if "://" in label else "") + LEFT_OUT


def _forms(address: str) -> set[str]:
    """The address, and the same without its scheme, and the name of its site alone (which carries nothing)."""

    return {address, address.partition("://")[2], urlsplit(address).netloc}


def _ends(reply: str, at: int) -> bool:
    """Whether an address that ends at ``at`` really ends there: only closing punctuation, then a space or other text."""

    run = _RUN.match(reply, at)
    return run is not None and not run.group().strip(_ENDING)


def _runs_on(reply: str, start: int, at: int) -> bool:
    """Whether text follows the address (after closing punctuation) without a space.

    Discord takes everything up to a space or ``<`` into a link, so such text would be sent to that site.
    """

    tail = _RUN.match(reply, at)
    end = at if tail is None else tail.end()
    after = reply[end : end + 1]
    enclosed = after == ">" and end == at and reply[start - 1 : start] == "<" and not reply[end + 1 : end + 2].strip()
    return bool(after) and not after.isspace() and after != "<" and not enclosed


def _is_address(found: re.Match[str]) -> bool:
    if found["last"].isdigit():
        return found["name"].count(".") == 3 and found["more"] is not None
    return found["more"] is not None or found["name"].lower().startswith("www.") or found["last"].lower() in _SITES


__all__ = ["LEFT_OUT", "only_these_links"]
