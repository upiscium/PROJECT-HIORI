"""Open one public web address, within fixed limits.  Standard library only.

Owns: which addresses may be opened, and the limits on time, size and redirects.
May: resolve names and connect to public addresses on ports 80 and 443.
Must not: reach this machine or the local network, send cookies, credentials or anything about HIORI, store or log an
address or a page, or raise: whatever goes wrong is a ``Refused`` with a closed reason.

The check is made on the resolved address, and the connection goes to that same address, for the first address and for
every redirect.  So a name that answers differently the second time, or a redirect into the local network, gets nowhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import http.client
import io
import ipaddress
import re
import socket
import ssl
import time
from typing import Any, Final
from urllib.parse import quote, urljoin, urlsplit
import zlib

MAX_BYTES: Final = 2_000_000
MAX_REDIRECTS: Final = 3
MAX_ADDRESS_CHARS: Final = 2000
CONNECT_SECONDS: Final = 4.0
_PORTS: Final = {"http": 80, "https": 443}
_REDIRECTS: Final = frozenset({301, 302, 303, 307, 308})
_TEXT_TYPES: Final = frozenset({"text/html", "application/xhtml+xml", "text/plain", "text/markdown"})
_HOST: Final = re.compile(r"[a-z0-9.\-]{1,253}|\[[0-9a-f:.]+\]")
_GLOBAL_V6: Final = ipaddress.IPv6Network("2000::/3")
_TUNNELS_V6: Final = (ipaddress.IPv6Network("2002::/16"), ipaddress.IPv6Network("2001::/32"))  # an IPv4 address inside

_Address = ipaddress.IPv4Address | ipaddress.IPv6Address


class Reason(str, Enum):
    BAD_ADDRESS = "bad_address"
    NOT_PUBLIC = "not_public"
    UNREACHABLE = "unreachable"
    TIMEOUT = "timeout"
    NOT_FOUND = "not_found"
    NOT_ALLOWED = "not_allowed"
    ERROR_ANSWER = "error_answer"
    TOO_MANY_REDIRECTS = "too_many_redirects"
    NOT_TEXT = "not_text"
    NO_TEXT = "no_text"
    TOO_LONG = "too_long"


@dataclass(frozen=True, slots=True)
class Refused:
    reason: Reason


@dataclass(frozen=True, slots=True)
class Body:
    """What came back: undecoded bytes, at most ``MAX_BYTES``; ``cut`` when there was more."""

    url: str
    media_type: str
    charset: str | None
    data: bytes
    cut: bool


class _Stop(Exception):
    def __init__(self, reason: Reason) -> None:
        super().__init__(reason.value)
        self.reason = reason


def fetch(url: str, deadline: float) -> Body | Refused:
    """The body behind ``url``, or why not.  ``deadline`` is a ``time.monotonic()`` value for everything together."""

    try:
        for _ in range(MAX_REDIRECTS + 1):
            found = _one(url, deadline)
            if isinstance(found, Body):
                return found
            url = found
        return Refused(Reason.TOO_MANY_REDIRECTS)
    except _Stop as stop:
        return Refused(stop.reason)
    except TimeoutError:
        return Refused(Reason.TIMEOUT)
    except (OSError, http.client.HTTPException):
        return Refused(Reason.UNREACHABLE)
    except (ValueError, zlib.error):
        return Refused(Reason.ERROR_ANSWER)


def is_public(address: _Address) -> bool:
    """Only ordinary internet addresses.  An IPv6 form that carries an IPv4 address is refused whatever is inside."""

    if isinstance(address, ipaddress.IPv6Address) and (
        address not in _GLOBAL_V6 or any(address in tunnel for tunnel in _TUNNELS_V6)
    ):
        return False
    return address.is_global and not address.is_multicast and not address.is_reserved


def _one(url: str, deadline: float) -> Body | str:
    """One request: the body, or the address it redirects to."""

    scheme, host, target = _parts(url)
    port = _PORTS[scheme]
    sock = _connect(_checked_addresses(host, port, deadline), port, deadline)
    try:
        if scheme == "https":
            sock.settimeout(_left(deadline))
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host.strip("[]"))
        sock.settimeout(_left(deadline))
        sock.sendall(
            f"GET {target} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: Mozilla/5.0 (compatible; page reader)\r\n"
            "Accept: text/html, text/plain;q=0.9\r\nAccept-Language: ja, en;q=0.8\r\nAccept-Encoding: identity\r\n"
            "Connection: close\r\n\r\n".encode("ascii")
        )
        response = http.client.HTTPResponse(_Reader(sock, deadline), method="GET")  # type: ignore[arg-type]
        response.begin()
        return _answer(url, response)
    finally:
        sock.close()


def _answer(url: str, response: http.client.HTTPResponse) -> Body | str:
    if response.status in _REDIRECTS:
        return urljoin(url, response.getheader("Location") or "")
    if response.status in (404, 410):
        raise _Stop(Reason.NOT_FOUND)
    if response.status in (401, 402, 403, 429, 451):
        raise _Stop(Reason.NOT_ALLOWED)
    if response.status != 200:
        raise _Stop(Reason.ERROR_ANSWER)
    media_type = response.headers.get_content_type() if response.getheader("Content-Type") else ""
    if media_type not in _TEXT_TYPES:
        raise _Stop(Reason.NOT_TEXT)
    encoding = (response.getheader("Content-Encoding") or "identity").strip().lower()
    if encoding not in ("identity", "gzip", "x-gzip"):
        raise _Stop(Reason.NOT_TEXT)
    data = response.read(MAX_BYTES + 1)
    cut = len(data) > MAX_BYTES
    if encoding != "identity":  # some servers send it unasked; the unpacked size is what is limited
        data = zlib.decompressobj(wbits=31).decompress(data, MAX_BYTES + 1)
        cut = cut or len(data) > MAX_BYTES
    return Body(url, media_type, response.headers.get_content_charset(), data[:MAX_BYTES], cut)


def _parts(url: str) -> tuple[str, str, str]:
    """(scheme, host, path and query), all ASCII without spaces or control characters; refuses anything unusual."""

    if len(url) > MAX_ADDRESS_CHARS:
        raise _Stop(Reason.BAD_ADDRESS)
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise _Stop(Reason.BAD_ADDRESS) from None
    host = parts.netloc.lower()
    if port is not None:
        host = host.rpartition(":")[0]
    if parts.scheme not in _PORTS or not _HOST.fullmatch(host):  # a user name or password in it does not match either
        raise _Stop(Reason.BAD_ADDRESS)
    if port not in (None, _PORTS[parts.scheme]):
        raise _Stop(Reason.NOT_PUBLIC)
    kept = "%/:=&?~#+!$,;'@()*[]"
    target = quote(parts.path or "/", safe=kept) + ("?" + quote(parts.query, safe=kept) if parts.query else "")
    return parts.scheme, host, target if target.startswith("/") else "/" + target


def _checked_addresses(host: str, port: int, deadline: float) -> list[_Address]:
    """Every address of ``host``; refused as a whole when one of them is not public."""

    _left(deadline)
    try:
        answers = socket.getaddrinfo(host.strip("[]"), port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        raise _Stop(Reason.UNREACHABLE) from None
    found = list(dict.fromkeys(ipaddress.ip_address(str(answer[4][0]).partition("%")[0]) for answer in answers))
    if not found:
        raise _Stop(Reason.UNREACHABLE)
    if not all(is_public(address) and not _in_our_network(address) for address in found):
        raise _Stop(Reason.NOT_PUBLIC)
    return found


def _in_our_network(address: _Address) -> bool:
    """Machines at home may have global IPv6 addresses too: the first 48 bits are then the same as ours."""

    if isinstance(address, ipaddress.IPv4Address):
        return False
    own = _own_v6(address)
    return own is not None and int(own) >> 80 == int(address) >> 80


def _own_v6(address: ipaddress.IPv6Address) -> ipaddress.IPv6Address | None:
    """Our own address towards ``address``.  Connecting a UDP socket only asks the routing table; nothing is sent."""

    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_DGRAM) as probe:
            probe.connect((str(address), 443))
            return ipaddress.IPv6Address(probe.getsockname()[0].partition("%")[0])
    except OSError:
        return None


def _connect(addresses: list[_Address], port: int, deadline: float) -> socket.socket:
    error: OSError | None = None
    for address in addresses[:4]:
        try:
            return _dial(str(address), port, min(CONNECT_SECONDS, _left(deadline)))
        except OSError as failed:
            error = failed
    assert error is not None
    raise error


def _dial(address: str, port: int, timeout: float) -> socket.socket:
    return socket.create_connection((address, port), timeout=timeout)


def _left(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError
    return left


class _Reader(io.RawIOBase):
    """The answer of a socket, where the deadline is for all reads together (a socket's timeout is for each one)."""

    def __init__(self, sock: socket.socket, deadline: float) -> None:
        self._sock, self._deadline = sock, deadline

    def makefile(self, *_args: Any) -> io.BufferedReader:
        return io.BufferedReader(self)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        self._sock.settimeout(_left(self._deadline))
        return self._sock.recv_into(buffer)


__all__ = ["Body", "MAX_BYTES", "Reason", "Refused", "fetch", "is_public"]
