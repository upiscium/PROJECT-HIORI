"""The bridge's own configuration (a YAML file; the bot token is read from a separate 0600 file, never from this one)."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import stat
from typing import Any, Final, Literal

import yaml  # type: ignore[import-untyped]

ROLES: Final = ("owner", "guest")
MODES: Final = ("sync", "turns")
MAX_DISCORD_MESSAGE: Final = 2000


class BridgeConfigError(ValueError):
    """The configuration is unusable (a closed, printable reason; never a token)."""


@dataclass(frozen=True, slots=True)
class Allowed:
    user_id: int
    role: Literal["owner", "guest"]


@dataclass(frozen=True, slots=True)
class BridgeSettings:
    api_base: str = "http://127.0.0.1:8000"
    mode: Literal["sync", "turns"] = "sync"
    token_file: Path = Path("discord.token")
    state_path: Path = Path("discord_bridge_state.json")
    allowed: tuple[Allowed, ...] = ()
    session_title: str = "Discord"
    request_timeout_s: float = 180.0
    poll_interval_s: float = 1.0
    turn_wait_s: float = 600.0
    extra: dict[str, Any] = field(default_factory=dict)

    def role_of(self, user_id: int) -> str | None:
        for entry in self.allowed:
            if entry.user_id == user_id:
                return entry.role
        return None


def load_settings(path: Path) -> BridgeSettings:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as error:
        raise BridgeConfigError(f"cannot read the bridge config ({type(error).__name__})") from error
    if not isinstance(raw, dict):
        raise BridgeConfigError("the bridge config must be a mapping")
    base = path.parent
    allowed: list[Allowed] = []
    for item in raw.get("allowed", []):
        if not isinstance(item, dict) or type(item.get("user_id")) is not int or item["user_id"] <= 0:
            raise BridgeConfigError("allowed entries need an integer user_id")
        role = item.get("role", "guest")
        if role not in ROLES:
            raise BridgeConfigError(f"role must be one of {ROLES}")
        allowed.append(Allowed(item["user_id"], role))
    if sum(1 for a in allowed if a.role == "owner") > 1:
        raise BridgeConfigError("at most one owner (the owner shares the WebUI's default context)")
    if not allowed:
        raise BridgeConfigError("allowed is empty: nobody could talk to it")
    mode = raw.get("mode", "sync")
    if mode not in MODES:
        raise BridgeConfigError(f"mode must be one of {MODES}")
    api_base = str(raw.get("api_base", "http://127.0.0.1:8000")).rstrip("/")
    if not api_base.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")) and not raw.get("allow_remote_api"):
        raise BridgeConfigError("api_base must be loopback (set allow_remote_api: true to override)")

    def rel(key: str, default: str) -> Path:
        value = Path(str(raw.get(key, default))).expanduser()
        return value if value.is_absolute() else base / value

    return BridgeSettings(
        api_base=api_base, mode=mode, token_file=rel("token_file", "discord.token"), state_path=rel("state_path", "discord_bridge_state.json"),
        allowed=tuple(allowed), session_title=str(raw.get("session_title", "Discord"))[:80],
        request_timeout_s=float(raw.get("request_timeout_s", 180.0)), poll_interval_s=float(raw.get("poll_interval_s", 1.0)),
        turn_wait_s=float(raw.get("turn_wait_s", 600.0)),
    )


def read_token(path: Path) -> str:
    """The bot token from its own file.  Refuses a file that other users can read; the token is never logged."""

    try:
        info = os.stat(path)
    except OSError as error:
        raise BridgeConfigError("the token file cannot be read") from error
    if info.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise BridgeConfigError("the token file must not be readable by group or others (chmod 600)")
    token = Path(path).read_text(encoding="utf-8").strip()
    if not token:
        raise BridgeConfigError("the token file is empty")
    return token
