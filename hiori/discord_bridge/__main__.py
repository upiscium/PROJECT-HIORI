"""``python -m hiori.discord_bridge --config /path/discord_bridge.yaml`` (needs discord.py: ``uv run --with discord.py python -m hiori.discord_bridge ...``)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

from hiori.discord_bridge.settings import BridgeConfigError, load_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hiori.discord_bridge", description="Discord interface for HIORI (chat only).")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        settings = load_settings(args.config)
        from hiori.discord_bridge.bot import run  # noqa: PLC0415

        run(settings)
    except BridgeConfigError as error:
        print(f"discord bridge: {error}", file=sys.stderr)
        return 1
    except ImportError:
        print("discord bridge: the discord.py package is missing (uv run --with discord.py ...)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
