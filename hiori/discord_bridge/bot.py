"""The discord.py adapter: turns Discord events into ``Incoming`` and sends the chunks back.  Needs the discord.py package
(run with ``uv run --with discord.py python -m hiori.discord_bridge``); ``discord`` is imported only here, so the rest of the package and the HIORI app never need it."""

from __future__ import annotations

import logging

from hiori.discord_bridge.bridge import Bridge, ChatApi, Incoming
from hiori.discord_bridge.settings import BridgeSettings, read_token

_LOG = logging.getLogger(__name__)


def run(settings: BridgeSettings) -> None:
    import discord  # type: ignore[import-not-found]  # noqa: PLC0415 - optional dependency, deliberately lazy

    token = read_token(settings.token_file)
    intents = discord.Intents.default()
    intents.message_content = True  # privileged: enable "Message Content Intent" for the bot in the Developer Portal
    intents.dm_messages = True
    client = discord.Client(intents=intents)
    api = ChatApi(settings)
    bridge = Bridge(settings, api)

    @client.event
    async def on_ready() -> None:
        _LOG.info("discord bridge connected")

    @client.event
    async def on_message(message: "discord.Message") -> None:
        incoming = Incoming(
            user_id=message.author.id, is_dm=isinstance(message.channel, discord.DMChannel), message_id=message.id,
            text=message.content or "", has_attachments=bool(message.attachments), is_bot=message.author.bot)
        if incoming.is_bot or not incoming.is_dm or settings.role_of(incoming.user_id) is None:
            await bridge.respond(incoming)  # logs the refusal class only; sends nothing
            return
        async with message.channel.typing():
            chunks = await bridge.respond(incoming)
        for chunk in chunks:
            await message.channel.send(chunk)

    try:
        client.run(token, log_handler=None)
    finally:
        import asyncio  # noqa: PLC0415

        asyncio.run(api.aclose())
