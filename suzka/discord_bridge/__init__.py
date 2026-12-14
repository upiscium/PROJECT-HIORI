"""Discord as an interface to SUZKA (chat send/receive only).  A SEPARATE process that is an ordinary client of the HTTP API.

The SUZKA app never imports this package and opens no outbound connection; only this bridge connects to Discord.
See ``bridge`` (the logic, library-free and fully testable) and ``bot`` (the discord.py adapter, imported lazily)."""
