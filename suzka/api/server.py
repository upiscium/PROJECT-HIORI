"""``python -m suzka.api.server`` (the pre-rename unit ExecStart) runs ``hiori.api.server``.  Remove with the ``suzka`` shim package."""

from __future__ import annotations

import sys

from hiori.api.server import main

if __name__ == "__main__":
    print("deprecated: the module is now hiori.api.server (edit the unit's ExecStart)", file=sys.stderr)
    main()
