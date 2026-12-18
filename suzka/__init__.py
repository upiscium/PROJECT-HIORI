"""Compatibility shim for the pre-rename package name (SUZKA -> HIORI).  The project lives in ``hiori``.

Only the entry point a deployed unit may still call (``python -m suzka.api.server``) is kept, so a deployment can ship the renamed code
BEFORE its systemd unit is edited.  Delete this package once every unit runs ``python -m hiori.api.server``."""
