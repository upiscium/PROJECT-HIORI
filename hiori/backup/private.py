"""A working place for plain text that is never on a disk and is gone when this process is, even after SIGKILL.

The command runs itself again in a mount namespace of its own, with a tmpfs only it can see.  The kernel frees the tmpfs when the
last process of the namespace ends.  What can remain is the EMPTY directory it was mounted on (in the temporary directory).
(A machine WITH swap may write a tmpfs to it.)"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import NoReturn

from hiori.backup.manifest import BackupRefused

_WORK = "HIORI_BACKUP_WORK"
_MOUNT = 'mount -t tmpfs -o mode=700,nosuid,nodev tmpfs "$1" || exit 97; shift; exec "$@"'


def _is_tmpfs(path: str) -> bool:
    for line in Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines():
        before, _, after = line.partition(" - ")
        if before.split()[4] == path and after.split()[0] == "tmpfs":
            return True
    return False


def enter(argv: list[str]) -> Path:
    """Returns the working place inside the namespace; outside it, replaces this process and does not return."""

    inherited = os.environ.pop(_WORK, None)
    if inherited is not None:
        if not _is_tmpfs(inherited) or os.listdir(inherited):
            raise BackupRefused("NO_PRIVATE_PLACE", "the working place is not a fresh tmpfs")
        return Path(inherited)
    _again(argv)


def _again(argv: list[str]) -> NoReturn:
    tools = [shutil.which(name) for name in ("unshare", "sh", "mount")]
    if None in tools:
        raise BackupRefused("NO_PRIVATE_PLACE", "unshare, sh and mount are needed")
    unshare, shell = str(tools[0]), str(tools[1])
    # root needs only the mount namespace; everyone else also needs a user namespace to be allowed to mount
    line = [unshare, "--mount", *([] if os.geteuid() == 0 else ["--map-root-user"])]
    if subprocess.run([*line, "true"], capture_output=True, check=False).returncode != 0:
        raise BackupRefused("NO_PRIVATE_PLACE", "this system does not allow a private mount namespace")
    work = os.path.realpath(tempfile.mkdtemp(prefix="hiori-backup-"))
    sys.stdout.flush()
    os.execve(unshare, [*line, shell, "-c", _MOUNT, "sh", work, sys.executable, "-m", "hiori.backup", *argv], {**os.environ, _WORK: work})


def leave(work: Path) -> None:
    subprocess.run(["umount", "--lazy", str(work)], capture_output=True, check=False)
    try:
        work.rmdir()
    except OSError:
        pass
