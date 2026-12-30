"""Private, atomic replacement for explicitly named report files."""

import contextlib
import os
import tempfile
from pathlib import Path


def write_private(target: Path, text: str) -> None:
    """Write *text* to *target* atomically. The temporary file gets a random name and is
    created exclusively, readable by the owner only, so another user can't redirect or
    read the write; a failed write leaves any previous report in place."""
    fd, tmp = tempfile.mkstemp(prefix=".agentprobe-", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
