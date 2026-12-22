"""gpuq's small files: writing and removing them while other processes may be
reading, and the locks that keep two processes off the same thing."""

import json
import os
import sys
import tempfile
import time
from pathlib import Path


def write_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        json.dump(data, file)
    # Whoever is reading the target at that moment can refuse the rename on
    # Windows for a few milliseconds.
    for _ in range(20):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    os.replace(temp, path)


class FileLock:
    """A lock one process at a time can hold; Windows drops it when that process ends, however it ends."""

    def __init__(self, path: Path):
        self.path = path
        self._file = None

    def acquire(self) -> bool:
        """Whether this process holds it now. Never waits."""
        if self._file is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        file = open(self.path, "a+")
        try:
            if sys.platform == "win32":
                import msvcrt
                # At the start of the file: "a+" opens it at its end.
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            file.close()
            return False
        self._file = file
        return True

    def release(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def unlink_when_free(path: Path) -> bool:
    """Whether the file ended up gone. A process that has just been killed can
    still hold it for a moment after it stops counting as alive, and so can
    whoever is reading it."""
    for _ in range(20):
        try:
            path.unlink(missing_ok=True)
            return True
        except OSError:
            time.sleep(0.1)
    return False
