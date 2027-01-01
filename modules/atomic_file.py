"""Failure-safe writes for small user-owned settings and metadata files."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from threading import RLock
from typing import Any

# Windows path resolution/stat calls can briefly deny a concurrent replacement.
# Serialize this small settings-only surface, including its metadata lookups.
_write_lock = RLock()


def discard_temporary(path: Path, original: os.stat_result) -> None:
    """Never remove another file at the same path after a directory swap."""
    with suppress(FileNotFoundError):
        if original.st_ino and os.path.samestat(original, path.lstat()):
            path.unlink()


def atomic_write_text(
    filename: str | os.PathLike[str], text: str, *, replace: Callable[[Path, Path], None] | None = None
) -> None:
    """Replace a file only after its complete UTF-8 contents have been flushed.

    Resolve symlinks to preserve the behavior of open(filename, "w"). Unique
    sibling temporary files prevent simultaneous saves from mixing their bytes.
    Existing permissions are retained; new files use tempfile's private defaults.
    A custom replacement must preserve permissions and either commit the file or raise.
    """
    payload = text.encode("utf-8")
    with _write_lock:
        target = Path(filename).resolve()
        try:
            mode = stat.S_IMODE(target.stat().st_mode) if replace is None else None
        except FileNotFoundError:
            mode = None

        temporary = original = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=".aikimi-", suffix=".tmp", dir=target.parent, delete=False
            ) as file:
                temporary = Path(file.name)
                if replace is not None:
                    original = os.fstat(file.fileno())
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            if mode is not None:
                os.chmod(temporary, mode)
            if replace is not None:
                replace(temporary, target)
                return
            os.replace(temporary, target)
        finally:
            if temporary is not None:
                if original is None:
                    temporary.unlink(missing_ok=True)
                else:
                    discard_temporary(temporary, original)


def atomic_write_json(
    filename: str | os.PathLike[str], value: Any, *, replace: Callable[[Path, Path], None] | None = None
) -> None:
    """Serialize before touching the destination, preserving the existing format."""
    atomic_write_text(filename, json.dumps(value, indent=4, ensure_ascii=False), replace=replace)
