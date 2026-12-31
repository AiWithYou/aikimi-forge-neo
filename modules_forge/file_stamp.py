"""File metadata for cache keys shared by the application and the stdlib installer."""

import os
import time
from functools import cache


@cache
def _basic_info_type():
    import ctypes

    class FileBasicInfo(ctypes.Structure):
        _fields_ = [(name, ctypes.c_longlong) for name in ("created", "accessed", "written", "changed")] + [
            ("attributes", ctypes.c_ulong)
        ]

    return FileBasicInfo


def _change_time(fd: int) -> int | None:
    try:
        import ctypes
        import msvcrt

        info_type = _basic_info_type()
        info = info_type()
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(fd))
        if ctypes.windll.kernel32.GetFileInformationByHandleEx(handle, 0, ctypes.byref(info), ctypes.sizeof(info)):
            return info.changed if info.changed > 0 else None
    except (AttributeError, ImportError, OSError, ValueError):
        pass
    return None


def _system_time() -> int:
    try:
        import ctypes

        tick = ctypes.c_ulonglong()
        ctypes.windll.kernel32.GetSystemTimeAsFileTime(ctypes.byref(tick))
        return tick.value
    except (AttributeError, ImportError, OSError, ValueError):
        return 0


def file_stamp(fd: int, *, wait: bool = True) -> tuple[os.stat_result, int | None]:
    """Return fstat and a reusable change time, or None for an uncertain Windows stamp."""
    info = os.fstat(fd)
    if os.name != "nt":
        return info, info.st_ctime_ns

    # Windows ctime is creation time. Two writes in the current NTFS tick can
    # share ChangeTime even if the second write restores the first one's mtime.
    changed = _change_time(fd)
    if changed is None:
        return info, None
    now = _system_time()
    if now != changed or not wait:
        return info, changed if now > changed else None

    deadline = time.monotonic() + 0.032
    for _ in range(32):
        time.sleep(0.001)
        now = _system_time()
        if now < changed or time.monotonic() >= deadline:
            break
        if now == changed:
            continue
        # A writer may have changed any field while we waited. Resample the
        # same handle and share the original deadline across further writes.
        info = os.fstat(fd)
        changed = _change_time(fd)
        now = _system_time()
        if changed is None or now < changed or time.monotonic() >= deadline:
            break
        if now > changed:
            return info, changed
    return info, None
