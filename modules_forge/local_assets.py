"""Local model references, content identities and LoRA rows; no model imports or downloads."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
import threading
from collections.abc import Callable
from contextlib import contextmanager, suppress
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "models" / ".local-assets" / "library.json"
HASH_CACHE = LIBRARY.with_name("hashes.json")
_LOCK = threading.RLock()
_HASH_BATCH = threading.local()


def local_path(value: str, *, directory: bool = False, suffixes=(".safetensors", ".gguf")) -> Path:
    if not isinstance(value, str) or not value.strip() or "://" in value:
        raise ValueError("このPCにあるファイル／フォルダーのパスを指定してください。")
    path = Path(value.strip().strip('"')).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if directory:
        if not path.is_dir():
            raise ValueError(f"フォルダーが見つかりません: {path}")
    elif not path.is_file() or path.suffix.lower() not in suffixes:
        raise ValueError(f"対応するローカルファイルが見つかりません: {path}")
    return path


def read_header(path: Path) -> dict:
    with Path(path).open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("safetensorsファイルが不完全です。")
        size = struct.unpack("<Q", prefix)[0]
        file_size = os.fstat(stream.fileno()).st_size
        if not 2 <= size <= 32 * 1024 * 1024 or size + 8 > file_size:
            raise ValueError("safetensorsのヘッダーが不正です。")
        header = json.loads(stream.read(size))
    if not isinstance(header, dict) or not any(key != "__metadata__" for key in header):
        raise ValueError("モデルのテンソルがありません。")
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        offsets = tensor.get("data_offsets") if isinstance(tensor, dict) else None
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(value) is not int for value in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= file_size - size - 8
        ):
            raise ValueError("safetensorsのテンソル範囲が不正、またはファイルが不完全です。")
    return header


def file_version(path: Path) -> tuple:
    """Include NTFS ChangeTime: Python's Windows ctime is creation time."""
    with Path(path).open("rb") as stream:
        stat = os.fstat(stream.fileno())
        changed = stat.st_ctime_ns
        if os.name == "nt":
            import ctypes
            import msvcrt

            class FileBasicInfo(ctypes.Structure):
                _fields_ = [(name, ctypes.c_longlong) for name in ("created", "accessed", "written", "changed")] + [
                    ("attributes", ctypes.c_ulong)
                ]

            info = FileBasicInfo()
            success = ctypes.windll.kernel32.GetFileInformationByHandleEx(
                ctypes.c_void_p(msvcrt.get_osfhandle(stream.fileno())),
                0,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            changed = info.changed if success else None
    return stat.st_size, stat.st_mtime_ns, changed, stat.st_ino


def _hash_cache_records() -> dict:
    try:
        records = json.loads(HASH_CACHE.read_text(encoding="utf-8"))
        return records if isinstance(records, dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def _merge_hash_cache(records: dict, pending: dict, snapshot: dict | None) -> None:
    for path, entry in pending.items():
        if snapshot is not None and path in records:
            # Only recheck the file if another writer saved a different version during this batch.
            if records[path] not in (snapshot.get(path), entry):
                try:
                    if tuple(entry["version"]) != file_version(Path(path)):
                        continue
                except OSError:
                    continue
            del records[path]  # Keep refreshed entries at the tail when trimming the cache.
        records[path] = entry


def _save_hash_cache(pending: dict, *, snapshot=None, check_cancel=None) -> None:
    temporary = None
    try:
        with _LOCK:
            if check_cancel is not None:
                check_cancel()
            # Other writers may have committed records while we were hashing.
            records = _hash_cache_records()
            _merge_hash_cache(records, pending, snapshot)
            HASH_CACHE.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=HASH_CACHE.parent, delete=False) as out:
                temporary = Path(out.name)
                json.dump(dict(list(records.items())[-1024:]), out)
            os.replace(temporary, HASH_CACHE)
    except OSError:
        pass  # Read-only workspaces still support local models.
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


@contextmanager
def hash_cache_batch():
    """Share a lazy snapshot on this thread and save verified hashes on outermost exit."""
    if hasattr(_HASH_BATCH, "pending"):
        yield
        return
    pending = _HASH_BATCH.pending = {}
    _HASH_BATCH.snapshot = None
    try:
        yield
    finally:
        snapshot = _HASH_BATCH.snapshot
        del _HASH_BATCH.pending, _HASH_BATCH.snapshot
        if pending:
            _save_hash_cache(pending, snapshot=snapshot)


def _hash_cache_entry(path: str):
    if not hasattr(_HASH_BATCH, "pending"):
        with _LOCK:
            return _hash_cache_records().get(path)
    if _HASH_BATCH.snapshot is None:
        with _LOCK:
            _HASH_BATCH.snapshot = _hash_cache_records()
    return _HASH_BATCH.pending.get(path, _HASH_BATCH.snapshot.get(path))


def _store_file_digest(path: str, version: tuple, digest: str, *, check_cancel=None) -> None:
    entry = {"version": list(version), "sha256": digest}
    if hasattr(_HASH_BATCH, "pending"):
        if check_cancel is not None:
            check_cancel()
        _HASH_BATCH.pending[path] = entry
    else:
        _save_hash_cache({path: entry}, check_cancel=check_cancel)


def record_file_digest(path: Path, version: tuple, digest: str) -> bool:
    """Reuse a full-file SHA-256 only while the file still matches the version that was read."""
    if not (isinstance(version, tuple) and len(version) == 4 and version[2] is not None):
        return False
    if not isinstance(digest, str) or len(digest) != 64:
        return False
    try:
        resolved = Path(path).resolve()
        if file_version(resolved) != version:
            return False
    except OSError:
        return False
    _store_file_digest(str(resolved), version, digest)
    return True


def _calculate_digest(path: str, *version, check_cancel=None) -> str:
    if check_cancel is not None:
        check_cancel()
    if version[2] is not None:
        entry = _hash_cache_entry(path)
        if (
            isinstance(entry, dict)
            and entry.get("version") == list(version)
            and isinstance(entry.get("sha256"), str)
            and len(entry["sha256"]) == 64
        ):
            if check_cancel is not None:
                check_cancel()
            return entry["sha256"]
    with Path(path).open("rb") as stream:
        if check_cancel is None:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            hasher = hashlib.sha256()
            while True:
                check_cancel()
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
            check_cancel()
            digest = hasher.hexdigest()
    if version[2] is not None and tuple(version) == file_version(Path(path)):
        _store_file_digest(path, version, digest, check_cancel=check_cancel)
    return digest


@lru_cache(maxsize=256)
def _digest(path: str, *version) -> str:
    return _calculate_digest(path, *version)


def file_identity(path: Path, *, check_cancel=None) -> dict:
    path = Path(path).resolve()
    before = file_version(path)
    # Filesystems without a reliable change counter are hashed on every check.
    if check_cancel is not None:
        digest = _calculate_digest(str(path), *before, check_cancel=check_cancel)
    else:
        digest_fn = _digest if before[2] is not None else _digest.__wrapped__
        digest = digest_fn(str(path), *before)
    if before != file_version(path):
        raise ValueError(f"確認中にファイルが変更されました。再実行してください: {path.name}")
    if check_cancel is not None:
        check_cancel()
    return {"path": str(path), "size": before[0], "sha256": digest}


def identity(path: Path) -> dict:
    path = Path(path).resolve()
    if path.is_file():
        return file_identity(path)
    files = [p for p in sorted(path.rglob("*")) if p.is_file() and ".cache" not in p.relative_to(path).parts]
    if not files:
        raise ValueError(f"モデルファイルがありません: {path}")
    with hash_cache_batch():
        records = [{**file_identity(p), "path": p.relative_to(path).as_posix()} for p in files]
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    return {"path": str(path), "sha256": digest, "files": records}


class _HashingWriter:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def write(self, data: bytes) -> int:
        written = self.stream.write(data)
        if written != len(data):
            raise OSError("PNGの書き込みが完了しませんでした。")
        self.digest.update(data)
        return written

    def flush(self) -> None:
        self.stream.flush()


def save_png_with_sha256(image, path: Path) -> str:
    """Hash the encoded PNG as it is written, without buffering or reopening it."""
    stream = path.open("wb")
    try:
        with stream:
            writer = _HashingWriter(stream)
            image.save(writer, format="PNG")
    except BaseException:
        with suppress(OSError):
            path.unlink(missing_ok=True)
        raise
    return writer.digest.hexdigest()


def library() -> dict:
    try:
        data = json.loads(LIBRARY.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_library(data: dict) -> None:
    LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    temporary = LIBRARY.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, LIBRARY)


def _remember_paths(data: dict, category: str, paths) -> bool:
    if not paths:
        return False
    previous = data.get(category, [])
    merged = list(dict.fromkeys([*previous, *paths]))
    if merged == previous:
        return False
    data[category] = merged
    return True


def remember(category: str, paths: list[str]) -> None:
    """Remember only explicitly selected references, never copy or modify weights."""
    with _LOCK:
        data = library()
        if _remember_paths(data, category, paths):
            _save_library(data)


def selection(engine: str) -> dict:
    value = library().get("selected_" + engine, {})
    return value if isinstance(value, dict) else {}


def update_selection(
    engine: str, updater: Callable[[dict], dict], *, remember_category=None, remember_paths=()
) -> None:
    """Update a selection and its optional paths under one lock, saving only changes."""
    with _LOCK:
        data = library()
        key = "selected_" + engine
        previous = data.get(key, {})
        value = updater(deepcopy(previous) if isinstance(previous, dict) else {})
        changed = remember_category is not None and _remember_paths(data, remember_category, remember_paths)
        if value != previous:
            data[key] = value
            changed = True
        if changed:
            _save_library(data)


def save_selection(engine: str, value: dict) -> None:
    update_selection(engine, lambda _: value)


def choices(category: str, roots=(), *, folders: bool = False, suffixes=(".safetensors", ".gguf")) -> list:
    from modules_forge import model_catalog

    paths = list(library().get(category, []))
    paths.extend(model_catalog.discover_files(roots, folders=folders, suffixes=suffixes))
    return model_catalog.choice_labels(paths, roots)


def lora_label(name: str) -> str:
    path = Path(name.strip().strip('"'))
    return f"{path.name} · {path.parent.name} [{path.parent}]" if path.is_absolute() else name


def lora_rows(names, rows) -> list:
    previous = {row[0]: row[1] for row in (rows or []) if len(row) == 2}
    return [[lora_label(name), previous.get(name, previous.get(lora_label(name), 1.0))] for name in (names or [])]


def lora_settings(names, rows) -> tuple[dict, ...]:
    previous = {row[0]: row[1] for row in (rows or []) if len(row) == 2}
    result = []
    seen = set()
    for name in names or []:
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("LoRAの名前が空欄、または重複しています。")
        seen.add(name)
        row_key = name if name in previous else lora_label(name)
        if row_key not in previous:
            raise ValueError("LoRAの強度欄が更新されるのを待ってください。")
        strength = previous[row_key]
        error = f"{lora_label(name)}: LoRAの強度は−2〜2の数値で指定してください。"
        if isinstance(strength, bool):
            raise ValueError(error)
        try:
            strength = float(strength)
        except (TypeError, ValueError) as exc:
            raise ValueError(error) from exc
        if not math.isfinite(strength) or not -2 <= strength <= 2:
            raise ValueError(error)
        result.append({"name": name, "strength": strength})
    return tuple(result)
