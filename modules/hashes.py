import hashlib
import os.path
import threading
from contextlib import contextmanager, suppress

import modules.cache
from modules import shared

dump_cache = modules.cache.dump_cache
cache = modules.cache.cache

_hash_locks_guard = threading.Lock()
_hash_locks = {}


@contextmanager
def _hash_request_lock(filename, title, use_addnet_hash):
    """同一要求の読み取りを直列化し、待機者がいなくなったロックは解放する。"""
    key = (os.path.normcase(os.path.abspath(filename)), title, bool(use_addnet_hash))
    with _hash_locks_guard:
        entry = _hash_locks.get(key)
        if entry is None:
            entry = [threading.Lock(), 0]
            _hash_locks[key] = entry
        entry[1] += 1
    try:
        with entry[0]:
            yield
    finally:
        with _hash_locks_guard:
            entry[1] -= 1
            if entry[1] == 0:
                del _hash_locks[key]


def calculate_sha256_real(filename: os.PathLike):
    with open(filename, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


calculate_sha256 = calculate_sha256_real


def _hash_file_identity(filename):
    from modules.file_identity import cache_file_identity

    return cache_file_identity(filename)


def sha256_from_cache(filename: os.PathLike, title: str, use_addnet_hash=False, prefetched_entry=...):
    entry = prefetched_entry
    if entry is ...:
        entry = cache("hashes-addnet" if use_addnet_hash else "hashes").get(title)
    if not entry or not entry.get("file_identity"):
        # 欠損以外の stat エラーは呼び出し元に伝え、Windows の ChangeTime 取得を省く。
        try:
            os.stat(filename)
        except FileNotFoundError:
            return None
        return None

    try:
        file_identity = _hash_file_identity(filename)
    except FileNotFoundError:
        return None
    if file_identity[-1] is None:
        return None
    if entry.get("file_identity") != file_identity:
        return None

    return entry.get("sha256")


def sha256(filename: os.PathLike, title: str, use_addnet_hash=False, prefetched_entry=...):
    return _sha256(filename, title, use_addnet_hash, prefetched_entry)[0]


def sha256_with_identity(filename: os.PathLike, title: str):
    """Return the digest and the seven fields verified by the same read or cache hit."""
    digest, identity, _ = _sha256(filename, title, False)
    return digest, identity


def sha256_with_full(filename: os.PathLike, title: str, use_addnet_hash=False):
    """Return the requested hash plus a file version and full digest only on a fresh read."""
    digest, identity, full = _sha256(filename, title, use_addnet_hash, with_full=True)
    # modules_forge.local_assets.file_version: size, mtime_ns, ChangeTime, inode.
    if full is None or identity[-1] is None:
        return digest, None, full
    return digest, (identity[2], identity[1], identity[6], identity[4]), full


def _cached_sha256(filename, title, use_addnet_hash, entry=...):
    """Only return None when the caller should try reading the file."""
    if entry is ...:
        entry = cache("hashes-addnet" if use_addnet_hash else "hashes").get(title)
    digest = sha256_from_cache(filename, title, use_addnet_hash, entry)
    if digest is not None:
        return digest, entry and entry.get("file_identity"), None
    if shared.cmd_opts.no_hashing:
        return None, None, None
    return None


def _sha256(filename, title, use_addnet_hash, prefetched_entry=..., *, with_full=False):
    result = _cached_sha256(filename, title, use_addnet_hash, prefetched_entry)
    if result is not None:
        return result
    with _hash_request_lock(filename, title, use_addnet_hash):
        # 待機中に完了した計算を再利用する。ファイルの差し替えも再確認する。
        result = _cached_sha256(filename, title, use_addnet_hash)
        if result is not None:
            return result
        return _sha256_locked(filename, title, use_addnet_hash, with_full=with_full)


def _sha256_locked(filename, title, use_addnet_hash, *, with_full=False):
    file_identity = _hash_file_identity(filename)
    with suppress(OSError, ValueError):
        print(f"Calculating sha256 for {filename}: ", end="", flush=True)  # noqa: T201 - console progress
    if use_addnet_hash:
        with open(filename, "rb") as file:
            if with_full:
                full_hasher = hashlib.sha256()
                sha256_value = addnet_hash_safetensors(file, full_hasher=full_hasher)
                full_digest = full_hasher.hexdigest()
            else:
                sha256_value = addnet_hash_safetensors(file)
                full_digest = None
    else:
        sha256_value = calculate_sha256_real(filename)
        full_digest = sha256_value
    after = _hash_file_identity(filename)
    reliable_stamp = file_identity[-1] is not None and after[-1] is not None
    if after[:6] != file_identity[:6] or (reliable_stamp and after[-1] != file_identity[-1]):
        raise RuntimeError(f"File changed while calculating sha256: {filename}")
    with suppress(OSError, ValueError):
        print(sha256_value)  # noqa: T201 - finish the progress line

    if reliable_stamp:
        cache("hashes-addnet" if use_addnet_hash else "hashes")[title] = {
            "mtime": file_identity[1] / 1_000_000_000,
            "file_identity": file_identity,
            "sha256": sha256_value,
        }
        dump_cache()
    else:
        file_identity = (*file_identity[:6], None)
    return sha256_value, file_identity, full_digest


def addnet_hash_safetensors(b, *, full_hasher=None):
    """kohya-ss hash for safetensors from https://github.com/kohya-ss/sd-scripts/blob/main/library/train_util.py"""
    hash_sha256 = hashlib.sha256()
    blksize = 1024 * 1024

    b.seek(0)
    header = b.read(8)
    if len(header) != 8:
        raise ValueError("Truncated safetensors header length")
    n = int.from_bytes(header, "little")

    offset = n + 8
    b.seek(0, os.SEEK_END)
    if offset > b.tell():
        raise ValueError("Safetensors header extends beyond the file")
    if full_hasher is None:
        b.seek(offset)
        for chunk in iter(lambda: b.read(blksize), b""):
            hash_sha256.update(chunk)
    else:
        full_hasher.update(header)
        b.seek(8)
        while n:
            chunk = b.read(min(n, blksize))
            if not chunk:
                raise ValueError("Truncated safetensors header")
            full_hasher.update(chunk)
            n -= len(chunk)
        for chunk in iter(lambda: b.read(blksize), b""):
            hash_sha256.update(chunk)
            full_hasher.update(chunk)

    return hash_sha256.hexdigest()
