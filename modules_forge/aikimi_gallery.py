"""Browse managed media without exposing server file names outside the output roots."""

import heapq
import io
import json
import ntpath
import os
import re
import stat
import threading
import uuid
import zlib
from collections import OrderedDict, deque
from functools import lru_cache, partial
from itertools import islice
from pathlib import Path, PurePosixPath
from sys import getsizeof

from PIL import Image, ImageOps

from modules.aikimi_security.redaction import redact_text
from modules_forge.p_h3_image import H3_IMAGE_OUTPUTS, OFFICIAL_H3_OUTPUT, P_H3_OUTPUT
from modules_forge.workspace_store import (
    STATE_DIRECTORY,
    managed_path,
    open_regular,
    read_json,
    resolved_root,
    state_transaction,
    validate_relative_path,
    write_json,
)

MAX_SCAN_ENTRIES = 8192
MAX_THUMBNAIL_PIXELS = 40_000_000
_THUMBNAIL_SLOTS = threading.BoundedSemaphore(2)
_SHARED_SIDECARS = ("project.json", "request.json", "parameters.json", "studio-result.json", "result.json")

MEDIA = {
    suffix: kind
    for kind, suffixes in {
        "image": (".png", ".jpg", ".jpeg", ".webp"),
        "video": (".mp4", ".webm", ".mov"),
        "audio": (".wav", ".mp3", ".flac", ".ogg", ".m4a"),
    }.items()
    for suffix in suffixes
}
STUDIOS = {
    "moss-image": "moss_image",
    "ming-image": "ming_image",
    "qwen-image-2.1": "qwen_image21",
    "minimax_h3": "minimax_h3",
    "p-h3-image": "minimax_h3_image",
    "minimax-h3-image": "minimax_h3_image",
    "flux3-klein": "flux3",
    "irodori": "irodori",
    "yue2": "yue2",
}
# Job directories also contain uploaded media. Only publish Studio result names.
STUDIO_RESULTS = {
    "moss-image": {"output.png"},
    "ming-image": {"output.png"},
    "flux3-klein": {"output.png"},
    "qwen-image-2.1": {"output.png", "output-preserved.png"},
    "irodori": {"audio.wav"},
    "yue2": {"audio.wav", "audio.flac"},
}

H3_SUBTABS = {
    P_H3_OUTPUT: "p_h3_image",
    OFFICIAL_H3_OUTPUT: "official_h3_image",
    "p-h3-image": "p_h3_image",
    "minimax-h3-image": "official_h3_image",
}
FIELDS = {
    "prompt",
    "negative_prompt",
    "seed",
    "model",
    "checkpoint",
    "steps",
    "width",
    "height",
    "sampler",
    "model_family",
    "model_id",
    "cfg",
    "cfg_scale",
    "scheduler",
    "denoise",
    "lyrics",
    "text",
    "precision",
}
ABSOLUTE = re.compile(r"(?:[a-zA-Z]:[/\\]|\\\\|(?:^|[\s\"'=:(\[])/[^\s/])")


def _is_gallery_result(relative):
    parts = tuple(part.casefold() for part in relative.parts)
    if len(parts) < 2 or relative.parts[0] not in {"output", "outputs"} or relative.suffix.lower() not in MEDIA:
        return False
    if any(part.startswith(".") or part.endswith(".partial") or part in {"input", "inputs", "references", "init-images"}
           for part in parts[1:]):
        return False
    studio = parts[1]
    if studio in STUDIO_RESULTS:
        return parts[-1] in STUDIO_RESULTS[studio]
    if "/".join(parts[1:3]) in {P_H3_OUTPUT, OFFICIAL_H3_OUTPUT}:
        return parts[-1] == "image.png"
    if studio == "minimax_h3" and "/".join(parts[1:3]) not in H3_IMAGE_OUTPUTS:
        return parts[-1].startswith(("minimax_h3_", "imported_")) and MEDIA[relative.suffix.lower()] == "video"
    return True


def _listing_item(relative, studio, media):
    identifier = relative.as_posix()
    name = relative.name
    if len(identifier) > 2048 or "\\" in name or ":" in name or ntpath.isreserved(name):
        return None
    kind = MEDIA[relative.suffix.lower()]
    owner = STUDIOS.get(relative.parts[1], "forge")
    if "/".join(relative.parts[1:3]) in H3_IMAGE_OUTPUTS:
        owner = "minimax_h3_image"
    if (studio and studio != owner) or (media and media != kind):
        return None
    return identifier, kind, owner


def _public(value):
    text = str(value)[:16384]
    return "" if ABSOLUTE.search(text) else redact_text(text)


def _collect(data, fields, depth=0):
    if not isinstance(data, dict) or depth > 8:
        return
    for key, value in data.items():
        name = key.lower().replace(" ", "_")
        if name in FIELDS and type(value) in (str, int, float):
            fields[name] = _public(value)
        elif isinstance(value, dict):
            _collect(value, fields, depth + 1)


def _comfy(data, fields):
    if not isinstance(data, dict):
        return
    for node in data.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for key, dest in (("positive", "prompt"), ("negative", "negative_prompt")):
            ref = inputs.get(key)
            if isinstance(ref, list) and ref:
                source = data.get(str(ref[0]))
                if isinstance(source, dict) and isinstance(source.get("inputs"), dict):
                    value = source["inputs"].get("text")
                    if isinstance(value, str):
                        fields[dest] = _public(value)
        if isinstance(inputs.get("ckpt_name"), str):
            fields["model"] = _public(inputs["ckpt_name"])
        _collect({key: inputs[key] for key in ("steps", "seed") if key in inputs}, fields)


def _png_text(stream):
    """Read bounded text chunks, skipping pixel data without decoding it."""
    if stream.read(8) != bytes.fromhex("89504e470d0a1a0a"):
        return
    remaining = 262144
    for _ in range(16384):
        header = stream.read(8)
        if len(header) != 8 or header[4:] == b"IEND":
            return
        size = int.from_bytes(header[:4], "big")
        kind = header[4:]
        if kind not in (b"iTXt", b"tEXt", b"zTXt") or size > remaining:
            stream.seek(size + 4, 1)
            continue
        chunk = stream.read(size)
        checksum = stream.read(4)
        if len(chunk) != size or zlib.crc32(kind + chunk) != int.from_bytes(checksum, "big"):
            continue
        remaining -= size
        key, separator, value = chunk.partition(bytes(1))
        if not separator or len(key) > 79:
            continue
        compressed = kind == b"zTXt"
        if compressed:
            if value[:1] != bytes(1):
                continue
            value = value[1:]
        elif kind == b"iTXt":
            if value[:2] not in (bytes(2), bytes((1, 0))):
                continue
            compressed = bool(value[0])
            fields = value[2:].split(bytes(1), 2)
            if len(fields) != 3:
                continue
            value = fields[-1]
        if compressed:
            decoder = zlib.decompressobj()
            try:
                value = decoder.decompress(value, remaining + 1)
            except zlib.error:
                continue
            if not decoder.eof or len(value) > remaining:
                continue
            remaining -= len(value)
        yield key.decode("latin1"), value.decode("utf-8" if kind == b"iTXt" else "latin1", errors="replace")


class _MetadataCache:
    """Shared LRU for public PNG and JSON fields. File I/O stays outside the lock."""

    def __init__(self, max_entries=8192, max_bytes=16 * 1024 * 1024):
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._entries = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            return entry[0].copy()

    def put(self, key, fields):
        # Charge the key and fields, including the larger of native and UTF-8 text sizes.
        size = getsizeof(key) + sum(map(getsizeof, key)) + getsizeof(fields)
        for name, value in fields.items():
            size += getsizeof(name) + max(getsizeof(value), len(value.encode("utf-8", "surrogatepass")))
        size += getsizeof((fields, size)) + getsizeof(size)
        if size > min(64 * 1024, self._max_bytes):
            return
        with self._lock:
            if key in self._entries:  # Another reader filled the same version.
                self._entries.move_to_end(key)
                return
            self._entries[key] = fields.copy(), size
            self._bytes += size
            while self._entries and (
                len(self._entries) > self._max_entries or self._bytes + getsizeof(self._entries) > self._max_bytes
            ):
                _, (_, removed) = self._entries.popitem(last=False)
                self._bytes -= removed

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._bytes = 0


_METADATA_CACHE = _MetadataCache()


def _png_fields(path, size, modified):
    key = ("png", os.path.normcase(str(path)), size, modified)
    cached = _METADATA_CACHE.get(key)
    if cached is not None:
        return cached
    fields = {}
    with open_regular(path) as stream:
        info = os.fstat(stream.fileno())
        for name, data in _png_text(stream):
            if name == "parameters":
                text, _, options = data.rpartition("\nSteps:")
                prompt, _, negative = (text if options else data).partition("\nNegative prompt:")
                fields.update(prompt=_public(prompt.strip()), negative_prompt=_public(negative.strip()))
                if options:
                    _collect(
                        dict(pair.split(": ", 1) for pair in ("Steps:" + options).strip().split(", ") if ": " in pair),
                        fields,
                    )
            elif name in {"hyperweave", "ming_image", "moss_image", "qwen", "qwen_image21", "prompt", "flux3_klein"}:
                try:
                    parsed = json.loads(data)
                except (ValueError, RecursionError):
                    continue
                if name == "prompt":
                    _comfy(parsed, fields)
                else:
                    _collect(parsed, fields)
    if (info.st_size, info.st_mtime_ns) == (size, modified):
        _METADATA_CACHE.put(key, fields)
    return fields


def _sidecar_fields(path, identity):
    key = ("sidecar", os.path.normcase(str(path)), identity)
    cached = _METADATA_CACHE.get(key)
    if cached is not None:
        return cached
    fields = {}
    _collect(read_json(path, 262144), fields)
    info = path.stat()
    if (info.st_mtime_ns, info.st_ctime_ns, info.st_size, info.st_ino) == identity:
        _METADATA_CACHE.put(key, fields)
    return fields


def _sidecar_lookup(parent, entries, remaining):
    # Names are a negative filter only. Every read still goes through managed_path.
    names = {entry.name.casefold() for entry in islice(entries, remaining) if entry.name.lower().endswith(".json")}
    if len(entries) <= remaining:
        return lambda name: name.casefold() in names

    # The directory was cut short. Probe unseen names, reusing the common
    # results across files in this directory for the duration of this scan.
    @lru_cache(maxsize=8)
    def present(name):
        return name.casefold() in names or (parent / name).is_file(follow_symlinks=False)

    return present


def _favorite_sidecar_lookup(parent):
    names = {}

    def present(name):
        key = name.casefold()
        # Distinct files (e.g. Straße and Strasse) can share a casefolded key.
        if key not in names or names[key][0] != name:
            names[key] = name, (parent / name).is_file(follow_symlinks=False)
        return names[key][1]

    present.shared_cache = {}
    return present


def _thumbnail_identity(info):
    return info.st_mtime_ns, info.st_ctime_ns, info.st_size, info.st_ino


@lru_cache(maxsize=96)
def _thumbnail(path, identity):
    # Limit concurrent decodes even when a client requests an entire page at once.
    with _THUMBNAIL_SLOTS, open_regular(path) as stream:
        if _thumbnail_identity(os.fstat(stream.fileno())) != identity:
            raise ValueError("ファイルが変更されました。")
        try:
            with Image.open(stream, formats=("PNG", "JPEG", "WEBP")) as source:
                if source.width * source.height > MAX_THUMBNAIL_PIXELS:
                    raise ValueError("縮小画像の画素数上限を超えています。")
                source.thumbnail((384, 384), Image.Resampling.LANCZOS)
                image = ImageOps.exif_transpose(source).convert("RGBA")
                image.info.clear()
                buffer = io.BytesIO()
                image.save(buffer, "WEBP", quality=82, method=2)
                return buffer.getvalue()
        except (Image.DecompressionBombError, SyntaxError, OverflowError) as error:
            raise ValueError("画像を読み込めません。") from error


class Gallery:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def media_path(self, identifier):
        path = managed_path(self.root, identifier)
        if not _is_gallery_result(path.relative_to(self.root)) or not path.is_file():
            raise ValueError("作品が見つかりません。")
        return path

    def prepare_thumbnail(self, identifier):
        """Check read access before allowing a cached response or decoding pixels."""
        path = self.media_path(identifier)
        if MEDIA[path.suffix.lower()] != "image":
            raise ValueError("画像を選択してください。")
        with open_regular(path) as stream:
            info = os.fstat(stream.fileno())
        return info, partial(_thumbnail, path, _thumbnail_identity(info))

    def thumbnail(self, identifier):
        _, render = self.prepare_thumbnail(identifier)
        return render()

    @property
    def favorites_path(self):
        return managed_path(self.root, STATE_DIRECTORY + "/gallery_favorites.json")

    def _read_favorites(self):
        try:
            values = read_json(self.favorites_path)
        except FileNotFoundError:
            return []
        if not isinstance(values, list) or len(values) > 4096:
            raise ValueError("お気に入りの形式が不正です。")
        return values

    def _favorites(self):
        values = self._read_favorites()
        with resolved_root(self.root) as base:
            if str(base) != str(self.root):
                raise ValueError("管理対象外です。")
            return {key for key in values if _is_gallery_result(managed_path(self.root, key).relative_to(self.root))}

    def _favorites_for_listing(self):
        # These IDs are only lookup keys. The scan and media_path validate the files.
        starred = set()
        for key in self._read_favorites():
            validate_relative_path(key)
            if _is_gallery_result(PurePosixPath(key)):
                starred.add(key)
        return starred

    def favorite(self, identifier, enabled):
        with state_transaction(self.root):
            self.media_path(identifier)
            values = self._favorites()
            (values.add if enabled else values.discard)(identifier)
            if len(values) > 4096:
                raise ValueError("お気に入りの件数上限です。")
            write_json(self.favorites_path, sorted(values))

    def quarantine(self, identifier):
        with state_transaction(self.root):
            path = self.media_path(identifier)
            destination = managed_path(
                self.root, "tmp/aikimi-gallery/quarantine/" + uuid.uuid4().hex + "/" + identifier
            )
            destination.parent.mkdir(parents=True)
            values = self._favorites()
            path.rename(destination)
            if identifier in values:
                try:
                    write_json(self.favorites_path, sorted(values - {identifier}))
                except Exception:
                    destination.rename(path)
                    raise

    def _metadata(self, path, info, has_sidecar, shared_cache=None):
        fields = {}
        for name in (*_SHARED_SIDECARS, path.stem + ".json"):
            if shared_cache is not None and name in shared_cache:
                fields.update(shared_cache[name])
                continue
            try:
                if not has_sidecar(name):
                    continue
                sidecar = path.parent / name
                safe = managed_path(self.root, sidecar.relative_to(self.root).as_posix())
                info_json = safe.stat()
                public = _sidecar_fields(
                    safe, (info_json.st_mtime_ns, info_json.st_ctime_ns, info_json.st_size, info_json.st_ino)
                )
            except (OSError, ValueError):
                public = {}
            if shared_cache is not None and name in _SHARED_SIDECARS:
                shared_cache[name] = public
            fields.update(public)
        if path.suffix.lower() == ".png":
            try:
                fields.update(_png_fields(path, info.st_size, info.st_mtime_ns))
            except (OSError, ValueError):
                pass
        if not fields.get("prompt"):
            fields["prompt"] = fields.get("lyrics") or fields.get("text", "")
        return fields

    def _scan(self, studio=""):
        # Count every directory entry, including ignored files and directories.
        remaining = MAX_SCAN_ENTRIES
        directories = ["output", "outputs"]
        studio_roots = set()
        if studio and studio != "forge":
            folders = [folder for folder, owner in STUDIOS.items() if owner == studio]
            if studio == "minimax_h3_image":
                folders.extend(sorted(H3_IMAGE_OUTPUTS))
            directories = [f"{base}/{folder}" for base in directories for folder in folders]
            studio_roots.update(directories)
        while directories:
            shared_cache = {}
            try:
                directory = directories.pop()
                parent = managed_path(self.root, directory)
                relative_parent = parent.relative_to(self.root)
                if directory in studio_roots:
                    # A direct lookup on Windows can match a differently cased studio folder.
                    if parent.resolve(strict=True).relative_to(self.root).parts[1:] != relative_parent.parts[1:]:
                        continue
                with os.scandir(parent) as entries:
                    batch = deque(islice(entries, remaining + 1))
                # Collect sibling names before searching any media, regardless of directory order.
                has_sidecar = _sidecar_lookup(parent, batch, remaining)
                has_sidecar.shared_cache = shared_cache
                while batch:
                    if remaining == 0:
                        yield None
                        return
                    remaining -= 1
                    entry = batch.popleft()
                    relative = relative_parent / entry.name
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if studio == "forge" and len(relative.parts) == 2 and entry.name in STUDIOS:
                                continue
                            if (
                                studio == "minimax_h3"
                                and len(relative.parts) == 3
                                and "/".join(relative.parts[1:3]) in H3_IMAGE_OUTPUTS
                            ):
                                continue
                            directories.append(relative.as_posix())
                            continue
                        if not _is_gallery_result(relative):
                            continue
                        info = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    attributes = getattr(info, "st_file_attributes", 0)
                    if not stat.S_ISREG(info.st_mode) or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                        continue
                    yield relative, info, has_sidecar
            except (OSError, ValueError):
                continue
            finally:
                # Page candidates keep the lookup alive, but need fresh validation.
                shared_cache.clear()

    def _scan_favorites(self, starred, studio="", media=""):
        if not starred:
            return

        # Apply the budget in ID order before grouping lookups by exact parent spelling.
        remaining = MAX_SCAN_ENTRIES
        truncated = False
        groups = {}
        for identifier in sorted(starred):
            relative = PurePosixPath(identifier)
            if _listing_item(relative, studio, media) is None:
                continue
            if remaining == 0:
                truncated = True
                break
            remaining -= 1
            groups.setdefault(relative.parent.as_posix(), []).append(relative)

        for directory, relatives in groups.items():
            try:
                parent = managed_path(self.root, directory)
                if parent.resolve(strict=True).relative_to(self.root).as_posix() != directory:
                    continue
            except (OSError, ValueError):
                continue

            has_sidecar = _favorite_sidecar_lookup(parent)
            try:
                for relative in relatives:
                    child = parent / relative.name
                    try:
                        info = child.lstat()
                        attributes = getattr(info, "st_file_attributes", 0)
                        if not stat.S_ISREG(info.st_mode) or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                            continue
                        # Compare all components to also reject a redirected parent.
                        if child.resolve(strict=True).relative_to(self.root).parts != relative.parts:
                            continue
                    except (OSError, ValueError):
                        continue
                    if _is_gallery_result(child.relative_to(self.root)):
                        yield relative, info, has_sidecar
            finally:
                has_sidecar.shared_cache.clear()

        if truncated:
            yield None

    def list_items(self, studio="", media="", query="", favorites=False, order="newest", offset=0, limit=40):
        if (
            not 1 <= limit <= 100
            or offset < 0
            or len(query) > 512
            or order not in {"newest", "oldest"}
            or media not in {"", "image", "video", "audio"}
            or studio not in {"", "forge", *STUDIOS.values()}
        ):
            raise ValueError("検索条件が不正です。")
        with resolved_root(self.root) as base:
            if str(base) != str(self.root):
                raise ValueError("管理対象外です。")
            starred = self._favorites_for_listing()
            total = 0
            truncated = False
            keyword = query.casefold()

            def matches():
                nonlocal total, truncated
                if favorites:
                    scan = self._scan_favorites(starred, studio, media)
                else:
                    scan = self._scan(studio) if studio else self._scan()
                for candidate in scan:
                    if candidate is None:
                        truncated = True
                        break
                    relative, info, has_sidecar = candidate
                    item = _listing_item(relative, studio, media)
                    if item is None:
                        continue
                    identifier, kind, owner = item
                    name = relative.name
                    if keyword and keyword not in name.casefold():
                        fields = self._metadata(self.root / relative, info, has_sidecar, has_sidecar.shared_cache)
                        if keyword not in " ".join((name, *fields.values())).casefold():
                            continue
                    total += 1
                    yield info.st_mtime_ns, identifier, kind, owner, has_sidecar

            select = heapq.nlargest if order == "newest" else heapq.nsmallest
            candidates = select(min(offset + limit, MAX_SCAN_ENTRIES), matches())
            page = []
            for _, identifier, kind, owner, has_sidecar in candidates[offset:]:
                try:
                    # Revalidate the entire path in case it changed after scandir.
                    path = self.media_path(identifier)
                    info = path.stat()
                    fields = self._metadata(path, info, has_sidecar)
                except (OSError, ValueError):
                    continue
                subtab = None
                if owner == "minimax_h3_image":
                    parts = path.relative_to(self.root).parts
                    subtab = H3_SUBTABS.get("/".join(parts[1:3])) or H3_SUBTABS.get(parts[1])
                    if not subtab:
                        subtab = {"P-H3 Image": "p_h3_image", "MiniMax-H3-Image": "official_h3_image"}.get(fields.get("model_family"))
                page.append(dict(id=identifier, studio=owner, studio_subtab=subtab, media=kind, metadata=fields,
                                 favorite=identifier in starred, modified=info.st_mtime))
            return {"items": page, "total": total, "truncated": truncated}
