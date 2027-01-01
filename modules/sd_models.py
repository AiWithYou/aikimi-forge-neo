import gc
import logging
import math
import os.path
import threading

import torch

from backend import memory_management
from backend.args import dynamic_args
from modules import (  # noqa
    cache,
    errors,
    extra_networks,
    hashes,
    modelloader,
    paths,
    processing,
    script_callbacks,
    sd_unet,
    sd_vae,
    shared,
)
from modules.prompt_parser import DictWithShape, SdConditioning  # noqa
from modules.shared import cmd_opts, opts
from modules.timer import Timer

model_dir = "Stable-diffusion"
model_path = os.path.abspath(os.path.join(paths.models_path, model_dir))

checkpoints_list: dict[str, "CheckpointInfo"] = {}
checkpoint_aliases: dict[str, "CheckpointInfo | None"] = {}
_checkpoint_lock = threading.Lock()
# A registration replaces the scanned entry. None requests a new cache lookup.
_pending_registrations: dict[str, "CheckpointInfo | None"] | None = None


class _CheckpointList(dict):
    """Remember hash/name collisions only while that literal filename is still listed."""

    extensions = (".ckpt", ".safetensors", ".gguf")

    @staticmethod
    def checksum_base(name):
        if len(name) in (8, 10, 64) and all(c in "0123456789abcdefABCDEF" for c in name):
            return ""
        if name.endswith("]"):
            base, bracket, tag = name.rpartition(" [")
            if bracket and len(tag) in (9, 11) and all(c in "0123456789abcdefABCDEF" for c in tag[:-1]):
                return base
        return None

    def protect_names(self, aliases, previous, changed):
        if changed is None:
            self.stems = {i.name_for_extra for i in self.values() if self.checksum_base(i.name_for_extra) is not None}
            self.conflicts = self.stems.intersection(getattr(previous, "conflicts", ()))
            if not self.stems:
                return
            # A saved title may predate a move or the first hash in the cache.
            names = {name for i in self.values() for name in (i.name, i.name_for_extra, os.path.basename(i.name))}
            for stem in self.stems:
                if self.checksum_base(stem) in names:
                    aliases[stem] = None
        else:
            self.stems = previous.stems
            self.conflicts = previous.conflicts.copy()
            if not self.stems:
                return

        for info in self.values() if changed is None else (changed,):
            keys = (info.hash, f"{info.name} [{info.hash}]")
            if info.shorthash:
                keys += (info.sha256, info.shorthash, info.title, info.short_title)
            for key in keys:
                if key in self.stems and aliases.get(key) is None:
                    self.conflicts.add(key)
        for key in self.conflicts:
            aliases[key] = None


def _checkpoint_index(infos, *, changed=None, old_ids=()):
    listed, aliases = {}, {}
    if changed is not None:
        retired = set(old_ids).difference(changed.ids)
        if all(checkpoint_aliases.get(alias) is changed for alias in retired):
            aliases = checkpoint_aliases.copy()
            for alias in retired:
                del aliases[alias]
        else:
            # Rebuild to find the remaining owner of a formerly ambiguous alias.
            changed = None
    for info in infos:
        key = info.title if info.title not in listed else info._abspath
        listed[key] = info
        if changed is not None and info is not changed:
            continue
        aliases[info._path_key] = info
        if info.model_name not in info.ids:
            # A flattened name resembling a checksum must not resolve to another model's short title.
            aliases[info.model_name] = None
        for alias in info.ids:
            if aliases.setdefault(alias, info) is not info:
                aliases[alias] = None
    listed = _CheckpointList(listed)
    listed.revision = object()
    listed.protect_names(aliases, checkpoints_list, changed)
    return listed, aliases


class CheckpointInfo:
    @staticmethod
    def cache_key(filename):
        return "checkpoint/" + os.path.normcase(os.path.abspath(filename))

    def __init__(
        self, filename, *, prefetched_metadata=..., prefetched_sha256_entry=..., pending_metadata_writes=None
    ):
        filename = os.path.abspath(filename)
        self.filename = filename
        abs_ckpt_dirs: list[str] = [os.path.abspath(_dir) for _dir in (*cmd_opts.ckpt_dirs, model_path)]

        self.is_safetensors = os.path.splitext(filename)[1].lower() == ".safetensors"

        # Initial fallback to prevent UnboundLocalError if no directory matches
        name: str = filename
        for _dir in abs_ckpt_dirs:
            try:
                relative_name = os.path.relpath(filename, _dir)
            except ValueError:  # A configured root can be on another Windows drive.
                continue
            if relative_name != os.pardir and not relative_name.startswith(os.pardir + os.sep):
                name = relative_name
                break

        name = name.strip("/").strip("\\")

        def read_metadata():
            metadata = read_metadata_from_safetensors(filename)
            metadata.pop("modelspec.thumbnail", None)
            return metadata

        cache_key = self.cache_key(filename)
        self.metadata = {}
        if self.is_safetensors:
            try:
                self.metadata = cache.cached_data_for_file(
                    "safetensors-metadata",
                    cache_key,
                    filename,
                    read_metadata,
                    prefetched_metadata,
                    pending_writes=pending_metadata_writes,
                )
            except Exception as e:
                errors.display(e, f"reading metadata for {filename}")

        self.name = name
        self.name_for_extra = os.path.splitext(os.path.basename(filename))[0]
        self.model_name = os.path.splitext(name.replace("/", "_").replace("\\", "_"))[0]
        self.hash = model_hash(filename)

        self._abspath = filename
        self._path_key = os.path.normcase(filename)
        self._hash_request = self._hash_applied = 0
        self._digest = [None]
        self._selected_version = None
        self._set_hash(hashes.sha256_from_cache(self.filename, cache_key, False, prefetched_sha256_entry))
        self._hash_entry = prefetched_sha256_entry if self.sha256 and prefetched_sha256_entry is not ... else None

    @property
    def sha256(self):
        return self._digest[0]

    def file_version(self):
        from modules.file_identity import cache_file_identity

        return cache_file_identity(self.filename)

    def hash_version(self, digest):
        # A later stat could already refer to another file. Use the stamp from the hash read.
        entry = self._hash_entry or cache.cache("hashes").get(self.cache_key(self.filename))
        if entry and entry.get("sha256") == digest:
            version = entry.get("file_identity")
            if version and len(version) == 7 and version[-1] is not None:
                return version
        return None

    def _set_hash(self, sha256, *, version=None):
        # Unhashed selections share the first result. Never overwrite a known digest.
        if self.sha256 is not None or self._selected_version != version:
            self._digest = [sha256]
        else:
            self._digest[0] = sha256
        self._selected_version = None
        self.shorthash = sha256[:10] if sha256 else None
        suffix = f" [{self.shorthash}]" if self.shorthash else ""
        self.title = self.name + suffix
        self.short_title = self.name_for_extra + suffix
        self.ids = [self._abspath, self.hash, self.name, self.name_for_extra, f"{self.name} [{self.hash}]"]
        if self.model_name != self.name_for_extra:
            # Only legacy and current checksums can impersonate a saved hash title.
            if not _CheckpointList.checksum_base(self.model_name):
                self.ids.append(self.model_name)
        if self.shorthash:
            self.ids.extend((self.shorthash, self.sha256, self.title, self.short_title))

    def register(self):
        global checkpoints_list, checkpoint_aliases
        with _checkpoint_lock:
            if _pending_registrations is not None:
                _pending_registrations[self._path_key] = self
            by_path = {info._path_key: info for info in checkpoints_list.values()}
            by_path[self._path_key] = self
            checkpoints_list, checkpoint_aliases = _checkpoint_index(by_path.values())

    def read_hash(self):
        digest, version = hashes.sha256_with_identity(self.filename, self.cache_key(self.filename))
        if digest is not None and (
            not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdefABCDEF" for c in digest)
        ):
            raise ValueError("Invalid checkpoint SHA-256")
        return digest, version

    def verified_hash(self, request, digest, version):
        current = self.file_version()
        if current == version or (version[-1] is None and current[:6] == version[:6]):
            return request, digest, version
        return None

    def _apply_hash(self, request, digest, version):
        """Under the registry lock, update the original instance and report a visible change."""
        if request < self._hash_applied:
            return False
        self._hash_applied = request
        self._hash_entry = None
        current = checkpoint_aliases.get(self._path_key)
        if _pending_registrations is not None and (current is self or (current and not current.sha256 and digest)):
            # The scan may have read a previous cache entry, even for an identical digest.
            _pending_registrations.setdefault(self._path_key, None)
        if digest == self.sha256:
            return False
        self._set_hash(digest, version=version if version and version[-1] is not None else None)
        return current is self

    def _hash_successor(self, request, digest):
        current = checkpoint_aliases.get(self._path_key)
        if (
            current is not None and current is not self and digest and current.sha256 is None
            and current.hash == self.hash and request == self._hash_request and current._hash_request == 0
        ):
            return current
        return None

    def _verified_hash_entry(self, digest, version):
        # A scan finished before the first digest reached the cache. Update only
        # its still-unhashed entry, never put the old instance back in the list.
        try:
            key = self.cache_key(self.filename)
            entry = cache.cache("hashes").get(key)
            if (
                entry and version and len(version) == 7 and version[-1] is not None
                and entry.get("file_identity") == version and entry.get("sha256") == digest
                and hashes.sha256_from_cache(self.filename, key, False, entry) == digest
                and self.file_version() == version
            ):
                return entry
        except Exception:
            # Failure to refresh a second entry must not fail the completed calculation.
            return None
        return None

    def _inherit_hash(self, request, digest, current, selected_version, entry):
        if not entry or request != self._hash_applied or self._hash_successor(request, digest) is not current:
            return False
        stamp = entry["file_identity"]
        if selected_version not in (None, stamp) or current._selected_version not in (None, stamp):
            return False
        current._hash_entry = entry
        current._set_hash(digest, version=stamp)
        return True

    def calculate_shorthash(self):
        global checkpoints_list, checkpoint_aliases
        with _checkpoint_lock:
            self._hash_request += 1
            request = self._hash_request
        digest, version = self.read_hash()
        with _checkpoint_lock:
            old_ids = self.ids
            if self._apply_hash(request, digest, version):
                checkpoints_list, checkpoint_aliases = _checkpoint_index(
                    checkpoints_list.values(), changed=self, old_ids=old_ids
                )
            current = self._hash_successor(request, digest)
            if current is None:
                return self.shorthash
            selected_version = current._selected_version

        entry = current._verified_hash_entry(digest, version)
        with _checkpoint_lock:
            old_ids = current.ids
            if self._inherit_hash(request, digest, current, selected_version, entry):
                checkpoints_list, checkpoint_aliases = _checkpoint_index(
                    checkpoints_list.values(), changed=current, old_ids=old_ids
                )
            return self.shorthash

    def tile(self, use_short=False):
        aliases = checkpoint_aliases
        if use_short and aliases.get(self.short_title) is self:
            # A bare stem can look exactly like a checksum or a retired title.
            if self.shorthash or _CheckpointList.checksum_base(self.short_title) is None:
                return self.short_title
        if self.shorthash and aliases.get(self.title) is self:
            return self.title
        return self.name if aliases.get(self.name) is self else self.filename

    def infotext_title(self):
        # Never save the absolute path used to disambiguate a dropdown.
        owner = self
        if self.shorthash:
            current = checkpoint_aliases.get(self._path_key)
            if current is not None and current.sha256 == self.sha256:
                owner = current
            if checkpoint_aliases.get(self.short_title) is owner:
                return self.short_title
        elif (
            checkpoint_aliases.get(self.short_title) is self
            and _CheckpointList.checksum_base(self.short_title) is None
            and not self.short_title.lower().endswith(_CheckpointList.extensions)
        ):
            return self.short_title
        basename = os.path.basename(self.filename)
        title = f"{basename} [{self.shorthash}]" if self.shorthash else basename
        return title if get_closet_checkpoint_match(title, from_infotext=True) is owner else self.short_title

    def __str__(self):
        return str(dict(filename=self.filename, hash=self.hash))

    def __repr__(self):
        return str(dict(filename=self.filename, hash=self.hash))


def setup_model():
    os.makedirs(model_path, exist_ok=True)


def checkpoint_tiles(use_short=False):
    with _checkpoint_lock:
        return [info.tile(use_short) for info in checkpoints_list.values()]


def checkpoint_hash_requests():
    requests = {}
    with _checkpoint_lock:
        for info in checkpoints_list.values():
            # An earlier request can still change the digest while this batch is running.
            stable_digest = info.sha256 if info._hash_request == info._hash_applied else None
            info._hash_request += 1
            requests[info] = info._hash_request, stable_digest
    return requests


def apply_checkpoint_hashes(results):
    """Publish a completed batch in the current list order, including verified rescan entries."""
    global checkpoints_list, checkpoint_aliases
    checked = {}
    while True:
        with _checkpoint_lock:
            pending = []
            for info, (request, digest, version) in results.items():
                if info not in checked and (current := info._hash_successor(request, digest)) is not None:
                    pending.append((info, current, current._selected_version, digest, version))
            if not pending:
                changed = False
                applied = 0
                for info, (request, digest, version) in results.items():
                    changed |= info._apply_hash(request, digest, version)
                    if info._hash_applied == request:
                        applied += 1
                        if info in checked:
                            changed |= info._inherit_hash(request, digest, *checked[info])
                if changed:
                    checkpoints_list, checkpoint_aliases = _checkpoint_index(checkpoints_list.values())
                return applied

        # A different path can be rescanned during I/O. Check each path at most once.
        for info, current, selected_version, digest, version in pending:
            checked[info] = current, selected_version, current._verified_hash_entry(digest, version)


def list_models():
    global checkpoints_list, checkpoint_aliases, _pending_registrations
    # Each scan owns its additions until a newer scan supersedes it.
    with _checkpoint_lock:
        _pending_registrations = pending = {}
    try:
        candidates = _scan_checkpoints()
        retries = {}
        while True:
            # Readers can keep iterating the previous dictionaries during file I/O.
            baseline = checkpoints_list
            indexes = _checkpoint_index(candidates.values())
            with _checkpoint_lock:
                if _pending_registrations is not pending:
                    return
                changed = {}
                invalidated = False
                for path, info in pending.copy().items():
                    if info is not None:
                        continue
                    del pending[path]
                    candidate = candidates.get(path)
                    if candidate is None:
                        continue
                    attempts = retries.get(path, 0)
                    if attempts and candidate.sha256 == checkpoint_aliases[path].sha256:
                        continue
                    if attempts >= 2:
                        # Continuous replacements cannot keep the scan alive or publish an unverified digest.
                        candidate._set_hash(None)
                        invalidated = True
                        continue
                    retries[path] = attempts + 1
                    changed[path] = candidate.filename
                if not changed:
                    # A hash published during indexing may collide with a name that remains in this scan.
                    if pending or invalidated or checkpoints_list is not baseline:
                        candidates.update(pending)
                        indexes = _checkpoint_index(candidates.values())
                    checkpoints_list, checkpoint_aliases = indexes
                    return

            # Re-read metadata and the legacy hash together with the new digest.
            keys = {path: CheckpointInfo.cache_key(filename) for path, filename in changed.items()}
            entries = cache.cache("hashes").get_many(keys.values())
            for path, filename in changed.items():
                candidates[path] = CheckpointInfo(filename, prefetched_sha256_entry=entries.get(keys[path]))
    finally:
        with _checkpoint_lock:
            if _pending_registrations is pending:
                _pending_registrations = None


def _scan_checkpoints():
    model_list: set[str] = set()

    for _dir in checkpoint_roots():
        model_list.update(modelloader.load_models(model_path=_dir, ext_filter=[".ckpt", ".safetensors", ".gguf"], ext_blacklist=[".vae.ckpt", ".vae.safetensors"]))
    from modules_forge.local_assets import library, selection

    def add_saved_paths(paths):
        for path in paths:
            if isinstance(path, str) and path in model_list:
                continue
            if os.path.isfile(path):
                model_list.add(path)

    add_saved_paths(library().get("forge_checkpoint", []))
    add_saved_paths(selection("forge").get("checkpoints", {}).values())

    if not model_list:
        return {}

    candidates = {}
    filenames = {
        CheckpointInfo.cache_key(filename): filename for filename in sorted(model_list, key=shared.natural_sort_key)
    }
    metadata_keys = [key for key, path in filenames.items() if os.path.splitext(path)[1].lower() == ".safetensors"]
    try:
        metadata = cache.cache("safetensors-metadata").get_many(metadata_keys) if metadata_keys else {}
    except Exception:
        # Preserve per-file error handling if a metadata record cannot be decoded.
        metadata = None
    sha256_entries = cache.cache("hashes").get_many(filenames)

    pending_metadata_writes = {}
    try:
        for key, filename in filenames.items():
            checkpoint_info = CheckpointInfo(
                filename,
                prefetched_metadata=metadata.get(key) if metadata is not None else ...,
                prefetched_sha256_entry=sha256_entries.get(key),
                pending_metadata_writes=pending_metadata_writes,
            )
            candidates[checkpoint_info._path_key] = checkpoint_info
    finally:
        if pending_metadata_writes:
            try:
                cache.cache("safetensors-metadata").set_many(pending_metadata_writes)
            except (TypeError, ValueError, RecursionError):
                # Encoding failed before the first write. Isolate the bad record.
                for key, entry in pending_metadata_writes.items():
                    try:
                        cache.cache("safetensors-metadata")[key] = entry
                    except Exception as e:
                        errors.display(e, f"saving metadata for {key}")
            except Exception as e:
                errors.display(e, "saving checkpoint metadata")
    return candidates


def checkpoint_roots():
    from modules_forge import model_catalog

    roots = model_catalog.checkpoint_roots("Stable-diffusion", (*cmd_opts.ckpt_dirs, model_path))
    for family in model_catalog.FORGE_FAMILIES:
        roots += model_catalog.checkpoint_roots(family)
    return tuple(dict.fromkeys(roots))


def checkpoint_choices(current=""):
    from modules_forge.model_catalog import choice_labels

    return choice_labels([info.filename for info in checkpoints_list.values()], checkpoint_roots(), current, preserve_absolute=True)


def _strip_checkpoint_checksum(title):
    trimmed = title.rstrip()
    if trimmed.endswith("]"):
        # The first '[' after the previous ']' opens the final non-empty tag.
        start = trimmed.find("[", trimmed.rfind("]", 0, -1) + 1)
        if 0 <= start < len(trimmed) - 2:
            return trimmed[:start].rstrip()
    return title


def match_checkpoint_to_name(name):
    name = name.split(" [")[0]

    for ckptname in checkpoints_list.values():
        title = ckptname.title.split(" [")[0]
        if (name in title) or (title in name):
            return ckptname.short_title if shared.opts.sd_checkpoint_dropdown_use_short else ckptname.name.split(" [")[0]

    return name


class CheckpointSelection:
    """Pin a deferred Hires or Refiner choice before a refresh can change its aliases."""

    def __init__(self, name):
        with _checkpoint_lock:
            info = _match_checkpoint(name, checkpoint_aliases, checkpoints_list)
            if info is None:
                raise ValueError(f'Could not find checkpoint with name "{name}"')
            self.path_key = info._path_key
            self._legacy = info.hash
            self._digest = info._digest
            expected = info.sha256
        self._confirmed = None
        self._resolved = None
        self._legacy_version = None
        self.info = self._bind(info, expected, expected, name)

    @property
    def sha256(self):
        return self._confirmed or self._digest[0]

    def _candidate(self):
        current = checkpoint_aliases.get(self.path_key)
        if not self.sha256 or (current and self.matches(current)):
            return current
        basename = os.path.basename(self.path_key)
        moved = [
            info for info in checkpoints_list.values()
            if info.sha256 == self.sha256 and os.path.basename(info._path_key) == basename
        ]
        if moved:
            return moved[0] if len(moved) == 1 else None
        # A scan can finish just before the old entry learns its first digest.
        if current is not None and current is not self._resolved and not current.sha256:
            return current
        return None

    def _bind(self, info, expected, observed, name=None):
        version = info.file_version()
        if name is not None:
            query = name.rstrip()
            base = _CheckpointList.checksum_base(query)
            if base is not None:
                checksum = (query[len(base) + 2:-1] if base else query).lower()
                if len(checksum) == 8:
                    # A stale registry entry cannot vouch for the bytes at this path.
                    if (
                        checksum != self._legacy or version[-1] is None
                        or model_hash(info.filename) != checksum or info.file_version() != version
                    ):
                        raise ValueError("The selected checkpoint changed before its hash was known.")
                    self._legacy_version = version
                elif not expected or not expected.startswith(checksum):
                    raise ValueError("The selected checkpoint does not match the requested hash.")

        rebind = expected and not observed
        if rebind and (
            version[-1] is None or self._version != version or self._resolved.hash_version(expected) != version
        ):
            raise ValueError("The selected checkpoint changed during refresh.")
        while True:
            with _checkpoint_lock:
                # A scan can publish while we inspect the file. Check the original
                # choice or the uniqueness of the move against that publication.
                latest = _match_checkpoint(name, checkpoint_aliases, checkpoints_list) if name is not None else self._candidate()
                if (
                    latest is None or latest._path_key != info._path_key
                    or (latest._path_key == self.path_key and latest.hash != self._legacy)
                    or (observed and latest.sha256 != observed)
                    or (self.sha256 and latest.sha256 != self.sha256 and not (rebind and not latest.sha256))
                    or (self._resolved is not None and self._resolved._path_key == info._path_key and self._version != version)
                ):
                    raise ValueError("The selected checkpoint changed during refresh.")
                if not expected and version[-1] is None and (latest is not info or self._resolved not in (None, latest)):
                    raise ValueError("The selected checkpoint changed before its hash was known.")
                if expected or not latest.sha256:
                    if rebind:
                        self._confirmed = expected
                    elif not latest.sha256:
                        if latest._selected_version not in (None, version):
                            latest._digest = [None]
                        latest._selected_version = version
                    self._resolved = latest
                    self._digest = latest._digest
                    self._version = version
                    self._revision = checkpoints_list.revision
                    return latest
                # The first digest appeared during selection. Verify it once outside
                # the lock, then accept only this digest when reacquiring the lock.
                observed = latest.sha256
            if latest.hash_version(observed) != version:
                raise ValueError("The selected checkpoint changed before its hash was known.")
            expected = observed

    def verify_switch(self, info) -> str:
        """Verify a fast Refiner switch and return the identifier for generation metadata."""
        # The in-place load bypasses the loader that normally verifies the full digest.
        digest = self.sha256
        if self._version[-1] is None or (digest and info.hash_version(digest) != self._version):
            raise ValueError("The selected checkpoint changed or could not be verified.")
        if not digest and self._legacy_version != self._version and model_hash(info.filename) != info.hash:
            raise ValueError("The selected checkpoint changed before the Refiner switch.")
        self.verify_file(info)
        if digest:
            # A new entry can still be waiting for the digest we just verified.
            if info.sha256 != digest:
                return f"{os.path.basename(info.filename)} [{digest[:10]}]"
            return info.infotext_title()

        # Avoid recording an ambiguous stem, even if one of the files later disappears.
        full = f"{os.path.basename(info.filename)} [{info.hash}]"
        short = f"{info.name_for_extra} [{info.hash}]"
        for title in (full, short, info.hash):
            if get_closet_checkpoint_match(title, from_infotext=True) is info:
                return title
        return full

    def verify_file(self, info):
        if self._resolved is not info or info.file_version() != self._version:
            raise ValueError("The selected checkpoint changed during loading.")

    def confirm_loaded(self, digest):
        with _checkpoint_lock:
            if self.sha256 and self.sha256 != digest:
                raise ValueError("The selected checkpoint changed during loading.")
            self._confirmed = digest

    def is_loaded(self, model):
        # The registry entry can be rehashed in place after the weights were loaded.
        active = model.sd_checkpoint_info
        if active is None or active._path_key != self._resolved._path_key:
            return False
        digest, version = model.loaded_checkpoint
        _, modified, size, _, inode, _, changed = self._version
        return version == (size, modified, changed, inode) and (not self.sha256 or digest == self.sha256)

    def matches(self, info):
        return info._path_key == self.path_key and (not self.sha256 or info.sha256 == self.sha256)

    def current(self):
        with _checkpoint_lock:
            current = self._resolved
            # A first digest can appear in place, without replacing the list.
            unchanged = current._digest is self._digest and (
                not self._confirmed or not current.sha256 or current.sha256 == self._confirmed
            )
            if (
                unchanged and (current._path_key == self.path_key or self._revision is checkpoints_list.revision)
                and checkpoint_aliases.get(current._path_key) is current
            ):
                return current
            current = self._candidate()
            if current is None:
                raise ValueError(f"The selected checkpoint changed or is no longer available: {self.info.name}")
            if current is self._resolved and unchanged:
                self._revision = checkpoints_list.revision
                return current
            expected, observed = self.sha256, current.sha256
        return self._bind(current, expected, observed)


def get_closet_checkpoint_match(search_string, *, from_infotext=False):
    with _checkpoint_lock:
        aliases, listed = checkpoint_aliases, checkpoints_list
    return _match_checkpoint(search_string, aliases, listed, from_infotext)


def _match_checkpoint(search_string, aliases, listed, from_infotext=False):
    if not search_string:
        return None
    if from_infotext:
        # A pasted name has no directory context. A new file at the root must
        # not take precedence over the earlier file in a subdirectory.
        name = _CheckpointList.checksum_base(search_string)
        info = aliases.get(search_string)
        if info is None and search_string in aliases:
            return None
        if name is None:
            if info is not None and search_string == info.model_name and search_string != info.name_for_extra:
                return None
            if os.path.basename(search_string) == search_string and search_string.lower().endswith(_CheckpointList.extensions):
                files = [i for i in listed.values() if os.path.basename(i.filename) == search_string]
                if len(files) == 1 and aliases.get(search_string, files[0]) is files[0]:
                    return files[0]
                return None
            return info
        if not name:
            return info if info and search_string in (info.hash, info.shorthash, info.sha256) else None
        if info and info.shorthash and search_string in (info.title, info.short_title):
            return info
    elif search_string in aliases:
        return aliases[search_string]
    if os.path.isabs(search_string):
        return aliases.get(os.path.normcase(os.path.abspath(search_string)))

    # Do not interpret an unknown or retired checksum as part of another filename.
    query = search_string.rstrip()
    checksum_base = _CheckpointList.checksum_base(query)
    if checksum_base == "":
        return None
    name = _strip_checkpoint_checksum(search_string)
    if name != search_string and checksum_base is None:
        # A literal version label such as "[v1]" can be part of a longer filename.
        literal = [info for info in listed.values() if query in info.name]
        if literal:
            return literal[0] if len(literal) == 1 else None
    if not name:
        return None
    if name != search_string:
        # A move can invalidate the path-based cache. Match the full filename
        # and the recorded checksum before considering a unique old name.
        suffix = query[len(name):]
        if checksum_base:
            # The relative directory can change. A real checksum must still
            # refer to the same filename and may never contradict a known SHA.
            filename = os.path.basename(name)
            matches = [
                info for info in listed.values()
                if filename in (os.path.basename(info.filename), info.name_for_extra) and info.name + suffix in info.ids
            ]
            if matches or from_infotext:
                return matches[0] if len(matches) == 1 else None
        candidates = [
            info for info in listed.values()
            if info.name == name or info.name.endswith(os.sep + name) or info.name_for_extra == name
        ]
        if len(candidates) != 1:
            return None
        if checksum_base and len(suffix) == len(" [0123456789]") and candidates[0].shorthash:
            return None
        return candidates[0]

    # Hashes change the title length. They cannot disambiguate a bare filename.
    suffix = os.sep + name
    namesakes = [info for info in listed.values() if info.name.endswith(suffix)]
    if namesakes:
        return namesakes[0] if len(namesakes) == 1 else None
    return min((info for info in listed.values() if name in info.title), key=lambda x: len(x.title), default=None)


def model_hash(filename):
    """old hash that only looks at a small part of the file and is prone to collisions"""

    try:
        with open(filename, "rb") as file:
            import hashlib

            m = hashlib.sha256()

            file.seek(0x100000)
            m.update(file.read(0x10000))
            return m.hexdigest()[0:8]
    except FileNotFoundError:
        return "NOFILE"


def select_checkpoint():
    """Raises `FileNotFoundError` if no checkpoints are found."""
    model_checkpoint = shared.opts.sd_model_checkpoint

    aliases = checkpoint_aliases
    checkpoint_info = aliases.get(model_checkpoint)
    if checkpoint_info is None and model_checkpoint and os.path.isabs(model_checkpoint):
        checkpoint_info = aliases.get(os.path.normcase(os.path.abspath(model_checkpoint)))
    if checkpoint_info is not None:
        if not os.path.isfile(checkpoint_info.filename):
            raise FileNotFoundError(f"The selected checkpoint is not available: {checkpoint_info.filename}")
        return checkpoint_info

    if model_checkpoint:
        raise FileNotFoundError(f"The selected checkpoint is not available: {model_checkpoint}")

    return next(iter(checkpoints_list.values()), None)


def read_metadata_from_safetensors(filename):
    import json

    with open(filename, mode="rb") as file:
        metadata_len = file.read(8)
        metadata_len = int.from_bytes(metadata_len, "little")
        json_start = file.read(2)

        assert metadata_len > 2 and json_start in (b'{"', b"{'"), f"{filename} is not a safetensors file"

        res = {}

        try:
            json_data = json_start + file.read(metadata_len - 2)
            json_obj = json.loads(json_data)
            for k, v in json_obj.get("__metadata__", {}).items():
                res[k] = v
                if isinstance(v, str) and v[0:1] == "{":
                    try:
                        res[k] = json.loads(v)
                    except Exception:
                        pass
        except Exception:
            errors.report(f"Error reading metadata from file: {filename}", exc_info=True)

        return res


class FakeInitialModel:
    """a dummy class for compatibility when no model is loaded yet"""

    @property
    def first_stage_model(self):
        return None

    @property
    def cond_stage_model(self):
        return None

    def get_prompt_lengths_on_ui(self, prompt):
        r = len(prompt.strip("!?,. ").replace(" ", ",").replace(".", ",").replace("!", ",").replace("?", ",").split(","))
        return r, math.ceil(max(r, 1) / 75) * 75


class SdModelData:
    def __init__(self):
        self.sd_model = FakeInitialModel()
        self.forge_loading_parameters = {}
        self.forge_hash = ""
        self.forge_loading = False
        self.last_load_seconds = None
        self.last_load_error = None

    def get_sd_model(self):
        return self.sd_model

    def set_sd_model(self, v):
        self.sd_model = v


model_data = SdModelData()


def _release_checkpoint(replacement=None):
    # Collect discarded weights before offloading models that still have owners.
    model_data.sd_model = replacement
    model_data.forge_hash = ""
    gc.collect()
    memory_management.unload_all_models()
    memory_management.soft_empty_cache()


def unload_model_weights(*args, **kwargs):
    modelloader.unload_postprocessing_models()
    _release_checkpoint(FakeInitialModel())


def list_loaded_weights():
    if len(memory_management.current_loaded_models) == 0:
        return

    from rich.console import Console
    from rich.table import Table

    table = Table(title="Currently Loaded Weights")
    table.add_column("Model", justify="left")
    table.add_column("VRAM", justify="right")
    table.add_column("Device", justify="right")

    for mdl in memory_management.current_loaded_models:
        table.add_row(
            str(mdl.model.model.__class__.__name__),
            f"{int(mdl.model_loaded_memory() / 2 ** 20)} (MB)" if mdl.model_loaded_memory() > 0 else "n.a.",
            str(mdl.device),
        )

    print("")
    console = Console()
    console.print(table)


def apply_token_merging(sd_model, token_merging_ratio):
    if token_merging_ratio > 0.0:
        from backend.misc.tomesd import TomePatcher

        sd_model.forge_objects.unet = TomePatcher.patch(model=sd_model.forge_objects.unet, ratio=token_merging_ratio)
        print(f"token_merging_ratio = {token_merging_ratio}")

    if opts.scaling_factor > 1.0 and sd_model.model_config.model_type.name == "EPS":
        from backend.misc.eps import EpsilonScaling

        sd_model.forge_objects.unet = EpsilonScaling.patch(model=sd_model.forge_objects.unet, scaling_factor=opts.scaling_factor)
        print(f"eps_scaling_factor = {opts.scaling_factor}")


def loading_file_identity(parameters):
    from pathlib import Path

    from modules_forge.local_assets import file_identity, file_version

    files = [parameters["checkpoint_info"].filename, *parameters.get("additional_modules", [])]
    result = []
    for filename in files:
        path = Path(filename).resolve()
        version = file_version(path)
        # Volumes without a reliable change counter require content verification.
        if version[2] is None:
            version += (file_identity(path)["sha256"],)
        result.append((str(path), version))
    return result


@torch.inference_mode()
def forge_model_reload(*, selection=None, additional_modules=None):
    model_data.forge_loading = True
    try:
        try:
            checkpoint_info = selection.current() if selection else select_checkpoint()
            if checkpoint_info is None:
                raise ValueError("Failed to find available model...")
            configured = None
            if selection is not None or additional_modules is not None:
                from modules_forge.main_entry import model_loading_parameters

                parameters = model_loading_parameters(checkpoint_info, additional_modules)
            else:
                if not {"additional_modules", "unet_storage_dtype"} <= model_data.forge_loading_parameters.keys():
                    from modules_forge.main_entry import refresh_model_loading_parameters

                    refresh_model_loading_parameters()
                configured = model_data.forge_loading_parameters
                parameters = dict(configured, checkpoint_info=checkpoint_info)
                parameters["additional_modules"] = list(parameters["additional_modules"])
            parameters["file_identity"] = loading_file_identity(parameters)
            if selection is not None:
                selection.verify_file(checkpoint_info)
            if configured is not None:
                configured.update(parameters)
        except Exception:
            if selection is None and additional_modules is None:
                model_data.forge_loading_parameters = {}
                model_data.forge_hash = ""
            raise
        current_hash = str(parameters)
        dynamic_args.online_lora = parameters.get("online_lora", False)

        if model_data.forge_hash == current_hash and (selection is None or selection.is_loaded(model_data.sd_model)):
            if selection is not None:
                selection.confirm_loaded(model_data.sd_model.loaded_checkpoint[0])
            return model_data.sd_model, False

        model_data.last_load_seconds = None
        model_data.last_load_error = None
        return _forge_model_reload(current_hash, parameters, selection)
    except Exception as exc:
        model_data.last_load_error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        model_data.forge_loading = False


def _forge_model_reload(current_hash, parameters, selection):
    logging.getLogger("ui_models").info("Loading model %s", os.path.basename(parameters["checkpoint_info"].filename))

    timer = Timer()

    _last_frame: torch.Tensor = None
    # maintain the end_image so that FirstLastFrame is not broken
    # when reloading Wan 2.2 models via Refiner

    if model_data.sd_model is not None:
        if getattr(model_data.sd_model, "end_image", None) is not None:
            _last_frame = model_data.sd_model.end_image.clone()

        _release_checkpoint()

    timer.record("unload existing model")

    checkpoint_info = parameters["checkpoint_info"]
    state_dict = checkpoint_info.filename
    additional_state_dicts = parameters["additional_modules"]

    dynamic_args.forge_unet_storage_dtype = parameters["unet_storage_dtype"]
    dynamic_args.embedding_dir = cmd_opts.embeddings_dir

    try:
        from backend.loader import forge_loader

        if selection is not None:
            # Unloading can yield to a rescan. Never read another file under the old cache key.
            if selection.current()._path_key != checkpoint_info._path_key or loading_file_identity(parameters) != parameters["file_identity"]:
                raise ValueError("The selected checkpoint changed during loading.")

        def verify_files():
            from modules_forge.local_assets import file_version

            # Even on volumes without ChangeTime, avoid another full read of every weight.
            for filename, (_, expected) in zip((state_dict, *additional_state_dicts), parameters["file_identity"], strict=True):
                if file_version(filename) != expected[:4]:
                    raise ValueError("The selected checkpoint or one of its modules changed during loading.")

        sd_model = forge_loader(state_dict, additional_state_dicts=additional_state_dicts)
        timer.record("forge model load")
        verify_files()
        checkpoint_info.calculate_shorthash()
        digest = checkpoint_info.sha256
        verify_files()
        if selection is not None:
            selection.confirm_loaded(digest)
        sd_model.loaded_checkpoint = (digest, parameters["file_identity"][0][1][:4])
        sd_model.sd_model_hash = digest[:10] if digest else None
        timer.record("calculate hash")
    except Exception:
        model_data.sd_model = FakeInitialModel()
        model_data.forge_hash = ""
        raise
    finally:
        memory_management.soft_empty_cache()

    sd_model.extra_generation_params = {}
    sd_model.comments = []
    sd_model.sd_checkpoint_info = checkpoint_info
    sd_model.filename = checkpoint_info.filename

    if _last_frame is not None:
        setattr(sd_model, "end_image", _last_frame)

    shared.opts.data["sd_checkpoint_hash"] = digest
    model_data.set_sd_model(sd_model)

    processing.opt_f = sd_model.forge_objects.vae.upscale_ratio if isinstance(sd_model.forge_objects.vae.upscale_ratio, int) else 8
    script_callbacks.model_loaded_callback(sd_model)
    timer.record("scripts callbacks")

    print(f"Model loaded in {timer.summary()}.")

    model_data.forge_hash = current_hash
    model_data.last_load_seconds = timer.total
    return sd_model, True
