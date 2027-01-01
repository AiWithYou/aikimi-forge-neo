import os
from typing import Final

from modules import cache, errors, hashes, sd_models, shared
from modules_forge.presets import PresetArch

SD_VERSION: Final[list[str]] = ["Unknown"] + PresetArch.choices()


class NetworkOnDisk:
    @staticmethod
    def prefetch(subsection, keys):
        if not keys:
            return {}
        try:
            entries = cache.cache(subsection).get_many(keys)
        except Exception:
            # Let individual lookups isolate a record that failed to decode.
            return None
        # A known miss is None. Keys omitted from a batch still need a lookup.
        return {key: entries.get(key) for key in keys}

    @staticmethod
    def flush_metadata(pending):
        if not pending:
            return
        try:
            cache.cache("safetensors-metadata").set_many(pending)
        except (TypeError, ValueError, RecursionError):
            # Encoding failed before the first write. Isolate the bad record.
            for key, entry in pending.items():
                try:
                    cache.cache("safetensors-metadata")[key] = entry
                except Exception as e:
                    errors.display(e, f"saving metadata for {key}")
        except Exception as e:
            errors.display(e, "saving LoRA metadata")

    def __init__(
        self, name, filename, *, prefetched_metadata=..., prefetched_sha256_entry=..., pending_metadata_writes=None
    ):
        self.name: str = name
        self.filename: os.PathLike = filename
        self.metadata: dict[str, str] = {}
        self.is_safetensors: bool = filename.lower().endswith(".safetensors")

        def read_metadata():
            return sd_models.read_metadata_from_safetensors(filename)

        # A verified AddNet hit also validates metadata with the same file identity.
        checked_addnet = self._can_share_identity(prefetched_metadata, prefetched_sha256_entry)
        digest = self._read_digest(prefetched_sha256_entry) if checked_addnet else None
        if digest:
            self.metadata = prefetched_metadata["value"]
        elif self.is_safetensors:
            try:
                metadata = cache.cached_data_for_file(
                    "safetensors-metadata",
                    "lora/" + self.name,
                    filename,
                    read_metadata,
                    prefetched_entry=prefetched_metadata,
                    pending_writes=pending_metadata_writes,
                )
                if not self._valid_metadata(metadata):
                    raise ValueError("Invalid LoRA metadata")
                self.metadata = metadata
            except Exception as e:
                errors.display(e, f'reading metadata of "{filename}"')

        self.alias: str = self.metadata.get("ss_output_name", self.name)

        self.hash: bytes = None
        self.shorthash: bytes = None
        if not digest:
            digest = self._read_digest(prefetched_sha256_entry, check_cache=not checked_addnet)
        self.set_hash(digest or "")

    def _valid_metadata(self, value):
        return isinstance(value, dict) and isinstance(value.get("ss_output_name", self.name), str)

    def _can_share_identity(self, metadata, addnet):
        if not self.is_safetensors or not isinstance(metadata, dict) or not isinstance(addnet, dict):
            return False
        shared_id = metadata.get("file_identity")
        return (
            bool(shared_id)
            and shared_id == addnet.get("file_identity")
            and "value" in metadata
            and self._valid_metadata(metadata["value"])
            and not metadata["value"].get("sshs_model_hash")
            and isinstance(addnet.get("sha256"), str)
            and bool(addnet["sha256"])
        )

    def _read_digest(self, prefetched_entry, *, check_cache=True):
        try:
            digest = self.metadata.get("sshs_model_hash")
            if not digest and check_cache:
                key = "lora/" + self.name
                if callable(prefetched_entry):
                    prefetched_entry = prefetched_entry(key)
                digest = hashes.sha256_from_cache(
                    self.filename,
                    key,
                    use_addnet_hash=self.is_safetensors,
                    prefetched_entry=prefetched_entry,
                )
            if digest is not None and not isinstance(digest, str):
                raise ValueError("Invalid LoRA hash")
            return digest
        except (ValueError, TypeError, AttributeError) as e:
            errors.display(e, f'reading cached hash of "{self.filename}"')
            return None

    def set_hash(self, h):
        self.hash = h
        self.shorthash = self.hash[0:12]

        if self.shorthash:
            import networks

            networks.available_network_hash_lookup[self.shorthash] = self

    def read_hash(self):
        if not self.hash:
            self.set_hash(hashes.sha256(self.filename, "lora/" + self.name, use_addnet_hash=self.is_safetensors) or "")

    def read_hash_with_full(self):
        if self.hash:
            return None, None
        digest, version, full_digest = hashes.sha256_with_full(
            self.filename, "lora/" + self.name, use_addnet_hash=self.is_safetensors
        )
        self.set_hash(digest or "")
        return version, full_digest

    def get_alias(self) -> str:
        import networks

        if shared.opts.lora_preferred_name == "Filename" or self.alias.lower() in networks.forbidden_network_aliases:
            return self.name
        else:
            return self.alias


class Network:
    def __init__(self, name, network_on_disk):
        self.name: str = name
        self.network_on_disk: NetworkOnDisk = network_on_disk
        self.te_multiplier: float = 1.0
        self.unet_multiplier: float = 1.0

        self.mtime: float = None
        self.mentioned_name: str = None
