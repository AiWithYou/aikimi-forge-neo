import html
import os

from modules import sd_models, shared, ui_extra_networks
from modules import ui_extra_networks_checkpoints_user_metadata as checkpoint_metadata


class ExtraNetworksPageCheckpoints(ui_extra_networks.ExtraNetworksPage):
    def __init__(self):
        super().__init__("Checkpoints")

        self.allow_prompt = False

    def refresh(self):
        shared.refresh_checkpoints()

    def _checkpoint_onclick(self, name, user_metadata):
        preferred_modules = user_metadata.get("vae_te") or None
        return html.escape(
            f"return selectCheckpoint({ui_extra_networks.quote_js(name)}, {ui_extra_networks.quote_js(preferred_modules)})"
        )

    def read_user_metadata(self, item, use_cache=True):
        if use_cache:
            super().read_user_metadata(item)
        else:
            metadata = checkpoint_metadata.read_checkpoint_metadata(item["filename"])
            previous = item.get("user_metadata") or {}
            if "description" in previous and "description" not in metadata:
                item["description"] = self.find_description(os.path.splitext(item["filename"])[0])
            if "vae_te" in previous or "vae" in previous:
                item.pop("vae", None)
            if "sd_version_str" in previous:
                item.pop("sd_version_str", None)
            self._apply_user_metadata(item, metadata)
        lookup_name = item.get("_checkpoint_lookup_name", item["name"])
        item["onclick"] = self._checkpoint_onclick(lookup_name, item["user_metadata"])

    def create_item(self, name, index=None, enable_filter=True, possible_directories=None):
        # A single-card refresh receives the displayed stem, which may also be another model's alias.
        if not enable_filter and (listed := self.items.get(name)) is not None:
            name = listed.get("_checkpoint_lookup_name", name)
        checkpoint = sd_models.checkpoint_aliases.get(name)
        if checkpoint is None:
            return

        path = os.path.splitext(checkpoint.filename)[0]
        digest = checkpoint.sha256
        search_terms = [self.search_terms_from_path(checkpoint.filename, possible_directories=possible_directories)]
        if digest:
            search_terms.append(digest)

        item = {
            "_checkpoint_lookup_name": checkpoint._abspath,
            "_checkpoint_sha256": digest,
            "name": checkpoint.name_for_extra,
            "filename": checkpoint.filename,
            "shorthash": checkpoint.shorthash,
            "preview": self.find_preview(path),
            "description": self.find_description(path),
            "search_terms": search_terms,
            "local_preview": f"{path}.{shared.opts.samples_format}",
            "metadata": checkpoint.metadata,
            "sort_keys": {"default": index, **self.get_sort_keys(checkpoint.filename)},
        }
        self.read_user_metadata(item, use_cache=enable_filter)
        return item

    _builtin_create_item = create_item

    @staticmethod
    def _matches(item, checkpoint):
        return (
            item.get("_checkpoint_lookup_name") == checkpoint._abspath
            and item["filename"] == checkpoint.filename
            and item["name"] == checkpoint.name_for_extra
            and item.get("_checkpoint_sha256") == checkpoint.sha256
            and item["shorthash"] == checkpoint.shorthash
            and item["metadata"] == checkpoint.metadata
        )

    @staticmethod
    def _model_version(path):
        if os.name != "nt":
            from modules.file_identity import cache_file_identity

            return cache_file_identity(path, require_regular=True)

        # One handle supplies both the file ID and ChangeTime, even if mtime is restored.
        import stat

        from modules_forge.file_stamp import file_stamp

        with open(path, "rb") as file:
            info, changed = file_stamp(file.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise OSError("Expected a regular checkpoint file.")
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, changed

    def _refresh_checkpoint_card(self, tabname, name):
        from contextlib import ExitStack

        items = self.items
        aliases = sd_models.checkpoint_aliases
        listed = items.get(name)
        if listed is None:
            # A registered title may identify a displayed card, never a second row.
            requested = aliases.get(name)
            if requested is None or requested.title != name:
                return
            name = requested.name_for_extra
            listed = items.get(name)
            if not listed or listed.get("_checkpoint_lookup_name") != requested._abspath:
                return

        path = listed.get("_checkpoint_lookup_name")
        checkpoint = aliases.get(path)
        if (
            checkpoint is None or checkpoint.name_for_extra != name or listed["name"] != name
            or checkpoint._abspath != path or listed["filename"] != path
        ):
            return
        # A later GET for this row wins even if the earlier render finishes first.
        with sd_models._checkpoint_lock:
            if self.items is not items or items.get(name) is not listed or listed.get("_checkpoint_previews"):
                return
            request = listed["_checkpoint_get"] = object()
            edit = listed.get("_checkpoint_edit")
        stamp = self._model_version(path)
        index = listed["sort_keys"]["default"]
        create = self.create_item
        if create == self._builtin_create_item:
            directories = self.allowed_directories_for_previews()
            version = checkpoint_metadata.metadata_version(path)
            item = create(path, index, enable_filter=False, possible_directories=directories)
        else:
            # An extension may return a cached item. Refresh a copy after the hook has finished.
            directories = None
            item = create(path, enable_filter=False)
            if not item or not self._matches(item, checkpoint):
                return
            item = item.copy()
            item["sort_keys"] = dict(item["sort_keys"], default=index)
            version = checkpoint_metadata.metadata_version(path)
            self.read_user_metadata(item, use_cache=False)
        if not item:
            return
        card = self.create_item_html(tabname, item, self.card_tpl, allowed_directories=directories)
        if not card or not self._matches(item, checkpoint) or stamp[-1] is None:
            return

        # Never carry a file check across a lock wait. Drop both locks before rechecking.
        for attempt in range(2):
            if self._model_version(path) != stamp or checkpoint_metadata.metadata_version(path) != version:
                return
            with ExitStack() as held:
                for lock in (checkpoint_metadata._save_lock, sd_models._checkpoint_lock):
                    if not lock.acquire(blocking=False):
                        break
                    held.callback(lock.release)
                else:
                    if (
                        aliases is not sd_models.checkpoint_aliases or aliases.get(path) is not checkpoint
                        or self.items is not items or items.get(name) is not listed
                        or listed.get("_checkpoint_lookup_name") != path or listed["filename"] != path
                        or listed.get("_checkpoint_edit") is not edit or listed.get("_checkpoint_get") is not request
                    ):
                        return
                    items[name] = item
                    return card
            if not attempt:
                with lock:
                    pass

    def list_items(self):
        checkpoints = sd_models.checkpoints_list
        possible_directories = self.allowed_directories_for_previews()
        for index, checkpoint in enumerate(checkpoints.values()):
            # Keep the extension hook's title argument when unambiguous. If a
            # refresh changes this item during preview lookup, retry it once.
            for _ in range(2):
                aliases = sd_models.checkpoint_aliases
                current = aliases.get(checkpoint._path_key)
                if current is None:
                    break
                name = current.title if aliases.get(current.title) is current else current._abspath
                item = self.create_item(name, index, possible_directories=possible_directories)
                aliases = sd_models.checkpoint_aliases
                latest = aliases.get(checkpoint._path_key)
                if latest is None or (item is None and latest is current and aliases.get(name) is current):
                    break
                # Check the entry actually used by the hook. An equivalent rescan is harmless.
                if item is not None and self._matches(item, latest):
                    yield item
                    break

    def allowed_directories_for_previews(self):
        return [v for v in (*shared.cmd_opts.ckpt_dirs, sd_models.model_path) if os.path.isdir(str(v))]

    def create_user_metadata_editor(self, ui, tabname):
        return checkpoint_metadata.CheckpointUserMetadataEditor(ui, tabname, self)
