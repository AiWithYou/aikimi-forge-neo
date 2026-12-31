import html
import os

from modules import sd_models, shared, ui_extra_networks
from modules.ui_extra_networks_checkpoints_user_metadata import CheckpointUserMetadataEditor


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
        super().read_user_metadata(item, use_cache=use_cache)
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
                if item is not None and (
                    item.get("_checkpoint_lookup_name") == latest._abspath
                    and item["filename"] == latest.filename
                    and item["name"] == latest.name_for_extra
                    and item.get("_checkpoint_sha256") == latest.sha256
                    and item["shorthash"] == latest.shorthash
                    and item["metadata"] == latest.metadata
                ):
                    yield item
                    break

    def allowed_directories_for_previews(self):
        return [v for v in (*shared.cmd_opts.ckpt_dirs, sd_models.model_path) if os.path.isdir(str(v))]

    def create_user_metadata_editor(self, ui, tabname):
        return CheckpointUserMetadataEditor(ui, tabname, self)
