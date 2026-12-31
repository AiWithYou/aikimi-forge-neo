import html
import os
from contextvars import ContextVar

from modules import sd_models, shared, ui_extra_networks
from modules.ui_extra_networks_checkpoints_user_metadata import CheckpointUserMetadataEditor


class ExtraNetworksPageCheckpoints(ui_extra_networks.ExtraNetworksPage):
    def __init__(self):
        super().__init__("Checkpoints")

        self.allow_prompt = False
        self._listed_checkpoint = ContextVar("listed_checkpoint", default=None)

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
        entry = self._listed_checkpoint.get()
        checkpoint = entry[1] if entry is not None and entry[0] == name else sd_models.checkpoint_aliases.get(name)
        if checkpoint is None:
            return

        path = os.path.splitext(checkpoint.filename)[0]
        search_terms = [self.search_terms_from_path(checkpoint.filename, possible_directories=possible_directories)]
        if checkpoint.sha256:
            search_terms.append(checkpoint.sha256)

        item = {
            "_checkpoint_lookup_name": name,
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
        for index, (name, checkpoint) in enumerate(checkpoints.items()):
            title = getattr(checkpoint, "title", name)
            if name != title and name != os.path.abspath(checkpoint.filename):
                name = title
            # Keep the extension hook's signature and bind only this call to the captured entry.
            token = self._listed_checkpoint.set((name, checkpoint))
            try:
                item = self.create_item(name, index, possible_directories=possible_directories)
            finally:
                self._listed_checkpoint.reset(token)
            if item is not None:
                yield item

    def allowed_directories_for_previews(self):
        return [v for v in (*shared.cmd_opts.ckpt_dirs, sd_models.model_path) if os.path.isdir(str(v))]

    def create_user_metadata_editor(self, ui, tabname):
        return CheckpointUserMetadataEditor(ui, tabname, self)
