import os.path

import gradio as gr

from modules import ui_extra_networks_user_metadata
from modules.ui_components import ToolButton
from modules_forge import main_entry, presets

refresh_symbol = '\U0001f504'  # 🔄


def _module_update(values, *, refresh=False):
    if isinstance(values, str):
        values = [values]
    if refresh:
        modules, _, missing = main_entry.checkpoint_module_snapshot()
        # Keep unavailable selections removable even if a different tab refreshed the registry first.
        for index, key in enumerate(values or (), start=1):
            if key != "Built in" and key not in modules:
                missing[key] = f"Module {index} (missing; reselect)"
    else:
        modules, saved, missing = main_entry.checkpoint_module_snapshot(values or ())
        if values is not None:
            values = saved

    choices = sorted(((label, key) for key, (label, _) in modules.items()), key=lambda item: item[0].casefold())
    choices.extend((label, key) for key, label in missing.items())
    # A refresh must not overwrite a selection changed while the scan was in flight.
    if refresh:
        return gr.update(choices=["Built in", *choices])
    return gr.update(choices=["Built in", *choices], value=values)


def _selected_paths(values):
    if isinstance(values, str):
        values = [values]
    if not values or values == ["Built in"]:
        return values
    if "Built in" in values:
        raise gr.Error("Select Built in alone or remove it before choosing additional modules.")
    modules, _, _ = main_entry.checkpoint_module_snapshot()
    if any(key not in modules for key in values):
        raise gr.Error("A selected VAE or text encoder is unavailable. Refresh the list and reselect it.")
    return sorted({modules[key][1] for key in values}, key=os.path.normcase)


class CheckpointUserMetadataEditor(ui_extra_networks_user_metadata.UserMetadataEditor):
    def __init__(self, ui, tabname, page):
        super().__init__(ui, tabname, page)

        self.select_vae = None
        self.sd_version = 'Unknown'

    def save_user_metadata(self, name, desc, notes, vae, sd_version):
        paths = _selected_paths(vae)
        user_metadata = self.get_user_metadata(name)
        updated = dict(user_metadata, description=desc, notes=notes, vae_te=paths, sd_arch=sd_version)
        self.write_user_metadata(name, updated)
        user_metadata.update(updated)

    def put_values_into_components(self, name):
        user_metadata = self.get_user_metadata(name)
        values = super().put_values_into_components(name)

        vae = user_metadata.get('vae_te', None)
        if vae is None:     # fallback to old type
            vae = user_metadata.get('vae', None)
        vae = _module_update(vae)

        version = user_metadata.get("sd_arch", "Unknown")

        return [
            *values[0:5],
            vae,
            version,
        ]

    def create_editor(self):
        def refresh_modules(selected):
            return _module_update(selected, refresh=True)

        self.create_default_editor_elems()

        self.sd_version = gr.Radio(["Unknown", *presets.PresetArch.choices()], value='Unknown', label='Base model', interactive=True)

        with gr.Row():
            self.select_vae = gr.Dropdown(choices=[], value=None, label="Preferred VAE / Text encoder(s)", elem_id="checpoint_edit_user_metadata_preferred_vae", multiselect=True)
            self.select_vae.do_not_save_to_config = True
            self.refresh = ToolButton(refresh_symbol)

            scan = self.refresh.click(fn=main_entry.refresh_module_registry, inputs=[], outputs=[], show_progress="hidden")
            # Read the current IDs after scanning. A removed ID must still be shown for reselection.
            choices = scan.success(
                fn=refresh_modules, inputs=self.select_vae, outputs=self.select_vae, preprocess=False, show_progress="hidden"
            )

        self.edit_notes = gr.TextArea(label='Notes', lines=4)

        self.create_default_buttons()

        viewed_components = [
            self.edit_name,
            self.edit_description,
            self.html_filedata,
            self.html_preview,
            self.edit_notes,
            self.select_vae,
            self.sd_version,
        ]

        edit = self.button_edit.click(
            fn=self.put_values_into_components,
            inputs=[self.edit_name_input],
            outputs=viewed_components,
            cancels=[scan, choices],
        )
        edit.then(fn=lambda: gr.update(visible=True), inputs=[], outputs=[self.box])

        edited_components = [
            self.edit_description,
            self.edit_notes,
            self.select_vae,
            self.sd_version,
        ]

        self.setup_save_handler(self.button_save, self.save_user_metadata, edited_components, close_on_success_only=True)
