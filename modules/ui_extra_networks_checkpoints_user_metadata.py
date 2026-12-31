import os.path
import uuid

import gradio as gr

from modules import ui_extra_networks_user_metadata
from modules.ui_components import ToolButton
from modules_forge import main_entry, presets

refresh_symbol = '\U0001f504'  # 🔄


def _module_choices(modules):
    choices = sorted(((label, key) for key, (label, _) in modules.items()), key=lambda item: item[0].casefold())
    return [("Built in", "Built in"), *choices]


def _module_update(values):
    if isinstance(values, str):
        values = [values]
    modules, selected, missing = main_entry.checkpoint_module_snapshot(values or ())
    choices = _module_choices(modules)
    choices.extend((label, key) for key, label in missing.items())
    return gr.update(choices=choices, value=selected if values is not None else None)


def _refresh_modules(generation):
    main_entry.refresh_module_registry()
    modules, _, _ = main_entry.checkpoint_module_snapshot()
    return {"generation": generation, "choices": _module_choices(modules)}


def _selected_paths(values):
    if isinstance(values, str):
        values = [values]
    if values is not None and (not isinstance(values, list) or not all(isinstance(key, str) for key in values)):
        raise gr.Error("Invalid module selection.")
    if not values or values == ["Built in"]:
        return values
    if "Built in" in values:
        raise gr.Error("Select Built in alone or remove it before choosing additional modules.")
    modules, _, _ = main_entry.checkpoint_module_snapshot()
    if any(key not in modules or not os.path.isfile(modules[key][1]) for key in dict.fromkeys(values)):
        raise gr.Error("A selected VAE or text encoder is unavailable. Refresh the list and reselect it.")
    return sorted({modules[key][1] for key in values}, key=os.path.normcase)


class CheckpointUserMetadataEditor(ui_extra_networks_user_metadata.UserMetadataEditor):
    def __init__(self, ui, tabname, page):
        super().__init__(ui, tabname, page)

        self.select_vae = None
        self.sd_version = 'Unknown'

    def save_user_metadata(self, name, desc, notes, vae, sd_version):
        if not all(isinstance(value, str) for value in (name, desc, notes)) or sd_version not in ("Unknown", *presets.PresetArch.choices()):
            raise gr.Error("Invalid checkpoint metadata.")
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
            uuid.uuid4().hex,
        ]

    def create_editor(self):
        self.create_default_editor_elems()
        self.edit_generation = gr.Textbox(visible=False)
        self.refresh_result = gr.JSON(visible=False)
        self.edit_generation.do_not_save_to_config = self.refresh_result.do_not_save_to_config = True

        self.sd_version = gr.Radio(["Unknown", *presets.PresetArch.choices()], value='Unknown', label='Base model', interactive=True)

        with gr.Row():
            self.select_vae = gr.Dropdown(choices=[], value=None, label="Preferred VAE / Text encoder(s)", elem_id="checpoint_edit_user_metadata_preferred_vae", multiselect=True)
            self.select_vae.do_not_save_to_config = True
            self.refresh = ToolButton(refresh_symbol)

            scan = self.refresh.click(fn=_refresh_modules, inputs=[self.edit_generation], outputs=[self.refresh_result], show_progress="hidden")
            # Merge with live browser selections only when the response reaches the same opening.
            scan.success(
                fn=None,
                js="checkpointModuleChoices",
                inputs=[self.refresh_result, self.edit_generation, self.select_vae],
                outputs=[self.select_vae],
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
            self.edit_generation,
        ]

        edit = self.button_edit.click(
            fn=self.put_values_into_components,
            inputs=[self.edit_name_input],
            outputs=viewed_components,
        )
        edit.then(fn=lambda: gr.update(visible=True), inputs=[], outputs=[self.box])

        edited_components = [
            self.edit_description,
            self.edit_notes,
            self.select_vae,
            self.sd_version,
        ]

        # The client can show newly scanned IDs before Gradio knows them. Validate against the live registry on save.
        self.setup_save_handler(self.button_save, self.save_user_metadata, edited_components, close_on_success_only=True, preprocess=False)
