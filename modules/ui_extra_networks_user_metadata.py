import datetime
import html
import json
import os.path

import gradio as gr

from modules import errors, images, infotext_utils, sysinfo, ui_extra_networks


class UserMetadataEditor:

    def __init__(self, ui, tabname, page):
        self.ui = ui
        self.tabname = tabname
        self.page = page
        self.id_part = f"{self.tabname}_{self.page.extra_networks_tabname}_edit_user_metadata"

        self.box = None

        self.edit_name_input = None
        self.button_edit = None

        self.edit_name = None
        self.edit_description = None
        self.edit_notes = None
        self.html_filedata = None
        self.html_preview = None
        self.html_status = None

        self.button_cancel = None
        self.button_replace_preview = None
        self.button_save = None

    def get_user_metadata(self, name, *, item=None):
        if item is None:
            item = self.page.items.get(name, {})

        user_metadata = item.get("user_metadata", None)
        if not user_metadata:
            user_metadata = {"description": item.get("description", "")}
            item["user_metadata"] = user_metadata

        return user_metadata

    def create_extra_default_items_in_left_column(self):
        pass

    def create_default_editor_elems(self):
        with gr.Row():
            with gr.Column(scale=2):
                self.edit_name = gr.HTML(elem_classes="extra-network-name")
                self.edit_description = gr.Textbox(label="Description", lines=4)
                self.html_filedata = gr.HTML()

                self.create_extra_default_items_in_left_column()

            with gr.Column(scale=1, min_width=0):
                self.html_preview = gr.HTML()

    def create_default_buttons(self):

        with gr.Row(elem_classes="edit-user-metadata-buttons"):
            self.button_cancel = gr.Button("Cancel")
            self.button_replace_preview = gr.Button("Replace preview", variant="primary")
            self.button_save = gr.Button("Save", variant="primary")

        self.html_status = gr.HTML(elem_classes="edit-user-metadata-status")

        self.button_cancel.click(fn=None, _js="closePopup")

    def get_card_html(self, name, *, item=None):
        if item is None:
            item = self.page.items.get(name, {})

        preview_url = item.get("preview", None)

        if not preview_url:
            filename, _ = os.path.splitext(item["filename"])
            preview_url = self.page.find_preview(filename)
            item["preview"] = preview_url

        preview = ""

        if preview_url:
            _, preview_format = os.path.splitext(preview_url.rsplit("&mtime=", 1)[0])
            if preview_format.lower() in (".mp4", ".webm"):
                preview = f'<video src="{html.escape(preview_url)}" class="preview" autoplay loop muted playsinline></video>'
            else:
                preview = f'<img src="{html.escape(preview_url)}" class="preview">'

        return f'<div class="card standalone-card-preview">{preview}</div>'

    def relative_path(self, path):
        for parent_path in self.page.allowed_directories_for_previews():
            if ui_extra_networks.path_is_parent(parent_path, path):
                return os.path.relpath(path, parent_path)

        return os.path.basename(path)

    def get_metadata_table(self, name, *, item=None):
        if item is None:
            item = self.page.items.get(name, {})
        try:
            filename = item["filename"]
            shorthash = item.get("shorthash", None)

            stats = os.stat(filename)
            params = [
                ("Filename: ", html.escape(self.relative_path(filename))),
                ("File size: ", sysinfo.pretty_bytes(stats.st_size)),
                ("Hash: ", shorthash),
                ("Modified: ", datetime.datetime.fromtimestamp(stats.st_mtime).strftime("%Y-%m-%d %H:%M")),
            ]

            return params
        except Exception as e:
            errors.display(e, f"reading info for {name}")
            return []

    def put_values_into_components(self, name, *, item=None):
        # Existing extension overrides take only the name.
        source = {} if item is None else {"item": item}
        user_metadata = self.get_user_metadata(name, **source)

        try:
            params = self.get_metadata_table(name, **source)
        except Exception as e:
            errors.display(e, f"reading metadata info for {name}")
            params = []

        table = '<table class="file-metadata">' + "".join(f"<tr><th>{name}</th><td>{value}</td></tr>" for name, value in params if value is not None) + "</table>"

        return html.escape(name), user_metadata.get("description", ""), table, self.get_card_html(name, **source), user_metadata.get("notes", "")

    def write_user_metadata(self, name, metadata, *, filename=None, before_replace=None):
        from modules.atomic_file import atomic_write_json

        if filename is None:
            filename = self.page.items.get(name, {}).get("filename")
        basename, ext = os.path.splitext(filename)

        metadata_path = basename + ".json"
        resolved_metadata_path = os.path.realpath(metadata_path)
        if not ui_extra_networks.path_is_parent(os.path.dirname(metadata_path), resolved_metadata_path) or os.path.splitext(resolved_metadata_path)[1].lower() != ".json":
            raise AssertionError("metadata target must be a JSON file in the model directory")
        atomic_write_json(resolved_metadata_path, metadata, before_replace=before_replace)
        self.page.lister.update_file_entry(metadata_path)

    def save_user_metadata(self, name, desc, notes):
        user_metadata = self.get_user_metadata(name)
        user_metadata["description"] = desc
        user_metadata["notes"] = notes

        self.write_user_metadata(name, user_metadata)

    def setup_save_handler(self, button, func, components, *, close_on_success_only=False, preprocess=True):
        saved = button.click(fn=func, inputs=[self.edit_name_input, *components], preprocess=preprocess)
        follow_up = saved.success if close_on_success_only else saved.then
        follow_up(fn=None, _js="function(name){closePopup(); extraNetworksRefreshSingleCard(" + json.dumps(self.page.name) + "," + json.dumps(self.tabname) + ", name);}", inputs=[self.edit_name_input])

    def create_editor(self):
        self.create_default_editor_elems()

        self.edit_notes = gr.TextArea(label="Notes", lines=4)

        self.create_default_buttons()

        self.button_edit.click(fn=self.put_values_into_components, inputs=[self.edit_name_input], outputs=[self.edit_name, self.edit_description, self.html_filedata, self.html_preview, self.edit_notes]).then(fn=lambda: gr.update(visible=True), outputs=[self.box])

        self.setup_save_handler(self.button_save, self.save_user_metadata, [self.edit_description, self.edit_notes])

    def create_ui(self):
        with gr.Group(visible=False, elem_id=self.id_part, elem_classes="edit-user-metadata") as box:
            self.box = box

            self.edit_name_input = gr.Textbox("Edit user metadata card id", visible=False, elem_id=f"{self.id_part}_name")
            self.button_edit = gr.Button("Edit user metadata", visible=False, elem_id=f"{self.id_part}_button")

            self.create_editor()

    def save_preview(self, index, gallery, name, *, item=None, write_image=None):
        source = {} if item is None else {"item": item}
        if len(gallery) == 0:
            return self.get_card_html(name, **source), "There is no image in gallery to save as a preview."

        if item is None:
            item = self.page.items.get(name, {})
        preview = item["local_preview"]

        index = int(index)
        index = 0 if index < 0 else index
        index = len(gallery) - 1 if index >= len(gallery) else index

        img_info = gallery[index if index >= 0 else 0]
        image = infotext_utils.image_from_url_text(img_info)
        geninfo, items = images.read_info_from_image(image)

        filename = os.path.realpath(preview)
        if not any(ui_extra_networks.path_is_parent(directory, filename) for directory in self.page.allowed_directories_for_previews()):
            raise AssertionError("writing to this directory is not allowed")
        (write_image or images.save_image_with_geninfo)(image, geninfo, filename)
        self.page.lister.update_file_entry(preview)
        item["preview"] = self.page.find_preview(preview)
        return self.get_card_html(name, **source), ""

    def setup_ui(self, gallery, *, extra_inputs=(), refresh_on_success_only=False):
        saved = self.button_replace_preview.click(
            fn=self.save_preview,
            _js=f"function(x, ...args){{return [selected_gallery_index_id('{self.tabname}_gallery_container'), ...args]}}",
            inputs=[self.edit_name_input, gallery, self.edit_name_input, *extra_inputs],
            outputs=[self.html_preview, self.html_status],
        )
        follow_up = saved.success if refresh_on_success_only else saved.then
        follow_up(fn=None, _js="function(name){extraNetworksRefreshSingleCard(" + json.dumps(self.page.name) + "," + json.dumps(self.tabname) + ", name);}", inputs=[self.edit_name_input])
