import csv
import dataclasses
import html
import json
import os
from contextlib import nullcontext
from functools import wraps

import gradio as gr

import modules.images
import modules.infotext_utils as parameters_copypaste
from modules import call_queue, gradio_compat, shared, ui_tempdir, util
from modules.ui_components import ToolButton

folder_symbol = "\U0001f4c2"  # 📂
refresh_symbol = "\U0001f504"  # 🔄


def plaintext_to_html(text, classname=None):
    content = "<br>\n".join(html.escape(x) for x in text.split("\n"))

    return f"<p class='{classname}'>{content}</p>" if classname else f"<p>{content}</p>"


def update_logfile(logfile_path, fields):
    """Update a logfile from old format to new format to maintain CSV integrity."""
    with open(logfile_path, encoding="utf8", newline="") as file:
        reader = csv.reader(file)
        header = next(reader, None)

        # blank file or already synced: leave it as is
        if header is None or len(header) == len(fields):
            return

        rows = [fields, *reader]

    # append new fields to each row as empty values
    for row in rows[1:]:
        while len(row) < len(fields):
            row.append("")

    with open(logfile_path, "w", encoding="utf8", newline="") as file:
        writer = csv.writer(file)
        writer.writerows(rows)


def _write_gallery_zip(zip_filepath, filenames, fullfns):
    import shutil
    import tempfile
    import time
    from zipfile import ZipFile, ZipInfo

    try:
        previous = os.stat(zip_filepath)
    except FileNotFoundError:
        previous = None

    temp = tempfile.NamedTemporaryFile(dir=os.path.dirname(zip_filepath), delete=False)
    try:
        with temp, ZipFile(temp, "w") as archive:
            for arcname, filename in zip(filenames, fullfns, strict=True):
                with open(filename, "rb") as src:
                    stat = os.fstat(src.fileno())
                    if previous is not None and os.path.samestat(previous, stat):
                        raise shutil.SameFileError("ZIP output cannot be one of its inputs")

                    info = ZipInfo(arcname, time.localtime()[:6])
                    info.file_size = stat.st_size  # Let zipfile choose ZIP64 before writing the header.
                    with archive.open(info, "w") as dst:
                        shutil.copyfileobj(src, dst, 256 * 1024)
                    if info.file_size != stat.st_size:
                        raise OSError(f"ZIP entry size mismatch for {arcname}")

        os.replace(temp.name, zip_filepath)
    except BaseException:
        # Closing the buffered file itself can fail when the disk is full.
        os.unlink(temp.name)
        raise


def save_files(js_data, images, do_make_zip, index):
    filenames = []
    fullfns = []
    parsed_infotexts = []

    # quick dictionary to class object conversion. Its necessary due apply_filename_pattern requiring it
    class MyObject:
        def __init__(self, d=None):
            if d is not None:
                for key, value in d.items():
                    setattr(self, key, value)

    data = json.loads(js_data)
    p = MyObject(data)

    path = shared.opts.outdir_save
    save_to_dirs = shared.opts.use_save_to_dirs_for_ui
    extension: str = shared.opts.samples_format
    start_index = 0

    if index > -1 and shared.opts.save_selected_only and (index >= data["index_of_first_image"]):  # ensures we are looking at a specific non-grid picture, and we have save_selected_only
        images = [images[index]]
        start_index = index

    os.makedirs(shared.opts.outdir_save, exist_ok=True)

    fields = [
        "prompt",
        "seed",
        "width",
        "height",
        "sampler",
        "cfgs",
        "steps",
        "filename",
        "negative_prompt",
        "sd_model_name",
        "sd_model_hash",
    ]
    logfile_path = os.path.join(shared.opts.outdir_save, "log.csv")

    # NOTE: ensure csv integrity when fields are added by
    # updating headers and padding with delimiters where needed
    if shared.opts.save_write_log_csv and os.path.exists(logfile_path):
        update_logfile(logfile_path, fields)

    with open(logfile_path, "a", encoding="utf8", newline="") if shared.opts.save_write_log_csv else nullcontext() as file:
        if file:
            at_start = file.tell() == 0
            writer = csv.writer(file)
            if at_start:
                writer.writerow(fields)

        for image_index, filedata in enumerate(images, start_index):
            image = filedata[0]
            is_grid = image_index < p.index_of_first_image
            p.batch_index = 0 if is_grid else (image_index - p.index_of_first_image) % p.batch_size

            try:
                infotext = data["infotexts"][image_index]
            except IndexError:
                infotext = None

            parameters = parameters_copypaste.parse_generation_parameters(infotext, []) if infotext else {}
            parsed_infotexts.append(parameters)
            fullfn, txt_fullfn = modules.images.save_image(image, path, "", seed=parameters.get("Seed"), prompt=parameters.get("Prompt", ""), extension=extension, info=infotext, grid=is_grid, p=p, save_to_dirs=save_to_dirs)

            filename = os.path.relpath(fullfn, path)
            filenames.append(filename)
            fullfns.append(fullfn)
            if txt_fullfn:
                filenames.append(os.path.basename(txt_fullfn))
                fullfns.append(txt_fullfn)

        if file:
            parameters = parsed_infotexts[0]
            log_data = data if parameters else {}
            writer.writerow([parameters.get("Prompt", ""), parameters.get("Seed", ""), log_data.get("width", images[0][0].width), log_data.get("height", images[0][0].height), log_data.get("sampler_name", ""), log_data.get("cfg_scale", ""), log_data.get("steps", ""), filenames[0], parameters.get("Negative prompt", ""), log_data.get("sd_model_name", ""), log_data.get("sd_model_hash", "")])

    # Make Zip
    if do_make_zip:
        p.all_seeds = [parameters["Seed"] for parameters in parsed_infotexts if "Seed" in parameters] or [""]
        parameters = next((parameters for parameters in parsed_infotexts if parameters), {})
        namegen = modules.images.FilenameGenerator(p, parameters.get("Seed", ""), parameters.get("Prompt", ""), image, True)
        zip_filename = namegen.apply(shared.opts.grid_zip_filename_pattern or "[datetime]_[[model_name]]_[seed]-[seed_last]")
        zip_filepath = os.path.join(path, f"{zip_filename}.zip")

        _write_gallery_zip(zip_filepath, filenames, fullfns)
        fullfns.insert(0, zip_filepath)

    return gr.update(value=fullfns, visible=True), plaintext_to_html(f"Saved: {filenames[0]}")


@dataclasses.dataclass
class OutputPanel:
    gallery: gr.Gallery = None
    player: gr.Video = None
    generation_info: gr.HTML = None
    infotext: gr.HTML = None
    html_log: gr.HTML = None
    button_upscale: gr.Button = None
    saved_paths: gr.State | gr.Textbox = None


def wrap_gradio_gallery_paths(func):
    @wraps(func)
    def wrapped(*args, **kwargs):
        result = func(*args, **kwargs)
        return (*result, ui_tempdir.gallery_saved_paths(result[0]))

    return wrapped


def open_folder(f, images=None, index=None, saved_paths=None):
    if shared.cmd_opts.hide_ui_dir_config:
        return

    if "Sub" in shared.opts.open_dir_button_choice and isinstance(index, int) and images and 0 <= index < len(images):
        selected = images[index]
        media = selected.get("image", selected.get("video", {})) if isinstance(selected, dict) else {}
        if isinstance(saved_paths, str):
            try:
                saved_paths = json.loads(saved_paths).get("saved_paths")
            except (AttributeError, TypeError, ValueError):
                saved_paths = None
        original = saved_paths[index] if isinstance(saved_paths, list) and index < len(saved_paths) else None
        cached = media.get("path") if isinstance(media, dict) else None
        for filename in (original, cached):
            if isinstance(filename, str) and os.path.isfile(filename) and ui_tempdir.check_tmp_file(shared.demo, filename):
                image_dir = os.path.dirname(filename)
                if "temp" in shared.opts.open_dir_button_choice or not ui_tempdir.is_gradio_temp_path(image_dir):
                    f = image_dir
                    break

    util.open_folder(f)


def create_output_panel(tabname, outdir, toprow=None):
    res = OutputPanel()

    with gr.Column(elem_id=f"{tabname}_results"):
        if toprow:
            toprow.create_inline_toprow_image()

        with gr.Column(variant="panel", elem_id=f"{tabname}_results_panel"):
            with gr.Group(elem_id=f"{tabname}_gallery_container"):
                res.gallery = gr.Gallery(label="Output", show_label=False, elem_id=f"{tabname}_gallery", columns=4, preview=True, height=shared.opts.gallery_height or None, interactive=False, type="pil", object_fit="contain")
                res.player = gr.Video(label="Output", show_label=False, elem_id=f"{tabname}_player", height=shared.opts.gallery_height or None, interactive=False, autoplay=shared.opts.video_player_auto, loop=shared.opts.video_player_loop, include_audio=False, buttons=[], visible=False)

            with gr.Row(elem_id=f"image_buttons_{tabname}", elem_classes="image-buttons"):
                open_folder_button = ToolButton(folder_symbol, elem_id=f"{tabname}_open_folder", visible=not shared.cmd_opts.hide_ui_dir_config, tooltip="Open images output directory.")

                if tabname != "extras":
                    save = ToolButton("💾", elem_id=f"save_{tabname}", tooltip=f"Save the image to a dedicated directory ({shared.opts.outdir_save}).")
                    save_zip = ToolButton("🗃️", elem_id=f"save_zip_{tabname}", tooltip=f"Save zip archive with images to a dedicated directory ({shared.opts.outdir_save})")

                buttons = {
                    "img2img": ToolButton("🖼️", elem_id=f"{tabname}_send_to_img2img", tooltip="Send image and generation parameters to img2img tab."),
                    "inpaint": ToolButton("🎨️", elem_id=f"{tabname}_send_to_inpaint", tooltip="Send image and generation parameters to img2img inpaint tab."),
                    "extras": ToolButton("📐", elem_id=f"{tabname}_send_to_extras", tooltip="Send image and generation parameters to extras tab."),
                }

                if tabname == "txt2img":
                    res.button_upscale = ToolButton("✨", elem_id=f"{tabname}_upscale", tooltip="Create an upscaled version of the current image using hires fix settings.")

            if tabname != "extras":
                download_files = gr.File(None, file_count="multiple", interactive=False, show_label=False, visible=False, elem_id=f"download_files_{tabname}")

                with gr.Group():
                    res.infotext = gr.HTML(elem_id=f"html_info_{tabname}", elem_classes="infotext")
                    res.html_log = gr.HTML(elem_id=f"html_log_{tabname}", elem_classes="html-log")

                    res.generation_info = gr.Textbox(visible=False, elem_id=f"generation_info_{tabname}")
                    if tabname in ("txt2img", "img2img"):
                        gr.on(
                            triggers=[res.gallery.select, res.generation_info.change],
                            fn=None,
                            js=f"(info) => galleryInfotext('{tabname}_gallery', info)",
                            inputs=res.generation_info,
                            outputs=res.infotext,
                            queue=False,
                            show_progress="hidden",
                        )

                    save.click(
                        fn=call_queue.wrap_gradio_call_no_job(save_files),
                        _js=f"(x, y, z, w) => [x, y, false, selected_gallery_index_id({json.dumps(res.gallery.elem_id)})]",
                        inputs=[
                            res.generation_info,
                            res.gallery,
                            res.infotext,
                            res.infotext,
                        ],
                        outputs=[
                            download_files,
                            res.html_log,
                        ],
                        show_progress=False,
                    )

                    save_zip.click(
                        fn=call_queue.wrap_gradio_call_no_job(save_files),
                        _js=f"(x, y, z, w) => [x, y, true, selected_gallery_index_id({json.dumps(res.gallery.elem_id)})]",
                        inputs=[
                            res.generation_info,
                            res.gallery,
                            res.infotext,
                            res.infotext,
                        ],
                        outputs=[
                            download_files,
                            res.html_log,
                        ],
                    )

            else:
                res.generation_info = gr.HTML(elem_id=f"html_info_x_{tabname}")
                res.infotext = gr.HTML(elem_id=f"html_info_{tabname}", elem_classes="infotext")
                res.html_log = gr.HTML(elem_id=f"html_log_{tabname}")

            res.saved_paths = gr.State(value=[]) if tabname == "extras" else res.generation_info

            def open_selected_folder(images, index, paths):
                if tabname == "extras" and isinstance(index, int) and index >= 0:
                    # Only the gallery row was sliced in the browser; gr.State still holds all paths.
                    paths = paths[index : index + 1] if isinstance(paths, list) else None
                    index = 0
                open_folder(shared.opts.outdir_samples or outdir, images, index, paths)

            open_folder_button.click(
                fn=open_selected_folder,
                _js=f"(images, _, paths) => galleryFolderInputs({json.dumps(res.gallery.elem_id)}, images, paths)",
                inputs=[res.gallery, open_folder_button, res.saved_paths],
                outputs=[],
                preprocess=False,
            )

            paste_field_names = []
            if tabname == "txt2img":
                paste_field_names = modules.scripts.scripts_txt2img.paste_field_names
            elif tabname == "img2img":
                paste_field_names = modules.scripts.scripts_img2img.paste_field_names

            for paste_tabname, paste_button in buttons.items():
                parameters_copypaste.register_paste_params_button(
                    parameters_copypaste.ParamBinding(
                        paste_button=paste_button,
                        tabname=paste_tabname,
                        source_tabname=tabname if (tabname == "txt2img" or (tabname == "img2img" and shared.opts.allow_i2i_send_info)) else None,
                        source_image_component=res.gallery,
                        paste_field_names=paste_field_names,
                    )
                )

    return res


def create_refresh_button(refresh_component, refresh_method, refreshed_args, elem_id):
    refresh_components = refresh_component if isinstance(refresh_component, list) else [refresh_component]

    label = None
    for comp in refresh_components:
        label = getattr(comp, "label", None)
        if label is not None:
            break

    def refresh():
        refresh_method()
        args = refreshed_args() if callable(refreshed_args) else refreshed_args

        for k, v in args.items():
            for comp in refresh_components:
                setattr(comp, k, v)

        return [gr.update(**(args or {})) for _ in refresh_components] if len(refresh_components) > 1 else gr.update(**(args or {}))

    refresh_button = ToolButton(value=refresh_symbol, elem_id=elem_id, tooltip=f"{label}: refresh" if label else "Refresh")
    refresh_button.click(fn=refresh, outputs=refresh_components)
    return refresh_button


def setup_dialog(button_show, dialog, *, button_close=None):
    """Sets up the UI so that the dialog (gr.Group) is invisible, and is only shown when buttons_show is clicked, in a fullscreen modal window."""

    dialog.visible = gradio_compat.keep_hidden_component_mounted(False)

    button_show.click(
        fn=lambda: gr.update(visible=True),
        outputs=[dialog],
    ).then(fn=None, _js="function(){ popupId('" + dialog.elem_id + "'); }")

    if button_close:
        button_close.click(fn=None, _js="closePopup")
