import json
from contextlib import closing

import gradio as gr

import modules.scripts
import modules.shared as shared
from modules import infotext_utils, processing, ui_tempdir
from modules.infotext_utils import (
    create_override_settings_dict,
    parse_generation_parameters,
)
from modules.shared import opts
from modules.ui import plaintext_to_html
from modules_forge import main_thread


def txt2img_create_processing(id_task: str, request: gr.Request, prompt: str, negative_prompt: str, prompt_styles, n_iter: int, batch_size: int, cfg_scale: float, distilled_cfg_scale: float, height: int, width: int, enable_hr: bool, denoising_strength: float, hr_scale: float, hr_upscaler: str, hr_second_pass_steps: int, hr_resize_x: int, hr_resize_y: int, hr_checkpoint_name: str, hr_additional_modules: list, hr_sampler_name: str, hr_scheduler: str, hr_prompt: str, hr_negative_prompt, hr_cfg: float, hr_distilled_cfg: float, override_settings_texts, *args, force_enable_hr=False):
    override_settings = create_override_settings_dict(override_settings_texts)

    if force_enable_hr:
        enable_hr = True

    p = processing.StableDiffusionProcessingTxt2Img(
        outpath_samples=opts.outdir_samples or opts.outdir_txt2img_samples,
        outpath_grids=opts.outdir_grids or opts.outdir_txt2img_grids,
        prompt=prompt,
        styles=prompt_styles,
        negative_prompt=negative_prompt,
        batch_size=batch_size,
        n_iter=n_iter,
        cfg_scale=cfg_scale,
        distilled_cfg_scale=distilled_cfg_scale,
        width=width,
        height=height,
        enable_hr=enable_hr,
        denoising_strength=denoising_strength,
        hr_scale=hr_scale,
        hr_upscaler=hr_upscaler,
        hr_second_pass_steps=hr_second_pass_steps,
        hr_resize_x=hr_resize_x,
        hr_resize_y=hr_resize_y,
        hr_checkpoint_name=None if hr_checkpoint_name == "Use same checkpoint" else hr_checkpoint_name,
        hr_additional_modules=hr_additional_modules,
        hr_sampler_name=None if hr_sampler_name == "Use same sampler" else hr_sampler_name,
        hr_scheduler=None if hr_scheduler == "Use same scheduler" else hr_scheduler,
        hr_prompt=hr_prompt,
        hr_negative_prompt=hr_negative_prompt,
        hr_cfg=hr_cfg,
        hr_distilled_cfg=hr_distilled_cfg,
        override_settings=override_settings,
    )

    p.scripts = modules.scripts.scripts_txt2img
    p.script_args = args

    p.user = request.username

    if shared.opts.enable_console_prompts:
        print(f"\ntxt2img: {prompt}", file=shared.progress_print_out)

    return p


def txt2img_upscale_function(id_task: str, request: gr.Request, gallery, gallery_index, generation_info, *args):
    def keep_gallery(message):
        return gr.skip(), gr.skip(), gr.skip(), plaintext_to_html(message, classname="error")

    if not gallery or not isinstance(gallery_index, int) or not 0 <= gallery_index < len(gallery):
        return keep_gallery("Select an image to upscale.")

    geninfo = json.loads(generation_info or "{}")
    # Grids from earlier upscales can sit between ordinary images.
    grid_indices = set(geninfo.get("upscale_grid_indices", []))
    if gallery_index < geninfo.get("index_of_first_image", 0) or gallery_index in grid_indices:
        return keep_gallery("Unable to upscale a grid. Select an individual image.")

    infotexts = geninfo.get("infotexts")
    infotext = infotexts[gallery_index] if isinstance(infotexts, list) and gallery_index < len(infotexts) else None
    if not isinstance(infotext, str) or not infotext.strip():
        return keep_gallery("Select an image with generation information to upscale.")

    p = txt2img_create_processing(id_task, request, *args, force_enable_hr=True)
    if opts.txt2img_upscale_single_batch:
        p.batch_size = 1
        p.n_iter = 1

    # txt2img_upscale attribute that signifies this is called by txt2img_upscale
    p.txt2img_upscale = True

    image_info = gallery[gallery_index]
    p.firstpass_image = infotext_utils.image_from_url_text(image_info)

    if opts.txt2img_upscale_same_seed:
        parameters = parse_generation_parameters(infotext, [])
        p.seed = parameters.get("Seed", -1)
        p.subseed = parameters.get("Variation seed", -1)

    # update processing width/height based on actual dimensions of source image
    p.width = gallery[gallery_index][0].size[0]
    p.height = gallery[gallery_index][0].size[1]
    p.extra_generation_params["Original Size"] = f"{args[8]}x{args[7]}"

    p.override_settings["save_images_before_highres_fix"] = False

    try:
        with closing(p):
            processed = modules.scripts.scripts_txt2img.run(p, *p.script_args)
            if processed is None:
                processed = processing.process_images(p)
    finally:
        shared.total_tqdm.clear()

    first_new = getattr(processed, "index_of_first_image", 0)
    if not processed.images or not isinstance(first_new, int) or not 0 <= first_new <= len(processed.images):
        return keep_gallery("Upscaling produced no images.")

    # An X/Y/Z plot can return just grids, or blank cells for failed images.
    result_grids = set(range(first_new))
    result_grids.update(getattr(processed, "upscale_grid_indices", ()))
    result_infotexts = processed.infotexts[: len(processed.images)]
    selected_new = next(
        (i for i, text in enumerate(result_infotexts) if i not in result_grids and text is not None),
        0,
    )

    insert = getattr(shared.opts, "hires_button_gallery_insert", False)
    new_gallery = []
    new_infotexts = []
    new_grid_indices = []
    old_saved_paths = geninfo.get("saved_paths", [])
    if not isinstance(old_saved_paths, list):
        old_saved_paths = []
    new_saved_paths = []

    for i, image in enumerate(gallery):
        if insert or i != gallery_index:
            if i in grid_indices:
                new_grid_indices.append(len(new_gallery))
            image[0].already_saved_as = image[0].filename.rsplit("?", 1)[0]
            new_gallery.append(image)
            new_saved_paths.append(old_saved_paths[i] if i < len(old_saved_paths) else None)
            new_infotexts.append(infotexts[i] if i < len(infotexts) else None)
        if i == gallery_index:
            selected_index = len(new_gallery) + selected_new
            new_grid_indices.extend(len(new_gallery) + j for j in sorted(result_grids))
            new_gallery.extend(processed.images)
            new_saved_paths.extend(ui_tempdir.gallery_saved_paths(processed.images))
            new_infotexts.extend(result_infotexts)
            new_infotexts.extend([None] * (len(new_gallery) - len(new_infotexts)))

    geninfo["infotexts"] = new_infotexts
    geninfo["saved_paths"] = new_saved_paths
    if new_grid_indices:
        geninfo["upscale_grid_indices"] = new_grid_indices

    return (
        gr.update(value=new_gallery, selected_index=selected_index),
        json.dumps(geninfo),
        plaintext_to_html(new_infotexts[selected_index] or ""),
        plaintext_to_html(processed.comments, classname="comments"),
    )


def txt2img_function(id_task: str, request: gr.Request, *args):
    p = txt2img_create_processing(id_task, request, *args)

    with closing(p):
        processed = modules.scripts.scripts_txt2img.run(p, *p.script_args)

        if processed is None:
            processed = processing.process_images(p)

    shared.total_tqdm.clear()

    if opts.samples_log_stdout:
        print(processed.js())

    if opts.do_not_show_images:
        processed.images = []
    generation_info_js = processed.js(include_saved_paths=True)

    if processed.video_path is None:
        gallery_arg = gr.update(value=processed.images + processed.extra_images, visible=True)
        video_arg = gr.update(value=None, visible=False)
    else:
        gallery_arg = gr.update(value=None, visible=False)
        video_arg = gr.update(value=processed.video_path, visible=True)

    return gallery_arg, video_arg, generation_info_js, plaintext_to_html(processed.info), plaintext_to_html(processed.comments, classname="comments")


def txt2img_upscale(id_task: str, request: gr.Request, gallery, gallery_index, generation_info, *args):
    return main_thread.run_and_wait_result(txt2img_upscale_function, id_task, request, gallery, gallery_index, generation_info, *args)


def txt2img(id_task: str, request: gr.Request, *args):
    return main_thread.run_and_wait_result(txt2img_function, id_task, request, *args)
