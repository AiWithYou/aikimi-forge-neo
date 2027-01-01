import base64
import copy
import datetime
import io
import os
import sys
import time
from contextlib import closing
from io import BytesIO
from threading import Lock
from typing import Any, Union, get_args, get_origin

import gradio as gr
import piexif
import piexif.helper
import uvicorn
from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import HTTPException
from fastapi.responses import JSONResponse
from fastapi.security.http import HTTPBase
from PIL import PngImagePlugin

import modules.progress as progress_module
import modules.shared as shared
import modules.textual_inversion.textual_inversion
from modules import errors, images, infotext_utils, postprocessing, restart, script_callbacks, scripts, sd_models, sd_samplers, sd_schedulers, shared_items, ui
from modules.api import models
from modules.api.script_args import overlay_script_args
from modules.aikimi_security.api_policy import public_cmd_flags
from modules.aikimi_security.auth import credentials_from_options, request_has_basic_auth
from modules.aikimi_security.redaction import redact_mapping, safe_error_message
from modules.aikimi_security.url_fetch import SafeFetchError, fetch_remote_image, validate_decoded_image
from modules.processing import StableDiffusionProcessingImg2Img, StableDiffusionProcessingTxt2Img, process_extra_images, process_images
from modules.progress import add_task_to_queue, create_task_id, finish_task, start_task
from modules.shared import cmd_opts, opts


def script_name_to_index(name, scripts):
    try:
        return [script.title().lower() for script in scripts].index(name.lower())
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Script '{name}' not found") from e


def validate_sampler_name(name):
    config = sd_samplers.all_samplers_map.get(name, None)
    if config is None:
        raise HTTPException(status_code=400, detail="Sampler not found")

    return name


def _portable_path_name(value):
    """Return a path's final component without exposing its local directory."""

    if value is None:
        return None
    text = os.fspath(value)
    if not text:
        return text
    return text.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _public_module_reference(value, module_list):
    """Prefer the public module selector and safely fall back to a basename."""

    text = os.fspath(value)
    if text in module_list:
        return text

    try:
        normalized = os.path.normcase(os.path.realpath(os.path.abspath(text)))
    except (OSError, TypeError, ValueError):
        normalized = None
    if normalized is not None:
        for selector, path in module_list.items():
            try:
                candidate = os.path.normcase(os.path.realpath(os.path.abspath(os.fspath(path))))
            except (OSError, TypeError, ValueError):
                continue
            if candidate == normalized:
                return selector

    return _portable_path_name(text)


def _public_forge_model_status(status, module_list):
    """Sanitize local model paths at the public API boundary."""

    payload = dict(status)
    payload["checkpoint"] = _portable_path_name(payload.get("checkpoint"))
    modules = payload.get("additional_modules") or []
    if isinstance(modules, (str, os.PathLike)):
        modules = [modules]
    payload["additional_modules"] = [
        _public_module_reference(value, module_list) for value in modules
    ]
    return payload


def _init_embedding_db(embeddings_dir):
    db = modules.textual_inversion.textual_inversion.EmbeddingDatabase(track_snapshot=False)
    db.add_embedding_dir(embeddings_dir)

    ui_module = sys.modules.get("modules.ui_extra_networks_textual_inversion")
    source = getattr(ui_module, "embedding_db", None)
    if (
        source is not None
        and getattr(source, "expected_shape", -1) == db.expected_shape
        and len(source.embedding_dirs) == 1
    ):
        source_dir = next(iter(source.embedding_dirs.values()))
        source_path = os.path.normcase(os.path.abspath(str(source_dir.path)))
        source_snapshot = getattr(source, "loaded_snapshot", None)
        if (
            source_snapshot is not None
            and source_path == os.path.normcase(os.path.abspath(str(embeddings_dir)))
            and not source_dir.has_changed()
            and db.directory_snapshot(embeddings_dir) == source_snapshot
        ):
            # Share loaded embeddings, but keep the indexes independent for API refreshes.
            db.word_embeddings.update(source.word_embeddings)
            db.skipped_embeddings.update(source.skipped_embeddings)
            db.ids_lookup.update({token: list(entries) for token, entries in source.ids_lookup.items()})
            db.embedding_dirs[embeddings_dir].mtime = source_dir.mtime
            db.loaded_snapshot = source_snapshot
            return db

    db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
    return db


def _run_api_processing(p, script_runner, selectable_scripts, script_args):
    """Run one generation request and map invalid overrides to client errors."""
    from modules.sysinfo import (
        InvalidOptionTypeError,
        RestrictedOptionError,
        UnknownOptionError,
    )

    # Assigning script_args can run setup scripts that change this flag.
    p._api_disable_extra_networks = getattr(p, "disable_extra_networks", False)
    try:
        if selectable_scripts is not None:
            p.script_args = script_args
            return script_runner.run(p, *p.script_args)
        p.script_args = tuple(script_args)
        return process_images(p)
    except RestrictedOptionError as exc:
        raise HTTPException(status_code=403, detail=safe_error_message(exc)) from exc
    except (InvalidOptionTypeError, UnknownOptionError) as exc:
        raise HTTPException(status_code=422, detail=safe_error_message(exc)) from exc


def setUpscalers(req: dict):
    reqDict = vars(req).copy()
    reqDict["extras_upscaler_1"] = reqDict.pop("upscaler_1", None)
    reqDict["extras_upscaler_2"] = reqDict.pop("upscaler_2", None)
    return reqDict


def decode_base64_to_image(encoding):
    if encoding.casefold().startswith(("http://", "https://")):
        if not opts.api_enable_requests:
            raise HTTPException(status_code=403, detail="Remote image requests are disabled")
        try:
            payload = fetch_remote_image(encoding, user_agent=opts.api_useragent)
            image = images.read(BytesIO(payload))
            validate_decoded_image(image)
            return image
        except SafeFetchError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(status_code=400, detail="Invalid remote image") from e

    try:
        if encoding.startswith("data:image/"):
            encoding = encoding.split(",", 1)[1]
        image = images.read(BytesIO(base64.b64decode(encoding)))
        return image
    except Exception as e:
        raise HTTPException(status_code=500, detail="Invalid encoded image") from e


def encode_pil_to_base64(image):
    with io.BytesIO() as output_bytes:
        if isinstance(image, str):
            return image
        if opts.samples_format.lower() == "png":
            use_metadata = False
            metadata = PngImagePlugin.PngInfo()
            for key, value in image.info.items():
                if isinstance(key, str) and isinstance(value, str):
                    metadata.add_text(key, value)
                    use_metadata = True
            image.save(output_bytes, format="PNG", pnginfo=(metadata if use_metadata else None), quality=opts.jpeg_quality)

        elif opts.samples_format.lower() in ("jpg", "jpeg", "webp"):
            if image.mode in ("RGBA", "LA", "P") and opts.samples_format.lower() in ("jpg", "jpeg"):
                image = image.convert("RGB")
            elif image.mode == "I;16":
                image = image.point(lambda p: p / 257).convert("RGB" if opts.samples_format.lower() == "webp" else "L")
            elif image.mode == "P":
                image = image.convert("RGBA")
            parameters = image.info.get("parameters", None)
            exif_bytes = piexif.dump({"Exif": {piexif.ExifIFD.UserComment: piexif.helper.UserComment.dump(parameters or "", encoding="unicode")}})
            if opts.samples_format.lower() in ("jpg", "jpeg"):
                image.save(output_bytes, format="JPEG", exif=exif_bytes, quality=opts.jpeg_quality)
            else:
                image.save(output_bytes, format="WEBP", exif=exif_bytes, quality=opts.jpeg_quality, lossless=opts.webp_lossless)

        else:
            raise HTTPException(status_code=500, detail="Invalid image format")

        bytes_data = output_bytes.getvalue()

    return base64.b64encode(bytes_data)


def api_middleware(app: FastAPI):
    rich_available = False
    try:
        if os.environ.get("WEBUI_RICH_EXCEPTIONS", None) is not None:
            import anyio  # importing just so it can be placed on silent list
            import starlette  # importing just so it can be placed on silent list
            from rich.console import Console

            console = Console()
            rich_available = True
    except Exception:
        pass

    @app.middleware("http")
    async def log_and_time(req: Request, call_next):
        ts = time.time()
        res: Response = await call_next(req)
        duration = str(round(time.time() - ts, 4))
        res.headers["X-Process-Time"] = duration
        endpoint = req.scope.get("path", "err")
        if shared.cmd_opts.api_log and endpoint.startswith("/sdapi"):
            print(
                "API {t} {code} {prot}/{ver} {method} {endpoint} {cli} {duration}".format(
                    t=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                    code=res.status_code,
                    ver=req.scope.get("http_version", "0.0"),
                    cli=req.scope.get("client", ("0:0.0.0", 0))[0],
                    prot=req.scope.get("scheme", "err"),
                    method=req.scope.get("method", "err"),
                    endpoint=endpoint,
                    duration=duration,
                )
            )
        return res

    def handle_exception(request: Request, e: Exception):
        err = {
            "error": type(e).__name__,
            "detail": safe_error_message(vars(e).get("detail", "")),
            "errors": safe_error_message(e),
        }
        if not isinstance(e, HTTPException):  # do not print backtrace on known httpexceptions
            message = f"API error: {request.method}: {request.url.path} {redact_mapping(err)}"
            if rich_available:
                print(message)
                console.print_exception(show_locals=False, max_frames=2, extra_lines=1, suppress=[anyio, starlette], word_wrap=False, width=min([console.width, 200]))
            else:
                errors.report(message, exc_info=True)
        return JSONResponse(status_code=vars(e).get("status_code", 500), content=jsonable_encoder(err))

    @app.middleware("http")
    async def exception_handling(request: Request, call_next):
        try:
            return await call_next(request)
        except Exception as e:
            return handle_exception(request, e)

    @app.exception_handler(Exception)
    async def fastapi_exception_handler(request: Request, e: Exception):
        return handle_exception(request, e)

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, e: HTTPException):
        return handle_exception(request, e)


class Api:
    def __init__(self, app: FastAPI, queue_lock: Lock, *, workspace_only=False):
        self.credentials = credentials_from_options(shared.cmd_opts, "api")

        self.router = APIRouter()
        self.app = app
        self.queue_lock = queue_lock
        self._progress_preview_lock = Lock()
        self._progress_encode_lock = Lock()
        self._progress_task = None
        self._progress_preview = {}
        from modules.aikimi_workspace_api import register_workspace_routes

        register_workspace_routes(app)
        if workspace_only:
            return
        # api_middleware(self.app)  # FIXME: (legacy) this will have to be fixed
        self.add_api_route("/sdapi/v1/txt2img", self.text2imgapi, methods=["POST"], response_model=models.TextToImageResponse)
        self.add_api_route("/sdapi/v1/img2img", self.img2imgapi, methods=["POST"], response_model=models.ImageToImageResponse)
        self.add_api_route("/sdapi/v1/extra-single-image", self.extras_single_image_api, methods=["POST"], response_model=models.ExtrasSingleImageResponse)
        self.add_api_route("/sdapi/v1/extra-batch-images", self.extras_batch_images_api, methods=["POST"], response_model=models.ExtrasBatchImagesResponse)
        self.add_api_route("/sdapi/v1/png-info", self.pnginfoapi, methods=["POST"], response_model=models.PNGInfoResponse)
        self.add_api_route("/sdapi/v1/progress", self.progressapi, methods=["GET"], response_model=models.ProgressResponse)
        self.add_api_route("/sdapi/v1/interrupt", self.interruptapi, methods=["POST"])
        self.add_api_route("/sdapi/v1/skip", self.skip, methods=["POST"])
        self.add_api_route("/sdapi/v1/options", self.get_config, methods=["GET"])
        self.add_api_route("/sdapi/v1/options", self.set_config, methods=["POST"])
        self.add_api_route("/sdapi/v1/cmd-flags", self.get_cmd_flags, methods=["GET"])
        self.add_api_route("/sdapi/v1/samplers", self.get_samplers, methods=["GET"], response_model=list[models.SamplerItem])
        self.add_api_route("/sdapi/v1/schedulers", self.get_schedulers, methods=["GET"], response_model=list[models.SchedulerItem])
        self.add_api_route("/sdapi/v1/upscalers", self.get_upscalers, methods=["GET"], response_model=list[models.UpscalerItem])
        self.add_api_route("/sdapi/v1/latent-upscale-modes", self.get_latent_upscale_modes, methods=["GET"], response_model=list[models.LatentUpscalerModeItem])
        self.add_api_route("/sdapi/v1/sd-models", self.get_sd_models, methods=["GET"], response_model=list[models.SDModelItem])
        self.add_api_route("/sdapi/v1/sd-modules", self.get_sd_vaes_and_text_encoders, methods=["GET"], response_model=list[models.SDModuleItem])
        self.add_api_route("/sdapi/v1/face-restorers", self.get_face_restorers, methods=["GET"], response_model=list[models.FaceRestorerItem])
        self.add_api_route("/sdapi/v1/prompt-styles", self.get_prompt_styles, methods=["GET"], response_model=list[models.PromptStyleItem])
        self.add_api_route("/sdapi/v1/embeddings", self.get_embeddings, methods=["GET"], response_model=models.EmbeddingsResponse)
        self.add_api_route("/sdapi/v1/refresh-embeddings", self.refresh_embeddings, methods=["POST"])
        self.add_api_route("/sdapi/v1/refresh-checkpoints", self.refresh_checkpoints, methods=["POST"])
        self.add_api_route("/sdapi/v1/refresh-vae", self.refresh_vae, methods=["POST"])
        self.add_api_route("/sdapi/v1/memory", self.get_memory, methods=["GET"], response_model=models.MemoryResponse)
        self.add_api_route(
            "/sdapi/v1/forge-model-status",
            self.get_forge_model_status,
            methods=["GET"],
            response_model=models.ForgeModelStatus,
        )
        self.add_api_route(
            "/sdapi/v1/forge-model-status/ensure-loaded",
            self.ensure_forge_model_status,
            methods=["POST"],
            response_model=models.ForgeModelStatus,
        )
        self.add_api_route("/sdapi/v1/unload-checkpoint", self.unloadapi, methods=["POST"])
        self.add_api_route("/sdapi/v1/scripts", self.get_scripts_list, methods=["GET"], response_model=models.ScriptsList)
        self.add_api_route("/sdapi/v1/script-info", self.get_script_info, methods=["GET"], response_model=list[models.ScriptInfo])
        self.add_api_route("/sdapi/v1/extensions", self.get_extensions_list, methods=["GET"], response_model=list[models.ExtensionItem])

        if shared.cmd_opts.api_server_stop:
            self.add_api_route("/sdapi/v1/server-kill", self.kill_webui, methods=["POST"])
            self.add_api_route("/sdapi/v1/server-restart", self.restart_webui, methods=["POST"])
            self.add_api_route("/sdapi/v1/server-stop", self.stop_webui, methods=["POST"])

        self.default_script_arg_txt2img = []
        self.default_script_arg_img2img = []

        txt2img_script_runner = scripts.scripts_txt2img
        img2img_script_runner = scripts.scripts_img2img

        if not txt2img_script_runner.scripts or not img2img_script_runner.scripts:
            ui.create_ui()

        if not txt2img_script_runner.scripts:
            txt2img_script_runner.initialize_scripts(False)
        if not self.default_script_arg_txt2img:
            self.default_script_arg_txt2img = self.init_default_script_args(txt2img_script_runner)

        if not img2img_script_runner.scripts:
            img2img_script_runner.initialize_scripts(True)
        if not self.default_script_arg_img2img:
            self.default_script_arg_img2img = self.init_default_script_args(img2img_script_runner)

        self.embedding_db = _init_embedding_db(cmd_opts.embeddings_dir)

    def add_api_route(self, path: str, endpoint, **kwargs):
        if self.credentials:
            return self.app.add_api_route(path, endpoint, dependencies=[Depends(self.auth), *kwargs.pop("dependencies", [])], **kwargs)
        return self.app.add_api_route(path, endpoint, **kwargs)

    def auth(self, request: Request, _scheme=Depends(HTTPBase(scheme="basic", auto_error=False))):
        if request_has_basic_auth(request, self.credentials):
            return True

        raise HTTPException(status_code=401, detail="Incorrect username or password", headers={"WWW-Authenticate": "Basic"})

    def get_selectable_script(self, script_name, script_runner):
        if script_name is None or script_name == "":
            return None, None

        script_idx = script_name_to_index(script_name, script_runner.selectable_scripts)
        script = script_runner.selectable_scripts[script_idx]
        return script, script_idx

    def get_scripts_list(self):
        t2ilist = [script.name for script in scripts.scripts_txt2img.scripts if script.name is not None]
        i2ilist = [script.name for script in scripts.scripts_img2img.scripts if script.name is not None]

        return models.ScriptsList(txt2img=t2ilist, img2img=i2ilist)

    def get_script_info(self):
        res = []

        for script_list in [scripts.scripts_txt2img.scripts, scripts.scripts_img2img.scripts]:
            res += [script.api_info for script in script_list if script.api_info is not None]

        return res

    def get_script(self, script_name, script_runner):
        if script_name is None or script_name == "":
            return None

        script_idx = script_name_to_index(script_name, script_runner.scripts)
        return script_runner.scripts[script_idx]

    def init_default_script_args(self, script_runner):
        # find max idx from the scripts in runner and generate a none array to init script_args
        last_arg_index = 1
        for script in script_runner.scripts:
            if last_arg_index < script.args_to:
                last_arg_index = script.args_to
        # None everywhere except position 0 to initialize script args
        script_args = [None] * last_arg_index
        script_args[0] = 0

        # Reuse defaults recorded by ScriptRunner when it built the UI.
        fallback_scripts = []
        for script in script_runner.scripts:
            api_info = getattr(script, "api_info", None)
            if api_info is not None and len(api_info.args) == script.args_to - script.args_from:
                script_args[script.args_from : script.args_to] = [copy.deepcopy(arg.value) for arg in api_info.args]
            else:
                fallback_scripts.append(script)

        if fallback_scripts:
            with gr.Blocks():
                for script in fallback_scripts:
                    controls = script.ui(script.is_img2img)
                    if controls:
                        script_args[script.args_from : script.args_to] = [elem.value for elem in controls]
        return script_args

    def init_script_args(self, request, default_script_args, selectable_scripts, selectable_idx, script_runner, *, input_script_args=None):
        script_args = default_script_args.copy()

        if input_script_args is not None:
            for index, value in input_script_args.items():
                script_args[index] = value

        # position 0 in script_arg is the idx+1 of the selectable script that is going to be run when using scripts.scripts_*2img.run()
        if selectable_scripts:
            overlay_script_args(script_args, selectable_scripts.args_from, selectable_scripts.args_to, request.script_args)
            script_args[0] = selectable_idx + 1

        # Now check for always on scripts
        if request.alwayson_scripts:
            for alwayson_script_name in request.alwayson_scripts.keys():
                alwayson_script = self.get_script(alwayson_script_name, script_runner)
                if alwayson_script is None:
                    raise HTTPException(status_code=422, detail=f"always on script {alwayson_script_name} not found")
                # Selectable script in always on script param check
                if alwayson_script.alwayson is False:
                    raise HTTPException(status_code=422, detail="Cannot have a selectable script in the always on scripts params")
                # always on script with no arg should always run so you don't really need to add them to the requests
                if "args" in request.alwayson_scripts[alwayson_script_name]:
                    # min between arg length in scriptrunner and arg length in the request
                    for idx in range(0, min((alwayson_script.args_to - alwayson_script.args_from), len(request.alwayson_scripts[alwayson_script_name]["args"]))):
                        script_args[alwayson_script.args_from + idx] = request.alwayson_scripts[alwayson_script_name]["args"][idx]
        return script_args

    def apply_infotext(self, request, tabname, *, script_runner=None, mentioned_script_args=None):
        """Processes `infotext` field from the `request`, and sets other fields of the `request` according to what's in infotext.

        If request already has a field set, and that field is encountered in infotext too, the value from infotext is ignored.

        Additionally, fills `mentioned_script_args` dict with index: value pairs for script arguments read from infotext.
        """

        if not request.infotext:
            return {}

        possible_fields = infotext_utils.paste_fields[tabname]["fields"]
        set_fields = request.model_dump(exclude_unset=True)
        params = infotext_utils.parse_generation_parameters(request.infotext)

        def get_base_type(annotation):
            origin = get_origin(annotation)

            if origin is Union:  # represents Optional
                args = get_args(annotation)  # filter out NoneType
                non_none_args = [arg for arg in args if arg is not type(None)]
                if len(non_none_args) == 1:  # annotation was Optional[X]
                    return get_base_type(non_none_args[0])

            return origin or annotation

        def get_field_value(field, params):
            value = field.function(params) if field.function else params.get(field.label)
            if value is None:
                return None

            if field.api in request.__fields__:
                target_type = get_base_type(request.__fields__[field.api].annotation)  # extract type from Optional[X]
            else:
                target_type = type(field.component.value)

            if target_type == type(None):
                return None

            if isinstance(value, dict) and value.get("__type__") == "update":
                value = value.get("value")

            if target_type is bool and value == "False":
                value = False
            elif value is not None and not isinstance(value, target_type):
                value = target_type(value)

            return value

        for field in possible_fields:
            if not field.api:
                continue

            if field.api in set_fields:
                continue

            value = get_field_value(field, params)
            if value is not None:
                setattr(request, field.api, value)

        if request.override_settings is None:
            request.override_settings = {}

        overridden_settings = infotext_utils.get_override_settings(params)
        for _, setting_name, value in overridden_settings:
            if setting_name not in request.override_settings:
                request.override_settings[setting_name] = value

        if script_runner is not None and mentioned_script_args is not None:
            indexes = {v: i for i, v in enumerate(script_runner.inputs)}
            script_fields = ((field, indexes[field.component]) for field in possible_fields if field.component in indexes)

            for field, index in script_fields:
                value = get_field_value(field, params)

                if value is None:
                    continue

                mentioned_script_args[index] = value

        return params

    def text2imgapi(self, txt2imgreq: models.StableDiffusionTxt2ImgProcessingAPI):
        task_id = txt2imgreq.force_task_id or create_task_id("txt2img")

        script_runner = scripts.scripts_txt2img

        infotext_script_args = {}
        self.apply_infotext(txt2imgreq, "txt2img", script_runner=script_runner, mentioned_script_args=infotext_script_args)

        selectable_scripts, selectable_script_idx = self.get_selectable_script(txt2imgreq.script_name, script_runner)
        sampler, scheduler = sd_samplers.get_sampler_and_scheduler(txt2imgreq.sampler_name or txt2imgreq.sampler_index, txt2imgreq.scheduler)

        populate = txt2imgreq.copy(
            update={  # Override __init__ params
                "sampler_name": validate_sampler_name(sampler),
                "do_not_save_samples": not txt2imgreq.save_images,
                "do_not_save_grid": not txt2imgreq.save_images,
            }
        )
        if populate.sampler_name:
            populate.sampler_index = None  # prevent a warning later on

        if not populate.scheduler and scheduler != "Automatic":
            populate.scheduler = scheduler

        args = vars(populate)
        args.pop("script_name", None)
        args.pop("script_args", None)  # will refeed them to the pipeline directly after initializing them
        args.pop("alwayson_scripts", None)
        args.pop("infotext", None)

        script_args = self.init_script_args(txt2imgreq, self.default_script_arg_txt2img, selectable_scripts, selectable_script_idx, script_runner, input_script_args=infotext_script_args)

        send_images = args.pop("send_images", True)
        args.pop("save_images", None)

        add_task_to_queue(task_id)

        acquired = False
        try:
            with self.queue_lock:
                acquired = True
                try:
                    shared.state.begin(job="scripts_txt2img")
                    start_task(task_id)
                    with closing(StableDiffusionProcessingTxt2Img(sd_model=shared.sd_model, **args)) as p:
                        p.is_api = True
                        p.scripts = script_runner
                        p.outpath_grids = opts.outdir_txt2img_grids
                        p.outpath_samples = opts.outdir_txt2img_samples
                        processed = _run_api_processing(
                            p,
                            scripts.scripts_txt2img,
                            selectable_scripts,
                            script_args,
                        )
                        process_extra_images(processed)
                finally:
                    finish_task(task_id)
                    shared.state.end()
                    shared.total_tqdm.clear()
        finally:
            if not acquired:
                finish_task(task_id)

        b64images = list(map(encode_pil_to_base64, processed.images + processed.extra_images)) if send_images else []

        return models.TextToImageResponse(images=b64images, parameters=vars(txt2imgreq), info=processed.js())

    def img2imgapi(self, img2imgreq: models.StableDiffusionImg2ImgProcessingAPI):
        task_id = img2imgreq.force_task_id or create_task_id("img2img")

        init_images = img2imgreq.init_images
        if init_images is None:
            raise HTTPException(status_code=404, detail="Init image not found")

        mask = img2imgreq.mask
        if mask:
            mask = decode_base64_to_image(mask)

        script_runner = scripts.scripts_img2img

        infotext_script_args = {}
        self.apply_infotext(img2imgreq, "img2img", script_runner=script_runner, mentioned_script_args=infotext_script_args)

        selectable_scripts, selectable_script_idx = self.get_selectable_script(img2imgreq.script_name, script_runner)
        sampler, scheduler = sd_samplers.get_sampler_and_scheduler(img2imgreq.sampler_name or img2imgreq.sampler_index, img2imgreq.scheduler)

        populate = img2imgreq.copy(
            update={  # Override __init__ params
                "sampler_name": validate_sampler_name(sampler),
                "do_not_save_samples": not img2imgreq.save_images,
                "do_not_save_grid": not img2imgreq.save_images,
                "mask": mask,
            }
        )
        if populate.sampler_name:
            populate.sampler_index = None  # prevent a warning later on

        if not populate.scheduler and scheduler != "Automatic":
            populate.scheduler = scheduler

        args = vars(populate)
        args.pop("include_init_images", None)  # this is meant to be done by "exclude": True in model, but it's for a reason that I cannot determine.
        args.pop("script_name", None)
        args.pop("script_args", None)  # will refeed them to the pipeline directly after initializing them
        args.pop("alwayson_scripts", None)
        args.pop("infotext", None)

        script_args = self.init_script_args(img2imgreq, self.default_script_arg_img2img, selectable_scripts, selectable_script_idx, script_runner, input_script_args=infotext_script_args)

        send_images = args.pop("send_images", True)
        args.pop("save_images", None)

        add_task_to_queue(task_id)

        acquired = False
        try:
            with self.queue_lock:
                acquired = True
                try:
                    shared.state.begin(job="scripts_img2img")
                    start_task(task_id)
                    with closing(StableDiffusionProcessingImg2Img(sd_model=shared.sd_model, **args)) as p:
                        p.init_images = [decode_base64_to_image(x) for x in init_images]
                        p.is_api = True
                        p.scripts = script_runner
                        p.outpath_grids = opts.outdir_img2img_grids
                        p.outpath_samples = opts.outdir_img2img_samples
                        processed = _run_api_processing(
                            p,
                            scripts.scripts_img2img,
                            selectable_scripts,
                            script_args,
                        )
                        process_extra_images(processed)
                finally:
                    finish_task(task_id)
                    shared.state.end()
                    shared.total_tqdm.clear()
        finally:
            if not acquired:
                finish_task(task_id)

        b64images = list(map(encode_pil_to_base64, processed.images + processed.extra_images)) if send_images else []

        if not img2imgreq.include_init_images:
            img2imgreq.init_images = None
            img2imgreq.mask = None

        return models.ImageToImageResponse(images=b64images, parameters=vars(img2imgreq), info=processed.js())

    def extras_single_image_api(self, req: models.ExtrasSingleImageRequest):
        reqDict = setUpscalers(req)

        reqDict["image"] = decode_base64_to_image(reqDict["image"])

        with self.queue_lock:
            result = postprocessing.run_extras(extras_mode=0, image_folder="", input_dir="", output_dir="", save_output=False, **reqDict)

        image = encode_pil_to_base64(result[0][0]) if result[0] else None
        return models.ExtrasSingleImageResponse(image=image, html_info=result[1])

    def extras_batch_images_api(self, req: models.ExtrasBatchImagesRequest):
        reqDict = setUpscalers(req)

        image_list = reqDict.pop("imageList", [])
        image_folder = [decode_base64_to_image(x.data) for x in image_list]

        with self.queue_lock:
            result = postprocessing.run_extras(extras_mode=1, image_folder=image_folder, image="", input_dir="", output_dir="", save_output=False, **reqDict)

        return models.ExtrasBatchImagesResponse(images=list(map(encode_pil_to_base64, result[0])), html_info=result[1])

    def pnginfoapi(self, req: models.PNGInfoRequest):
        image = decode_base64_to_image(req.image.strip())
        if image is None:
            return models.PNGInfoResponse(info="")

        geninfo, items = images.read_info_from_image(image)
        if geninfo is None:
            geninfo = ""

        params = infotext_utils.parse_generation_parameters(geninfo)
        script_callbacks.infotext_pasted_callback(geninfo, params)

        return models.PNGInfoResponse(info=geninfo, items=items, parameters=params)

    @staticmethod
    def _progress_preview_key(state, image, current_task):
        # Preserve PNG chunk order and iTXt attributes. Never compare arbitrary plugin objects.
        info = []
        for name, value in image.info.copy().items():
            kind = type(value)
            if kind is PngImagePlugin.iTXt:
                value = (str(value), value.lang, value.tkey)
            parts = value if type(value) is tuple else (value,)
            if type(name) is not str or any(type(part) not in (str, bytes, int, float, bool, type(None)) for part in parts):
                return None
            info.append((name, kind, value))
        return (current_task, id(image), state.id_live_preview, opts.samples_format, opts.jpeg_quality, opts.webp_lossless, tuple(info))

    def _encode_progress_preview(self, state, current_task, cache):
        image = state.current_image
        if current_task != progress_module.current_task or not image:
            cache.clear()
            return None
        if isinstance(image, str):
            cache.clear()
            return image

        key = self._progress_preview_key(state, image, current_task)
        if key is not None and cache.get("image") is image and cache["key"] == key:
            return cache["value"]

        cache.clear()
        value = encode_pil_to_base64(image).decode("ascii")
        if (
            key is not None
            and state.current_image is image
            and state.job_count != 0
            and key == self._progress_preview_key(state, image, progress_module.current_task)
        ):
            cache.update(image=image, key=key, value=value)
        return value

    def progressapi(self, req: models.ProgressRequest = Depends()):
        # copy from check_progress_call of ui.py

        state = shared.state
        # Detach old entries without making status-only polls wait for a decode or save.
        with self._progress_preview_lock:
            current_task = progress_module.current_task
            job_count = state.job_count
            if job_count == 0 or self._progress_task != current_task:
                self._progress_task = current_task
                self._progress_preview = {}
            cache = self._progress_preview
        if job_count == 0:
            return models.ProgressResponse(progress=0, eta_relative=0, state=state.dict(), textinfo=state.textinfo, current_task=current_task)

        job_no = state.job_no
        sampling_steps, sampling_step = state.sampling_steps, state.sampling_step
        time_start = state.time_start

        # avoid dividing zero
        progress = 0.01

        if job_count > 0:
            progress += job_no / job_count
            if sampling_steps > 0:
                progress += 1 / job_count * sampling_step / sampling_steps

        progress = min(progress, 1)

        time_since_start = time.time() - time_start
        eta = time_since_start / progress
        eta_relative = eta - time_since_start

        current_image = None
        if not req.skip_current_image:
            with self._progress_encode_lock:
                if current_task == progress_module.current_task:
                    state.set_current_image()
                    current_image = self._encode_progress_preview(state, current_task, cache)

        return models.ProgressResponse(progress=progress, eta_relative=eta_relative, state=state.dict(), current_image=current_image, textinfo=state.textinfo, current_task=current_task)

    def interruptapi(self):
        shared.state.interrupt()

        return {}

    def unloadapi(self):
        with self.queue_lock:
            sd_models.unload_model_weights()

        return {}

    def skip(self):
        shared.state.skip()

    def get_config(self):
        from modules.sysinfo import get_api_config

        return get_api_config()

    def set_config(self, req: dict[str, Any]):
        from modules.sysinfo import InvalidOptionTypeError, RestrictedOptionError, UnknownOptionError, set_config

        try:
            changed = set_config(req, is_api=True)
        except RestrictedOptionError as exc:
            raise HTTPException(status_code=403, detail=safe_error_message(exc)) from exc
        except (InvalidOptionTypeError, UnknownOptionError) as exc:
            raise HTTPException(status_code=422, detail=safe_error_message(exc)) from exc
        return {"changed": changed}

    def get_cmd_flags(self):
        return public_cmd_flags(shared.cmd_opts)

    def get_samplers(self):
        return [{"name": sampler[0], "aliases": sampler[2], "options": sampler[3]} for sampler in sd_samplers.all_samplers]

    def get_schedulers(self):
        return [
            {
                "name": scheduler.name,
                "label": scheduler.label,
                "aliases": scheduler.aliases,
                "default_rho": scheduler.default_rho,
                "need_inner_model": scheduler.need_inner_model,
            }
            for scheduler in sd_schedulers.schedulers
        ]

    def get_upscalers(self):
        return [
            {
                "name": upscaler.name,
                "model_name": upscaler.scaler.model_name,
                "model_path": _portable_path_name(upscaler.data_path),
                "model_url": None,
                "scale": upscaler.scale,
            }
            for upscaler in shared.sd_upscalers
        ]

    def get_latent_upscale_modes(self):
        return [
            {
                "name": upscale_mode,
            }
            for upscale_mode in [*(shared.latent_upscale_modes or {})]
        ]

    def get_sd_models(self):
        import modules.sd_models as sd_models

        return [
            {
                "title": x.title,
                "model_name": x.model_name,
                "hash": x.shorthash,
                "sha256": x.sha256,
                "filename": _portable_path_name(x.filename),
                "config": _portable_path_name(getattr(x, "config", None)),
            }
            for x in sd_models.checkpoints_list.values()
        ]

    def get_sd_vaes_and_text_encoders(self):
        from modules_forge import main_entry

        main_entry.ensure_module_registry()
        return [
            {"model_name": selector, "filename": selector}
            for selector in main_entry.module_list
        ]

    def get_face_restorers(self):
        return [
            {
                "name": restorer.name(),
                "cmd_dir": _portable_path_name(getattr(restorer, "cmd_dir", None)),
            }
            for restorer in shared.face_restorers
        ]

    def get_prompt_styles(self):
        styleList = []
        for k in shared.prompt_styles.styles:
            style = shared.prompt_styles.styles[k]
            styleList.append({"name": style[0], "prompt": style[1], "negative_prompt": style[2]})

        return styleList

    def get_embeddings(self):
        def convert_embedding(embedding):
            return {
                "step": embedding.step,
                "sd_checkpoint": embedding.sd_checkpoint,
                "sd_checkpoint_name": embedding.sd_checkpoint_name,
                "shape": embedding.shape,
                "vectors": embedding.vectors,
            }

        def convert_embeddings(embeddings):
            return {embedding.name: convert_embedding(embedding) for embedding in embeddings.values()}

        return {
            "loaded": convert_embeddings(self.embedding_db.word_embeddings),
            "skipped": convert_embeddings(self.embedding_db.skipped_embeddings),
        }

    def refresh_embeddings(self):
        with self.queue_lock:
            self.embedding_db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)

    def refresh_checkpoints(self):
        with self.queue_lock:
            shared.refresh_checkpoints()

    def refresh_vae(self):
        with self.queue_lock:
            shared_items.refresh_vae_list()

    def get_memory(self):
        try:
            import os

            import psutil

            process = psutil.Process(os.getpid())
            res = process.memory_info()  # only rss is cross-platform guaranteed so we dont rely on other values
            ram_total = 100 * res.rss / process.memory_percent()  # and total memory is calculated as actual value is not cross-platform safe
            ram = {"free": ram_total - res.rss, "used": res.rss, "total": ram_total}
        except Exception as err:
            ram = {"error": f"{err}"}
        from modules_forge import gpu_fault

        if gpu_fault.STATE.blocked():
            return models.MemoryResponse(ram=ram, cuda={"error": gpu_fault.MESSAGE})
        try:
            import torch

            if torch.cuda.is_available():
                _backend = torch.cuda
            elif torch.xpu.is_available():
                _backend = torch.xpu
            else:
                _backend = None

            if _backend is not None:
                s = _backend.mem_get_info()
                system = {"free": s[0], "used": s[1] - s[0], "total": s[1]}
                s = dict(_backend.memory_stats(shared.device))
                allocated = {"current": s["allocated_bytes.all.current"], "peak": s["allocated_bytes.all.peak"]}
                reserved = {"current": s["reserved_bytes.all.current"], "peak": s["reserved_bytes.all.peak"]}
                active = {"current": s.get("active_bytes.all.current") or s.get("active.all.current") or 0, "peak": s.get("active_bytes.all.peak") or s.get("active.all.peak") or 0}
                inactive = {"current": s["inactive_split_bytes.all.current"], "peak": s["inactive_split_bytes.all.peak"]}
                warnings = {"retries": s["num_alloc_retries"], "oom": s["num_ooms"]}
                cuda = {
                    "device": str(shared.device),
                    "system": system,
                    "active": active,
                    "allocated": allocated,
                    "reserved": reserved,
                    "inactive": inactive,
                    "events": warnings,
                }
            else:
                cuda = {"error": "unavailable"}
        except Exception as err:
            cuda = {"error": f"{err}"}
        return models.MemoryResponse(ram=ram, cuda=cuda)

    def get_forge_model_status(self):
        from modules_forge import main_entry
        from modules_forge.gpu_residency import engine_scope
        from modules_forge.model_runtime_status import describe_loaded_model

        main_entry.ensure_module_registry()
        with engine_scope(None), self.queue_lock:
            return _public_forge_model_status(
                describe_loaded_model(
                    sd_models.model_data.sd_model,
                    sd_models.model_data.forge_loading_parameters,
                ),
                main_entry.module_list,
            )

    def ensure_forge_model_status(self):
        from modules_forge.model_runtime_status import describe_loaded_model
        from modules_forge import main_entry

        main_entry.ensure_module_registry()
        with self.queue_lock:
            sd_model, _loaded_now = sd_models.forge_model_reload()
            return _public_forge_model_status(
                describe_loaded_model(
                    sd_model,
                    sd_models.model_data.forge_loading_parameters,
                ),
                main_entry.module_list,
            )

    def get_extensions_list(self):
        from modules import extensions

        extensions.list_extensions()
        ext_list = []

        def append_row(ext):
            if ext.remote is not None:
                ext_list.append(
                    {
                        "name": ext.name,
                        "remote": ext.remote,
                        "branch": ext.branch,
                        "commit_hash": ext.commit_hash,
                        "commit_date": ext.commit_date,
                        "version": ext.version,
                        "enabled": ext.enabled,
                    }
                )

        extensions.read_extensions_git_metadata(append_row)
        return ext_list

    def launch(self, server_name, port, root_path):
        self.app.include_router(self.router)
        uvicorn.run(
            self.app,
            host=server_name,
            port=port,
            timeout_keep_alive=shared.cmd_opts.timeout_keep_alive,
            root_path=root_path,
            ssl_keyfile=shared.cmd_opts.tls_keyfile,
            ssl_certfile=shared.cmd_opts.tls_certfile,
        )

    def kill_webui(self):
        restart.stop_program()

    def restart_webui(self):
        if restart.is_restartable():
            restart.restart_program()
        return Response(status_code=501)

    def stop_webui(request):
        shared.state.server_command = "stop"
        return Response("Stopping.")
