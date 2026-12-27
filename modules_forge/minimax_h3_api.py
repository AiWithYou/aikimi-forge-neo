"""Authenticated, single-flight H3 video jobs. The only upload transport is inline image data."""

from __future__ import annotations

import base64
import ctypes
import io
import logging
import re
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse

from modules.aikimi_security.auth import require_api_auth
from modules_forge import gpu_fault
from modules_forge import minimax_h3_bridge as bridge
from modules_forge.gpu_ownership import GPUOwnership
from modules_forge.minimax_h3_acceleration import H3Acceleration
from modules_forge.minimax_h3_conditioning import install_conditioning
from modules_forge.minimax_h3_runtime import (
    candidate_runtime_root,
    installed_runtime_root,
    model_root,
    require_accelerator,
    require_managed_revision,
    runtime_manifest,
)

BASE = "/sdapi/v1/h3-video"
IMAGE_LIMIT = 8 * 1024**2
UPLOAD_LIMIT = 3 * IMAGE_LIMIT
BODY_LIMIT = UPLOAD_LIMIT * 4 // 3 + 512 * 1024
PIXEL_LIMIT = 16_000_000
MEDIA_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
MODES = {"t2v": bridge.MODE_TEXT, "i2v": bridge.MODE_KEYFRAMES, "flf2v": bridge.MODE_KEYFRAMES,
         "ref2v": bridge.MODE_REFERENCES}
_LOG = logging.getLogger(__name__)


class _MemoryInfo(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("total", "free", "used")]


def _open_nvml():
    return ctypes.WinDLL("nvml.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32


@contextmanager
def device_meter():
    """Sample the whole board without creating a CUDA context in Forge."""
    driver = None
    device = ctypes.c_void_p()

    def sample():
        if device.value:
            info = _MemoryInfo()
            with suppress(AttributeError, OSError):
                if driver.nvmlDeviceGetMemoryInfo(device, ctypes.byref(info)) == 0:
                    return round(info.used / 2**30, 3)
        return None

    try:
        with suppress(AttributeError, OSError):
            library = _open_nvml()
            if library.nvmlInit_v2() == 0:
                driver = library
                count = ctypes.c_uint()
                # NVML and CUDA may enumerate multiple boards in different orders.
                if driver.nvmlDeviceGetCount_v2(ctypes.byref(count)) == 0 and count.value == 1:
                    handle = ctypes.c_void_p()
                    if driver.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) == 0:
                        device = handle
        yield sample
    finally:
        if driver is not None:
            with suppress(AttributeError, OSError):
                driver.nvmlShutdown()


class JobInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)

    mode: Literal["t2v", "i2v", "flf2v", "ref2v"]
    prompt: str = Field(min_length=1, max_length=20_000)
    preset: Literal["auto", "fast", "quality"] = "auto"
    model_profile: Literal["hybrid_w4", "official_int8"] = "hybrid_w4"
    runtime_profile: Literal["auto", "fast", "low_commit", "low_ram", "ram"] = "auto"
    width: int = Field(default=864, ge=256, le=2048, multiple_of=32)
    height: int = Field(default=480, ge=256, le=2048, multiple_of=32)
    frames: int = Field(default=73, ge=73, le=362)
    seed: int = Field(default=-1, ge=-1, lt=2**63)
    include_audio: bool = True
    reuse_conditioning: bool = True
    auto_tag_references: bool = True
    start_image: str | None = None
    end_image: str | None = None
    reference_images: list[str] = Field(default_factory=list, max_length=9)

    def prepare(self, directory: Path) -> bridge.H3Request:
        if not self.prompt.strip() or (self.frames - 5) % 17:
            raise ValueError
        if ((self.start_image is not None) != (self.mode in {"i2v", "flf2v"})
                or (self.end_image is not None) != (self.mode == "flf2v")
                or bool(self.reference_images) != (self.mode == "ref2v")):
            raise ValueError
        prompt = self.prompt
        plain = re.sub(r"<Picture [1-9][0-9]*>", "", prompt)
        if "<" in plain or ">" in plain:
            raise ValueError
        media = {"images": self.reference_images}
        if self.reference_images and self.auto_tag_references and prompt == plain:
            prompt = " ".join((*bridge.expected_reference_tags(media), prompt))
        bridge.validate_reference_prompt_tags(prompt, media)

        remaining = UPLOAD_LIMIT

        def save(value, stem):
            nonlocal remaining
            if value is None:
                return None
            data, suffix = decode_image(value, min(remaining, IMAGE_LIMIT))
            remaining -= len(data)
            path = directory / (stem + "." + suffix)
            path.write_bytes(data)
            return str(path)

        request = bridge.H3Request(
            mode=MODES[self.mode], prompt=prompt, preset=self.preset,
            acceleration=H3Acceleration(
                model_variant=self.model_profile,
                clip_cache="auto" if self.runtime_profile == bridge.RUNTIME_PROFILE_RAM else "off",
            ),
            quality=f"custom:{self.width}x{self.height}", duration_seconds=min(self.frames / bridge.H3_FPS, 15),
            seed=self.seed, include_audio=self.include_audio, reuse_conditioning=self.reuse_conditioning,
            first_frame=save(self.start_image, "start"), last_frame=save(self.end_image, "end"),
            reference_images=tuple(save(value, str(i)) for i, value in enumerate(self.reference_images)),
        )
        bridge.validate_request(request)
        return request


def decode_image(value: str, limit: int) -> tuple[bytes, str]:
    header = ""
    if value.startswith("data:"):
        header, _, value = value.partition(",")
    if not value or len(value) > 4 * ((limit + 2) // 3):
        raise ValueError
    data = base64.b64decode(value, validate=True)
    if len(data) > limit:
        raise ValueError
    try:
        with Image.open(io.BytesIO(data), formats=list(MEDIA_TYPES)) as image:
            fmt = image.format
            if image.width * image.height > PIXEL_LIMIT or getattr(image, "n_frames", 1) != 1:
                raise ValueError
            if header and header != f"data:{MEDIA_TYPES[fmt]};base64":
                raise ValueError
            image.verify()
        with Image.open(io.BytesIO(data), formats=[fmt]) as verified:
            verified.load()
    except (OSError, SyntaxError, Image.DecompressionBombError, EOFError, OverflowError) as exc:
        raise ValueError from exc
    return data, fmt.lower()


def installed_profiles(root):
    if root is None or root != candidate_runtime_root():
        return []
    try:
        if bridge._live_metadata(root) is None:
            require_managed_revision(root)
            require_accelerator(root)
            install_conditioning(root, verify_only=True)
        directory = model_root(root)
        manifest = runtime_manifest()

        def present(entry):
            file = directory / entry["path"]
            return file.is_file() and file.stat().st_size == entry["size"]

        common = [entry for entry in manifest["models"] if not entry["path"].startswith("diffusion_models/")]
        if not all(map(present, common)):
            return []
        return [key for key in ("hybrid_w4", "official_int8")
                if all(map(present, manifest["models" if key == "hybrid_w4" else key]))]
    except (OSError, ValueError):
        return []


def capabilities():
    profiles = installed_profiles(installed_runtime_root())
    return {
        "ready": bool(profiles) and not gpu_fault.STATE.blocked(), "model_profiles": profiles,
        "runtime_profiles": [bridge.RUNTIME_PROFILE_AUTO, *sorted(bridge.RUNTIME_PROFILES)],
        "modes": list(MODES), "presets": ["auto", "fast", "quality"],
        "defaults": {"width": 864, "height": 480, "frames": 73, "fps": bridge.H3_FPS, "seed": -1,
                     "model_profile": "hybrid_w4", "runtime_profile": "auto", "preset": "auto", "include_audio": True,
                     "reuse_conditioning": True, "auto_tag_references": True},
        "constraints": {"min_dimension": 256, "max_dimension": 2048, "dimension_multiple": 32,
                        "min_frames": 73, "max_frames": 362, "frame_step": 17, "max_reference_images": 9,
                        "max_image_bytes": IMAGE_LIMIT, "max_total_image_bytes": UPLOAD_LIMIT,
                        "max_image_pixels": PIXEL_LIMIT, "image_formats": list(MEDIA_TYPES), "concurrency": 1},
    }


def _not_found():
    return HTTPException(404, detail="ジョブまたは動画が見つかりません。")


def _busy():
    return HTTPException(409, detail="GPU は使用中です。処理の終了後に再試行してください。")


class Service:
    def __init__(self, *, outputs=None, logs=None):
        self.outputs = outputs
        self.logs = logs
        self.lock = threading.Lock()
        self.jobs = {}
        self.videos = {}
        self.active = None

    def start(self, body):
        with self.lock:
            if self.active is not None:
                raise _busy()
        directory = tempfile.TemporaryDirectory(prefix="h3-video-")
        ownership = GPUOwnership()
        ownership.engine = "h3"
        try:
            try:
                options = JobInput.model_validate_json(body)
                request = options.prepare(Path(directory.name))
            except (ValueError, bridge.H3BridgeError) as exc:
                raise HTTPException(422, detail="動画の設定、画像データ、参照タグを確認してください。") from exc
            root = installed_runtime_root()
            if request.acceleration.model_variant not in installed_profiles(root):
                raise HTTPException(503, detail="指定した H3 モデルと実行環境を準備してください。")
            with self.lock:
                if self.active is not None or not ownership.acquire():
                    raise _busy()
                if self.outputs is None or self.logs is None:
                    from modules.paths_internal import data_path
                    self.outputs = Path(data_path) / "outputs" / "minimax_h3"
                    self.logs = Path(data_path) / "logs" / "minimax_h3"
                identifier = str(uuid.uuid4())
                job = dict(id=identifier, status="running", stage="queued", current=0, total=100, error=None, metadata={})
                worker = threading.Thread(
                    target=self._generate, args=(job, request, root, ownership, directory, options.runtime_profile), daemon=True,
                )
                worker.start()
                self.active = identifier
                self.jobs[identifier] = job
                if len(self.jobs) > 64:
                    oldest = next(iter(self.jobs))
                    del self.jobs[oldest]
                    self.videos.pop(oldest, None)
            return {"id": identifier, "status": "running"}
        except BaseException:
            try:
                directory.cleanup()
            finally:
                ownership.release()
            raise

    def _generate(self, job, request, root, ownership, directory, runtime_profile=bridge.RUNTIME_PROFILE_AUTO):
        identifier = job["id"]
        started = time.monotonic()
        result = {}
        try:
            device_peak = None
            with directory, device_meter() as sample:
                runtime_profile = bridge.select_runtime_profile(request, root, runtime_profile)
                for event in bridge.run_generation(
                    request, root, bridge.H3_SERVER_URL, self.logs, self.outputs,
                    runtime_profile=runtime_profile, ownership=ownership, submission_id=identifier, capture_handoff=False,
                ):
                    if event["stage"] in {"running", "complete"}:
                        used = sample()
                        if used is not None:
                            device_peak = max(device_peak or 0.0, used)
                    with self.lock:
                        if job["stage"] != "cancelling" and event["stage"] != "complete":
                            job.update(stage=event["stage"], current=int(100 * event["progress"]))
                    if event["stage"] == "complete":
                        result = event
            path, identity = self._video_path(Path(result["path"]).name)
            if Path(result["path"]).resolve() != path:
                raise ValueError("Unregistered video output")
            width, height = request.dimensions
            metadata = {
                "width": width, "height": height, "frames": request.frame_count, "fps": bridge.H3_FPS,
                "seed": result["seed"], "preset": request.resolved_preset, "model_profile": request.acceleration.model_variant,
                "runtime_profile": runtime_profile,
                "include_audio": request.include_audio, "conditioning_cache_hit": result["conditioning_cache_hit"],
                "elapsed_seconds": round(time.monotonic() - started, 3), "peak_vram_gib": result["peak_vram_gib"],
                "device_peak_vram_gib": device_peak,
                "output_filename": path.name, "video_url": f"{BASE}/jobs/{identifier}/video",
            }
            outcome = dict(status="complete", stage="complete", current=100, metadata=metadata)
        except bridge.H3GenerationCancelled:
            outcome = dict(status="cancelled", stage="cancelled")
        except Exception:
            _LOG.exception("H3 video job %s failed", identifier)
            outcome = dict(status="error", stage="error", error="動画の生成に失敗しました。Forge Neo のログを確認してください。")
        finally:
            try:
                bridge.release_generation_ownership(ownership, identifier)
            except Exception:
                _LOG.exception("H3 cleanup failed for job %s", identifier)
                outcome = dict(status="error", stage="error", error="GPU の終了処理に失敗しました。Forge Neo のログを確認してください。")
        with self.lock:
            if outcome["status"] == "complete":
                self.videos[identifier] = identity
            job.update(outcome)
            self.active = None

    def poll(self, identifier):
        with self.lock:
            if identifier not in self.jobs:
                raise _not_found()
            return dict(self.jobs[identifier])

    def cancel(self, identifier):
        with self.lock:
            if identifier not in self.jobs:
                raise _not_found()
            job = self.jobs[identifier]
            if self.active != identifier or job["stage"] == "cancelling":
                return dict(job)
            job["stage"] = "cancelling"
        try:
            bridge.cancel_generation(identifier, bridge.H3_SERVER_URL)
        except (bridge.H3BridgeError, OSError):
            # The bridge retries a pending cancellation while polling the same prompt.
            _LOG.warning("H3 cancellation pending for %s", identifier)
        return self.poll(identifier)

    def _video_path(self, name):
        try:
            path = self.outputs.resolve() / name
            if Path(name).name != name or path.suffix.lower() != ".mp4" or path.resolve() != path or not path.is_file():
                raise _not_found()
            info = path.stat()
        except (OSError, RuntimeError) as exc:
            raise _not_found() from exc
        if info.st_nlink != 1:
            raise _not_found()
        return path, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def video(self, identifier):
        job = self.poll(identifier)
        if job["status"] != "complete":
            raise _not_found()
        path, identity = self._video_path(job["metadata"]["output_filename"])
        with self.lock:
            if self.videos.get(identifier) != identity:
                raise _not_found()
        return FileResponse(path, media_type="video/mp4", filename=path.name)


SERVICE = Service()


def register_api(app):
    def authenticate(request: Request):
        require_api_auth(request)

    router = APIRouter(prefix=BASE, dependencies=[Depends(authenticate)])

    @router.post("/jobs", status_code=202)
    async def start(request: Request):
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > BODY_LIMIT:
                raise HTTPException(422, detail="画像データが大きすぎます。")
            body.extend(chunk)
        try:
            return await run_in_threadpool(SERVICE.start, body)
        except gpu_fault.GPUFaultError as exc:
            raise HTTPException(503, detail=gpu_fault.MESSAGE) from exc

    router.add_api_route("/capabilities", capabilities, methods=["GET"])
    router.add_api_route("/jobs/{identifier}", SERVICE.poll, methods=["GET"])
    router.add_api_route("/jobs/{identifier}/video", SERVICE.video, methods=["GET"])
    router.add_api_route("/jobs/{identifier}/cancel", SERVICE.cancel, methods=["POST"])
    app.include_router(router)
