"""Bounded, process-local H3 conditioning. Also installed as a standalone ComfyUI node pack."""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import tempfile
from collections import OrderedDict
from pathlib import Path


def conditioning_key(*, prompt, mode, images, width, height, frames, fps, te_sha256, vae_sha256, preprocessing):
    fields = [prompt, mode, images, width, height, frames, fps, te_sha256, vae_sha256, preprocessing]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def workflow_key(request, runtime_root, prepared, files, *, check_cancel=None):
    from modules_forge.local_assets import file_identity
    from modules_forge.minimax_h3_bridge import H3_FPS
    from modules_forge.minimax_h3_runtime import model_root

    if not request.cache_enabled:
        return ""
    models = model_root(runtime_root)
    vae = "Video Encoder VAE" if "Video Encoder VAE" in files and request.video_mode == "ref2v" else "Video VAE"
    image_root = (runtime_root / "input").resolve()
    names = ([prepared.get("first_frame"), prepared.get("last_frame")] if request.mode == "keyframes"
             else prepared.get("images", []))
    images = []
    for name in names:
        if not name:
            images.append(None)  # Last-frame-only and first-frame-only are different conditions.
            continue
        path = (image_root / name).resolve(strict=True)
        if not path.is_relative_to(image_root):
            raise ValueError("H3 の入力画像が保存領域の外を指しています。")
        with path.open("rb") as stream:
            images.append(hashlib.file_digest(stream, "sha256").hexdigest())
    width, height = request.dimensions
    return conditioning_key(
        prompt=request.prompt, mode=request.video_mode, images=images, width=width, height=height,
        frames=request.frame_count, fps=H3_FPS,
        te_sha256=file_identity(models.joinpath(*files["Qwen3-VL 32B"]), check_cancel=check_cancel)["sha256"],
        vae_sha256=file_identity(models.joinpath(*files[vae]), check_cancel=check_cancel)["sha256"],
        preprocessing=f"h3-v1:{request.ref_image_size}",
    )


def install_conditioning(runtime_root: Path, *, verify_only: bool = False) -> Path:
    from modules_forge.minimax_h3_runtime import CONDITION_PACK

    root = runtime_root.resolve(strict=True)
    target = root / "custom_nodes" / CONDITION_PACK
    if not (root / "main.py").is_file() or target.resolve() != target or target.is_symlink():
        raise ValueError("H3 条件キャッシュの導入先を確認してください。")
    source = Path(__file__).read_bytes()
    if not verify_only and not target.exists():
        target.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as stage:
            package = Path(stage) / CONDITION_PACK
            package.mkdir()
            (package / "__init__.py").write_bytes(source)
            os.rename(package, target)
    node = target / "__init__.py"
    if (node.resolve() != node or not node.is_file() or node.read_bytes() != source
            or any(child.name not in {"__init__.py", "__pycache__"} or child.resolve() != child
                   for child in target.iterdir())):
        raise ValueError("H3 条件キャッシュが同梱版と異なります。変更を退避してください。")
    return target


def _cpu(value):
    import torch

    if torch.is_tensor(value):
        return value.detach().to(device="cpu", copy=True).contiguous()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(v) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("Unsupported H3 conditioning type")


class ConditionCache:
    """The single ComfyUI prompt executor stores immutable CPU data, never models or sampler state."""

    def __init__(self, max_bytes=256 * 1024**2, max_entries=8):
        self.entries = OrderedDict()
        self.max_bytes = max_bytes
        self.max_entries = max_entries

    def put(self, key, positive):
        import torch

        if not key:
            return
        buffer = io.BytesIO()
        torch.save(_cpu(positive), buffer)
        data = buffer.getvalue()
        if len(data) > self.max_bytes:
            return
        self.entries[key] = data, hashlib.sha256(data).digest()
        self.entries.move_to_end(key)
        while len(self.entries) > self.max_entries or sum(len(v[0]) for v in self.entries.values()) > self.max_bytes:
            self.entries.popitem(last=False)

    def get(self, key):
        import torch

        if not key or key not in self.entries:
            return None
        try:
            data, checksum = self.entries[key]
            if hashlib.sha256(data).digest() != checksum:
                raise ValueError("H3 condition checksum mismatch")
            positive = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, TypeError, ValueError, EOFError, IndexError, KeyError, pickle.UnpicklingError):
            del self.entries[key]
            return None
        self.entries.move_to_end(key)
        return positive

    def clear(self):
        self.entries.clear()


CACHE = ConditionCache()


def empty_latent(width, height, length):
    from comfy_extras.nodes_minimax_h3 import _empty_av_latent

    return _empty_av_latent(width, height, length)[0]


class AikimiH3Prompt:
    """Do not allow ComfyUI's own output cache to bypass a miss or an explicit opt-out."""

    RETURN_TYPES = ("STRING",)
    FUNCTION = "execute"
    CATEGORY = "Aikimi/H3"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"prompt": ("STRING", {"multiline": True})}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def execute(self, prompt):
        return (prompt,)


class AikimiH3Conditioning:
    """Lazy links prevent even loading CLIP or the input VAE when the complete condition is present."""

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    FUNCTION = "execute"
    CATEGORY = "Aikimi/H3"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "key": ("STRING",), "width": ("INT",), "height": ("INT",), "length": ("INT",),
            "positive": ("CONDITIONING", {"lazy": True}), "latent": ("LATENT", {"lazy": True}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")  # Never cache a job result, sample, or hit receipt.

    def check_lazy_status(self, key, positive=None, latent=None, **kwargs):
        import torch

        if positive is None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.restored = CACHE.get(key)
        if self.restored is not None:
            return []
        return [name for name, value in (("positive", positive), ("latent", latent)) if value is None]

    def execute(self, key, width, height, length, positive=None, latent=None):
        hit = self.restored is not None
        if hit:
            positive, self.restored = self.restored, None
            latent = empty_latent(width, height, length)
        else:
            if positive is None or latent is None:
                raise ValueError("H3 conditioning is incomplete")
            CACHE.put(key, positive)
        return {"ui": {"conditioning_cache_hit": [hit]}, "result": (positive, latent)}


class AikimiH3VideoStats:
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "execute"
    CATEGORY = "Aikimi/H3"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("VIDEO",)}}

    def execute(self, video):
        import torch

        peak = round(torch.cuda.max_memory_reserved() / 1024**3, 3) if torch.cuda.is_available() else None
        return {"ui": {"peak_vram_gib": [peak]}, "result": (video,)}


NODE_CLASS_MAPPINGS = {
    "AikimiH3Prompt": AikimiH3Prompt,
    "AikimiH3Conditioning": AikimiH3Conditioning,
    "AikimiH3VideoStats": AikimiH3VideoStats,
}
