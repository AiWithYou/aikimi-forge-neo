from __future__ import annotations

import atexit
import copy
import ctypes
import functools
import hashlib
import html
import json
import logging
import math
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
import urllib.parse
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from modules.aikimi_security.redaction import sanitized_subprocess_environment
from modules_forge import minimax_h3_fun_control as fun_control
from modules_forge import minimax_h3_handoff as workflow_handoff
from modules_forge import minimax_h3_hybrid as hybrid
from modules_forge import minimax_h3_negpip_cache as negpip_cache
from modules_forge import minimax_h3_orbit_assets as orbit_assets
from modules_forge import minimax_h3_pending as pending_jobs
from modules_forge import minimax_h3_union2_vae as union2_vae
from modules_forge.gpu_ownership import GPUOwnership, release_forge_vram
from modules_forge.minimax_h3_acceleration import FAST_VAE_PACK, SPARSE_COMMIT, H3Acceleration
from modules_forge.minimax_h3_clipcache import CLIP_CACHE_PACK, CLIP_CACHE_REVISION, require_clipcache
from modules_forge.minimax_h3_handoff_store import PACK as HANDOFF_PACK
from modules_forge.minimax_h3_negpip import NEGPIP_NODE, NEGPIP_PACK, custom_node_whitelist, install_bundled_negpip
from modules_forge.minimax_h3_runtime import (
    ACCELERATOR_PACK,
    CONDITION_PACK,
    SERVER_URL,
    installed_runtime_root,
    managed_runtime_root,
    model_root,
    require_accelerator,
    require_managed_revision,
    runtime_manifest,
    setup_lock,
)

H3_FPS = 24
H3_MIN_SECONDS = 3.0
H3_MAX_SECONDS = 15.0
H3_SERVER_URL = SERVER_URL
H3_FL_MODEL = H3_REF_MODEL = "minimax_h3_hybrid_fl2va_ref2va_b25-49_w4a8_mixed.safetensors"
H3_TEXT_ENCODER = "qwen3vl_32b_minimax_h3_w4a8_g16.safetensors"
H3_VIDEO_VAE = "minimax_h3_lightvae_lite_vae_int8_convrot.safetensors"
H3_DECODE_VAE = "minimax_h3_sol_vae_int8_convrot.safetensors"
FL_TURBO = "minimax_h3_fl2v_turbo_8step_v1.2_768p_pruned_avg_rank_24_bf16.safetensors"
REF_TURBO = "minimax_h3_ref2v_turbo_fusion_8step_v1.0_lite_r32_pruned_comfyui.safetensors"
H3_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
H3_MINIMUM_COMFY_COMMIT = "9d14e3326bcb3e7ada2afbd12ec6d19cd92c9935"
LIGHT_VAE_COMMIT = "1d9cec9e8cab32f26360254031c967d25e3fbc6b"


def required_core_commit(acceleration: H3Acceleration) -> str:
    if acceleration.video_vae in {"light_int8", "light_fp32", "lynnreal"}:
        return LIGHT_VAE_COMMIT
    return SPARSE_COMMIT if acceleration.attention != "dense" else H3_MINIMUM_COMFY_COMMIT


H3_HISTORY_METADATA_MAX_BYTES = 1024 * 1024
H3_STATUS_POLL_MAX_FAILURES = 3

RUNTIME_PROFILE_AUTO = "auto"
RUNTIME_PROFILE_FAST = "fast"
RUNTIME_PROFILE_LOW_COMMIT = "low_commit"
RUNTIME_PROFILE_LOW_RAM = "low_ram"
RUNTIME_PROFILE_RAM = "ram"
RUNTIME_PROFILES = {RUNTIME_PROFILE_FAST, RUNTIME_PROFILE_LOW_COMMIT, RUNTIME_PROFILE_LOW_RAM, RUNTIME_PROFILE_RAM}
RUNTIME_PROFILE_LABELS = {
    RUNTIME_PROFILE_FAST: "高速（Pinned Memory + Async 2）",
    RUNTIME_PROFILE_LOW_COMMIT: "コミット節約（Pinned無効 + Async 2）",
    RUNTIME_PROFILE_LOW_RAM: "省RAM（cacheなし + Pinned/Async無効）",
    RUNTIME_PROFILE_RAM: "RAM保持（64GB以上・ファイル逐次読込を抑制）",
}

MODE_TEXT = "text"
MODE_KEYFRAMES = "keyframes"
MODE_REFERENCES = "references"
MODE_ORBIT = "orbit"
MODES = {MODE_TEXT, MODE_KEYFRAMES, MODE_REFERENCES, MODE_ORBIT}

ASPECTS = ("21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
QUALITY_DIMENSIONS: dict[str, dict[str, tuple[int, int]]] = {
    "draft": {
        "21:9": (672, 288),
        "16:9": (608, 352),
        "4:3": (512, 384),
        "1:1": (448, 448),
        "3:4": (384, 512),
        "9:16": (352, 608),
    },
    "preview": {
        "21:9": (960, 416),
        "16:9": (864, 480),
        "4:3": (736, 544),
        "1:1": (640, 640),
        "3:4": (544, 736),
        "9:16": (480, 864),
    },
    "balanced": {
        "21:9": (1120, 480),
        "16:9": (960, 544),
        "4:3": (832, 640),
        "1:1": (736, 736),
        "3:4": (640, 832),
        "9:16": (544, 960),
    },
    "native": {
        "21:9": (1344, 576),
        "16:9": (1344, 768),
        "4:3": (1024, 768),
        "1:1": (768, 768),
        "3:4": (768, 1024),
        "9:16": (768, 1344),
    },
}

REQUIRED_NODE_TYPES = {
    "BasicGuider",
    "BasicScheduler",
    "CLIPLoader",
    "CreateVideo",
    "GetVideoComponents",
    "KSamplerSelect",
    "LoadAudio",
    "LoadImage",
    "LoadVideo",
    "LoraLoaderModelOnly",
    "MiniMaxH3SigmaShift",
    "MiniMaxH3Accelerator",
    "AikimiH3Prompt",
    "AikimiH3Conditioning",
    "AikimiH3VideoStats",
    "MiniMaxH3ImageToVideo",
    "MiniMaxH3ReferenceToVideo",
    "ModelAttentionBackend",
    "RandomNoise",
    "SamplerCustomAdvanced",
    "SaveVideo",
    "UNETLoader",
    "VAEDecode",
    "VAEDecodeAudio",
    "VAELoader",
}

MODEL_FILES = {
    "FL2VA": ("diffusion_models", H3_FL_MODEL),
    "Ref2VA": ("diffusion_models", H3_REF_MODEL),
    "Qwen3-VL 32B": ("text_encoders", H3_TEXT_ENCODER),
    "Video VAE": ("vae", H3_VIDEO_VAE),
    "Video Decoder VAE": ("vae", H3_DECODE_VAE),
    "FL Turbo": ("loras", FL_TURBO),
    "Ref Turbo": ("loras", REF_TURBO),
    "Audio VAE": ("vae", H3_AUDIO_VAE),
}

_MANAGED_PROCESS: subprocess.Popen | None = None
_MANAGED_PROCESS_IDENTITY: tuple[Path, str] | None = None
_PROCESS_LOCK = threading.Lock()
_RUNTIME_LIFECYCLE_LOCK = threading.RLock()
_RUNTIME_SETUP_ACTIVE = False
_CANCELLED_JOB_LOCK = threading.Lock()
_CANCELLED_JOB_IDS: set[str] = set()
_CANCEL_ACK_IDS: set[str] = set()
_ACTIVE_GENERATION_LOCK = threading.Lock()
_ACTIVE_GENERATION_IDS: set[str] = set()
_GPU_OWNERSHIPS: dict[str, GPUOwnership] = {}
_LOG = logging.getLogger(__name__)
_TERMINAL_JOB_STATUSES = {"completed", "success", "failed", "error", "cancelled", "canceled"}


class H3BridgeError(RuntimeError):
    """A user-actionable MiniMax H3 bridge error."""


class H3GenerationCancelled(H3BridgeError):
    """The user intentionally stopped an in-flight MiniMax H3 generation."""


class H3JobNotFound(H3BridgeError):
    """A ComfyUI job endpoint no longer knows the requested prompt ID."""


class H3SubmissionRejected(H3BridgeError):
    """固定版の入力検証が投入前に拒否した要求。"""


class _WindowsPerformanceInformation(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_ulong),
        ("ProcessCount", ctypes.c_ulong),
        ("ThreadCount", ctypes.c_ulong),
    ]


def _local_commit_free_gib() -> float | None:
    if os.name != "nt":
        return None
    information = _WindowsPerformanceInformation()
    information.cb = ctypes.sizeof(information)
    try:
        get_performance_info = ctypes.windll.psapi.GetPerformanceInfo
        get_performance_info.argtypes = [
            ctypes.POINTER(_WindowsPerformanceInformation),
            ctypes.c_ulong,
        ]
        get_performance_info.restype = ctypes.c_int
        if not get_performance_info(ctypes.byref(information), information.cb):
            return None
    except (AttributeError, OSError, ValueError):
        return None
    if not information.PageSize or not information.CommitLimit:
        return None
    free_pages = max(0, int(information.CommitLimit) - int(information.CommitTotal))
    return free_pages * int(information.PageSize) / 1024**3


def _mark_cancelled_job(prompt_id: str) -> None:
    with _CANCELLED_JOB_LOCK:
        _CANCELLED_JOB_IDS.add(prompt_id)


def _is_cancelled_job(prompt_id: str) -> bool:
    with _CANCELLED_JOB_LOCK:
        return prompt_id in _CANCELLED_JOB_IDS


def _clear_cancelled_job(prompt_id: str) -> None:
    with _CANCELLED_JOB_LOCK:
        _CANCELLED_JOB_IDS.discard(prompt_id)
        _CANCEL_ACK_IDS.discard(prompt_id)


def _mark_active_generation(prompt_id: str) -> None:
    with _ACTIVE_GENERATION_LOCK:
        _ACTIVE_GENERATION_IDS.add(prompt_id)


def _clear_active_generation(prompt_id: str) -> None:
    with _ACTIVE_GENERATION_LOCK:
        _ACTIVE_GENERATION_IDS.discard(prompt_id)


def _active_generation_count() -> int:
    with _ACTIVE_GENERATION_LOCK:
        return len(_ACTIVE_GENERATION_IDS)


@dataclass(frozen=True)
class H3Request:
    mode: str
    prompt: str
    aspect: str = "16:9"
    quality: str = "preview"
    duration_seconds: float = H3_MIN_SECONDS
    steps: int = 8
    seed: int = -1
    scheduler: str = "simple"
    ref_image_size: str = "match"
    first_frame: str | None = None
    last_frame: str | None = None
    reference_images: tuple[str, ...] = ()
    reference_videos: tuple[str, ...] = ()
    reference_audios: tuple[str, ...] = ()
    acceleration: H3Acceleration = field(default_factory=H3Acceleration)
    control: fun_control.H3FunControl = field(default_factory=fun_control.H3FunControl)
    control_video: str | None = None
    orbit_strength: float = 1.0
    preset: str = "auto"
    include_audio: bool = True
    reuse_conditioning: bool = True

    @property
    def video_mode(self) -> str:
        if self.mode == MODE_REFERENCES:
            return "ref2v"
        if self.mode == MODE_KEYFRAMES:
            return "flf2v" if self.first_frame and self.last_frame else "i2v"
        return "orbit" if self.mode == MODE_ORBIT else "t2v"

    @property
    def turbo_enabled(self) -> bool:
        return (self.acceleration.uses_video_profile and self.mode != MODE_ORBIT
                and not self.acceleration.hybrid.enabled and self.preset != "standard_20step"
                and self.steps == 8 and self.scheduler == "simple")

    @property
    def resolved_preset(self) -> str:
        if self.preset != "auto":
            return self.preset
        return "quality" if self.video_mode == "flf2v" else "fast"

    @property
    def cache_enabled(self) -> bool:
        return (self.reuse_conditioning and self.mode != MODE_ORBIT
                and not self.acceleration.hybrid.enabled and not self.acceleration.negpip.enabled
                and self.acceleration.clip_cache == "off" and not self.reference_videos
                and not self.reference_audios)

    @property
    def dimensions(self) -> tuple[int, int]:
        return dimensions_for(self.aspect, self.quality)

    @property
    def frame_count(self) -> int:
        frames = snap_h3_frames(self.duration_seconds, orbit=self.mode == MODE_ORBIT)
        return self.acceleration.hybrid.frame_count(frames) if self.acceleration.hybrid.enabled else frames

    @property
    def effective_seconds(self) -> float:
        return self.frame_count / H3_FPS

    @property
    def has_audio(self) -> bool:
        return self.include_audio and self.mode != MODE_ORBIT

    @property
    def resolved_seed(self) -> int:
        if self.seed == -1:
            return secrets.randbelow(2**53)
        return self.seed


@dataclass
class _ServerMetadata:
    """Only the active listener's immutable results. Never cache free memory or local file presence."""

    runtime_root: Path
    process: tuple[int, float]
    acceleration: H3Acceleration
    system: tuple[str, tuple[str, ...], dict[str, str]]
    core_optimized: bool
    revision: str | None
    nodes: dict[str, Any] = field(default_factory=dict)
    ancestors: set[str] = field(default_factory=set)


_READINESS_CACHE: _ServerMetadata | None = None


def invalidate_readiness_cache() -> None:
    global _READINESS_CACHE
    with _RUNTIME_LIFECYCLE_LOCK:
        _READINESS_CACHE = None


@dataclass(frozen=True)
class RuntimeReadiness:
    runtime_root: Path | None
    server_url: str
    connected: bool
    comfy_version: str | None = None
    gpu_name: str | None = None
    vram_gib: float | None = None
    package_versions: dict[str, str] = field(default_factory=dict)
    runtime_args: tuple[str, ...] = ()
    ck_attention_available: bool = False
    core_revision: str | None = None
    h3_core_optimized: bool = False
    runtime_profile: str | None = None
    ram_free_gib: float | None = None
    ram_total_gib: float | None = None
    commit_free_gib: float | None = None
    model_files: dict[str, bool] = field(default_factory=dict)
    server_model_files: dict[str, bool] = field(default_factory=dict)
    missing_nodes: tuple[str, ...] = ()
    error: str | None = None
    connection_unavailable: bool = False
    acceleration: H3Acceleration = field(default_factory=H3Acceleration)
    node_schemas: dict[str, Any] = field(default_factory=dict)
    _metadata: _ServerMetadata | None = field(default=None, repr=False, compare=False)

    def _ready_for_model(self, model: str) -> bool:
        required = self.acceleration.required_files(model)
        return (
            self.connected
            and not self.missing_nodes
            and self.ck_attention_available
            and self.h3_core_optimized
            and all(self.model_files.get(name) for name in required)
            and all(self.server_model_files.get(name) for name in required)
        )

    @property
    def ready_for_fl2va(self) -> bool:
        return self._ready_for_model("FL2VA")

    @property
    def ready_for_ref2va(self) -> bool:
        return self._ready_for_model("Ref2VA")


@dataclass(frozen=True)
class HistoryItem:
    path: Path
    modified_at: float
    source: str
    size_bytes: int | None = None

    @property
    def public_id(self) -> str:
        """Return an opaque browser value without disclosing the local path."""

        normalized = os.path.normcase(os.fspath(self.path.resolve(strict=False)))
        return f"h3-{hashlib.sha256(normalized.encode('utf-8')).hexdigest()[:32]}"

    @property
    def label(self) -> str:
        stamp = datetime.fromtimestamp(self.modified_at).strftime("%m/%d %H:%M")
        return f"{stamp} · {self.path.name}"


def snap_h3_frames(seconds: float, *, orbit: bool = False) -> int:
    try:
        seconds = float(seconds)
    except (TypeError, ValueError, OverflowError) as exc:
        raise H3BridgeError("長さは秒数で指定してください。") from exc
    minimum = 3.0 if orbit else H3_MIN_SECONDS
    if not math.isfinite(seconds) or not minimum <= seconds <= H3_MAX_SECONDS:
        raise H3BridgeError(f"MiniMax H3 の長さは {minimum:g}〜15 秒で指定してください。")
    requested = max(5, int(seconds * H3_FPS + 0.5))
    return requested + (5 - requested % 17) % 17


def dimensions_for(aspect: str, quality: str) -> tuple[int, int]:
    if isinstance(quality, str) and quality.startswith("custom:"):
        from modules_forge.studio_dimensions import custom_dimensions
        try:
            width, height = quality.removeprefix("custom:").split("x")
            return custom_dimensions(width, height, maximum=2048, max_pixels=2048 * 2048)
        except ValueError as exc:
            raise H3BridgeError(f"カスタム解像度: {exc}") from exc
    if quality not in QUALITY_DIMENSIONS:
        raise H3BridgeError(f"未対応の品質プリセットです: {quality}")
    try:
        width, height = QUALITY_DIMENSIONS[quality][aspect]
    except KeyError as exc:
        raise H3BridgeError(f"未対応のアスペクト比です: {aspect}") from exc
    if width % 32 or height % 32:
        raise AssertionError("MiniMax H3 dimensions must be multiples of 32")
    return width, height


def normalize_file_list(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, os.PathLike)):
        return (os.fspath(value),)
    result: list[str] = []
    for item in value:
        if item is None:
            continue
        if isinstance(item, dict):
            item = item.get("path") or item.get("name")
        elif hasattr(item, "name"):
            item = item.name
        if item:
            result.append(os.fspath(item))
    return tuple(result)


def _integer_setting(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise H3BridgeError(f"{label} は整数で指定してください。")
    if isinstance(value, str) and not re.fullmatch(r"[+-]?[0-9]+", value.strip()):
        raise H3BridgeError(f"{label} は整数で指定してください。")
    try:
        number = int(value)
        if not isinstance(value, str) and number != value:
            raise ValueError("fractional integer setting")
    except (TypeError, ValueError, OverflowError) as exc:
        raise H3BridgeError(f"{label} は有限の整数で指定してください。") from exc
    return number


def validate_request(request: H3Request, *, require_media: bool = True) -> None:
    try:
        if not isinstance(request.acceleration, H3Acceleration):
            raise ValueError("H3 高速化設定の形式が不正です。")
        request.acceleration.validate()
        request.acceleration.checkpoint_for_mode(request.mode)
        if not isinstance(request.control, fun_control.H3FunControl):
            raise ValueError("Fun ControlNet設定の形式が不正です。")
        request.control.validate()
    except ValueError as exc:
        raise H3BridgeError(str(exc)) from exc
    if request.preset not in ("auto", "fast", "quality", "standard_20step"):
        raise H3BridgeError("動画プリセットが不正です。")
    if type(request.include_audio) is not bool or type(request.reuse_conditioning) is not bool:
        raise H3BridgeError("音声と条件再利用の設定が不正です。")
    if request.turbo_enabled and request.acceleration.attention != "dense":
        raise H3BridgeError("Reference Cache と Sol-Attn / SLA は併用できません。Attention を dense に戻してください。")
    if request.mode not in MODES:
        raise H3BridgeError("生成モードを選択してください。")
    if request.mode == MODE_ORBIT:
        if (
            isinstance(request.orbit_strength, bool)
            or not isinstance(request.orbit_strength, (int, float))
            or not math.isfinite(request.orbit_strength)
            or not 0 < request.orbit_strength <= 2
        ):
            raise H3BridgeError("Orbitの強さは0より大きく2以下で指定してください。")
        if require_media and not request.first_frame:
            raise H3BridgeError("360°周回に使う写真を追加してください。")
        if request.last_frame:
            raise H3BridgeError("360°周回は一枚の写真を両端に使います。終了画像は指定しません。")
        if request.acceleration.hybrid.enabled:
            raise H3BridgeError("360°周回は一周の動画を作ります。長尺生成をオフにしてください。")
    if require_media and request.control.enabled and not request.control_video:
        raise H3BridgeError("Fun ControlNetの制御動画を追加してください。")
    if not request.prompt or not request.prompt.strip():
        raise H3BridgeError("映像と音のプロンプトを入力してください。")
    if len(request.prompt) > 20_000:
        raise H3BridgeError("プロンプトが長すぎます。20,000文字以内にしてください。")
    dimensions_for(request.aspect, request.quality)
    snap_h3_frames(request.duration_seconds, orbit=request.mode == MODE_ORBIT)
    if request.acceleration.hybrid.enabled:
        try:
            request.acceleration.hybrid.frame_count(snap_h3_frames(request.duration_seconds))
        except ValueError as exc:
            raise H3BridgeError(str(exc)) from exc
        if request.control.enabled:
            raise H3BridgeError("長尺生成ではFun ControlNetをオフにしてください。")
        if request.reference_videos or request.reference_audios:
            raise H3BridgeError("長尺生成の参照素材には画像を指定してください。")
    steps = _integer_setting(request.steps, "Steps")
    seed = _integer_setting(request.seed, "Seed")
    if not 1 <= steps <= 100:
        raise H3BridgeError("Steps は 1〜100 で指定してください。")
    if request.acceleration.hybrid.enabled and request.acceleration.hybrid.switch_step > steps:
        raise H3BridgeError("長尺の切替ステップはSteps以下にしてください。")
    if seed < -1 or seed >= 2**63:
        raise H3BridgeError("Seed は -1、または 0〜2^63-1 で指定してください。")
    if request.scheduler not in {"simple", "beta", "normal"}:
        raise H3BridgeError("Scheduler は simple / beta / normal から選択してください。")
    if request.ref_image_size not in {"match", "max"}:
        raise H3BridgeError("参照画像サイズは match または max を選択してください。")

    if require_media and request.mode == MODE_KEYFRAMES and not (request.first_frame or request.last_frame):
        raise H3BridgeError("キーフレームモードでは開始画像または終了画像を追加してください。")

    if request.mode == MODE_REFERENCES:
        image_count = len(request.reference_images)
        video_count = len(request.reference_videos)
        audio_count = len(request.reference_audios)
        if image_count > 9:
            raise H3BridgeError("参照画像は最大9枚です。")
        if video_count > 3:
            raise H3BridgeError("参照動画は最大3本です。")
        if audio_count > 3:
            raise H3BridgeError("参照音声は最大3本です。")
        if image_count + video_count + audio_count > 12:
            raise H3BridgeError("参照素材は合計12個までです。")
        if require_media and not image_count and not video_count:
            raise H3BridgeError("参照モードには画像または動画が必要です。音声だけでは生成できません。")


def normalize_loopback_url(url: str) -> str:
    parsed = urllib.parse.urlsplit((url or "").strip())
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise H3BridgeError("H3 backend は安全のため 127.0.0.1 / localhost の HTTP URL のみ利用できます。")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise H3BridgeError("H3 backend URL に認証情報、query、fragmentは指定できません。")
    if parsed.path not in {"", "/"}:
        raise H3BridgeError("H3 backend URL にはパスを付けないでください。")
    try:
        port = parsed.port or 80
    except ValueError as exc:
        raise H3BridgeError("H3 backend のポート番号が不正です。") from exc
    return f"http://{parsed.hostname}:{port}"


def _local_filesystem_path(value: str | os.PathLike[str], label: str) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(os.fspath(value)))
    normalized = expanded.replace("/", "\\")
    if normalized.startswith("\\\\"):
        raise H3BridgeError(f"{label}にUNCネットワークパスは使用できません。ローカルディスクを指定してください。")
    path = Path(expanded)
    if os.name == "nt" and path.drive:
        drive_root = path.drive.rstrip("\\/") + "\\"
        drive_type = int(ctypes.windll.kernel32.GetDriveTypeW(drive_root))
        if drive_type == 4:
            raise H3BridgeError(
                f"{label}にネットワークドライブ {path.drive} は使用できません。ローカルディスクを指定してください。"
            )
        if drive_type in {0, 1}:
            raise H3BridgeError(f"{label}のドライブ種別を確認できません: {path.drive}")
    return path


def _resolve_local_path(value: str | os.PathLike[str], label: str) -> Path:
    unresolved = _local_filesystem_path(value, label)
    resolved = unresolved.resolve()
    _local_filesystem_path(resolved, label)
    return resolved


def resolve_runtime_root(value: str | os.PathLike[str] | None) -> Path:
    if not value:
        raise H3BridgeError("ComfyUI のフォルダーを指定してください。")
    root = _resolve_local_path(value, "ComfyUI runtime")
    if root == managed_runtime_root() and installed_runtime_root() is None:
        raise H3BridgeError("H3 Studioの「環境とモデルを準備」を実行してください。")
    if not (root / "main.py").is_file():
        raise H3BridgeError(f"ComfyUI main.py が見つかりません: {root}")
    _resolve_local_path(root / "main.py", "ComfyUI main.py")
    if not (root / "models").is_dir():
        raise H3BridgeError(f"ComfyUI models フォルダーが見つかりません: {root}")
    return root


def model_file_status(runtime_root: Path | None, acceleration: H3Acceleration | None = None) -> dict[str, bool]:
    files = (acceleration or H3Acceleration()).model_files(MODEL_FILES)
    if runtime_root is None:
        return {name: False for name in files}
    try:
        models = model_root(runtime_root)
    except ValueError as exc:
        raise H3BridgeError(str(exc)) from exc
    return {
        name: (Path(acceleration.checkpoint).is_file() if acceleration and acceleration.checkpoint and name == acceleration.checkpoint_mode else (models / directory / filename).is_file())
        for name, (directory, filename) in files.items()
    }


def server_model_file_status(nodes: dict[str, Any], acceleration: H3Acceleration | None = None) -> dict[str, bool]:
    loader_inputs = {
        "UNETLoader": "unet_name",
        "CLIPLoader": "clip_name",
        "VAELoader": "vae_name",
        "LoraLoaderModelOnly": "lora_name",
    }
    choices: dict[str, set[str]] = {}
    for node_name, input_name in loader_inputs.items():
        try:
            spec = nodes[node_name]["input"]["required"][input_name]
            values = spec[1].get("options", []) if spec[0] == "COMBO" else spec[0]
        except (KeyError, IndexError, TypeError):
            values = []
        choices[node_name] = {str(value) for value in values if isinstance(value, str)}
    loaders = {"diffusion_models": "UNETLoader", "text_encoders": "CLIPLoader", "vae": "VAELoader",
               "loras": "LoraLoaderModelOnly"}
    return {
        name: filename in choices[loaders[directory]]
        for name, (directory, filename) in (acceleration or H3Acceleration()).model_files(MODEL_FILES).items()
    }


def ck_attention_available(nodes: dict[str, Any]) -> bool:
    try:
        definition = nodes["ModelAttentionBackend"]["input"]["required"]["attention"]
        # ComfyUIはV1の列挙値とV3のCOMBO/optionsを同じAPIで返す。
        values = definition[1].get("options", ()) if definition[0] == "COMBO" else definition[0]
    except (KeyError, IndexError, TypeError):
        return False
    return "comfy kitchen attention" in values


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version)[:3])


def _cli_option_value(arguments: Sequence[str], option: str) -> str | None:
    values = _cli_option_values(arguments, option)
    return values[0] if len(values) == 1 else None


def _cli_option_values(arguments: Sequence[str], option: str) -> tuple[str, ...]:
    values: list[str] = []
    for index, argument in enumerate(arguments):
        if argument.startswith(f"{option}="):
            values.append(argument.split("=", 1)[1])
        if argument == option:
            if index + 1 < len(arguments) and not arguments[index + 1].startswith("--"):
                values.append(arguments[index + 1])
            else:
                values.append("")
    return tuple(values)


def _runtime_arguments_are_allowed(arguments: Sequence[str]) -> bool:
    value_options = {
        "--async-offload",
        "--listen",
        "--port",
        "--preview-method",
        "--reserve-vram",
        "--vram-headroom",
        "--whitelist-custom-nodes",
        "--extra-model-paths-config",
    }
    flag_options = {
        "--cache-classic",
        "--disable-dynamic-vram",
        "--auto-launch",
        "--cache-none",
        "--disable-all-custom-nodes",
        "--disable-api-nodes",
        "--disable-async-offload",
        "--disable-pinned-memory",
        "--disable-comfy-compiler",
    }
    try:
        arguments = union2_vae.strip_selected_fast(tuple(str(argument) for argument in arguments))
    except ValueError:
        return False
    whitelist = custom_node_whitelist(arguments)
    if whitelist is None or set(whitelist) - {HANDOFF_PACK, ACCELERATOR_PACK, CONDITION_PACK, FAST_VAE_PACK, NEGPIP_PACK, CLIP_CACHE_PACK, negpip_cache.PACK, hybrid.PACK, orbit_assets.PACK}:
        return False
    index = 0
    saw_main = False
    while index < len(arguments):
        argument = arguments[index]
        if not argument.startswith("--"):
            if index == 0 and Path(argument).name.lower() == "main.py":
                saw_main = True
                index += 1
                continue
            return False
        option, has_equals, _ = argument.partition("=")
        if option in flag_options:
            if has_equals:
                return False
            index += 1
            continue
        if option not in value_options:
            return False
        if option == "--extra-model-paths-config":
            if has_equals:
                index += 1
                continue
            index += 1
            if index >= len(arguments) or arguments[index].startswith("--"):
                return False
            while index < len(arguments) and not arguments[index].startswith("--"):
                index += 1
            continue
        if option == "--whitelist-custom-nodes":
            index += 1
            while index < len(arguments) and not arguments[index].startswith("--"):
                index += 1
            continue
        if has_equals:
            index += 1
            continue
        if index + 1 < len(arguments) and not arguments[index + 1].startswith("--"):
            index += 2
            continue
        if option == "--async-offload":
            index += 1
            continue
        return False
    return saw_main


def runtime_profile_from_args(
    arguments: Sequence[str],
    expected_port: int | None = None,
) -> str | None:
    try:
        arguments = union2_vae.strip_selected_fast(tuple(str(argument) for argument in arguments))
    except ValueError:
        return None
    async_value = _cli_option_value(arguments, "--async-offload")
    if async_value == "":
        async_value = "2"
    headroom_value = _cli_option_value(arguments, "--vram-headroom")
    try:
        reserve_matches = float(_cli_option_value(arguments, "--reserve-vram") or "nan") == 2.0
        if _cli_option_values(arguments, "--disable-dynamic-vram"):
            headroom_matches = headroom_value is None or float(headroom_value) == 0.0
        else:
            headroom_matches = headroom_value is not None and float(headroom_value) == 2.0
        port_matches = (
            expected_port is None
            or int(_cli_option_value(arguments, "--port") or "-1") == expected_port
        )
    except ValueError:
        return None
    forbidden = {
        "--cpu",
        "--fast",
        "--fast-disk",
        "--gpu-only",
        "--highvram",
        "--novram",
    }
    common_profile = (
        _runtime_arguments_are_allowed(arguments)
        and len(_cli_option_values(arguments, "--listen")) == 1
        and _cli_option_value(arguments, "--listen") == "127.0.0.1"
        and len(_cli_option_values(arguments, "--port")) == 1
        and port_matches
        and len(_cli_option_values(arguments, "--disable-all-custom-nodes")) == 1
        and len(_cli_option_values(arguments, "--disable-api-nodes")) == 1
        and len(_cli_option_values(arguments, "--reserve-vram")) == 1
        and reserve_matches
        and len(_cli_option_values(arguments, "--preview-method")) == 1
        and _cli_option_value(arguments, "--preview-method") == "none"
        and len(_cli_option_values(arguments, "--vram-headroom")) <= 1
        and len(_cli_option_values(arguments, "--disable-comfy-compiler")) <= 1
        and headroom_matches
        and not any(_cli_option_values(arguments, option) for option in forbidden)
    )
    if not common_profile:
        return None
    cache_options = ("--cache-none", "--cache-lru", "--cache-classic")
    if (
        len(_cli_option_values(arguments, "--disable-dynamic-vram")) == 1
        and len(_cli_option_values(arguments, "--cache-classic")) == 1
        and len(_cli_option_values(arguments, "--disable-async-offload")) == 1
        and len(_cli_option_values(arguments, "--disable-pinned-memory")) == 1
        and not any(_cli_option_values(arguments, option) for option in (
            "--cache-none", "--cache-lru", "--async-offload"
        ))
    ):
        return RUNTIME_PROFILE_RAM
    if _cli_option_values(arguments, "--disable-dynamic-vram"):
        return None
    if (
        len(_cli_option_values(arguments, "--async-offload")) == 1
        and async_value == "2"
        and not _cli_option_values(arguments, "--disable-async-offload")
        and len(_cli_option_values(arguments, "--disable-pinned-memory")) <= 1
        and not any(_cli_option_values(arguments, option) for option in cache_options)
    ):
        return RUNTIME_PROFILE_LOW_COMMIT if "--disable-pinned-memory" in arguments else RUNTIME_PROFILE_FAST
    if (
        not _cli_option_values(arguments, "--async-offload")
        and len(_cli_option_values(arguments, "--disable-async-offload")) == 1
        and len(_cli_option_values(arguments, "--disable-pinned-memory")) == 1
        and len(_cli_option_values(arguments, "--cache-none")) == 1
        and not _cli_option_values(arguments, "--cache-lru")
        and not _cli_option_values(arguments, "--cache-classic")
    ):
        return RUNTIME_PROFILE_LOW_RAM
    return None


def _git_is_ancestor(runtime_root: Path, minimum_commit: str, revision: str) -> bool:
    result = subprocess.run(  # noqa: S603 - fixed local Git command
        ["git", "merge-base", "--is-ancestor", minimum_commit, revision],  # noqa: S607
        cwd=runtime_root,
        check=False,
        capture_output=True,
        timeout=5,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return result.returncode == 0


def h3_core_optimization_status(runtime_root: Path, minimum_commit: str = H3_MINIMUM_COMFY_COMMIT) -> tuple[bool, str | None]:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        revision_result = subprocess.run(  # noqa: S603 - fixed local Git command
            ["git", "rev-parse", "HEAD"],  # noqa: S607 - Git resolves from the managed PATH
            cwd=runtime_root,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            creationflags=creationflags,
        )
        revision = revision_result.stdout.strip() if revision_result.returncode == 0 else None
        if not revision:
            return False, None
        return _git_is_ancestor(runtime_root, minimum_commit, revision), revision
    except (OSError, subprocess.TimeoutExpired):
        return False, None


def _loopback_server_process(server_url: str) -> Any | None:
    normalized_url = normalize_loopback_url(server_url)
    port = urllib.parse.urlsplit(normalized_url).port or 80
    try:
        import psutil
    except ImportError as exc:
        raise H3BridgeError(f"H3 backend processを確認できません: {exc}") from exc
    try:
        listeners = [
            connection
            for connection in psutil.net_connections(kind="tcp")
            if connection.status == psutil.CONN_LISTEN
            and connection.laddr
            and int(connection.laddr.port) == port
        ]
    except (OSError, psutil.Error) as exc:
        raise H3BridgeError(f"H3 backend processを確認できません: {exc}") from exc
    if not listeners:
        return None

    loopback = [
        connection
        for connection in listeners
        if str(connection.laddr.ip).split("%", 1)[0] in {"127.0.0.1", "::1"}
    ]
    if len(loopback) != len(listeners):
        raise H3BridgeError(
            f"port {port} のprocessはloopback専用ではありません。H3 backendは127.0.0.1だけで起動してください。"
        )
    process_ids = {connection.pid for connection in loopback}
    if None in process_ids:
        raise H3BridgeError(f"port {port} を使用中のprocess IDを確認できません。")
    if len(process_ids) != 1:
        raise H3BridgeError(
            f"port {port} を複数のprocessが待ち受けています。H3 backendを1つだけ起動してください。"
        )
    process_id = process_ids.pop()
    try:
        return psutil.Process(process_id)
    except psutil.Error as exc:
        raise H3BridgeError(f"port {port} のprocessを確認できません: {exc}") from exc


def server_runtime_root(server_url: str, *, process: Any | None = None) -> Path | None:
    if process is None:
        process = _loopback_server_process(server_url)
    if process is None:
        return None
    port = urllib.parse.urlsplit(normalize_loopback_url(server_url)).port or 80
    try:
        import psutil
    except ImportError as exc:
        raise H3BridgeError(f"H3 backend processを確認できません: {exc}") from exc
    try:
        cwd = Path(process.cwd())
        for argument in process.cmdline()[1:]:
            candidate = Path(argument)
            if candidate.name.lower() != "main.py":
                continue
            main_path = candidate if candidate.is_absolute() else cwd / candidate
            if main_path.is_file():
                return _resolve_local_path(main_path.parent, "接続中のComfyUI runtime")
        if (cwd / "main.py").is_file():
            return _resolve_local_path(cwd, "接続中のComfyUI runtime")
    except (OSError, psutil.Error) as exc:
        raise H3BridgeError(f"port {port} のComfyUI processを確認できません: {exc}") from exc
    raise H3BridgeError(f"port {port} を使用中のprocessがComfyUI main.pyから起動されたことを確認できません。")


def _same_local_path(left: Path, right: Path) -> bool:
    return os.path.normcase(os.fspath(left.resolve())) == os.path.normcase(os.fspath(right.resolve()))


def _validated_prompt_id(value: str) -> str:
    try:
        normalized = str(uuid.UUID(value))
    except (ValueError, AttributeError, TypeError) as exc:
        raise H3BridgeError("H3のジョブIDが正規形式のUUIDではありません。") from exc
    if normalized != value:
        raise H3BridgeError("H3のジョブIDが正規形式のUUIDではありません。")
    return normalized


class ComfyH3Client:
    def __init__(self, server_url: str = H3_SERVER_URL, timeout: float = 15.0):
        self.server_url = normalize_loopback_url(server_url)
        self.timeout = timeout
        self.client_id = str(uuid.uuid4())
        self._client = httpx.Client(
            base_url=self.server_url,
            trust_env=False,
            timeout=timeout,
            limits=httpx.Limits(
                max_connections=1,
                max_keepalive_connections=1,
                keepalive_expiry=30.0,
            ),
        )

    def close(self) -> None:
        self._client.close()

    def _request_json(self, path: str, payload: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        body = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        try:
            response = self._client.request(
                "POST" if body is not None else "GET",
                path,
                content=body,
                headers=headers,
                timeout=self.timeout if timeout is None else timeout,
            )
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            raise H3BridgeError(f"ComfyUI に接続できません: {exc}") from exc
        if response.status_code >= 400:
            details = response.text
            try:
                parsed = json.loads(details)
                details = _format_comfy_error(parsed)
            except json.JSONDecodeError:
                pass
            error_type = H3JobNotFound if response.status_code == 404 else H3BridgeError
            if path == "/prompt" and response.status_code == 400:
                error_type = H3SubmissionRejected
            raise error_type(
                f"ComfyUI が要求を拒否しました (HTTP {response.status_code}): {details[:1200]}"
            )
        raw = response.content
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise H3BridgeError("ComfyUI から不正な応答を受信しました。") from exc

    def system_stats(self) -> dict[str, Any]:
        value = self._request_json("/system_stats")
        if not isinstance(value, dict):
            raise H3BridgeError("ComfyUI system_stats の形式が不正です。")
        return value

    def queue_counts(self) -> tuple[int, int]:
        value = self._request_json("/queue")
        if not isinstance(value, dict):
            raise H3BridgeError("ComfyUI queue の形式が不正です。")
        if "queue_running" not in value or "queue_pending" not in value:
            raise H3BridgeError("ComfyUI queue の必須項目がありません。空と推測しません。")
        running = value["queue_running"]
        pending = value["queue_pending"]
        if not isinstance(running, list) or not isinstance(pending, list):
            raise H3BridgeError("ComfyUI queue の形式が不正です。")
        return len(running), len(pending)

    def object_info(self, node_types: Sequence[str] | None = None, timeout: float = 8.0) -> dict[str, Any]:
        if node_types is None:
            value = self._request_json("/object_info", timeout=timeout)
            if not isinstance(value, dict):
                raise H3BridgeError("ComfyUI object_info の形式が不正です。")
            return value

        deadline = time.monotonic() + timeout
        nodes: dict[str, Any] = {}
        for class_type in sorted(set(node_types)):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise H3BridgeError("ComfyUI H3 node情報の取得が時間切れになりました。")
            value = self._request_json(
                f"/object_info/{urllib.parse.quote(class_type, safe='')}",
                timeout=remaining,
            )
            if not isinstance(value, dict):
                raise H3BridgeError(f"ComfyUI object_info/{class_type} の形式が不正です。")
            nodes.update(value)
        return nodes

    def submit(self, workflow: dict[str, Any], prompt_id: str) -> str:
        prompt_id = _validated_prompt_id(prompt_id)
        response = self._request_json(
            "/prompt",
            {
                "prompt": workflow,
                "client_id": self.client_id,
                "prompt_id": prompt_id,
                "extra_data": {"workflow_id": "forge-neo-minimax-h3-studio"},
            },
            timeout=90,
        )
        result = response.get("prompt_id") if isinstance(response, dict) else None
        if result != prompt_id:
            raise H3BridgeError("ComfyUIの応答IDが送信前に記録したIDと一致しません。記録したIDで照合します。")
        return str(result)

    def job(self, prompt_id: str) -> dict[str, Any]:
        prompt_id = _validated_prompt_id(prompt_id)
        value = self._request_json(f"/api/jobs/{urllib.parse.quote(prompt_id)}")
        if not isinstance(value, dict):
            raise H3BridgeError("ComfyUI job status の形式が不正です。")
        return value

    def history(self, prompt_id: str) -> dict[str, Any]:
        prompt_id = _validated_prompt_id(prompt_id)
        value = self._request_json(f"/history/{urllib.parse.quote(prompt_id)}")
        if not isinstance(value, dict):
            raise H3BridgeError("ComfyUI history の形式が不正です。")
        return value

    def cancel(self, prompt_id: str) -> None:
        if prompt_id:
            prompt_id = _validated_prompt_id(prompt_id)
            _mark_cancelled_job(prompt_id)
            pending_jobs.update(prompt_id, cancel_requested=True)
            response = self._request_json(f"/api/jobs/{urllib.parse.quote(prompt_id)}/cancel", {})
            if isinstance(response, dict) and response.get("cancelled") is True:
                pending_jobs.update(prompt_id, cancel_ack=True)
                with _CANCELLED_JOB_LOCK:
                    _CANCEL_ACK_IDS.add(prompt_id)


def _queue_counts(server_url: str) -> tuple[int, int]:
    client = ComfyH3Client(server_url)
    try:
        return client.queue_counts()
    finally:
        client.close()


def _server_api_responding(server_url: str) -> bool:
    client: ComfyH3Client | None = None
    try:
        client = ComfyH3Client(server_url, timeout=1.0)
        client.system_stats()
        return True
    except H3BridgeError:
        return False
    finally:
        if client is not None:
            client.close()


def _format_comfy_error(value: Any) -> str:
    if not isinstance(value, dict):
        return str(value)
    error = value.get("error")
    if isinstance(error, dict):
        parts = [error.get("message"), error.get("details")]
        node_errors = value.get("node_errors")
        if node_errors:
            parts.append(json.dumps(node_errors, ensure_ascii=False))
        return " / ".join(str(part) for part in parts if part)
    return str(error or value)


def _process_identity(process: Any) -> tuple[int, float]:
    import psutil

    try:
        return process.pid, process.create_time()
    except (psutil.Error, OSError) as exc:
        raise H3BridgeError("H3 backendの起動時刻を確認できません。") from exc


def _live_metadata(runtime_root: Path) -> _ServerMetadata | None:
    """Check the original PID without enumerating all TCP sockets."""
    with _RUNTIME_LIFECYCLE_LOCK:
        metadata = _READINESS_CACHE
        if metadata is None or metadata.runtime_root != runtime_root:
            return None
        import psutil

        try:
            process = psutil.Process(metadata.process[0])
            if (process.pid, process.create_time()) == metadata.process:
                return metadata
        except (psutil.Error, OSError):
            pass
        invalidate_readiness_cache()
        return None


def _server_signature(system: dict[str, Any]) -> tuple[str, tuple[str, ...], dict[str, str]]:
    args = system.get("argv") or ()
    versions = system.get("comfy_package_versions") or ()
    if not isinstance(args, (list, tuple)) or not isinstance(versions, (list, tuple)):
        raise H3BridgeError("ComfyUI system_stats の起動引数またはパッケージ情報が不正です。")
    packages = {
        str(item["name"]): str(item["installed"])
        for item in versions
        if isinstance(item, dict) and item.get("name") and item.get("installed")
    }
    return str(system.get("comfyui_version") or ""), tuple(map(str, args)), packages


def _memory_stats(system: dict[str, Any]) -> dict[str, float | None]:
    def gib(name: str) -> float | None:
        value = system.get(name)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise H3BridgeError("ComfyUI system_stats のメモリ情報が不正です。")
        return value / 1024**3

    return {"ram_free_gib": gib("ram_free"), "ram_total_gib": gib("ram_total"), "commit_free_gib": _local_commit_free_gib()}


def _cached_object_info(client, required, metadata: _ServerMetadata | None, *, timeout: float = 8.0):
    with _RUNTIME_LIFECYCLE_LOCK:
        if metadata is None or metadata is not _READINESS_CACHE:
            return client.object_info(required, timeout=timeout)
        missing = set(required) - metadata.nodes.keys()
        if missing:
            fetched = client.object_info(missing, timeout=timeout)
            # Don't retain missing nodes or allow an unrelated response to overwrite a verified schema.
            metadata.nodes.update({name: fetched[name] for name in missing if name in fetched})
        return copy.deepcopy({name: metadata.nodes[name] for name in required if name in metadata.nodes})


def recheck_readiness(readiness: RuntimeReadiness) -> RuntimeReadiness | None:
    """Under the submission lock, refresh volatile data or request a full inspection."""
    if _RUNTIME_SETUP_ACTIVE:
        raise H3BridgeError("H3のセットアップが完了するまでお待ちください。")
    metadata = getattr(readiness, "_metadata", None)
    if metadata is None or metadata is not _live_metadata(readiness.runtime_root):
        return None
    client = ComfyH3Client(readiness.server_url, timeout=2.0)
    try:
        system = client.system_stats().get("system")
        if isinstance(system, dict) and _server_signature(system) == metadata.system:
            files = model_file_status(readiness.runtime_root, readiness.acceleration) if readiness.model_files else {}
            return replace(readiness, model_files=files, **_memory_stats(system))
    except H3BridgeError:
        pass
    finally:
        client.close()
    invalidate_readiness_cache()
    return None


def submission_process_identity(readiness: RuntimeReadiness, server_url: str) -> dict[str, int | float]:
    """Bind the pending record to the listener verified before media preparation."""
    process = _loopback_server_process(server_url)
    if process is None:
        raise H3BridgeError("H3の送信先processを確認できません。")
    identity = _process_identity(process)
    metadata = getattr(readiness, "_metadata", None)
    if metadata is not None and identity != metadata.process:
        invalidate_readiness_cache()
        raise H3BridgeError("H3の送信先processが変更されました。生成をやり直してください。")
    return {"pid": identity[0], "created": identity[1]}


def inspect_readiness(
    runtime_root: Path | None,
    server_url: str = H3_SERVER_URL,
    object_timeout: float = 8.0,
    acceleration: H3Acceleration | None = None,
    *,
    refresh: bool = True,
    check_video_nodes: bool = True,
) -> RuntimeReadiness:
    """Studio's manual rescan calls this directly. Automatic checks opt into reuse."""
    global _READINESS_CACHE
    acceleration = acceleration or H3Acceleration()
    acceleration.validate()
    required_nodes = (REQUIRED_NODE_TYPES | acceleration.extra_nodes()) if check_video_nodes else set()
    files = model_file_status(runtime_root, acceleration=acceleration) if check_video_nodes else {}
    client: ComfyH3Client | None = None
    api_responded = False
    if refresh:
        invalidate_readiness_cache()
    try:
        client = ComfyH3Client(server_url, timeout=2.0)
        stats = client.system_stats()
        api_responded = True
        process = _loopback_server_process(client.server_url)
        if process is None:
            raise H3BridgeError("ComfyUI APIは応答しましたが、対応するloopback processを確認できません。")
        connected_root = server_runtime_root(client.server_url, process=process)
        if runtime_root is None:
            raise H3BridgeError(f"接続中のComfyUI runtimeを選択してください: {connected_root}")
        selected_root = resolve_runtime_root(runtime_root)
        if not _same_local_path(connected_root, selected_root):
            raise H3BridgeError(
                "別のComfyUIがこのportを使用中です。"
                f" 選択: {selected_root} / 接続中: {connected_root}"
            )
        identity = _process_identity(process)
        system = stats.get("system")
        if not isinstance(system, dict):
            raise H3BridgeError("ComfyUI system_stats の形式が不正です。")
        signature = _server_signature(system)
        version, runtime_args, packages = signature
        if _version_tuple(version) < (0, 31, 0):
            raise H3BridgeError(
                f"最新のMiniMax H3最適化には ComfyUI 0.31.0 以降が必要です（現在 {version or '不明'}）。"
            )
        with _RUNTIME_LIFECYCLE_LOCK:
            metadata = _READINESS_CACHE
            if (metadata is None or not metadata.revision or metadata.runtime_root != selected_root or metadata.process != identity
                    or metadata.acceleration != acceleration or metadata.system != signature):
                try:
                    require_managed_revision(selected_root)
                    require_accelerator(selected_root)
                    from modules_forge.minimax_h3_conditioning import install_conditioning

                    install_conditioning(selected_root, verify_only=True)
                except (OSError, ValueError) as exc:
                    raise H3BridgeError(str(exc)) from exc
                optimized, revision = h3_core_optimization_status(selected_root, required_core_commit(acceleration))
                metadata = _ServerMetadata(selected_root, identity, acceleration, signature, optimized, revision)
                _READINESS_CACHE = metadata
            nodes = _cached_object_info(client, required_nodes, metadata, timeout=object_timeout)
        missing_nodes = tuple(sorted(required_nodes - set(nodes)))
        server_files = server_model_file_status(nodes, acceleration=acceleration) if check_video_nodes else {}
        devices = stats.get("devices") or []
        device = devices[0] if devices else {}
        return RuntimeReadiness(
            runtime_root=selected_root,
            server_url=client.server_url,
            connected=True,
            comfy_version=version or None,
            gpu_name=str(device.get("name") or "") or None,
            vram_gib=(float(device["vram_total"]) / 1024**3) if device.get("vram_total") else None,
            package_versions=packages.copy(),
            runtime_args=runtime_args,
            ck_attention_available=ck_attention_available(nodes),
            core_revision=metadata.revision,
            h3_core_optimized=metadata.core_optimized,
            runtime_profile=runtime_profile_from_args(
                runtime_args,
                expected_port=urllib.parse.urlsplit(client.server_url).port or 80,
            ),
            **_memory_stats(system),
            model_files=files,
            server_model_files=server_files,
            missing_nodes=missing_nodes,
            acceleration=acceleration,
            node_schemas=nodes,
            _metadata=metadata,
        )
    except H3BridgeError as exc:
        invalidate_readiness_cache()
        return RuntimeReadiness(
            runtime_root=runtime_root,
            server_url=server_url,
            connected=False,
            model_files=files,
            error=str(exc),
            connection_unavailable=(
                not api_responded
                and isinstance(exc.__cause__, (httpx.TimeoutException, httpx.RequestError))
            ),
            acceleration=acceleration,
        )
    finally:
        if client is not None:
            client.close()


def _python_for_runtime(runtime_root: Path) -> Path:
    try:
        updated_python = union2_vae.preferred_python(runtime_root)
    except (OSError, ValueError) as exc:
        raise H3BridgeError(str(exc)) from exc
    if updated_python is not None:
        return _resolve_local_path(updated_python, "更新版H3専用Python")
    python = runtime_root.parent / ".venv" / "Scripts" / "python.exe"
    if python.is_file():
        return _resolve_local_path(python, "H3専用Python")
    raise H3BridgeError(
        "H3専用Pythonがありません。H3 Studioの「環境とモデルを準備」を実行してください。"
    )


def _runtime_command(
    python: Path,
    port: int,
    runtime_profile: str = RUNTIME_PROFILE_FAST,
    acceleration: H3Acceleration | None = None,
    trusted_custom_nodes: tuple[str, ...] = (),
) -> list[str]:
    acceleration = acceleration or H3Acceleration()
    acceleration.validate()
    if runtime_profile not in RUNTIME_PROFILES:
        raise H3BridgeError(f"未対応のH3 runtime profileです: {runtime_profile}")
    command = [
        os.fspath(python),
        "main.py",
        "--listen",
        "127.0.0.1",
        "--port",
        str(port),
        "--disable-all-custom-nodes",
        "--disable-api-nodes",
        "--reserve-vram",
        "2",
        "--preview-method",
        "none",
    ]
    if runtime_profile == RUNTIME_PROFILE_RAM:
        command.extend(["--disable-dynamic-vram", "--cache-classic", "--disable-async-offload", "--disable-pinned-memory"])
    elif runtime_profile in {RUNTIME_PROFILE_FAST, RUNTIME_PROFILE_LOW_COMMIT}:
        command.extend(["--async-offload", "2"])
        if runtime_profile == RUNTIME_PROFILE_LOW_COMMIT:
            command.append("--disable-pinned-memory")
    else:
        command.extend(["--cache-none", "--disable-async-offload", "--disable-pinned-memory"])
    if runtime_profile != RUNTIME_PROFILE_RAM:
        # DynamicVRAM keeps this space free across all GPU processes. The
        # reserve-vram option above instead controls its model-loading budget.
        command.extend(["--vram-headroom", "2"])
    if acceleration.decode_mode == "fp16_accumulation":
        command.extend(["--fast", "fp16_accumulation"])
    if acceleration.compiler_mode == "off":
        command.append("--disable-comfy-compiler")
    if packs := tuple(dict.fromkeys((*acceleration.runtime_packs(), *trusted_custom_nodes))):
        command.extend(["--whitelist-custom-nodes", *packs])
    return command


def start_runtime(
    runtime_root: Path,
    server_url: str,
    log_directory: Path,
    runtime_profile: str = RUNTIME_PROFILE_FAST,
    wait_seconds: float = 120.0,
    initial_readiness: RuntimeReadiness | None = None,
    acceleration: H3Acceleration | None = None,
    log_prefix: str = "minimax-h3",
    extra_model_configs: tuple[str, ...] = (),
) -> RuntimeReadiness:
    if _RUNTIME_SETUP_ACTIVE:
        raise H3BridgeError("H3のセットアップが完了するまでお待ちください。")
    if runtime_profile == RUNTIME_PROFILE_RAM:
        import psutil

        if psutil.virtual_memory().total < 60 * 1024**3:
            raise H3BridgeError("RAM保持プロファイルは64GB以上の物理RAMが必要です。通常の高速プロファイルを選んでください。")
    runtime_root = resolve_runtime_root(runtime_root)
    try:
        if (
            log_prefix == "minimax-h3"
            and not (initial_readiness is not None and initial_readiness.connected)
            and server_runtime_root(normalize_loopback_url(server_url)) is None
        ):
            runtime_root = orbit_assets.trusted_runtime_root(runtime_root)
        with setup_lock(runtime_root):
            readiness = _start_runtime_locked(
                runtime_root, server_url, log_directory, runtime_profile, wait_seconds, initial_readiness, acceleration,
                log_prefix,
                extra_model_configs,
            )
            return require_checkpoint_registration(readiness, runtime_root, acceleration or H3Acceleration())
    except ValueError as exc:
        raise H3BridgeError(str(exc)) from exc


def _start_runtime_locked(
    runtime_root: Path,
    server_url: str,
    log_directory: Path,
    runtime_profile: str = RUNTIME_PROFILE_FAST,
    wait_seconds: float = 120.0,
    initial_readiness: RuntimeReadiness | None = None,
    acceleration: H3Acceleration | None = None,
    log_prefix: str = "minimax-h3",
    extra_model_configs: tuple[str, ...] = (),
) -> RuntimeReadiness:
    global _MANAGED_PROCESS, _MANAGED_PROCESS_IDENTITY
    acceleration = acceleration or H3Acceleration()
    acceleration.validate()
    if initial_readiness is not None and initial_readiness.acceleration != acceleration:
        raise H3BridgeError("H3 backendの事前確認と高速化設定が一致しません。状態を再確認してください。")
    runtime_root = resolve_runtime_root(runtime_root)
    if acceleration.hybrid.enabled:
        try:
            hybrid.verify_directory(runtime_root / "custom_nodes" / hybrid.PACK)
        except (OSError, ValueError) as exc:
            raise H3BridgeError(str(exc)) from exc
    if acceleration.clip_cache != "off":
        try:
            require_clipcache(runtime_root)
        except (OSError, ValueError) as exc:
            raise H3BridgeError(str(exc)) from exc
    normalized_url = normalize_loopback_url(server_url)
    parsed = urllib.parse.urlsplit(normalized_url)
    if parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise H3BridgeError("ローカル以外のComfyUIは起動できません。")
    port = parsed.port or 80
    identity = (runtime_root, normalized_url)

    if initial_readiness is None:
        current = inspect_readiness(runtime_root, normalized_url, acceleration=acceleration, check_video_nodes=log_prefix != "p-h3")
    else:
        try:
            initial_root = (
                resolve_runtime_root(initial_readiness.runtime_root)
                if initial_readiness.runtime_root is not None
                else None
            )
            initial_url = normalize_loopback_url(initial_readiness.server_url)
        except H3BridgeError as exc:
            raise H3BridgeError(f"H3 backendの事前確認結果が不正です: {exc}") from exc
        if initial_root is None or not _same_local_path(initial_root, runtime_root) or initial_url != normalized_url:
            raise H3BridgeError("H3 backendの事前確認結果が、選択中のruntimeまたはURLと一致しません。")
        current = initial_readiness
    if current.connected:
        return current
    listening_root = server_runtime_root(normalized_url)
    if listening_root is not None and not _same_local_path(listening_root, runtime_root):
        raise H3BridgeError(
            f"別のComfyUIがport {port}を使用中です。選択: {runtime_root} / 接続中: {listening_root}"
        )
    if listening_root is not None and current.error and "接続できません" not in current.error:
        raise H3BridgeError(current.error)

    orbit_runtime = log_prefix == "minimax-h3"
    if orbit_runtime and listening_root is None:
        try:
            runtime_root = orbit_assets.trusted_runtime_root(runtime_root)
        except (OSError, ValueError) as exc:
            raise H3BridgeError(str(exc)) from exc
    python = _python_for_runtime(runtime_root)
    if not re.fullmatch(r"[a-z0-9-]+", log_prefix):
        raise H3BridgeError("実行ログの名前が不正です。")
    log_directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stdout_path = log_directory / f"{log_prefix}-{stamp}.stdout.log"
    stderr_path = log_directory / f"{log_prefix}-{stamp}.stderr.log"
    extra_nodes = (orbit_assets.PACK,) if orbit_runtime else ()
    command = _runtime_command(python, port, runtime_profile, acceleration=acceleration,
                               trusted_custom_nodes=extra_nodes)
    if extra_model_configs:
        command.extend(["--extra-model-paths-config", *extra_model_configs])
    selected_checkpoint = acceleration.checkpoint or acceleration.model_path
    if selected_checkpoint:
        from modules_forge.studio_checkpoints import write_comfy_config
        command.extend(["--extra-model-paths-config", str(write_comfy_config(runtime_root, selected_checkpoint))])

    spawned = None
    invalidate_readiness_cache()
    with _PROCESS_LOCK:
        if _MANAGED_PROCESS is not None and _MANAGED_PROCESS.poll() is None:
            if _MANAGED_PROCESS_IDENTITY != identity:
                managed_root, managed_url = _MANAGED_PROCESS_IDENTITY or (Path("不明"), "不明")
                raise H3BridgeError(
                    "H3 Studioが別のruntimeを管理中です。"
                    f" 実行中: {managed_root} ({managed_url}) / 要求: {runtime_root} ({normalized_url})"
                )
        elif listening_root is None:
            try:
                if orbit_runtime:
                    orbit_assets.install_node(runtime_root)
                from modules_forge.minimax_h3_conditioning import install_conditioning

                require_managed_revision(runtime_root)
                require_accelerator(runtime_root)
                install_conditioning(runtime_root)
                workflow_handoff.install_bundle(runtime_root)
            except (OSError, ValueError) as exc:
                raise H3BridgeError(str(exc)) from exc
            if acceleration.negpip.enabled:
                try:
                    install_bundled_negpip(runtime_root)
                    if acceleration.clip_cache != "off":
                        negpip_cache.install(runtime_root)
                except (OSError, ValueError) as exc:
                    raise H3BridgeError(str(exc)) from exc
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr:
                _MANAGED_PROCESS = subprocess.Popen(  # noqa: S603 - validated local runtime command
                    command,
                    cwd=runtime_root,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    env=sanitized_subprocess_environment(os.environ),
                    creationflags=creationflags,
                )
                _MANAGED_PROCESS_IDENTITY = identity
                spawned = _MANAGED_PROCESS

    try:
        deadline = time.monotonic() + wait_seconds
        last = current
        while time.monotonic() < deadline:
            if _MANAGED_PROCESS is not None and _MANAGED_PROCESS.poll() is not None:
                raise H3BridgeError(
                    f"ComfyUI が起動直後に終了しました。ログを確認してください: {stderr_path}"
                )
            time.sleep(1.0)
            if not _server_api_responding(normalized_url):
                continue
            last = inspect_readiness(runtime_root, normalized_url, acceleration=acceleration, check_video_nodes=log_prefix != "p-h3")
            if last.connected:
                return last
        raise H3BridgeError(
            f"ComfyUI の起動を {int(wait_seconds)} 秒待ちましたが接続できません。ログ: {stderr_path}"
        )
    except BaseException:
        if spawned is not None:
            try:
                _stop_managed_runtime(expected_process=spawned)
            except Exception as exc:
                _LOG.warning("Failed H3 startup cleanup did not complete (%s).", type(exc).__name__)
        raise


def _owns_runtime_process(listener: Any, identity: tuple[Path, str]) -> bool:
    """Pythonの起動用プロセスを含め、このセッションのプロセス系統か確認する。"""
    with _PROCESS_LOCK:
        parent = _MANAGED_PROCESS
        if parent is None or parent.poll() is not None or _MANAGED_PROCESS_IDENTITY != identity or listener is None:
            return False
    if parent.pid == int(listener.pid):
        return True
    import psutil

    try:
        return any(ancestor.pid == parent.pid for ancestor in listener.parents())
    except (OSError, psutil.Error):
        return False


def _stop_managed_runtime(listener: Any | None = None, *, expected_process: Any | None = None) -> None:
    """Stop the owned launcher and its descendants, including before binding."""
    global _MANAGED_PROCESS, _MANAGED_PROCESS_IDENTITY
    with _PROCESS_LOCK:
        if expected_process is not None and _MANAGED_PROCESS is not expected_process:
            return
        process = _MANAGED_PROCESS
        identity = _MANAGED_PROCESS_IDENTITY
    invalidate_readiness_cache()
    if process is not None and process.poll() is None:
        import psutil

        try:
            children = psutil.Process(process.pid).children(recursive=True)
            owned = []
            for child in children:
                try:
                    created = child.create_time()
                    if psutil.Process(child.pid).create_time() == created:
                        owned.append(child)
                except psutil.NoSuchProcess:
                    continue
            for child in owned:
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    continue
            _, alive = psutil.wait_procs(owned, timeout=10)
            for child in alive:
                child.kill()
            if alive:
                _, alive = psutil.wait_procs(alive, timeout=10)
                if alive:
                    _LOG.warning("Managed H3 descendants did not stop cleanly.")
                    return
        except psutil.NoSuchProcess:
            pass
        except (OSError, psutil.Error) as exc:
            _LOG.warning("Managed H3 descendants could not be confirmed or stopped (%s).", type(exc).__name__)
            return
        listener_stopped = False
        if identity is not None:
            try:
                listener = listener if listener is not None else _loopback_server_process(identity[1])
                if listener is not None and _owns_runtime_process(listener, identity):
                    listener.terminate()
                    try:
                        listener.wait(timeout=10)
                    except psutil.TimeoutExpired:
                        listener.kill()
                        listener.wait(timeout=10)
                    listener_stopped = True
            except psutil.NoSuchProcess:
                listener_stopped = True
            except (H3BridgeError, OSError, psutil.Error) as exc:
                _LOG.warning("Managed H3 listener could not be stopped (%s).", type(exc).__name__)
                return
        try:
            if not listener_stopped and process.poll() is None:
                process.terminate()
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
                process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired) as exc:
                _LOG.warning(
                    "Managed H3 runtime did not stop cleanly (%s).",
                    type(exc).__name__,
                )
        except OSError as exc:
            _LOG.warning(
                "Managed H3 runtime could not be stopped (%s).", type(exc).__name__
            )
    with _PROCESS_LOCK:
        if _MANAGED_PROCESS is process and (process is None or process.poll() is not None):
            _MANAGED_PROCESS = None
            _MANAGED_PROCESS_IDENTITY = None


atexit.register(_stop_managed_runtime)


@contextmanager
def runtime_setup_session(runtime_root: Path, server_url: str = H3_SERVER_URL):
    """生成・保存が終わった自分のH3だけを停止して、導入中の再起動を防ぐ。"""
    global _RUNTIME_SETUP_ACTIVE
    with _RUNTIME_LIFECYCLE_LOCK:
        if _RUNTIME_SETUP_ACTIVE:
            raise H3BridgeError("H3のセットアップを実行中です。")
        if _active_generation_count():
            raise H3BridgeError("H3の生成・保存が完了してからセットアップを実行してください。")
        listening = server_runtime_root(server_url)
        if listening is not None:
            process = _loopback_server_process(server_url)
            owned = _owns_runtime_process(process, (runtime_root, server_url))
            if not _same_local_path(listening, runtime_root) or not owned:
                raise H3BridgeError("別のセッションがH3を使用中です。そのセッションを終了してください。")
            if any(_queue_counts(server_url)):
                raise H3BridgeError("H3の生成キューが空になってからセットアップを実行してください。")
            _stop_managed_runtime(process)
            if server_runtime_root(server_url) is not None:
                raise H3BridgeError("H3を停止できませんでした。セットアップを中止します。")
        invalidate_readiness_cache()
        _RUNTIME_SETUP_ACTIVE = True
    # Gradioのgeneratorは別workerで再開され得るため、RLockをyield越しに保持しない。
    try:
        yield
    finally:
        with _RUNTIME_LIFECYCLE_LOCK:
            invalidate_readiness_cache()
            _RUNTIME_SETUP_ACTIVE = False


def _restart_runtime_locked(
    runtime_root: Path,
    server_url: str,
    log_directory: Path,
    runtime_profile: str = RUNTIME_PROFILE_FAST,
    wait_seconds: float = 120.0,
    acceleration: H3Acceleration | None = None,
    log_prefix: str = "minimax-h3",
    extra_model_configs: tuple[str, ...] = (),
) -> RuntimeReadiness:
    runtime_root = resolve_runtime_root(runtime_root)
    log_options = {"log_prefix": log_prefix} if log_prefix != "minimax-h3" else {}
    if extra_model_configs:
        log_options["extra_model_configs"] = extra_model_configs
    normalized_url = normalize_loopback_url(server_url)
    active_generations = _active_generation_count()
    if active_generations:
        raise H3BridgeError(
            f"Forge Neoが生成結果を処理中のため再起動しません（処理中 {active_generations}件）。"
        )
    invalidate_readiness_cache()
    listening_root = server_runtime_root(normalized_url)
    if listening_root is None:
        return start_runtime(
            runtime_root,
            normalized_url,
            log_directory,
            runtime_profile=runtime_profile,
            wait_seconds=wait_seconds,
            acceleration=acceleration,
            **log_options,
        )
    if not _same_local_path(listening_root, runtime_root):
        raise H3BridgeError(
            "別のComfyUIは再起動できません。"
            f" 選択: {runtime_root} / 接続中: {listening_root}"
        )

    running, pending = _queue_counts(normalized_url)
    if running or pending:
        raise H3BridgeError(
            f"生成キューが空ではないため再起動しません（実行中 {running} / 待機 {pending}）。"
        )

    process = _loopback_server_process(normalized_url)
    if process is None:
        return start_runtime(
            runtime_root,
            normalized_url,
            log_directory,
            runtime_profile=runtime_profile,
            wait_seconds=wait_seconds,
            acceleration=acceleration,
            **log_options,
        )
    identity = (runtime_root, normalized_url)
    if not _owns_runtime_process(process, identity):
        raise H3BridgeError(
            "接続中のH3 backendはこのForgeセッションが起動したprocessではないため、自動停止しません。"
            " 外部ランチャーを閉じてから「接続 / 起動」を押してください。"
        )

    running, pending = _queue_counts(normalized_url)
    if running or pending:
        raise H3BridgeError(
            f"生成キューが空ではないため再起動しません（実行中 {running} / 待機 {pending}）。"
        )
    _stop_managed_runtime(process)

    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if _loopback_server_process(normalized_url) is None:
            break
        time.sleep(0.25)
    else:
        raise H3BridgeError("H3 backendの停止を15秒待ちましたがportが解放されません。")

    return start_runtime(
        runtime_root,
        normalized_url,
        log_directory,
        runtime_profile=runtime_profile,
        wait_seconds=wait_seconds,
        acceleration=acceleration,
        **log_options,
    )


def restart_runtime(
    runtime_root: Path,
    server_url: str,
    log_directory: Path,
    runtime_profile: str = RUNTIME_PROFILE_FAST,
    wait_seconds: float = 120.0,
    acceleration: H3Acceleration | None = None,
) -> RuntimeReadiness:
    with _RUNTIME_LIFECYCLE_LOCK:
        readiness = _restart_runtime_locked(
            runtime_root,
            server_url,
            log_directory,
            runtime_profile=runtime_profile,
            wait_seconds=wait_seconds,
            acceleration=acceleration,
        )
        return validate_readiness(readiness, runtime_profile)


def _check_vae_runtime(readiness: RuntimeReadiness, *, union2: bool = False) -> None:
    # Keep the live activation/marker and package checks, caching only positive
    # ancestry results for the exact revision inspected on this process.
    metadata = readiness._metadata

    def ancestor(commit: str) -> bool:
        if commit not in metadata.ancestors:
            if not _git_is_ancestor(metadata.runtime_root, commit, metadata.revision):
                return False
            metadata.ancestors.add(commit)
        return True

    union2_vae.check_runtime(
        readiness, decode_mode=readiness.acceleration.decode_mode, union2=union2,
        ancestor=ancestor if metadata is not None and metadata.revision else None,
    )


def validate_readiness(
    readiness: RuntimeReadiness,
    runtime_profile: str = RUNTIME_PROFILE_FAST,
) -> RuntimeReadiness:
    acceleration = readiness.acceleration
    acceleration.validate()
    try:
        _check_vae_runtime(readiness)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise H3BridgeError(str(exc)) from exc
    if runtime_profile not in RUNTIME_PROFILES:
        raise H3BridgeError(f"未対応のH3 runtime profileです: {runtime_profile}")
    if not readiness.connected:
        raise H3BridgeError(readiness.error or "H3 backendへ接続できません。")
    if NEGPIP_NODE in readiness.missing_nodes:
        raise H3BridgeError("NegPiPノードがありません。生成キューを空にして「選択設定で再起動」を押すと、同梱の固定版だけを導入・許可します。")
    if readiness.missing_nodes:
        raise H3BridgeError("ComfyUI に H3 必須ノードがありません: " + ", ".join(readiness.missing_nodes))
    if not readiness.h3_core_optimized:
        revision = readiness.core_revision[:12] if readiness.core_revision else "未確認"
        raise H3BridgeError(
            "選択した設定に必要なH3 core修正を確認できません。"
            f" ComfyUIを {required_core_commit(acceleration)[:12]} 以降へ更新してください（現在 {revision}）。"
        )
    kitchen = readiness.package_versions.get("comfy-kitchen", "")
    if acceleration.uses_video_profile and kitchen != "0.2.45":
        raise H3BridgeError("H3 動画の W4A8 構成には comfy-kitchen 0.2.45 の専用環境が必要です。")
    if not readiness.ck_attention_available or _version_tuple(kitchen) < (0, 2, 30):
        raise H3BridgeError(
            "Comfy Kitchen INT8 attentionを利用できません。"
            f" comfy-kitchen 0.2.30以上を導入してください（現在 {kitchen or '未確認'}）。"
        )
    if readiness.runtime_profile != runtime_profile:
        expected = RUNTIME_PROFILE_LABELS[runtime_profile]
        detected = RUNTIME_PROFILE_LABELS.get(readiness.runtime_profile or "", "未対応の起動設定")
        raise H3BridgeError(
            f"H3 backendの起動設定が一致しません（選択: {expected} / 接続中: {detected}）。"
            " 実行環境とモデルの「選択設定で再起動」を押してください。"
        )
    compiler_disabled = len(_cli_option_values(readiness.runtime_args, "--disable-comfy-compiler")) == 1
    if compiler_disabled != (acceleration.compiler_mode == "off"):
        raise H3BridgeError("Comfy Compilerの選択と起動引数が一致しません。「選択設定で再起動」を押してください。")
    whitelist = custom_node_whitelist(readiness.runtime_args)
    expected_whitelist = acceleration.runtime_packs()
    if whitelist is not None:
        # The managed H3 launcher also enables its bundled Orbit loader.
        whitelist = tuple(pack for pack in whitelist if pack != orbit_assets.PACK)
    if whitelist != expected_whitelist:
        raise H3BridgeError(
            "追加ノード（Fast VAE / NegPiP / CLIPCached / 長尺生成）の許可設定が一致しません。「選択設定で再起動」を押してください。"
            " 選択した追加ノードだけを許可し、他のcustom nodeは無効のままにします。"
        )
    if acceleration.attention != "dense" and _version_tuple(kitchen) < (0, 2, 33):
        raise H3BridgeError("Sparse Attentionにはcomfy-kitchen 0.2.33以上が必要です。ComfyUIのrequirementsを更新してください。")
    if acceleration.storage_variant == "w4a8":
        if acceleration.checkpoint:
            from packaging.version import InvalidVersion, Version

            try:
                kitchen_supported = Version(kitchen) >= Version("0.2.41")
            except InvalidVersion:
                kitchen_supported = False
            if not kitchen_supported:
                raise H3BridgeError("追加のW4A8本体にはcomfy-kitchen 0.2.41以上が必要です。H3専用環境を更新してください。")
        elif _version_tuple(kitchen) < (0, 2, 31):
            raise H3BridgeError("W4A8にはcomfy-kitchen 0.2.31以上が必要です。H3専用環境を更新してください。")
    try:
        acceleration.validate_nodes(readiness.node_schemas)
        if acceleration.hybrid.enabled:
            hybrid.verify_directory(readiness.runtime_root / "custom_nodes" / hybrid.PACK)
        if acceleration.clip_cache != "off":
            require_clipcache(readiness.runtime_root)
            if acceleration.negpip.enabled:
                negpip_cache.verify(readiness.runtime_root)
    except ValueError as exc:
        raise H3BridgeError(str(exc)) from exc
    if not (readiness.ready_for_fl2va or readiness.ready_for_ref2va):
        required = dict.fromkeys(acceleration.required_files("FL2VA") + acceleration.required_files("Ref2VA"))
        selected = acceleration.model_files(MODEL_FILES)
        missing_local = [f"{name}: models/{selected[name][0]}/{selected[name][1]}" for name in required if not readiness.model_files.get(name)]
        missing_server = [f"{name}: {selected[name][1]}" for name in required if not readiness.server_model_files.get(name)]
        details = []
        if missing_local:
            details.append("filesystem: " + ", ".join(missing_local))
        if missing_server:
            details.append("接続先のmodel一覧: " + ", ".join(missing_server))
        raise H3BridgeError("選択したH3構成のモデルが不足しています: " + " / ".join(details))
    return readiness


def _ensure_ready_locked(
    runtime_root: Path,
    server_url: str,
    log_directory: Path,
    runtime_profile: str = RUNTIME_PROFILE_FAST,
    acceleration: H3Acceleration | None = None,
) -> RuntimeReadiness:
    if runtime_profile not in RUNTIME_PROFILES:
        raise H3BridgeError(f"未対応のH3 runtime profileです: {runtime_profile}")
    readiness = inspect_readiness(runtime_root, server_url, acceleration=acceleration, refresh=False)
    if readiness.connected:
        acceleration = acceleration or H3Acceleration()
        readiness = ensure_checkpoint_registration(readiness, runtime_root, server_url, log_directory, acceleration, runtime_profile)
        if {runtime_profile, readiness.runtime_profile} == {RUNTIME_PROFILE_FAST, RUNTIME_PROFILE_LOW_COMMIT}:
            # Changing the pinned pool needs a restart. The normal restart path
            # refuses external processes, active work and non-empty queues.
            from modules_forge.studio_checkpoints import user_comfy_configs

            readiness = _restart_runtime_locked(
                runtime_root, server_url, log_directory, runtime_profile=runtime_profile, acceleration=acceleration,
                extra_model_configs=user_comfy_configs(readiness),
            )
    if not readiness.connected:
        readiness = start_runtime(
            runtime_root,
            server_url,
            log_directory,
            runtime_profile=runtime_profile,
            initial_readiness=readiness,
            acceleration=acceleration,
        )
    require_checkpoint_registration(readiness, runtime_root, acceleration or H3Acceleration())
    return validate_readiness(readiness, runtime_profile)


def require_checkpoint_registration(readiness, runtime_root, acceleration):
    from modules_forge.studio_checkpoints import config_loaded

    if not config_loaded(readiness, runtime_root, acceleration.checkpoint or acceleration.model_path):
        raise H3BridgeError("選択した本体に対応する探索先の登録を確認できません。実行環境の起動引数を確認してください。")
    return readiness


def ensure_checkpoint_registration(readiness, runtime_root, server_url, log_directory, acceleration, runtime_profile=RUNTIME_PROFILE_FAST, log_prefix="minimax-h3"):
    from modules_forge.studio_checkpoints import config_loaded, user_comfy_configs

    checkpoint = acceleration.checkpoint or acceleration.model_path
    if config_loaded(readiness, runtime_root, checkpoint):
        return readiness
    identity = (runtime_root, normalize_loopback_url(server_url))
    with _PROCESS_LOCK:
        managed = _MANAGED_PROCESS is not None and _MANAGED_PROCESS.poll() is None and _MANAGED_PROCESS_IDENTITY == identity
    if not managed:
        if not checkpoint:
            raise H3BridgeError("接続中の外部ComfyUIの起動引数から .neo-checkpoints-*.json の追加設定だけを取り除き、再起動してください。")
        from modules_forge.studio_checkpoints import write_comfy_config
        config = write_comfy_config(runtime_root, checkpoint)
        raise H3BridgeError(f'接続中の外部ComfyUIへ選択モデルを登録してください。起動引数に --extra-model-paths-config "{config}" を追加して再起動します。')
    readiness = _restart_runtime_locked(runtime_root, server_url, log_directory, runtime_profile=runtime_profile, acceleration=acceleration, log_prefix=log_prefix, extra_model_configs=user_comfy_configs(readiness))
    return require_checkpoint_registration(readiness, runtime_root, acceleration)


def ensure_ready(
    runtime_root: Path,
    server_url: str,
    log_directory: Path,
    runtime_profile: str = RUNTIME_PROFILE_FAST,
    acceleration: H3Acceleration | None = None,
) -> RuntimeReadiness:
    with _RUNTIME_LIFECYCLE_LOCK:
        if _RUNTIME_SETUP_ACTIVE:
            raise H3BridgeError("H3のセットアップが完了するまでお待ちください。")
        return _ensure_ready_locked(
            runtime_root,
            server_url,
            log_directory,
            runtime_profile=runtime_profile,
            acceleration=acceleration,
        )


def _validate_media_path(path_value: str, expected: str) -> Path:
    path = Path(path_value).resolve()
    if not path.is_file():
        raise H3BridgeError(f"参照ファイルが見つかりません: {path}")
    allowed = {
        "image": {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"},
        "video": {".mp4", ".mov", ".mkv", ".webm", ".avi"},
        "audio": {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus"},
    }[expected]
    if path.suffix.lower() not in allowed:
        raise H3BridgeError(f"{expected}として未対応の形式です: {path.suffix or '(拡張子なし)'}")
    return path


@functools.lru_cache(maxsize=64)
def _probe_media_cached(
    path_value: str,
    _size_bytes: int,
    _modified_ns: int,
    _changed_ns: int,
) -> tuple[float, bool, float | None]:
    path = Path(path_value)
    try:
        import av

        with av.open(os.fspath(path)) as container:
            duration = float(container.duration or 0) / float(av.time_base)
            has_audio = bool(container.streams.audio)
            video_stream = container.streams.video[0] if container.streams.video else None
            video_rate = None
            if video_stream is not None:
                video_rate = video_stream.average_rate or video_stream.base_rate
            video_fps = float(video_rate) if video_rate else None
    except Exception as exc:
        raise H3BridgeError(f"参照メディアを解析できません: {path.name}: {exc}") from exc
    return duration, has_audio, video_fps


def _probe_media(path: Path) -> tuple[float, bool, float | None]:
    try:
        resolved = path.resolve()
        file_stat = resolved.stat()
    except OSError as exc:
        raise H3BridgeError(f"参照メディアを確認できません: {path.name}: {exc}") from exc
    return _probe_media_cached(
        os.fspath(resolved),
        file_stat.st_size,
        file_stat.st_mtime_ns,
        file_stat.st_ctime_ns,
    )


def _managed_input_root(runtime_root: Path, create: bool = False) -> tuple[Path, Path]:
    input_root = _resolve_local_path(runtime_root / "input", "ComfyUI input")
    managed_candidate = input_root / "forge_h3"
    if create:
        managed_candidate.mkdir(parents=True, exist_ok=True)
    managed_root = _resolve_local_path(managed_candidate, "MiniMax H3 input")
    if input_root not in managed_root.parents:
        raise H3BridgeError("MiniMax H3 input フォルダーが ComfyUI input の外を指しています。")
    return input_root, managed_root


def _copy_to_comfy_input(source: Path, runtime_root: Path) -> str:
    input_root, target_dir = _managed_input_root(runtime_root, create=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", source.name).strip("._") or "reference"
    target_name = f"{uuid.uuid4().hex[:12]}_{safe_name}"
    target = _resolve_local_path(target_dir / target_name, "MiniMax H3 input copy")
    if input_root not in target.parents:
        raise H3BridgeError("ComfyUI input フォルダー外への書き込みを拒否しました。")
    shutil.copy2(source, target)
    os.utime(target, None)
    return f"forge_h3/{target_name}"


def _prepared_media_names(prepared: dict[str, Any]) -> Iterator[str]:
    for key in ("first_frame", "last_frame", "control_video"):
        if prepared.get(key):
            yield str(prepared[key])
    for name in prepared.get("images") or []:
        yield str(name)
    for video in prepared.get("videos") or []:
        if isinstance(video, dict) and video.get("name"):
            yield str(video["name"])
    for name in prepared.get("audios") or []:
        yield str(name)


def cleanup_prepared_media(prepared: dict[str, Any], runtime_root: Path) -> None:
    input_root, managed_root = _managed_input_root(runtime_root)
    for relative_name in set(_prepared_media_names(prepared)):
        candidate = _resolve_local_path(input_root / relative_name, "MiniMax H3 input copy")
        if managed_root not in candidate.parents:
            continue
        last_error: OSError | None = None
        for attempt in range(3):
            try:
                candidate.unlink(missing_ok=True)
                last_error = None
                break
            except OSError as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(0.1 * (attempt + 1))
        if last_error is not None:
            _LOG.warning("MiniMax H3 input copy could not be removed: %s: %s", candidate, last_error)


def cleanup_stale_prepared_media(
    runtime_root: Path,
    max_age_seconds: float = 7 * 24 * 60 * 60,
) -> None:
    _, managed_root = _managed_input_root(runtime_root)
    if not managed_root.is_dir():
        return
    cutoff = time.time() - max(60.0, float(max_age_seconds))
    protected = {
        name for record in pending_jobs.read_all()
        if _same_local_path(Path(record["runtime_root"]), runtime_root)
        for name in _prepared_media_names(record["prepared"])
    }
    stale_pattern = re.compile(r"^[0-9a-f]{12}_.+")
    for candidate in managed_root.iterdir():
        if f"forge_h3/{candidate.name}" in protected:
            continue
        try:
            if not candidate.is_file() or not stale_pattern.fullmatch(candidate.name):
                continue
            if candidate.stat().st_mtime >= cutoff:
                continue
        except OSError:
            continue
        cleanup_prepared_media({"images": [f"forge_h3/{candidate.name}"]}, runtime_root)


def _cleanup_after_terminal(
    client: ComfyH3Client,
    prompt_id: str,
    prepared: dict[str, Any],
    runtime_root: Path,
    wait_seconds: float | None = None,
) -> None:
    try:
        deadline = None if wait_seconds is None else time.monotonic() + wait_seconds
        while deadline is None or time.monotonic() < deadline:
            try:
                if _is_cancelled_job(prompt_id) and not _cancel_confirmed(prompt_id):
                    try:
                        client.cancel(prompt_id)
                    except (H3BridgeError, OSError) as exc:
                        # A failed cancel must not hide a naturally completed job.
                        _LOG.warning("ComfyUI cancellation retry failed for job %s: %s", prompt_id, exc)
                status = str(client.job(prompt_id).get("status") or "").lower()
                if status in _TERMINAL_JOB_STATUSES:
                    try:
                        cleanup_prepared_media(prepared, runtime_root)
                        pending_jobs.remove(prompt_id)
                    finally:
                        _clear_cancelled_job(prompt_id)
                        _finish_gpu_generation(prompt_id)
                    return
            except H3JobNotFound:
                if _cancel_confirmed(prompt_id):
                    try:
                        cleanup_prepared_media(prepared, runtime_root)
                        pending_jobs.remove(prompt_id)
                    finally:
                        _clear_cancelled_job(prompt_id)
                        _finish_gpu_generation(prompt_id)
                    return
            except H3BridgeError:
                pass
            record = next((record for record in pending_jobs.read_all() if record["prompt_id"] == prompt_id), None)
            if record is not None and pending_jobs.server_stopped(record):
                cleanup_prepared_media(prepared, runtime_root)
                pending_jobs.remove(prompt_id)
                _clear_cancelled_job(prompt_id)
                _finish_gpu_generation(prompt_id)
                return
            time.sleep(1.0)
        _LOG.warning("MiniMax H3 deferred input cleanup timed out for job %s", prompt_id)
    finally:
        try:
            client.close()
        except (OSError, httpx.HTTPError) as exc:
            _LOG.warning("MiniMax H3 cleanup HTTP client could not be closed: %s", exc)


def _schedule_deferred_cleanup(
    client: ComfyH3Client,
    prompt_id: str,
    prepared: dict[str, Any],
    runtime_root: Path,
) -> None:
    worker = threading.Thread(
        target=_cleanup_after_terminal,
        args=(client, prompt_id, prepared, runtime_root),
        name=f"minimax-h3-cleanup-{prompt_id[:8]}",
        daemon=True,
    )
    worker.start()


def _cancel_confirmed(prompt_id: str) -> bool:
    with _CANCELLED_JOB_LOCK:
        return prompt_id in _CANCEL_ACK_IDS


def recover_pending_generations(records: list[dict], release) -> None:
    """アプリ再起動後、同じIDを照会する。再送と推測による入力削除は行わない。"""
    try:
        for record in records:
            prompt_id = record["prompt_id"]
            _mark_active_generation(prompt_id)
            if record.get("cancel_requested"):
                _mark_cancelled_job(prompt_id)
            if record.get("cancel_ack"):
                with _CANCELLED_JOB_LOCK:
                    _CANCEL_ACK_IDS.add(prompt_id)
            if pending_jobs.server_stopped(record):
                cleanup_prepared_media(record["prepared"], Path(record["runtime_root"]))
                pending_jobs.remove(prompt_id)
                _clear_active_generation(prompt_id)
                continue
            client = ComfyH3Client(record["server_url"])
            _cleanup_after_terminal(client, prompt_id, record["prepared"], Path(record["runtime_root"]))
        release()
    except Exception:
        # 記録破損・照会不能で、所有権を推測して返却しない。
        _LOG.exception("H3の未確定ジョブ照合が停止しました。記録とGPU所有権を保持します。")


def prepare_media(request: H3Request, runtime_root: Path) -> dict[str, Any]:
    validate_request(request)
    prepared: dict[str, Any] = {
        "first_frame": None,
        "last_frame": None,
        "images": [],
        "videos": [],
        "audios": [],
    }
    try:
        if request.control.enabled:
            source = _validate_media_path(request.control_video, "video")
            _, managed_root = _managed_input_root(runtime_root)
            managed_root.mkdir(parents=True, exist_ok=True)
            name = f"{uuid.uuid4().hex[:12]}_fun_control.mp4"
            prepared["control_video"] = f"forge_h3/{name}"
            fun_control.prepare_video(
                source, managed_root / name, *request.dimensions, request.frame_count, request.control.mode
            )
        if request.mode in {MODE_KEYFRAMES, MODE_ORBIT}:
            if request.first_frame:
                source = _validate_media_path(request.first_frame, "image")
                prepared["first_frame"] = _copy_to_comfy_input(source, runtime_root)
            if request.mode == MODE_KEYFRAMES and request.last_frame:
                source = _validate_media_path(request.last_frame, "image")
                prepared["last_frame"] = _copy_to_comfy_input(source, runtime_root)
            return prepared

        if request.mode != MODE_REFERENCES:
            return prepared

        total_timed_seconds = 0.0
        for value in request.reference_images:
            source = _validate_media_path(value, "image")
            prepared["images"].append(_copy_to_comfy_input(source, runtime_root))
        for value in request.reference_videos:
            source = _validate_media_path(value, "video")
            duration, has_audio, video_fps = _probe_media(source)
            if not 2.0 <= duration <= 15.0:
                raise H3BridgeError(f"参照動画 {source.name} は 2〜15 秒にしてください（{duration:.1f}秒）。")
            if video_fps is None or abs(video_fps - H3_FPS) > 0.05:
                shown_fps = "不明" if video_fps is None else f"{video_fps:.3f}"
                raise H3BridgeError(f"参照動画 {source.name} は24fpsに変換してください（現在 {shown_fps}fps）。")
            total_timed_seconds += duration
            prepared["videos"].append(
                {
                    "name": _copy_to_comfy_input(source, runtime_root),
                    "has_audio": has_audio,
                    "duration": duration,
                    "fps": video_fps,
                }
            )
        for value in request.reference_audios:
            source = _validate_media_path(value, "audio")
            duration, _, _ = _probe_media(source)
            if not 2.0 <= duration <= 15.0:
                raise H3BridgeError(f"参照音声 {source.name} は 2〜15 秒にしてください（{duration:.1f}秒）。")
            total_timed_seconds += duration
            prepared["audios"].append(_copy_to_comfy_input(source, runtime_root))
        if total_timed_seconds > 15.0 + 1e-6:
            raise H3BridgeError(f"参照動画と音声の合計は15秒までです（現在 {total_timed_seconds:.1f}秒）。")
        return prepared
    except Exception:
        cleanup_prepared_media(prepared, runtime_root)
        raise


def _node(class_type: str, **inputs: Any) -> dict[str, Any]:
    return {"class_type": class_type, "inputs": inputs}


def expected_reference_tags(prepared_media: dict[str, Any]) -> tuple[str, ...]:
    tags = [f"<Picture {index}>" for index, _ in enumerate(prepared_media.get("images") or [], 1)]
    audio_index = 1
    for video_index, video in enumerate(prepared_media.get("videos") or [], 1):
        if video.get("has_audio"):
            tags.append(f"<Audio {audio_index}>")
            audio_index += 1
        tags.append(f"<Video {video_index}>")
    for _ in prepared_media.get("audios") or []:
        tags.append(f"<Audio {audio_index}>")
        audio_index += 1
    return tuple(tags)


def validate_reference_prompt_tags(prompt: str, prepared_media: dict[str, Any]) -> None:
    expected = expected_reference_tags(prepared_media)
    related_tags = re.findall(r"<(?:Picture|Video|Audio)\b[^<>]*>", prompt, flags=re.IGNORECASE)
    exact_tags = re.findall(r"<(?:Picture|Video|Audio) [1-9][0-9]*>", prompt)
    malformed = sorted(set(related_tags) - set(exact_tags))
    if malformed:
        raise H3BridgeError(
            "参照タグの形式が不正です: "
            + ", ".join(malformed)
            + "。大文字小文字と半角スペースを含め、<Picture 1> の形式で入力してください。"
        )

    expected_set = set(expected)
    supplied_set = set(exact_tags)
    unknown = [tag for tag in exact_tags if tag not in expected_set]
    if unknown:
        raise H3BridgeError(
            "選択した素材に存在しない参照タグです: " + ", ".join(dict.fromkeys(unknown))
        )
    missing = [tag for tag in expected if tag not in supplied_set]
    if missing:
        raise H3BridgeError(
            "Prompt に未使用の参照素材があります。次のタグを追加してください: " + ", ".join(missing)
        )


def build_workflow(request: H3Request, prepared_media: dict[str, Any], seed: int | None = None, *, orbit_snapshot: dict | None = None) -> dict[str, Any]:
    validate_request(request)
    width, height = request.dimensions
    seed = request.resolved_seed if seed is None else int(seed)
    model_name = H3_REF_MODEL if request.mode == MODE_REFERENCES else H3_FL_MODEL

    workflow: dict[str, Any] = {
        "1": _node("UNETLoader", unet_name=model_name, weight_dtype="default"),
        "15": _node(
            "ModelAttentionBackend",
            model=["1", 0],
            attention="comfy kitchen attention",
        ),
        "2": _node("CLIPLoader", clip_name=H3_TEXT_ENCODER, type="minimax", device="default"),
        "3": _node("VAELoader", vae_name=H3_VIDEO_VAE),
        "4": _node("VAELoader", vae_name=H3_AUDIO_VAE),
        "6": _node("RandomNoise", noise_seed=seed),
        "7": _node("KSamplerSelect", sampler_name="res_multistep"),
        "8": _node(
            "BasicScheduler",
            model=["1", 0],
            scheduler=request.scheduler,
            steps=int(request.steps),
            denoise=1.0,
        ),
        "9": _node("BasicGuider", model=["15", 0], conditioning=["5", 0]),
        "10": _node(
            "SamplerCustomAdvanced",
            noise=["6", 0],
            guider=["9", 0],
            sampler=["7", 0],
            sigmas=["8", 0],
            latent_image=["5", 1],
        ),
        "11": _node("VAEDecode", samples=["10", 0], vae=["3", 0]),
        "12": _node("VAEDecodeAudio", samples=["10", 0], vae=["4", 0]),
        "13": _node("CreateVideo", images=["11", 0], audio=["12", 0], fps=H3_FPS, bit_depth=8),
        "14": _node(
            "SaveVideo",
            video=["13", 0],
            filename_prefix="video/Forge_Neo_MiniMax_H3",
            format="auto",
            codec="auto",
        ),
    }

    conditioning_inputs: dict[str, Any]
    if request.mode == MODE_REFERENCES:
        validate_reference_prompt_tags(request.prompt, prepared_media)
        if request.acceleration.hybrid.enabled:
            for continuation in request.acceleration.hybrid.prompts.strip().splitlines():
                validate_reference_prompt_tags(request.prompt + "\n" + continuation, prepared_media)
        conditioning_inputs = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "audio_vae": ["4", 0],
            "prompt": request.prompt.strip(),
            "width": width,
            "height": height,
            "length": request.frame_count,
            "ref_image_size": request.ref_image_size,
        }
        next_id = 20
        for index, image_name in enumerate(prepared_media.get("images") or []):
            node_id = str(next_id)
            next_id += 1
            workflow[node_id] = _node("LoadImage", image=image_name)
            conditioning_inputs[f"ref_images.ref_image_{index}"] = [node_id, 0]
        for index, video in enumerate(prepared_media.get("videos") or []):
            load_id = str(next_id)
            components_id = str(next_id + 1)
            next_id += 2
            workflow[load_id] = _node("LoadVideo", file=video["name"])
            workflow[components_id] = _node("GetVideoComponents", video=[load_id, 0])
            conditioning_inputs[f"ref_videos.ref_video_{index}"] = [components_id, 0]
            if video.get("has_audio"):
                conditioning_inputs[f"ref_video_audios.ref_video_audio_{index}"] = [components_id, 1]
        for index, audio_name in enumerate(prepared_media.get("audios") or []):
            node_id = str(next_id)
            next_id += 1
            workflow[node_id] = _node("LoadAudio", audio=audio_name)
            conditioning_inputs[f"ref_audios.ref_audio_{index}"] = [node_id, 0]
        workflow["5"] = _node("MiniMaxH3ReferenceToVideo", **conditioning_inputs)
    else:
        conditioning_inputs = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": request.prompt.strip(),
            "width": width,
            "height": height,
            "length": request.frame_count,
        }
        if request.mode in {MODE_KEYFRAMES, MODE_ORBIT}:
            if prepared_media.get("first_frame"):
                workflow["20"] = _node("LoadImage", image=prepared_media["first_frame"])
                conditioning_inputs["first_frame"] = ["20", 0]
            if request.mode == MODE_KEYFRAMES and prepared_media.get("last_frame"):
                workflow["21"] = _node("LoadImage", image=prepared_media["last_frame"])
                conditioning_inputs["last_frame"] = ["21", 0]
        workflow["5"] = _node("MiniMaxH3ImageToVideo", **conditioning_inputs)

    if request.mode == MODE_ORBIT:
        if not prepared_media.get("first_frame"):
            raise H3BridgeError("360°周回の写真を準備できませんでした。")
        if orbit_snapshot is None:
            raise H3BridgeError("Orbit LoRAの受付時の実体情報がありません。")
        workflow["40"] = _node(
            orbit_assets.NODE,
            model=["1", 0],
            strength_model=request.orbit_strength,
            **orbit_assets.node_inputs(orbit_snapshot),
        )
        workflow["15"]["inputs"]["model"] = ["40", 0]
        workflow["8"]["inputs"]["model"] = ["40", 0]
        workflow["41"] = _node(
            "ImageScale", image=["20", 0], upscale_method="lanczos", width=width, height=height, crop="center"
        )
        workflow["5"]["inputs"].update(first_frame=["41", 0], last_frame=["41", 0])
        del workflow["4"], workflow["12"]
        del workflow["13"]["inputs"]["audio"]
    request.acceleration.apply_workflow(workflow, MODEL_FILES, request.mode)
    if not request.has_audio:
        workflow.pop("12", None)
        workflow["13"]["inputs"].pop("audio", None)
        if request.mode != MODE_REFERENCES:
            workflow.pop("4", None)
    if request.turbo_enabled:
        ref = request.mode == MODE_REFERENCES
        workflow["50"] = _node("LoraLoaderModelOnly", model=["1", 0],
                               lora_name=REF_TURBO if ref else FL_TURBO, strength_model=1.0)
        workflow["51"] = _node("MiniMaxH3SigmaShift", model=["50", 0], shift_video=12.0, shift_audio=3.0)
        workflow["15"]["inputs"]["model"] = ["51", 0]
        workflow["7"]["inputs"]["sampler_name"] = "euler" if ref else "res_multistep"
    fun_control.apply_workflow(workflow, request.control, prepared_media.get("control_video"))
    if request.turbo_enabled:
        workflow["52"] = _node(
            "MiniMaxH3Accelerator", model=workflow["9"]["inputs"]["model"],
            preset="Balanced" if request.resolved_preset == "fast" else "Reference Cache Only",
        )
        workflow["8"]["inputs"]["model"] = workflow["9"]["inputs"]["model"] = ["52", 0]
    if request.acceleration.hybrid.enabled:
        hybrid.apply_workflow(
            workflow,
            request.acceleration.hybrid,
            snap_h3_frames(request.duration_seconds),
            int(request.steps),
            request.scheduler,
            seed,
        )
    return workflow


def execution_workflow(request, workflow, prepared, runtime_root, submission_id=None):
    """Keep the editable handoff graph independent of job-specific caching and telemetry."""
    from modules_forge.minimax_h3_conditioning import workflow_key

    if (request.acceleration.hybrid.enabled or request.mode == MODE_ORBIT
            or request.acceleration.clip_cache != "off" or request.acceleration.negpip.enabled
            or not request.acceleration.uses_video_profile):
        return workflow
    graph = copy.deepcopy(workflow)
    files = request.acceleration.model_files(MODEL_FILES)

    def check_cancel():
        if _is_cancelled_job(submission_id):
            raise H3GenerationCancelled("生成を停止しました。")

    key = workflow_key(request, runtime_root, prepared, files, check_cancel=check_cancel if submission_id else None)
    width, height = request.dimensions
    graph["55"] = _node("AikimiH3Prompt", prompt=graph["5"]["inputs"]["prompt"])
    graph["5"]["inputs"]["prompt"] = ["55", 0]
    graph["53"] = _node(
        "AikimiH3Conditioning", key=key, width=width, height=height, length=request.frame_count,
        positive=["5", 0], latent=["5", 1],
    )
    graph["9"]["inputs"]["conditioning"] = ["53", 0]
    graph["10"]["inputs"]["latent_image"] = ["53", 1]
    graph["54"] = _node("AikimiH3VideoStats", video=["13", 0])
    graph["14"]["inputs"]["video"] = ["54", 0]
    return graph


def execution_stats(history, prompt_id):
    outputs = history.get(prompt_id, {}).get("outputs", {})
    hit = outputs.get("53", {}).get("conditioning_cache_hit", [])
    peak = outputs.get("54", {}).get("peak_vram_gib", [])
    return {
        "conditioning_cache_hit": bool(hit and hit[0] is True),
        "peak_vram_gib": peak[0] if peak and isinstance(peak[0], (float, int)) else None,
    }


def extract_history_video(history: dict[str, Any], prompt_id: str, runtime_root: Path) -> Path:
    item = history.get(prompt_id)
    if not isinstance(item, dict):
        raise H3BridgeError("完了履歴に生成結果がありません。")
    outputs = item.get("outputs") or {}
    candidates: list[dict[str, Any]] = []
    for output in outputs.values():
        if not isinstance(output, dict):
            continue
        for key in ("images", "videos"):
            values = output.get(key) or []
            if isinstance(values, list):
                candidates.extend(value for value in values if isinstance(value, dict))
    for candidate in reversed(candidates):
        filename = str(candidate.get("filename") or "")
        if Path(filename).suffix.lower() not in {".mp4", ".webm", ".mov", ".mkv"}:
            continue
        folder_type = candidate.get("type") or "output"
        base = runtime_root / ("output" if folder_type == "output" else "temp")
        path = (base / str(candidate.get("subfolder") or "") / filename).resolve()
        if base.resolve() not in path.parents or not path.is_file():
            continue
        return path
    raise H3BridgeError("ComfyUI の完了履歴から動画ファイルを特定できません。")


def _execution_error(job: dict[str, Any]) -> str:
    error = job.get("execution_error")
    if isinstance(error, dict):
        return str(error.get("exception_message") or error.get("message") or error)
    return str(error or "生成処理が失敗しました。ComfyUIログを確認してください。")


def _validate_video_result(path: Path, request: H3Request) -> dict[str, Any]:
    """全フレームを復号し、要求した映像と音声の有無・長さを確認する。"""
    import av

    expected_frames = request.frame_count
    expected_size = request.dimensions
    frame_count = audio_samples = 0
    try:
        with av.open(os.fspath(path)) as container:
            if len(container.streams.video) != 1 or len(container.streams.audio) != int(request.has_audio):
                expected = "映像と音声が一つずつ" if request.has_audio else "映像一つだけ"
                raise H3BridgeError(f"完成動画に{expected}含まれていません。")
            video = container.streams.video[0]
            if (video.width, video.height) != expected_size or video.average_rate != H3_FPS:
                raise H3BridgeError("完成動画の解像度またはフレームレートが生成条件と一致しません。")
            sample_rate = channels = 0
            streams = [video]
            if request.has_audio:
                audio = container.streams.audio[0]
                sample_rate = audio.codec_context.sample_rate
                channels = len(audio.codec_context.layout.channels)
                if sample_rate != 32000 or channels != 2:
                    raise H3BridgeError("完成動画の音声が32kHzステレオではありません。")
                streams.append(audio)
            for packet in container.demux(*streams):
                for frame in packet.decode():
                    if isinstance(frame, av.VideoFrame):
                        if (frame.width, frame.height) != expected_size:
                            raise H3BridgeError("完成動画の途中で解像度が変化しています。")
                        if frame.time is None or abs(frame.time - frame_count / H3_FPS) > 0.001:
                            raise H3BridgeError("完成動画のフレーム時刻が連続していません。")
                        frame_count += 1
                        if frame_count > expected_frames:
                            raise H3BridgeError("完成動画のフレーム数が生成条件を超えています。")
                    else:
                        if frame.time is None or abs(frame.time - audio_samples / sample_rate) > 0.001:
                            raise H3BridgeError("完成動画の音声時刻が連続していません。")
                        audio_samples += frame.samples
                        if audio_samples / sample_rate > request.effective_seconds + 0.1:
                            raise H3BridgeError("完成動画の音声が指定した長さを超えています。")
        if frame_count != expected_frames:
            raise H3BridgeError(f"完成動画が途中で終わっています（{frame_count}/{expected_frames}フレーム）。")
        # AACの末尾パディングを許容し、音声の欠落や大きな尺違いを拒否する。
        if request.has_audio and (
            not audio_samples or abs(audio_samples / sample_rate - request.effective_seconds) > 2 / H3_FPS
        ):
            raise H3BridgeError("完成動画の音声の長さが映像と一致しません。")
    except H3BridgeError:
        raise
    except (OSError, ValueError, av.FFmpegError) as exc:
        raise H3BridgeError(f"完成動画を最後まで読み込めません: {exc}") from exc
    return {
        "width": expected_size[0],
        "height": expected_size[1],
        "frames": frame_count,
        "fps": H3_FPS,
        "audio_sample_rate": sample_rate,
        "audio_channels": channels,
        "audio_samples": audio_samples,
    }


def _remux_video(source: Path, target: Path, *, include_audio: bool) -> None:
    """Keep compressed packets and timestamps, omitting workflow metadata and unrequested tracks."""
    import av

    try:
        with av.open(str(source)) as incoming, av.open(str(target), "w", format="mp4") as outgoing:
            streams = list(incoming.streams.video)
            if include_audio:
                streams.extend(incoming.streams.audio)
            if len(incoming.streams.video) != 1 or len(streams) != 1 + int(include_audio):
                raise H3BridgeError("必要な映像・音声トラックを確認できません。")
            copies = {stream.index: outgoing.add_stream_from_template(stream) for stream in streams}
            for packet in incoming.demux(*streams):
                if packet.size:
                    packet.stream = copies[packet.stream.index]
                    outgoing.mux(packet)
    except (av.FFmpegError, ValueError, OSError) as exc:
        raise H3BridgeError("MP4 の映像・音声を保存できません。") from exc


def mirror_result(
    source: Path,
    output_directory: Path,
    request: H3Request,
    prompt_id: str,
    seed: int,
    readiness: RuntimeReadiness,
    *, checkpoint_snapshot: dict | None = None, orbit_snapshot: dict | None = None, orbit_identity: dict | None = None,
    orbit_model_snapshot: dict | None = None,
    conditioning_cache_hit: bool = False, peak_vram_gib: float | None = None,
    public_video: bool = False,
) -> Path:
    from modules_forge.studio_checkpoints import result_identity, verify_snapshot
    checkpoint_identity = result_identity(request.acceleration.checkpoint, checkpoint_snapshot)
    verify_snapshot(orbit_model_snapshot)
    if request.mode == MODE_ORBIT and (orbit_snapshot is None or orbit_identity != orbit_assets.applied_identity(orbit_snapshot, request.orbit_strength)):
        raise H3BridgeError("Orbit LoRAの読み込み結果を受付時の実体と照合できません。")
    output_directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    token = uuid.uuid4().hex
    target = output_directory / f"MiniMax_H3_{stamp}_{prompt_id[:8]}_{token[:8]}{source.suffix.lower()}"
    metadata_path = target.with_suffix(".json")
    staged_video = target.with_name(f".{target.name}.{token}.part")
    staged_metadata = metadata_path.with_name(f".{metadata_path.name}.{token}.part")
    metadata = {
        "schema_version": 2,
        "model": "MiniMax H3",
        "prompt_id": prompt_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": request.mode,
        "prompt": request.prompt,
        "aspect": request.aspect,
        "quality": request.quality,
        "dimensions": list(request.dimensions),
        "requested_seconds": request.duration_seconds,
        "preset": request.preset,
        "resolved_preset": request.resolved_preset if request.turbo_enabled else None,
        "video_mode": request.video_mode,
        "include_audio": request.has_audio,
        "reuse_conditioning": request.reuse_conditioning,
        "conditioning_cache_hit": conditioning_cache_hit,
        "peak_vram_gib": peak_vram_gib,
        "frames": request.frame_count,
        "effective_seconds": request.effective_seconds,
        "hybrid_revision": hybrid.REVISION if request.acceleration.hybrid.enabled else None,
        "steps": request.steps,
        "seed": seed,
        "scheduler": request.scheduler,
        "ref_image_size": request.ref_image_size,
        "attention_backend": "comfy-kitchen-int8"
        if request.acceleration.attention == "dense"
        else f"comfy-kitchen-sparse-{request.acceleration.attention}",
        "acceleration": request.acceleration.to_dict(),
        "fun_control": request.control.to_dict(),
        "fun_control_model": request.control.model_name if request.control.enabled else None,
        "orbit": orbit_metadata(request, orbit_identity),
        "orbit_identity": orbit_identity,
        "clip_cache_revision": CLIP_CACHE_REVISION if request.acceleration.clip_cache != "off" else None,
        "selected_models": {
            name: filename for name, (_, filename) in request.acceleration.model_files(MODEL_FILES).items()
        },
        "checkpoint_identity": checkpoint_identity,
        "video_decoder": "MiniMaxH3FastVAEDecode" if request.acceleration.decode_mode == "fast" else "VAEDecode",
        "comfyui_version": readiness.comfy_version,
        "comfy_kitchen_version": readiness.package_versions.get("comfy-kitchen"),
        "comfyui_revision": readiness.core_revision,
        "runtime_profile": readiness.runtime_profile,
        "source_backend": "comfyui",
        "source_file": source.name,
    }
    try:
        if public_video or (not request.has_audio and request.mode != MODE_ORBIT):
            _remux_video(source, staged_video, include_audio=request.has_audio)
        else:
            shutil.copy2(source, staged_video)
        metadata["output_validation"] = _validate_video_result(staged_video, request)
        with staged_video.open("rb") as stream:
            metadata["output_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        staged_metadata.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        verify_snapshot(checkpoint_snapshot)
        verify_snapshot(orbit_model_snapshot)
        orbit_assets.verify(orbit_snapshot)
        os.replace(staged_metadata, metadata_path)
        try:
            os.replace(staged_video, target)
        except OSError:
            metadata_path.unlink(missing_ok=True)
            raise
    except OSError as exc:
        if not target.exists():
            metadata_path.unlink(missing_ok=True)
        raise H3BridgeError(f"完成動画を Forge Neo の出力へ保存できません: {exc}") from exc
    finally:
        staged_video.unlink(missing_ok=True)
        staged_metadata.unlink(missing_ok=True)
    return target


@functools.lru_cache(maxsize=1)
def _managed_model_sizes() -> dict[str, int]:
    manifest = runtime_manifest()
    return {entry["path"]: entry["size"] for group in ("models", "official_int8") for entry in manifest[group]}


def _cold_load_commit_gib(
    request: H3Request, runtime_profile: str, runtime_root: Path | None, ram_total_gib: float | None,
) -> float:
    # File-backed weights are not all private commit. Budget one staging copy
    # of the larger of the encoder and the selected diffusion model.
    sizes = _managed_model_sizes()
    mode = "Ref2VA" if request.mode == MODE_REFERENCES else "FL2VA"
    files = request.acceleration.model_files(MODEL_FILES)
    model = "/".join(files[mode])
    encoder_bytes = sizes["/".join(files["Qwen3-VL 32B"])]
    model_bytes = sizes.get(model, 0)
    if request.acceleration.checkpoint:
        model_bytes = Path(request.acceleration.checkpoint).stat().st_size
    elif not model_bytes and runtime_root is not None:
        path = model_root(runtime_root) / model
        if path.is_file():
            model_bytes = path.stat().st_size
    staging_gib = max(model_bytes, encoder_bytes) / 1024**3
    if runtime_profile != RUNTIME_PROFILE_FAST:
        return staging_gib
    # ComfyUI 9d14e332, model_management.py: Windows MAX_PINNED_MEMORY.
    # The pinned pool can coexist with the transient load allocation.
    if not ram_total_gib:
        import psutil

        try:
            ram_total_gib = psutil.virtual_memory().total / 1024**3
        except (OSError, psutil.Error):
            # Commit is measurable but the RAM limit is unknown. Budget both weight files.
            return staging_gib + (model_bytes + encoder_bytes) / 1024**3
    return staging_gib + 0.40 * ram_total_gib


def _estimated_required_free_gib(
    request: H3Request, runtime_profile: str, runtime_root: Path | None = None, *,
    for_commit: bool = True, ram_total_gib: float | None = None,
) -> float:
    if runtime_profile not in RUNTIME_PROFILES:
        raise H3BridgeError(f"未対応のH3 runtime profileです: {runtime_profile}")
    width, height = request.dimensions
    decoded_video_gib = width * height * request.frame_count * 3 * 4 / 1024**3
    safety_gib = 2.0 if runtime_profile == RUNTIME_PROFILE_LOW_RAM else 4.0
    control_gib = 0.0
    if request.control.enabled:
        model_bytes = fun_control.MODEL_BYTES
        if runtime_root is not None:
            model_path = fun_control.model_root(runtime_root) / "model_patches" / request.control.model_name
            if model_path.is_file():
                model_bytes = model_path.stat().st_size
        control_gib = decoded_video_gib + model_bytes / 1024**3
    cold_gib = _cold_load_commit_gib(request, runtime_profile, runtime_root, ram_total_gib) if for_commit else 0.0
    return decoded_video_gib + safety_gib + control_gib + cold_gib


def select_runtime_profile(request: H3Request, runtime_root: Path, runtime_profile: str = RUNTIME_PROFILE_AUTO) -> str:
    if runtime_profile != RUNTIME_PROFILE_AUTO:
        if runtime_profile not in RUNTIME_PROFILES:
            raise H3BridgeError(f"未対応のH3 runtime profileです: {runtime_profile}")
        return runtime_profile
    # Do not bounce a running unpinned server back to fast as soon as commit recovers.
    metadata = _live_metadata(runtime_root.resolve())
    if metadata and runtime_profile_from_args(metadata.system[1]) == RUNTIME_PROFILE_LOW_COMMIT:
        return RUNTIME_PROFILE_LOW_COMMIT
    commit_free = _local_commit_free_gib()
    if commit_free is not None and commit_free < _estimated_required_free_gib(request, RUNTIME_PROFILE_FAST, runtime_root):
        return RUNTIME_PROFILE_LOW_COMMIT
    return RUNTIME_PROFILE_FAST


def _memory_limits(request: H3Request, readiness: RuntimeReadiness, runtime_profile: str):
    for label, available, for_commit in (
        ("空き物理RAM", readiness.ram_free_gib, False),
        ("OS commit余力", readiness.commit_free_gib, True),
    ):
        if available is None:
            continue
        if not isinstance(available, (int, float)) or not math.isfinite(available) or available < 0:
            raise H3BridgeError(f"{label}の情報が不正です。backendを再起動してください。")
        required = _estimated_required_free_gib(
            request, runtime_profile, readiness.runtime_root, for_commit=for_commit, ram_total_gib=readiness.ram_total_gib,
        )
        yield label, float(available), required


def orbit_metadata(request: H3Request, identity: dict | None = None) -> dict[str, Any] | None:
    if request.mode != MODE_ORBIT:
        return None
    return {
        "strength": request.orbit_strength,
        "model": orbit_assets.MODEL_NAME,
        "revision": orbit_assets.REVISION,
        "sha256": identity["sha256"] if identity is not None else orbit_assets.MODEL_SHA256,
    }


def validate_orbit_runtime(readiness: RuntimeReadiness) -> None:
    client = None
    try:
        if readiness.runtime_root is None:
            raise ValueError("Orbitの実行環境を確認できません。")
        orbit_assets.validate_model(readiness.runtime_root)
        client = ComfyH3Client(readiness.server_url)
        specs = _cached_object_info(client, {orbit_assets.NODE, "ImageScale"}, readiness._metadata)
        for node, required in (
            (orbit_assets.NODE, {"model", "canonical_path", "size", "sha256", "version", "strength_model"}),
            ("ImageScale", {"image", "width", "height", "crop", "upscale_method"}),
        ):
            inputs = specs.get(node, {}).get("input", {}).get("required", {})
            if not required <= inputs.keys():
                raise ValueError(f"Orbit専用ノードが未導入、または入力仕様が異なります。同梱の{orbit_assets.PACK}を導入してComfyUIを再起動してください。")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise H3BridgeError(str(exc)) from exc
    finally:
        if client is not None:
            client.close()


def _validate_request_runtime_constraints(
    request: H3Request,
    readiness: RuntimeReadiness,
    runtime_profile: str,
) -> None:
    if runtime_profile not in RUNTIME_PROFILES:
        raise H3BridgeError(f"未対応のH3 runtime profileです: {runtime_profile}")
    if readiness.acceleration != request.acceleration:
        raise H3BridgeError("生成要求と確認済みの高速化構成が一致しません。状態を再確認してください。")
    if runtime_profile == RUNTIME_PROFILE_RAM and request.acceleration.clip_cache == "off":
        raise H3BridgeError(
            "RAM保持ではCLIP条件キャッシュを「自動」にしてください。文章の処理後に大きなエンコーダーを解放します。"
        )
    if request.mode == MODE_REFERENCES and not readiness.ready_for_ref2va:
        raise H3BridgeError("参照モード用 Ref2VA モデルがありません。")
    if request.mode != MODE_REFERENCES and not readiness.ready_for_fl2va:
        raise H3BridgeError("テキスト・画像モード用 FL2VA モデルがありません。")
    if request.mode == MODE_ORBIT:
        validate_orbit_runtime(readiness)
    if request.control.enabled:
        control_client = ComfyH3Client(readiness.server_url)
        try:
            _check_vae_runtime(readiness, union2=request.control.is_union2)
            fun_control.validate_model(readiness.runtime_root, request.control)
            fun_control.validate_nodes(_cached_object_info(control_client, fun_control.NODES, readiness._metadata), request.control)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise H3BridgeError(str(exc)) from exc
        finally:
            control_client.close()
    limits = list(_memory_limits(request, readiness, runtime_profile))
    if not limits:
        return
    limiting_label, limiting_free_gib, required_free_gib = min(limits, key=lambda item: item[1] - item[2])
    if limiting_free_gib >= required_free_gib:
        return
    profile_hint = (
        "省RAM profileへ切り替えてbackendを再起動するか、他のアプリを閉じてください。"
        if runtime_profile == RUNTIME_PROFILE_FAST
        else "他のアプリを閉じるか、解像度・長さを下げてください。"
    )
    resource = "空きRAM" if limiting_label == "空き物理RAM" else limiting_label
    raise H3BridgeError(
        f"生成前の{resource}が不足しています。"
        f" 必要目安 {required_free_gib:.1f} GiB / {limiting_label} {limiting_free_gib:.1f} GiB。"
        f" {profile_hint}"
    )


def _generation_poll_interval(running: bool, elapsed_seconds: float) -> float:
    if not running:
        return 1.0
    return 2.0 if elapsed_seconds < 60.0 else 5.0


def run_generation(
    request: H3Request,
    runtime_root: Path,
    server_url: str,
    log_directory: Path,
    output_directory: Path,
    runtime_profile: str = RUNTIME_PROFILE_AUTO,
    poll_seconds: float | None = None,
    *,
    ownership: GPUOwnership | None = None,
    submission_id: str | None = None,
    capture_handoff: bool = True,
) -> Iterator[dict[str, Any]]:
    from modules_forge.studio_checkpoints import h3_variant, snapshot_checkpoint, verify_snapshot
    checkpoint_snapshot = snapshot_checkpoint(request.acceleration.checkpoint)
    orbit_snapshot = orbit_assets.snapshot(runtime_root) if request.mode == MODE_ORBIT else None
    orbit_model_snapshot = None
    if orbit_snapshot is not None and request.orbit_strength != 0 and request.acceleration.storage_variant == "w4a8":
        selected = request.acceleration.checkpoint
        if not selected:
            directory, filename = request.acceleration.model_files(MODEL_FILES)["FL2VA"]
            selected = str(model_root(runtime_root) / directory / filename)
        orbit_model_snapshot = checkpoint_snapshot or snapshot_checkpoint(selected)
        h3_variant(selected, lora_targets=orbit_snapshot["targets"])
        verify_snapshot(orbit_model_snapshot)
    ownership = ownership or GPUOwnership()
    ownership.engine = "h3"
    waiting_id = _validated_prompt_id(submission_id) if submission_id is not None else str(uuid.uuid4())
    try:
        while not ownership.acquire():
            if _is_cancelled_job(waiting_id):
                raise H3GenerationCancelled("生成を停止しました。")
            yield {"stage": "queued", "message": "GPUの使用終了を待っています", "progress": 0.01, "prompt_id": waiting_id}
            time.sleep(0.1)
        if _is_cancelled_job(waiting_id):
            raise H3GenerationCancelled("生成を停止しました。")
        orbit_assets.verify(orbit_snapshot)
        release_forge_vram()
        snapshot_options = {"orbit_model_snapshot": orbit_model_snapshot} if orbit_model_snapshot is not None else {}
        yield from _run_generation(request, runtime_root, server_url, log_directory, output_directory, runtime_profile, poll_seconds, ownership, waiting_id, checkpoint_snapshot, orbit_snapshot, capture_handoff=capture_handoff, **snapshot_options)
    finally:
        release_generation_ownership(ownership, waiting_id)


def release_generation_ownership(ownership: GPUOwnership, prompt_id: str) -> None:
    """A submitted prompt keeps its GPU lease until terminal status or deferred cleanup."""
    with _ACTIVE_GENERATION_LOCK:
        retained = ownership in _GPU_OWNERSHIPS.values()
    if not retained:
        _clear_cancelled_job(prompt_id)
        ownership.release()


def _release_retained_runtime(server_url):
    # /freeは受付応答だけで、非同期allocatorではメモリ統計から完了を判定できない。
    # Neo所有の実行環境を終了し、GPUを使うプロセスの終了を確認する。
    with _RUNTIME_LIFECYCLE_LOCK:
        with _PROCESS_LOCK:
            process = _MANAGED_PROCESS
        listener = _loopback_server_process(server_url)
        if process is None:
            if listener is not None:
                raise H3BridgeError("外部起動のH3実行環境は自動終了できません。終了後にモデルを解放してください。")
            return
        running, pending = _queue_counts(server_url)
        if running or pending:
            raise H3BridgeError(
                "ComfyUIの生成・待機キューが空ではないため、モデルを解放しません。"
                f"（実行中 {running} / 待機 {pending}）"
            )
        _stop_managed_runtime(listener)
        if process.poll() is None or _loopback_server_process(server_url) is not None:
            raise H3BridgeError("H3実行環境の終了を確認できません。モデルを解放し直してください。")


def _finish_gpu_generation(prompt_id: str) -> None:
    with _ACTIVE_GENERATION_LOCK:
        ownership = _GPU_OWNERSHIPS.pop(prompt_id, None)
        _ACTIVE_GENERATION_IDS.discard(prompt_id)
    if ownership is not None:
        ownership.release()


def _run_generation(
    request: H3Request,
    runtime_root: Path,
    server_url: str,
    log_directory: Path,
    output_directory: Path,
    runtime_profile: str,
    poll_seconds: float | None,
    ownership: GPUOwnership,
    submission_id: str,
    checkpoint_snapshot: dict | None = None,
    orbit_snapshot: dict | None = None,
    orbit_model_snapshot: dict | None = None,
    capture_handoff: bool = True,
) -> Iterator[dict[str, Any]]:
    from modules_forge.studio_checkpoints import result_identity, verify_snapshot
    result_identity(request.acceleration.checkpoint, checkpoint_snapshot)
    verify_snapshot(orbit_model_snapshot)
    if request.mode == MODE_ORBIT and orbit_snapshot is None:
        raise H3BridgeError("Orbit LoRAの受付時の実体情報がありません。")
    orbit_assets.verify(orbit_snapshot)
    validate_request(request)
    yield {
        "stage": "runtime",
        "message": "H3 backendを確認しています。未起動なら自動起動します（初回は1〜2分）。",
        "progress": 0.03,
        "prompt_id": submission_id,
    }
    verify_snapshot(checkpoint_snapshot)
    orbit_assets.verify(orbit_snapshot)
    runtime_profile = select_runtime_profile(request, runtime_root, runtime_profile)
    readiness = ensure_ready(
        runtime_root,
        server_url,
        log_directory,
        runtime_profile=runtime_profile,
        acceleration=request.acceleration,
    )
    from modules_forge import gpu_residency

    gpu_residency.register("h3", lambda: _release_retained_runtime(server_url), "h3")
    _validate_request_runtime_constraints(request, readiness, runtime_profile)
    cleanup_stale_prepared_media(runtime_root)
    yield {"stage": "prepare", "message": "入力素材を検証しています", "progress": 0.06, "prompt_id": submission_id}
    prepared = prepare_media(request, runtime_root)
    client: ComfyH3Client | None = None
    prompt_id = ""
    terminal = False
    deferred_cleanup_scheduled = False
    try:
        seed = request.resolved_seed
        workflow_options = {"orbit_snapshot": orbit_snapshot} if orbit_snapshot is not None else {}
        workflow = build_workflow(request, prepared, seed=seed, **workflow_options)
        with _RUNTIME_LIFECYCLE_LOCK:
            verify_snapshot(checkpoint_snapshot)
            verify_snapshot(orbit_model_snapshot)
            orbit_assets.verify(orbit_snapshot)
            readiness = recheck_readiness(readiness) or ensure_ready(
                runtime_root,
                server_url,
                log_directory,
                runtime_profile=runtime_profile,
                acceleration=request.acceleration,
            )
            _validate_request_runtime_constraints(request, readiness, runtime_profile)
            handoff_record, handoff_warning = None, ""
            if capture_handoff:
                handoff_record, handoff_warning = workflow_handoff.capture_generation(
                    request, workflow, prepared, seed, readiness, runtime_root,
                    runtime_profile, submission_id,
                )
            workflow = execution_workflow(request, workflow, prepared, runtime_root, submission_id)
            client = ComfyH3Client(server_url, timeout=hybrid.POLL_TIMEOUT_SECONDS if request.acceleration.hybrid.enabled else 15.0)
            if _is_cancelled_job(submission_id):
                raise H3GenerationCancelled("生成を停止しました。")
            server_process = submission_process_identity(readiness, server_url)
            verify_snapshot(checkpoint_snapshot)
            verify_snapshot(orbit_model_snapshot)
            orbit_assets.verify(orbit_snapshot)
            pending_jobs.write({
                "version": 1, "prompt_id": submission_id,
                "runtime_root": os.fspath(runtime_root.resolve()),
                "server_url": normalize_loopback_url(server_url),
                "server_process": server_process,
                "prepared": prepared, "state": "submitting", "cancel_ack": False,
            })
            prompt_id = submission_id
            _mark_active_generation(prompt_id)
            with _ACTIVE_GENERATION_LOCK:
                _GPU_OWNERSHIPS[prompt_id] = ownership
            try:
                client.submit(workflow, prompt_id)
                pending_jobs.update(prompt_id, state="submitted")
            except H3SubmissionRejected:
                terminal = True
                raise
            except H3BridgeError as exc:
                # 同じIDでも固定版は重複投入を防がない。送信は一度だけ行う。
                _LOG.warning("H3の送信応答を確認できません。同じIDで照合します: %s", exc)
        yield {
            "stage": "queued",
            "message": "ComfyUI のキューに追加しました",
            "progress": 0.12,
            "prompt_id": prompt_id,
            "seed": seed,
        }
        started = time.monotonic()
        consecutive_poll_failures = 0
        while True:
            try:
                if _is_cancelled_job(prompt_id) and not _cancel_confirmed(prompt_id):
                    client.cancel(prompt_id)
                job = client.job(prompt_id)
            except H3JobNotFound:
                if _cancel_confirmed(prompt_id):
                    terminal = True
                    _clear_cancelled_job(prompt_id)
                    raise H3GenerationCancelled("生成を停止しました。") from None
                raise
            except H3BridgeError as exc:
                consecutive_poll_failures += 1
                if consecutive_poll_failures >= H3_STATUS_POLL_MAX_FAILURES:
                    raise H3BridgeError(
                        "H3 backendの状態確認に連続して失敗しました。"
                        f" 最後のエラー: {exc}"
                    ) from exc
                elapsed = time.monotonic() - started
                yield {
                    "stage": "reconnecting",
                    "message": (
                        "H3 backendの応答を待っています"
                        f"（再試行 {consecutive_poll_failures}/{H3_STATUS_POLL_MAX_FAILURES - 1}）"
                    ),
                    "progress": 0.13,
                    "prompt_id": prompt_id,
                    "seed": seed,
                    "elapsed": elapsed,
                }
                retry_wait = min(
                    3.0,
                    max(0.5, poll_seconds) if poll_seconds is not None else float(consecutive_poll_failures),
                )
                time.sleep(retry_wait)
                continue
            consecutive_poll_failures = 0
            status = str(job.get("status") or "pending").lower()
            elapsed = time.monotonic() - started
            if status in {"completed", "success"}:
                terminal = True
                _clear_cancelled_job(prompt_id)
                history_error: H3BridgeError | None = None
                for attempt in range(1, H3_STATUS_POLL_MAX_FAILURES + 1):
                    try:
                        history = client.history(prompt_id)
                        source = extract_history_video(history, prompt_id, runtime_root)
                        break
                    except H3BridgeError as exc:
                        history_error = exc
                        if attempt >= H3_STATUS_POLL_MAX_FAILURES:
                            raise H3BridgeError(
                                "完成済みH3ジョブの結果取得に連続して失敗しました。"
                                f" 最後のエラー: {exc}"
                            ) from exc
                        time.sleep(
                            min(
                                3.0,
                                max(0.5, poll_seconds) if poll_seconds is not None else float(attempt),
                            )
                        )
                else:  # pragma: no cover - loop either breaks or raises
                    raise H3BridgeError(f"完成済みH3ジョブの結果を取得できません: {history_error}")
                verify_snapshot(checkpoint_snapshot)
                verify_snapshot(orbit_model_snapshot)
                snapshot_options = {"checkpoint_snapshot": checkpoint_snapshot} if checkpoint_snapshot is not None else {}
                if orbit_model_snapshot is not None:
                    snapshot_options["orbit_model_snapshot"] = orbit_model_snapshot
                if orbit_snapshot is not None:
                    try:
                        orbit_identity = orbit_assets.receipt_identity(history, prompt_id, orbit_snapshot, request.orbit_strength)
                    except ValueError as exc:
                        raise H3BridgeError(str(exc)) from exc
                    snapshot_options.update(orbit_snapshot=orbit_snapshot, orbit_identity=orbit_identity)
                stats = execution_stats(history, prompt_id)
                target = mirror_result(
                    source, output_directory, request, prompt_id, seed, readiness,
                    public_video=not capture_handoff, **stats, **snapshot_options,
                )
                handoff_warning = workflow_handoff.finish_generation(target, handoff_record, handoff_warning, source=source)
                yield {
                    "stage": "complete",
                    "message": ("音声付き動画を保存しました" if request.has_audio else "無音動画を保存しました")
                    + (" — " + handoff_warning if handoff_warning else ""),
                    "progress": 1.0,
                    "prompt_id": prompt_id,
                    "seed": seed,
                    "path": os.fspath(target),
                    "elapsed": elapsed,
                    **stats,
                }
                return
            if status in {"failed", "error"}:
                terminal = True
                _clear_cancelled_job(prompt_id)
                raise H3BridgeError(_execution_error(job))
            if status in {"cancelled", "canceled"}:
                terminal = True
                _clear_cancelled_job(prompt_id)
                raise H3GenerationCancelled("生成を停止しました。")
            running = status in {"running", "in_progress"}
            message = "生成中 — RTX 3090 では長時間かかる場合があります" if running else "キューで待機しています"
            progress = min(0.88, 0.16 + elapsed / 7200.0) if running else 0.13
            yield {
                "stage": "running" if running else "queued",
                "message": message,
                "progress": progress,
                "prompt_id": prompt_id,
                "seed": seed,
                "elapsed": elapsed,
            }
            if poll_seconds is None:
                wait_seconds = _generation_poll_interval(running, elapsed)
            else:
                wait_seconds = max(0.5, poll_seconds)
            time.sleep(wait_seconds)
    finally:
        try:
            if prompt_id and not terminal and client is not None:
                try:
                    client.cancel(prompt_id)
                except H3BridgeError as exc:
                    _LOG.warning("MiniMax H3 job %s could not be cancelled during cleanup: %s", prompt_id, exc)
                _schedule_deferred_cleanup(client, prompt_id, prepared, runtime_root)
                deferred_cleanup_scheduled = True
            if not prompt_id or terminal:
                cleanup_prepared_media(prepared, runtime_root)
                if prompt_id:
                    pending_jobs.remove(prompt_id)
        finally:
            if prompt_id and terminal:
                _finish_gpu_generation(prompt_id)
            if client is not None and not deferred_cleanup_scheduled:
                try:
                    client.close()
                except (OSError, httpx.HTTPError) as exc:
                    _LOG.warning("MiniMax H3 HTTP client could not be closed: %s", exc)


def cancel_generation(prompt_id: str, server_url: str) -> None:
    if prompt_id:
        _mark_cancelled_job(prompt_id)
        with _ACTIVE_GENERATION_LOCK:
            if prompt_id not in _ACTIVE_GENERATION_IDS:
                return
        client = ComfyH3Client(server_url)
        try:
            client.cancel(prompt_id)
        finally:
            client.close()


def list_history(runtime_root: Path | None, output_directory: Path, limit: int = 12) -> list[HistoryItem]:
    found: dict[Path, HistoryItem] = {}
    if output_directory.is_dir():
        output_root = output_directory.resolve()
        for path in output_directory.glob("MiniMax_H3_*.mp4"):
            try:
                resolved = path.resolve()
                if not resolved.is_relative_to(output_root) or not resolved.is_file():
                    continue
                file_stat = resolved.stat()
            except OSError:
                continue
            found[resolved] = HistoryItem(
                resolved,
                file_stat.st_mtime,
                "Forge Neo",
                file_stat.st_size,
            )
    if runtime_root is not None:
        runtime_output = runtime_root / "output" / "video"
        if runtime_output.is_dir():
            runtime_output_root = runtime_output.resolve()
            for pattern in ("*MiniMax*H3*.mp4", "*minimax*h3*.mp4"):
                for path in runtime_output.glob(pattern):
                    try:
                        resolved = path.resolve()
                        if not resolved.is_relative_to(runtime_output_root) or not resolved.is_file():
                            continue
                        file_stat = resolved.stat()
                    except OSError:
                        continue
                    found.setdefault(
                        resolved,
                        HistoryItem(
                            resolved,
                            file_stat.st_mtime,
                            "ComfyUI",
                            file_stat.st_size,
                        ),
                    )
    return sorted(found.values(), key=lambda item: item.modified_at, reverse=True)[:limit]


def history_html(items: Sequence[HistoryItem]) -> str:
    if not items:
        return (
            '<div class="h3-history-empty"><span>履歴はまだありません</span>'
            '<small>生成が完了すると、MP4がここに並びます。</small></div>'
        )
    rows = []
    for item in items[:6]:
        size_text = (
            f"{item.size_bytes / 1024**2:.1f} MiB"
            if item.size_bytes is not None
            else "サイズ不明"
        )
        rows.append(
            '<div class="h3-history-row">'
            '<span class="h3-history-thumb" aria-hidden="true">MP4</span>'
            '<span class="h3-history-copy">'
            f'<strong>{html.escape(item.path.stem)}</strong>'
            f'<small>{html.escape(item.label.split(" · ", 1)[0])} · {size_text} · {html.escape(item.source)}</small>'
            "</span></div>"
        )
    return '<div class="h3-history-list">' + "".join(rows) + "</div>"


def history_choices(items: Sequence[HistoryItem]) -> list[tuple[str, str]]:
    return [(item.label, item.public_id) for item in items]


def _resolve_history_selection(selected: str, items: Sequence[HistoryItem]) -> Path:
    if not isinstance(selected, str) or not re.fullmatch(r"h3-[0-9a-f]{32}", selected):
        raise H3BridgeError("選択された履歴ファイルは現在の一覧にありません。")
    try:
        public_matches = {
            item.public_id: item.path.resolve() for item in items
        }
        selected_path = public_matches.get(selected)
    except (OSError, RuntimeError) as exc:
        raise H3BridgeError(f"履歴ファイルを確認できません: {exc}") from exc
    if selected_path is None:
        raise H3BridgeError("選択された履歴ファイルは現在の一覧にありません。")
    if not selected_path.is_file():
        raise H3BridgeError("選択された履歴ファイルは削除されたか、移動されています。")
    return selected_path


def load_history_request(
    selected: str,
    items: Sequence[HistoryItem],
    output_directory: Path,
) -> H3Request:
    selected_path = _resolve_history_selection(selected, items)
    try:
        output_root = output_directory.resolve()
    except OSError as exc:
        raise H3BridgeError(f"Forge Neoの出力フォルダーを確認できません: {exc}") from exc
    if selected_path.parent != output_root:
        raise H3BridgeError("設定を復元できるのはForge Neoで保存した生成履歴だけです。")

    try:
        metadata_path = selected_path.with_suffix(".json").resolve()
    except OSError as exc:
        raise H3BridgeError(f"生成履歴の設定ファイルを確認できません: {exc}") from exc
    if metadata_path.parent != output_root:
        raise H3BridgeError("生成履歴の設定ファイルがForge Neoの出力フォルダー外を参照しています。")
    try:
        metadata_stat = metadata_path.stat()
        if metadata_stat.st_size > H3_HISTORY_METADATA_MAX_BYTES:
            raise H3BridgeError("生成履歴の設定ファイルが大きすぎるため読み込めません。")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except H3BridgeError:
        raise
    except FileNotFoundError as exc:
        raise H3BridgeError("この生成履歴には復元用の設定ファイルがありません。") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise H3BridgeError(f"生成履歴の設定ファイルを読み込めません: {exc}") from exc

    if not isinstance(metadata, dict) or metadata.get("model") != "MiniMax H3":
        raise H3BridgeError("生成履歴の設定ファイルがMiniMax H3形式ではありません。")
    required = {
        "mode",
        "prompt",
        "aspect",
        "quality",
        "requested_seconds",
        "steps",
        "seed",
        "scheduler",
        "ref_image_size",
    }
    missing = sorted(required.difference(metadata))
    if missing:
        raise H3BridgeError("復元用の設定が不足しています: " + ", ".join(missing))
    for name in ("mode", "prompt", "aspect", "quality", "scheduler", "ref_image_size"):
        if not isinstance(metadata[name], str):
            raise H3BridgeError(f"復元用の設定 {name} の形式が不正です。")
    if (
        isinstance(metadata["requested_seconds"], bool)
        or isinstance(metadata["steps"], bool)
        or isinstance(metadata["seed"], bool)
    ):
        raise H3BridgeError("復元用の数値設定の形式が不正です。")

    orbit_record = metadata.get("orbit")
    if orbit_record is not None and not isinstance(orbit_record, dict):
        raise H3BridgeError("復元用のOrbit設定の形式が不正です。")
    if metadata["mode"] == MODE_ORBIT:
        if not isinstance(orbit_record, dict) or set(orbit_record) != {"strength", "model", "revision", "sha256"}:
            raise H3BridgeError("復元用のOrbit設定が不足しているか形式が不正です。")
        if (
            orbit_record["model"] != orbit_assets.MODEL_NAME
            or orbit_record["revision"] != orbit_assets.REVISION
            or orbit_record["sha256"] != orbit_assets.MODEL_SHA256
        ):
            raise H3BridgeError("履歴のOrbitモデルが現在の固定版と一致しません。")
    try:
        request = H3Request(
            mode=metadata["mode"],
            prompt=metadata["prompt"],
            aspect=metadata["aspect"],
            quality=metadata["quality"],
            duration_seconds=float(metadata["requested_seconds"]),
            steps=_integer_setting(metadata["steps"], "Steps"),
            seed=_integer_setting(metadata["seed"], "Seed"),
            scheduler=metadata["scheduler"],
            ref_image_size=metadata["ref_image_size"],
            acceleration=H3Acceleration.from_dict(metadata.get("acceleration")),
            control=fun_control.H3FunControl.from_dict(metadata.get("fun_control")),
            orbit_strength=(orbit_record or {}).get("strength", 1.0),
            preset=metadata.get("preset", "auto"),
            include_audio=metadata.get("include_audio", True),
            reuse_conditioning=metadata.get("reuse_conditioning", True),
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise H3BridgeError(f"復元用の数値設定が不正です: {exc}") from exc
    if request.mode not in MODES:
        raise H3BridgeError("復元用の生成モードが不正です。")
    validate_request(request, require_media=False)
    return request


def reference_guide_html(image_values: Any, video_values: Any, audio_values: Any) -> str:
    images = normalize_file_list(image_values)
    videos = normalize_file_list(video_values)
    audios = normalize_file_list(audio_values)
    total = len(images) + len(videos) + len(audios)
    issues: list[str] = []
    if len(images) > 9:
        issues.append("画像は9枚まで")
    if len(videos) > 3:
        issues.append("動画は3本まで")
    if len(audios) > 3:
        issues.append("単独音声は3本まで")
    if total > 12:
        issues.append("参照素材は合計12個まで")
    if (audios or videos) and not (images or videos):
        issues.append("音声だけでは生成できません")

    chips: list[str] = []
    for index, value in enumerate(images, 1):
        title = html.escape(Path(value).name, quote=True)
        chips.append(f'<code title="{title}">&lt;Picture {index}&gt;</code>')

    audio_index = 1
    total_timed_seconds = 0.0
    for video_index, value in enumerate(videos, 1):
        path = Path(value)
        has_audio = False
        try:
            path = _validate_media_path(value, "video")
            duration, has_audio, video_fps = _probe_media(path)
            total_timed_seconds += duration
            if not 2.0 <= duration <= 15.0:
                issues.append(f"{path.name}: 動画は2〜15秒")
            if video_fps is None or abs(video_fps - H3_FPS) > 0.05:
                shown_fps = "不明" if video_fps is None else f"{video_fps:.3f}"
                issues.append(f"{path.name}: 24fpsへ変換（現在 {shown_fps}fps）")
        except H3BridgeError as exc:
            issues.append(str(exc))
        title = html.escape(path.name, quote=True)
        if has_audio:
            chips.append(f'<code title="{title} · paired audio">&lt;Audio {audio_index}&gt;</code>')
            audio_index += 1
        chips.append(f'<code title="{title}">&lt;Video {video_index}&gt;</code>')

    for value in audios:
        path = Path(value)
        try:
            path = _validate_media_path(value, "audio")
            duration, _, _ = _probe_media(path)
            total_timed_seconds += duration
            if not 2.0 <= duration <= 15.0:
                issues.append(f"{path.name}: 音声は2〜15秒")
        except H3BridgeError as exc:
            issues.append(str(exc))
        title = html.escape(path.name, quote=True)
        chips.append(f'<code title="{title}">&lt;Audio {audio_index}&gt;</code>')
        audio_index += 1

    if total_timed_seconds > 15.0 + 1e-6:
        issues.append(f"動画＋音声は合計15秒まで（現在 {total_timed_seconds:.1f}秒）")

    tone = "error" if issues else "ready"
    issue_html = ""
    if issues:
        issue_html = '<span class="h3-reference-issue">' + html.escape(" / ".join(issues)) + "</span>"
    elif not chips:
        issue_html = "<span>素材を追加すると、実際の presentation 順でタグを表示します。</span>"
    else:
        issue_html = "<span>このタグをクリックせず、そのままPromptへ記述してください。</span>"
    chips_html = "".join(chips) or "<code>&lt;Picture 1&gt;</code><code>&lt;Video 1&gt;</code><code>&lt;Audio 1&gt;</code>"
    return (
        f'<div class="h3-reference-note" data-tone="{tone}" role="status" aria-live="polite">'
        f'<strong>画像 {len(images)}/9 · 動画 {len(videos)}/3 · 音声 {len(audios)}/3 · 合計 {total}/12</strong>'
        f"{chips_html}{issue_html}</div>"
    )


def cache_history_video(selected: str, items: Sequence[HistoryItem], output_directory: Path) -> str:
    selected_path = _resolve_history_selection(selected, items)
    if selected_path.parent == output_directory.resolve():
        return os.fspath(selected_path)
    source_key = hashlib.sha256(
        os.path.normcase(os.fspath(selected_path)).encode("utf-8")
    ).hexdigest()[:12]
    target = output_directory / f"Imported_{source_key}_{selected_path.name}"
    staged = target.with_name(f".{target.name}.{uuid.uuid4().hex}.part")
    try:
        output_directory.mkdir(parents=True, exist_ok=True)
        source_stat = selected_path.stat()
        refresh = target.is_symlink() or not target.exists()
        if not refresh:
            target_stat = target.stat()
            refresh = (
                target_stat.st_size != source_stat.st_size
                or target_stat.st_mtime_ns < source_stat.st_mtime_ns
            )
        if refresh:
            shutil.copy2(selected_path, staged)
            os.replace(staged, target)
    except OSError as exc:
        staged.unlink(missing_ok=True)
        raise H3BridgeError(f"履歴動画をプレイヤー用cacheへ準備できません: {exc}") from exc
    return os.fspath(target)


def readiness_html(
    readiness: RuntimeReadiness,
    expected_profile: str = RUNTIME_PROFILE_FAST,
) -> str:
    if expected_profile not in RUNTIME_PROFILES:
        expected_profile = RUNTIME_PROFILE_FAST
    selected_files = readiness.acceleration.model_files(MODEL_FILES)
    validation_error = None
    if readiness.connected:
        try:
            validate_readiness(readiness, expected_profile)
        except H3BridgeError as exc:
            validation_error = str(exc)
    connected_tone = "ready" if readiness.connected else "warn"
    connected_text = "ComfyUI 接続済み" if readiness.connected else "ComfyUI 未接続"
    files_ready = sum(1 for present in readiness.model_files.values() if present)
    total_files = len(readiness.model_files)
    server_files_ready = sum(1 for present in readiness.server_model_files.values() if present)
    server_files_total = len(selected_files)
    gpu = readiness.gpu_name or "GPU 未確認"
    if readiness.vram_gib:
        gpu += f" · {readiness.vram_gib:.0f} GiB"
    node_text = "H3 nodes OK" if readiness.connected and not readiness.missing_nodes else "H3 nodes 未確認"
    kitchen_version = readiness.package_versions.get("comfy-kitchen")
    attention_text = "Kitchen INT8" if readiness.ck_attention_available else "Attention 未確認"
    profile_matches = readiness.connected and readiness.runtime_profile == expected_profile
    runtime_text = {
        RUNTIME_PROFILE_FAST: "高速 · Async 2",
        RUNTIME_PROFILE_LOW_COMMIT: "コミット節約 · Pinned無効 · Async 2",
        RUNTIME_PROFILE_LOW_RAM: "省RAM · Async無効",
        RUNTIME_PROFILE_RAM: "RAM保持 · Pinned/Async無効",
    }.get(readiness.runtime_profile or "", "起動設定 未確認")
    core_text = (
        f"Core {readiness.core_revision[:8]}+"
        if readiness.h3_core_optimized and readiness.core_revision
        else "H3 core 未確認"
    )
    try:
        limits = list(_memory_limits(
            H3Request(mode=MODE_TEXT, prompt="ready-check", acceleration=readiness.acceleration), readiness, expected_profile,
        ))
    except (H3BridgeError, OSError, ValueError) as exc:
        limits = []
        validation_error = validation_error or str(exc)
    memory_label, memory_free_gib, recommended_required_gib = min(
        limits, key=lambda item: item[1] - item[2], default=("", None, 0.0),
    )
    memory_low = (
        readiness.connected
        and memory_free_gib is not None
        and memory_free_gib < recommended_required_gib
    )
    memory_hint = (
        "他のアプリを閉じるか、省RAM profileまたは動作確認設定を使ってください。"
        if expected_profile == RUNTIME_PROFILE_FAST
        else "他のアプリを閉じるか、動作確認設定を使ってください。"
    )
    missing_server_files = [
        name for name in selected_files if not readiness.server_model_files.get(name)
    ] if readiness.connected else []
    details = readiness.error or validation_error or (
        "不足ノード: " + ", ".join(readiness.missing_nodes)
        if readiness.missing_nodes
        else "接続先で未検出のmodel: " + ", ".join(missing_server_files)
        if missing_server_files
        else "Comfy Kitchen INT8 attentionを利用できません。runtimeを更新してください。"
        if readiness.connected and not readiness.ck_attention_available
        else f"H3 coreを {required_core_commit(readiness.acceleration)[:12]} 以降へ更新してください。"
        if readiness.connected and not readiness.h3_core_optimized
        else (
            "選択した起動profileと接続中の設定が一致しません。"
            "「選択設定で再起動」を押してください。"
        )
        if readiness.connected and not profile_matches
        else (
            f"{memory_label}が基本構成の目安（約 {recommended_required_gib:.1f} GiB）を下回っています。"
            "必要量は生成設定で変わります。"
            f"{memory_hint}"
        )
        if memory_low
        else "ローカルH3生成の準備ができています。"
    )
    root = os.fspath(readiness.runtime_root) if readiness.runtime_root else "runtime未検出"
    gpu_detail = readiness.gpu_name or "未確認"
    ram_detail = (
        f"空き {readiness.ram_free_gib:.1f} / 合計 {readiness.ram_total_gib:.1f} GiB"
        if readiness.ram_free_gib is not None and readiness.ram_total_gib is not None
        else "未確認"
    )
    if readiness.commit_free_gib is not None:
        ram_detail += f" · commit余力 {readiness.commit_free_gib:.1f} GiB"
    memory_badge = ""
    if memory_free_gib is not None:
        memory_badge = (
            f'<span data-tone="{"warn" if memory_low else "ready"}" '
            'data-mobile="primary" '
            f'title="{html.escape(ram_detail, quote=True)}">'
            f'<i></i>{memory_label} {memory_free_gib:.1f} GiB</span>'
        )
    profile_detail = RUNTIME_PROFILE_LABELS.get(readiness.runtime_profile or "", "未対応の起動設定")
    expected_detail = RUNTIME_PROFILE_LABELS[expected_profile]
    revision_detail = readiness.core_revision or "未確認"
    runtime_ready = (
        readiness.connected
        and files_ready == total_files
        and server_files_ready == server_files_total
        and not readiness.missing_nodes
        and readiness.ck_attention_available
        and readiness.h3_core_optimized
        and profile_matches
        and not memory_low
        and not validation_error
    )
    auto_start_pending = (
        not readiness.connected
        and readiness.connection_unavailable
        and readiness.runtime_root is not None
        and total_files > 0
        and files_ready == total_files
    )
    if runtime_ready:
        summary_title = "生成できます"
        summary_tone = "ready"
    elif auto_start_pending:
        summary_title = "生成時にH3を起動します"
        summary_tone = "idle"
    else:
        summary_title = "準備を確認してください"
        summary_tone = "error" if readiness.error else "warn"
    return (
        f'<div class="h3-runtime-card" data-tone="{summary_tone}" role="status" '
        'aria-live="polite" aria-atomic="true">'
        '<div class="h3-runtime-summary">'
        f'<span class="h3-runtime-primary" data-tone="{summary_tone}" data-mobile="primary">'
        f'<i aria-hidden="true"></i><strong>{html.escape(summary_title)}</strong></span>'
        f'<p>{html.escape("モデルは導入済みです。そのまま生成するか、実行環境の「接続 / 起動」を押してください。" if auto_start_pending else details)}</p>'
        '</div><details class="h3-runtime-details"><summary>詳細を開く</summary>'
        + (f'<p>{html.escape(details)}</p>' if auto_start_pending else '')
        +
        '<div class="h3-runtime-badges">'
        f'<span data-tone="{connected_tone}" data-mobile="primary"><i></i>{html.escape(connected_text)}</span>'
        f'<span title="{html.escape(gpu_detail, quote=True)}"><i></i>{html.escape(gpu)}</span>'
        f'<span data-tone="{"ready" if files_ready == total_files else "warn"}"><i></i>Files {files_ready}/{total_files}</span>'
        f'<span data-tone="{"ready" if server_files_ready == server_files_total else "warn"}"><i></i>Backend {server_files_ready}/{server_files_total}</span>'
        f'<span data-tone="{"ready" if readiness.connected and not readiness.missing_nodes else "warn"}"><i></i>{html.escape(node_text)}</span>'
        f'<span data-tone="{"ready" if readiness.ck_attention_available else "warn"}"><i></i>{html.escape(attention_text)}</span>'
        f'<span data-tone="{"ready" if readiness.h3_core_optimized else "warn"}" title="{html.escape(revision_detail, quote=True)}"><i></i>{html.escape(core_text)}</span>'
        f'<span data-tone="{"ready" if profile_matches else "warn"}" data-mobile="primary" title="{html.escape(profile_detail, quote=True)}"><i></i>{html.escape(runtime_text)}</span>'
        f"{memory_badge}"
        f'<span title="ComfyUI {html.escape(readiness.comfy_version or "不明", quote=True)} / comfy-kitchen {html.escape(kitchen_version or "不明", quote=True)}"><i></i>Comfy {html.escape(readiness.comfy_version or "不明")} · Kitchen {html.escape(kitchen_version or "不明")}</span>'
        '</div><dl>'
        f'<dt>GPU</dt><dd>{html.escape(gpu_detail)}</dd>'
        f'<dt>RAM</dt><dd>{html.escape(ram_detail)}</dd>'
        f'<dt>接続中profile</dt><dd>{html.escape(profile_detail)}</dd>'
        f'<dt>選択中profile</dt><dd>{html.escape(expected_detail)}</dd>'
        f'<dt>ComfyUI / Kitchen</dt><dd>{html.escape(readiness.comfy_version or "不明")} / {html.escape(kitchen_version or "不明")}</dd>'
        f'<dt>Core revision</dt><dd><code>{html.escape(revision_detail)}</code></dd>'
        f'<dt>Runtime</dt><dd><code title="{html.escape(root, quote=True)}">{html.escape(root)}</code></dd>'
        + "".join(
            f"<dt>{html.escape(name)}</dt><dd><code>{html.escape(filename)}</code></dd>"
            for name, (_, filename) in selected_files.items()
        )
        + '</dl></details>'
        "</div>"
    )


GENERATION_PRESETS: dict[str, tuple[str, float, int]] = {
    "quick": ("draft", 3.0, 8),
    "recommended": ("preview", 3.0, 8),
    "final": ("native", 3.0, 8),
}


def generation_preset_values(
    preset: str,
    aspect: str,
) -> tuple[str, float, int, str, str, str]:
    try:
        quality, duration, steps = GENERATION_PRESETS[preset]
    except KeyError as exc:
        raise H3BridgeError(f"未対応の生成プリセットです: {preset}") from exc
    scheduler = "simple"
    ref_image_size = "match"
    return (
        quality,
        duration,
        steps,
        scheduler,
        ref_image_size,
        settings_summary_html(
            aspect,
            quality,
            duration,
            steps,
            scheduler,
            ref_image_size,
        ),
    )


def relative_workload(aspect: str, quality: str, duration: float, steps: int, *, orbit: bool = False) -> float:
    width, height = dimensions_for(aspect, quality)
    frames = snap_h3_frames(duration, orbit=orbit)
    baseline = 864 * 480 * 124 * 20
    return (width * height * frames * int(steps)) / baseline


def settings_summary_html(
    aspect: str,
    quality: str,
    duration: float,
    steps: int,
    scheduler: str = "simple",
    ref_image_size: str = "match",
    *,
    orbit: bool = False,
) -> str:
    try:
        width, height = dimensions_for(aspect, quality)
        frames = snap_h3_frames(duration, orbit=orbit)
        effective = frames / H3_FPS
        workload = relative_workload(aspect, quality, duration, steps, orbit=orbit)
        official_preview = (
            quality == "preview"
            and frames == 124
            and int(steps) == 20
            and scheduler == "simple"
            and ref_image_size == "match"
        )
        tone = (
            "warn"
            if quality == "native" or scheduler != "simple" or ref_image_size == "max" or workload >= 2.0
            else "ready"
        )
        if orbit:
            note = "360°周回 · 同じ写真を両端に使用。推奨は768×768・73フレーム・28 Steps・強さ1.0。"
        elif ref_image_size == "max":
            note = "Reference Maxは非常に重い設定です。まずMatchで内容を確認してください。"
        elif scheduler != "simple":
            note = "実験的schedulerです。再現性重視ならsimpleへ戻してください。"
        elif quality == "native":
            note = "Native最終出力です。RTX 3090では生成時間とRAM使用量が大きく増えます。"
        elif workload >= 5.0:
            note = "非常に重い設定です。まず「標準」で構図と音を確認してください。"
        elif workload >= 2.0:
            note = "重い設定です。RTX 3090では生成時間が大きく伸びます。"
        elif workload < 0.75:
            note = "高速な動作確認向けです。解像度は低くなります。"
        elif quality.startswith("custom:"):
            note = "指定した幅・高さで生成します。32px刻み・各辺256〜2048px。"
        elif official_preview:
            note = "公式Fast Preview相当の標準設定です。"
        else:
            note = "H3の32pxキャンバスと17-frameグリッドへ整列済みです。"
        return (
            f'<div class="h3-settings-summary" data-tone="{tone}" role="status" aria-live="polite">'
            f"<strong>{width} × {height}</strong><span>{frames} frames · {effective:.2f} sec · {int(steps)} steps · 24fps{' 無音' if orbit else ''} · 相対負荷 {workload:.2f}×</span>"
            f"<small>{html.escape(note)} 相対負荷は所要時間の予測ではありません。</small></div>"
        )
    except (H3BridgeError, TypeError, ValueError, OverflowError) as exc:
        return f'<div class="h3-settings-summary" data-tone="error" role="alert">{html.escape(str(exc))}</div>'


def progress_html(stage: str, message: str, progress: float = 0.0, elapsed: float | None = None) -> str:
    try:
        progress = float(progress)
    except (TypeError, ValueError, OverflowError):
        progress = 0.0
    if not math.isfinite(progress):
        progress = 0.0
    progress = min(1.0, max(0.0, progress))
    percent = int(progress * 100)
    elapsed_text = ""
    if elapsed is not None:
        minutes, seconds = divmod(int(elapsed), 60)
        elapsed_text = f" · {minutes:02d}:{seconds:02d}"
    stage_labels = {
        "idle": "待機中",
        "validation": "入力修正待ち",
        "runtime": "接続確認中",
        "prepare": "準備中",
        "queued": "キュー待ち",
        "running": "生成中",
        "reconnecting": "再接続中",
        "complete": "完了",
        "cancelled": "停止済み",
        "error": "エラー",
        "active": "処理中",
    }
    stage_label = stage_labels.get(stage, stage)
    tone = "ready" if stage == "complete" else "error" if stage == "error" else "active"
    if stage == "running":
        progress_track = (
            '<div class="h3-progress-track" role="progressbar" aria-label="MiniMax H3 progress" '
            f'aria-valuetext="{html.escape(message, quote=True)}"><i></i></div>'
        )
    else:
        progress_track = (
            '<div class="h3-progress-track" role="progressbar" aria-label="MiniMax H3 progress" '
            f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{percent}">'
            f'<i style="width:{percent}%"></i></div>'
        )
    return (
        f'<div class="h3-progress" data-tone="{tone}" data-stage="{html.escape(stage, quote=True)}"'
        '>'
        '<div class="h3-progress-copy">'
        f'<strong>{html.escape(message)}</strong><span>{html.escape(stage_label)}{elapsed_text}</span></div>'
        f"{progress_track}</div>"
    )


def append_prompt_section(prompt: str, section: str) -> str:
    templates = {
        "camera": "Camera: ゆっくり安定したプッシュイン。自然な動きと明確な構図。",
        "dialogue": 'Dialogue: 「」を自然に発話。正確なリップシンク。',
        "sfx": "SFX: 空間が伝わる環境音と、動きに同期した細かな効果音。",
        "music": "Music: 編集の流れに寄り添い、最後にきれいに収束する控えめな劇伴。",
    }
    addition = templates.get(section)
    if addition is None:
        return prompt
    prompt = (prompt or "").rstrip()
    if addition in prompt:
        return prompt
    return f"{prompt}\n\n{addition}".lstrip()


def prompt_template(prompt: str) -> str:
    prompt = (prompt or "").strip()
    if any(marker in prompt for marker in ("Scene:", "Camera:", "Audio:")):
        return prompt
    scene = prompt or "主役、場所、画の質感、起こしたい動きを書いてください。"
    return (
        f"Scene: {scene}\n\n"
        "Shot plan:\n"
        "[0s-2s] 主役と場所を一目で伝える。\n"
        "[2s-4s] 連続性を保ちながら中心の動きを展開する。\n"
        "[4s-end] 意図のある最後の画で締める。\n\n"
        "Camera: 構図、レンズ感、カメラ移動、カットを書く。\n"
        "Audio: 台詞、環境音、効果音、音楽をショットと同じ時系列で書く。"
    )
