"""Lightweight built-in workflow capability checks for Aikimi diagnostics."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from modules.aikimi_diagnostics import (
    CheckState,
    DiagnosticCheck,
    DiagnosticPaths,
)

_SAFETENSORS_HEADER_LIMIT = 16 * 1024 * 1024
_SHA256 = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)


@dataclass(frozen=True)
class _FileContract:
    relative_path: str
    expected_bytes: int
    markers: tuple[str, ...] = ()


_KREA2_FILES = (
    _FileContract(
        "Stable-diffusion/krea2_turbo_int8_convrot.safetensors",
        13_492_686_496,
        ("blocks.0.attn.gate.weight_scale", "blocks.0.attn.gate.comfy_quant"),
    ),
    _FileContract(
        "text_encoder/qwen3vl_4b_fp8_scaled.safetensors",
        5_242_467_968,
        ("model.embed_tokens.weight", "model.visual.blocks.0.attn.qkv.weight"),
    ),
    _FileContract(
        "VAE/qwen_image_vae.safetensors",
        253_806_246,
        ("conv1.weight", "decoder.conv1.weight"),
    ),
)

_ANIMA38_FILES = (
    _FileContract(
        "Stable-diffusion/Anima-3.8B-v1.1-int8-convrot.safetensors",
        5_543_364_574,
        (
            "anima38_v11_main_attention_mlp_v1",
            "net.anima_v2_connector.semantic_resampler.query_tokens",
            "net.blocks.51.mlp.layer2.weight",
        ),
    ),
    _FileContract(
        "text_encoder/qwen35_4b.safetensors",
        4_779_016_600,
        ("embed_tokens.weight", "layers.31.input_layernorm.weight"),
    ),
    _FileContract("text_encoder/qwen_3_06b_base.safetensors", 1_192_135_096),
    _FileContract(
        "VAE/qwen_image_vae.safetensors",
        253_806_246,
        ("conv1.weight", "decoder.conv1.weight"),
    ),
)


def _safe_file_stat(path: Path) -> os.stat_result | None:
    try:
        return path.stat() if path.is_file() else None
    except OSError:
        return None


def _matches_file_contract(models_root: Path, contract: _FileContract) -> bool:
    """Check size and bounded safetensors markers without hashing model data."""

    path = models_root / contract.relative_path
    file_stat = _safe_file_stat(path)
    if file_stat is None or file_stat.st_size != contract.expected_bytes:
        return False
    if not contract.markers:
        return True
    try:
        with path.open("rb") as stream:
            header_size_raw = stream.read(8)
            if len(header_size_raw) != 8:
                return False
            header_size = int.from_bytes(header_size_raw, "little", signed=False)
            if not 2 <= header_size <= _SAFETENSORS_HEADER_LIMIT:
                return False
            header_raw = stream.read(header_size)
        if len(header_raw) != header_size:
            return False
        header_text = header_raw.decode("utf-8")
        if not isinstance(json.loads(header_text), dict):
            return False
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return False
    return all(marker in header_text for marker in contract.markers)


def _valid_sha256_sidecar(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size > 1024:
            return False
        token = path.read_text(encoding="utf-8-sig").strip().split()[0]
    except (OSError, UnicodeError, IndexError):
        return False
    return bool(_SHA256.fullmatch(token))


def _alternative_krea2_present(models_root: Path) -> bool:
    directory = models_root / "Stable-diffusion"
    try:
        return any(
            item.is_file()
            and item.suffix.casefold() == ".safetensors"
            and "krea2" in item.name.casefold()
            and item.stat().st_size > 1024 * 1024
            for item in directory.iterdir()
        )
    except OSError:
        return False


def _krea2_check(paths: DiagnosticPaths) -> DiagnosticCheck:
    verified = sum(_matches_file_contract(paths.models_root, contract) for contract in _KREA2_FILES)
    if verified == len(_KREA2_FILES):
        return DiagnosticCheck(
            "krea2",
            "Krea2",
            CheckState.READY,
            "Pinned Krea2 model, text encoder, and VAE files were detected.",
            "Use the model installer verify command before a release to recompute full hashes.",
            available=True,
        )
    if _alternative_krea2_present(paths.models_root):
        return DiagnosticCheck(
            "krea2",
            "Krea2",
            CheckState.WARNING,
            f"A Krea2 checkpoint was detected, but {verified}/{len(_KREA2_FILES)} pinned support files matched.",
            "Run download_krea2_int8_convrot_models.bat to install and verify the supported file set.",
            available=True,
        )
    return DiagnosticCheck(
        "krea2",
        "Krea2",
        CheckState.BLOCKED,
        "The supported Krea2 model set was not detected.",
        "Run download_krea2_int8_convrot_models.bat, review the model license, and retry the check.",
        available=False,
    )


def _anima38_check(paths: DiagnosticPaths) -> DiagnosticCheck:
    verified = sum(_matches_file_contract(paths.models_root, contract) for contract in _ANIMA38_FILES)
    checkpoint = paths.models_root / _ANIMA38_FILES[0].relative_path
    sidecar_valid = _valid_sha256_sidecar(Path(f"{checkpoint}.sha256"))
    if verified == len(_ANIMA38_FILES) and sidecar_valid:
        return DiagnosticCheck(
            "anima38",
            "Anima 3.8B",
            CheckState.READY,
            "The v1.1 52-block bundle, Semantic Connector v2, Qwen encoders, VAE, and integrity record were detected.",
            "No action is required. Re-run installer verification after moving model files.",
            available=True,
        )
    if verified:
        return DiagnosticCheck(
            "anima38",
            "Anima 3.8B",
            CheckState.WARNING,
            f"Anima support is partially installed ({verified}/{len(_ANIMA38_FILES)} files; integrity record {'present' if sidecar_valid else 'missing'}).",
            "Run download_anima38_v11_int8_convrot_models.bat to verify or repair the supported file set.",
            available=False,
        )
    return DiagnosticCheck(
        "anima38",
        "Anima 3.8B",
        CheckState.BLOCKED,
        "The supported Anima 3.8B model set was not detected.",
        "Run download_anima38_v11_int8_convrot_models.bat and review all upstream model licenses.",
        available=False,
    )


def _implementation_check(
    paths: DiagnosticPaths,
    *,
    check_id: str,
    label: str,
    relative_files: Sequence[str],
    summary: str,
    missing_action: str,
) -> DiagnosticCheck:
    present = all((paths.root / relative).is_file() for relative in relative_files)
    if not present:
        return DiagnosticCheck(
            check_id,
            label,
            CheckState.BLOCKED,
            f"{label} implementation files are missing.",
            missing_action,
            available=False,
        )
    return DiagnosticCheck(
        check_id,
        label,
        CheckState.READY,
        summary,
        "No action is required.",
        available=True,
    )


def _h3_selected_model_status(runtime) -> bool:
    """Report file presence for either explicitly selected H3 mode."""
    from modules_forge import local_assets
    from modules_forge.minimax_h3_acceleration import H3Acceleration
    from modules_forge.minimax_h3_bridge import model_file_status

    for mode, engine in (("FL2VA", "h3_fl2va"), ("Ref2VA", "h3_ref2va")):
        try:
            selected = local_assets.selection(engine).get("checkpoint", "")
            for profile in (("hybrid_w4",) if selected else ("hybrid_w4", "official_int8")):
                option = H3Acceleration(model_variant=profile, checkpoint=selected or "", checkpoint_mode=mode)
                files = model_file_status(runtime, acceleration=option)
                if all(files.get(name) for name in option.required_files(mode)):
                    return True
        except (OSError, ValueError, TypeError):
            continue
    return False


def _minimax_h3_check(paths: DiagnosticPaths) -> DiagnosticCheck:
    implementation = (paths.root / "modules_forge/minimax_h3_bridge.py").is_file() and (
        paths.root / "extensions-builtin/minimax-h3-studio/scripts/minimax_h3_studio.py"
    ).is_file()
    if not implementation:
        return DiagnosticCheck(
            "minimax_h3",
            "MiniMax H3",
            CheckState.BLOCKED,
            "MiniMax H3 Studio implementation files are missing.",
            "Restore the built-in MiniMax H3 Studio files.",
            available=False,
        )
    try:
        from modules_forge.minimax_h3_runtime import candidate_runtime_root, installed_runtime_root

        runtime = installed_runtime_root(paths.root)
        if runtime != candidate_runtime_root(paths.root):
            runtime = None
        ready = runtime is not None and _h3_selected_model_status(runtime)
    except Exception:
        runtime = None
        ready = False
    if runtime is None:
        return DiagnosticCheck(
            "minimax_h3",
            "MiniMax H3",
            CheckState.WARNING,
            "H3 Studio is installed, but a compatible local ComfyUI runtime was not detected.",
            "Open H3 Studio and prepare the managed runtime and models.",
            available=False,
        )
    if not ready:
        return DiagnosticCheck(
            "minimax_h3",
            "MiniMax H3",
            CheckState.WARNING,
            "A local ComfyUI runtime was detected, but neither selected H3 mode has all required files.",
            "Install the missing H3 files, then run the Studio status check.",
            available=False,
        )
    return DiagnosticCheck(
        "minimax_h3",
        "MiniMax H3",
        CheckState.WARNING,
        "A local ComfyUI runtime and the files for at least one selected H3 mode were detected; no live backend request was sent.",
        "Open H3 Studio and run its status check before generation.",
        available=True,
    )


def _qwen_image21_check(paths: DiagnosticPaths) -> DiagnosticCheck:
    try:
        from modules_forge.qwen_image21.core import installed_precision

        if installed_precision(paths.models_root / "Qwen-Image-2.1") is None:
            raise ValueError("No installed Qwen Image 2.1 model.")
    except Exception:
        return DiagnosticCheck(
            "qwen_image21",
            "Qwen Image 2.1",
            CheckState.BLOCKED,
            "The pinned Qwen Image 2.1 runtime or model files are unavailable.",
            "Run aikimi-qwen-image21-setup.bat, then open Qwen Image 2.1 Studio.",
            available=False,
        )
    return DiagnosticCheck(
        "qwen_image21",
        "Qwen Image 2.1",
        CheckState.READY,
        "The pinned Qwen Image 2.1 setup is registered. No generation was run.",
        "Open Qwen Image 2.1 Studio to check status and generate.",
        available=True,
    )


def h3_image_files(paths: DiagnosticPaths) -> tuple[bool, bool, bool]:
    ph3_ready = official_ready = upsampler_ready = False
    try:
        from modules_forge import local_assets, p_h3_image
        from modules_forge.minimax_h3_runtime import candidate_runtime_root, installed_runtime_root, model_root

        runtime = installed_runtime_root(paths.root)
        if runtime is not None:
            if (paths.root / "modules_forge/p_h3_image.py").is_file() and runtime.resolve() == candidate_runtime_root(paths.root).resolve():
                models = model_root(runtime)
                official_ready = all((models / folder / name).is_file() for folder, name in (
                    ("diffusion_models", p_h3_image.OFFICIAL_MODEL),
                    ("text_encoders", p_h3_image.OFFICIAL_TEXT_ENCODER),
                    ("vae", p_h3_image.OFFICIAL_VAE),
                ))
                selected = local_assets.selection("p-h3-image").get("checkpoint", "")
                checkpoint = Path(selected) if selected else models / "diffusion_models" / p_h3_image.MODEL
                ph3_ready = (
                    checkpoint.is_absolute() and checkpoint.suffix.casefold() == ".safetensors" and checkpoint.is_file()
                    and (models / "text_encoders" / p_h3_image.TEXT_ENCODER).is_file()
                    and (models / "vae" / p_h3_image.VAE).is_file()
                )
                upsampler_ready = (models / "text_encoders" / p_h3_image.UPSAMPLER).is_file()
    except (OSError, ValueError, TypeError, ImportError):
        pass

    return ph3_ready, official_ready, upsampler_ready


def _minimax_h3_image_check(paths: DiagnosticPaths) -> DiagnosticCheck:
    implementation = all((paths.root / name).is_file() for name in (
        "modules_forge/p_h3_image.py",
        "extensions-builtin/minimax-h3-studio/scripts/minimax_h3_image_studio.py",
    ))
    if not implementation:
        return DiagnosticCheck(
            "minimax_h3_image", "MiniMax H3 Image", CheckState.BLOCKED,
            "H3 Imageの画面または実行部品が見つかりません。", "H3 Imageの組み込みファイルを復元してください。", available=False,
        )

    ph3_ready, official_ready, upsampler_ready = h3_image_files(paths)
    summary = f"P-H3: {'必要ファイルあり' if ph3_ready else '未確認'} / MiniMax-H3-Image: {'必要ファイルあり' if official_ready else '未確認'}。"
    if ph3_ready and not upsampler_ready:
        summary += "プロンプト補助はオフで使用できます。"
    action = "ファイルの存在による簡易確認です。生成時にモデルと実行環境を確認します。" if ph3_ready or official_ready else "H3 Imageの使いたい方式で実行環境とモデルを準備してください。"
    return DiagnosticCheck("minimax_h3_image", "MiniMax H3 Image", CheckState.WARNING, summary, action,
                           available=ph3_ready or official_ready)


def feature_check(feature: str, paths: DiagnosticPaths) -> DiagnosticCheck | None:
    if feature in _IMPLEMENTATIONS:
        label, files = _IMPLEMENTATIONS[feature]
        return _implementation_check(paths, check_id=feature, label=label, relative_files=files,
                                     summary=f"{label} is installed.", missing_action=f"Restore the built-in {label} files.")
    if feature in {"ming_image", "moss_image", "flux3", "clef"}:
        return _studio_files(feature, paths)
    check = _CHECKS.get(feature)
    return check(paths) if check else None


def _irodori_check(paths: DiagnosticPaths) -> DiagnosticCheck:
    from modules_forge.irodori.checkpoints import inventory
    from modules_forge.irodori.core import ready

    runtime, models = paths.root / "repositories/irodori", paths.models_root / "Irodori-TTS"
    available = ready(runtime, models, checkpoint="official") or any(
        ready(runtime, models, checkpoint=name) for _, name in inventory(models) if name != "official"
    )
    return DiagnosticCheck(
        "irodori",
        "Irodori TTS",
        CheckState.READY if available else CheckState.BLOCKED,
        "実行環境とモデルを確認しました。" if available else "実行環境またはモデルが不足しています。",
        "" if available else "aikimi-irodori-setup.batで準備してください。",
        available=available,
    )


def _yue2_check(paths: DiagnosticPaths) -> DiagnosticCheck:
    from modules_forge.yue2_studio.core import runtime_manifest

    runtime = paths.root / "extensions-builtin/yue2-studio/runtime"
    for engine, fields in (("official", ("python", "model", "vae")), ("cpp", ("binary", "models"))):
        try:
            entry = runtime_manifest(runtime, engine)
            if all(isinstance(entry.get(name), str) and Path(entry[name]).exists() for name in fields):
                return DiagnosticCheck(
                    "yue2", "YuE2 Music", CheckState.READY, "YuE2の実行環境とモデルを確認しました。", available=True
                )
        except (OSError, ValueError):
            pass
    return DiagnosticCheck(
        "yue2",
        "YuE2 Music",
        CheckState.BLOCKED,
        "YuE2の実行環境またはモデルが不足しています。",
        "aikimi-yue2-setup.batで準備してください。",
        available=False,
    )


_CHECKS = {"krea2": _krea2_check, "anima38": _anima38_check, "qwen_image21": _qwen_image21_check,
           "minimax_h3_image": _minimax_h3_image_check, "minimax_h3": _minimax_h3_check,
           "irodori": _irodori_check, "yue2": _yue2_check}
_IMPLEMENTATIONS = {
    "forge_canvas": ("Forge Canvas", ("modules_forge/forge_canvas/canvas.py", "modules_forge/forge_canvas/canvas.js")),
    "hyperweave": ("HyperWeave", ("extensions-builtin/hyperweave/hyperweave/engine.py", "extensions-builtin/hyperweave/scripts/hyperweave.py")),
    "gallery": ("ギャラリー", ("modules_forge/aikimi_gallery.py", "extensions-builtin/aikimi-gallery/scripts/aikimi_gallery_studio.py")),
}
FEATURES = (*_CHECKS, "flux3", "ming_image", "moss_image", "clef", *_IMPLEMENTATIONS)


def _studio_files(feature, paths):
    from modules_forge.clef.bundle import bundle_manifest
    from modules_forge.clef.core import PROFILES, ClefError
    from modules_forge.flux3_klein import core as flux
    from modules_forge.ming_image import core as ming
    from modules_forge.moss_image import core as moss

    label, directory = {"ming_image": ("Ming Image", "Ming-Image"), "flux3": ("FLUX 3", "Flux-3-Klein"), "moss_image": ("MOSS Image", "MOSS-Image"),
                        "clef": ("Clef", "Clef")}[feature]
    root = paths.models_root / directory
    available = False
    if root.is_dir():
        if feature == "clef":
            for profile in PROFILES:
                try:
                    bundle_manifest(root, profile)
                    available = True
                    break
                except ClefError:
                    continue
        elif feature == "ming_image":
            available = ming.python_path(root).is_file() and any(
                all((root / item["path"]).is_file() for item in ming.model_specs({"profile": profile}))
                for profile, spec in ming.manifest()["profiles"].items() if spec["status"] == "published")
        elif feature == "flux3":
            available = flux.python_path(root).is_file() and any(
                all((root / spec["path"]).is_file() for key, spec in flux.model_specs({"model": mode, "precision": precision}).items()
                    if key not in {"pup", "pup_prompts"})
                for mode in ("distilled", "base") for precision in ("int8", "bf16", "nvfp4"))
        else:
            available = moss.python_path(root).is_file() and any(
                all((root / spec["path"]).is_file() for spec in moss.model_specs({"precision": precision, "text_precision": text}))
                for precision in ("int8", "bf16") for text in ("int8", "bf16", "w4a8"))
    return DiagnosticCheck(feature, label, CheckState.WARNING if available else CheckState.BLOCKED,
                           "標準モデルのファイルを確認しました。" if available else "標準モデルの準備を確認できません。",
                           "セットアップでモデルと実行環境を確認できます。", available=available)


def feature_checks(paths: DiagnosticPaths) -> tuple[DiagnosticCheck, ...]:
    return tuple(feature_check(feature, paths) for feature in FEATURES)
