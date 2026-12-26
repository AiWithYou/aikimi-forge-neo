"""Pinned H3 video and image setup, without downloading any weights."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from modules_forge import minimax_h3_bridge as bridge
from modules_forge import minimax_h3_runtime as runtime
from modules_forge import p_h3_image
from tools import setup_minimax_h3 as setup
from tools import setup_minimax_h3_image, setup_p_h3_image

CORE = "9d14e3326bcb3e7ada2afbd12ec6d19cd92c9935"
ACC = "9ced63c0434fd7acb5f5c2f359185148824c9907"
PACK = "ComfyUI-MiniMaxH3-Accelerator"
DEFAULT = (
    ("diffusion_models/minimax_h3_hybrid_fl2va_ref2va_b25-49_w4a8_mixed.safetensors", 12_540_858_008,
     "d55f674bbcdab8ec32fd64ab9dbbfa181cfb68d3df0a5cbfcd287186c590a636",
     "binglingzhimeng/minimax_h3_hybrid_fl2va_ref2va_b25-49_w4a8_mixed", "7d227227e1b452384d52183c4659721f0cc8d019",
     "minimax_h3_hybrid_fl2va_ref2va_b25-49_w4a8_mixed.safetensors"),
    ("text_encoders/qwen3vl_32b_minimax_h3_w4a8_g16.safetensors", 16_475_469_894,
     "ce26ca9b32257b1a9ef457dc6ac583aa6eaae37135b2b2d8f8059a1232abba2f",
     "ansteinhuynh/MiniMax-H3-TextEncoder-ComfyUI-Quants", "a9041800be2b9fd4c5469ef70c307836f8695b34",
     "qwen3vl_32b_minimax_h3_w4a8_g16.safetensors"),
    ("vae/minimax_h3_lightvae_lite_vae_int8_convrot.safetensors", 1_036_943_392,
     "d9bde765b71ac35ee6531a32546c7ad2d50b89e5a812e1b0962b20add1ee6867",
     "Kijai/MiniMax-H3-experimental", "43680538b2fc75274b1852b41b1e9cc7956b5dfb",
     "minimax_h3_lightvae_lite_vae_int8_convrot.safetensors"),
    ("vae/minimax_h3_sol_vae_int8_convrot.safetensors", 1_988_306_504,
     "a742069ba173bc3aba64cf8d8289d073e0818f2753f2fc2768f0342645089682",
     "Comfy-Org/MiniMax-H3", "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e",
     "vae/minimax_h3_sol_vae_int8_convrot.safetensors"),
    ("vae/minimax_h3_audio_vae_fp32.safetensors", 605_254_808,
     "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
     "Comfy-Org/MiniMax-H3", "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e",
     "vae/minimax_h3_audio_vae_fp32.safetensors"),
    ("loras/minimax_h3_fl2v_turbo_8step_v1.2_768p_pruned_avg_rank_24_bf16.safetensors", 335_604_966,
     "77f19effc5f42df09431a3041daf326a53fa5850ea8407d82f1c235933d394fb",
     "Kijai/MiniMax-H3_comfy", "01187b7590c2b2d9a4317ad35570604b7f3e8267",
     "loras/minimax_h3_fl2v_turbo_8step_v1.2_768p_pruned_avg_rank_24_bf16.safetensors"),
    ("loras/minimax_h3_ref2v_turbo_fusion_8step_v1.0_lite_r32_pruned_comfyui.safetensors", 818_925_468,
     "425d1c1c105effdb04c360a235710d36e6cf0680b51d40c132d48f8ad422ef72",
     "lightx2v/Minimax-H3-Turbo-Fusion", "660ce29d8082a504bc14bf6b7299e60441c05633",
     "pruned/minimax_h3_ref2v_turbo_fusion_8step_v1.0_lite_r32_pruned_comfyui.safetensors"),
)


def test_exact_default_model_set_and_pinned_sources():
    profile = setup.model_profile()
    assert sum(a.size for a in profile.artifacts) == 33_801_363_040
    assert len(profile.artifacts) == len(DEFAULT)
    actual = {a.relative_path: a for a in profile.artifacts}
    for path, size, sha, repo, revision, source in DEFAULT:
        item = actual[path]
        assert (item.size, item.sha256) == (size, sha)
        assert item.url == f"https://huggingface.co/{repo}/resolve/{revision}/{source}"
        assert "MiniMaxAI/MiniMax-H3" in item.license_url
    data = json.dumps(setup.manifest())
    assert "Apache-2.0" in data and "MiniMax H3 Community License" in data


def test_official_int8_replaces_only_the_dit_and_is_never_mandatory(tmp_path):
    profile = setup.model_profile("official_int8")
    names = {a.relative_path for a in profile.artifacts}
    assert names == {row[0] for row in DEFAULT[1:]} | {
        "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    }
    assert setup.plan(tmp_path)["model_download_bytes"] == 33_801_363_040
    with pytest.raises(ValueError):
        setup.model_profile("../custom")
    with (
        patch.object(sys, "argv", ["setup", "--model-profile", "official_int8", "--dry-run"]),
        patch.object(setup, "emit") as emit,
    ):
        assert setup.main() == 0
    assert json.loads(emit.call_args.args[0])["model_download_bytes"] <= sum(a.size for a in profile.artifacts)


def test_core_pack_kitchen_and_image_contracts():
    assert setup.manifest()["comfy_revision"] == CORE
    assert runtime.RUNTIME_DIRECTORY == Path("repositories/minimax-h3-9d14e332/ComfyUI")
    assert runtime.PREVIOUS_RUNTIME_DIRECTORY == Path("repositories/minimax-h3-989d93d0/ComfyUI")
    assert runtime.PREVIOUS_FINGERPRINT == "f9926c03b2b35badcaf61318be90247f58f6594b117377039cd6416d0f2678ec"
    assert setup.manifest()["accelerator"]["revision"] == ACC
    for file in (setup.LOCK_PATH, setup.LOCK_PATH.with_suffix(".in")):
        text = file.read_text("utf-8")
        for spec in ["comfy-kitchen==0.2.45", "comfy-aimdo==0.6.2", "comfyui-frontend-package==1.62.3"]:
            assert spec in text
    assert "av==19.0.1 " not in setup.LOCK_PATH.read_text()
    assert "ec8a5524cafee047243c5a4d4c61d3c66a5407f29247ced3af9d1df2cc6a29fb" in setup.LOCK_PATH.read_text()
    assert setup_p_h3_image.RuntimeInstaller is setup.RuntimeInstaller
    image = {Path(x.relative_path).name for x in setup_minimax_h3_image.model_profile().artifacts}
    assert p_h3_image.OFFICIAL_TEXT_ENCODER in image
    assert bridge.H3_TEXT_ENCODER not in image


def test_accelerator_whitelist_is_exact():
    args = bridge._runtime_command(Path("python"), 8189)[1:]
    assert "--disable-all-custom-nodes" in args and "--disable-api-nodes" in args
    assert bridge.custom_node_whitelist(args).count(PACK) == 1
    assert bridge.runtime_profile_from_args(args) == "fast"
    assert bridge.runtime_profile_from_args([*args, "OtherNodes"]) is None


def test_accelerator_identity_checked_before_use_and_drift_is_fatal(tmp_path):
    pack = tmp_path / "custom_nodes" / PACK
    pack.mkdir(parents=True)
    (pack / ".git").mkdir()
    (pack / "__init__.py").write_text("fixture")
    with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "bad", "")):
        with pytest.raises(ValueError, match="Accelerator"):
            runtime.require_accelerator(tmp_path)
    with patch.object(subprocess, "run", side_effect=[
        subprocess.CompletedProcess([], 0, ACC, ""),
        subprocess.CompletedProcess([], 0, " M __init__.py", ""),
    ]):
        with pytest.raises(ValueError, match="Accelerator"):
            runtime.require_accelerator(tmp_path)


def test_installer_runs_accelerator_before_finishing(tmp_path):
    installer = setup.RuntimeInstaller(tmp_path)
    with patch.object(installer, "install_accelerator", side_effect=ValueError("stop at pack")):
        with pytest.raises(ValueError, match="stop at pack"):
            installer.install_nodes()


def test_unavailable_optional_clipcache_does_not_block_shared_runtime(tmp_path):
    installer = setup.RuntimeInstaller(tmp_path)
    with (
        patch.object(installer, "install_accelerator"),
        patch("modules_forge.minimax_h3_conditioning.install_conditioning") as cache,
        patch("modules_forge.minimax_h3_negpip.install_bundled_negpip"),
        patch("modules_forge.minimax_h3_negpip_cache.install"),
        patch("tools.install_minimax_h3_hybrid.install"),
        patch("tools.install_minimax_h3_clipcache.install", side_effect=OSError("HTTP 404")),
    ):
        installer.install_nodes()
        cache.assert_called_once_with(installer.runtime)


def test_hybrid_runtime_rejects_an_outdated_kitchen_even_with_int8_attention(tmp_path):
    args = bridge._runtime_command(Path("python"), 8189)[1:]
    ready = bridge.RuntimeReadiness(
        tmp_path, bridge.H3_SERVER_URL, connected=True, h3_core_optimized=True, ck_attention_available=True,
        runtime_args=tuple(args), package_versions={"comfy-kitchen": "0.2.44"}, runtime_profile="fast",
        model_files=dict.fromkeys(bridge.MODEL_FILES, True), server_model_files=dict.fromkeys(bridge.MODEL_FILES, True),
    )
    with pytest.raises(bridge.H3BridgeError, match="0.2.45"):
        bridge.validate_readiness(ready)


def test_managed_runtime_rejects_different_comfy_revision(tmp_path):
    root = runtime.candidate_runtime_root(tmp_path)
    with (
        patch.object(runtime, "candidate_runtime_root", return_value=root),
        patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "a" * 40, "")),
    ):
        with pytest.raises(ValueError, match="ComfyUI"):
            runtime.require_managed_revision(root)


def test_official_int8_alone_is_detected_by_diagnostics(tmp_path):
    from modules import aikimi_capabilities as capabilities

    def files(root, acceleration):
        return dict.fromkeys(bridge.MODEL_FILES, acceleration.model_variant == "official_int8")

    with (
        patch("modules_forge.local_assets.selection", return_value={}),
        patch.object(bridge, "model_file_status", side_effect=files),
    ):
        assert capabilities._h3_selected_model_status(tmp_path)


def test_previous_runtime_cannot_report_new_video_stack_ready(tmp_path):
    from modules import aikimi_capabilities as capabilities
    from modules.aikimi_diagnostics import DiagnosticPaths
    from modules_forge import minimax_h3_setup_ui as ui

    for relpath in ("modules_forge/minimax_h3_bridge.py", "extensions-builtin/minimax-h3-studio/scripts/minimax_h3_studio.py"):
        file = tmp_path / relpath
        file.parent.mkdir(parents=True)
        file.touch()
    paths = DiagnosticPaths(root=tmp_path, models_root=tmp_path / "models", output_root=tmp_path / "outputs")
    previous = tmp_path / runtime.PREVIOUS_RUNTIME_DIRECTORY
    with (
        patch.object(runtime, "installed_runtime_root", return_value=previous),
        patch.object(ui, "installed_runtime_root", return_value=previous),
        patch.object(ui, "model_file_status", return_value={"shared": True}),
        patch.object(capabilities, "_h3_selected_model_status", return_value=True),
    ):
        assert not capabilities._minimax_h3_check(paths).available
        assert ui.initial_setup_state(tmp_path)[1] != "準備済み"
