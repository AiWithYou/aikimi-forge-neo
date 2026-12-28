"""Pinned H3 video and image setup, without downloading any weights."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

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


@pytest.fixture
def running_h3(tmp_path, monkeypatch):
    """Run the real bridge, including its per-node request loop, against a fake listener."""
    root = tmp_path.resolve()
    (root / "main.py").touch()
    pack = root / "custom_nodes" / PACK
    (pack / ".git").mkdir(parents=True)
    (pack / "__init__.py").touch()
    for directory, filename in bridge.MODEL_FILES.values():
        path = root / "models" / directory / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    state = SimpleNamespace(root=root, url=bridge.H3_SERVER_URL, paths=[], git=[], commit=64.0, created=1.0)
    state.listener = SimpleNamespace(
        pid=123, create_time=lambda: state.created, cwd=lambda: str(root), cmdline=lambda: ["python", "main.py"],
    )
    state.system = {
        "comfyui_version": "0.45.0", "argv": bridge._runtime_command(Path("python"), 8189)[1:],
        "ram_free": 12 * 1024**3, "ram_total": 64 * 1024**3,
        "comfy_package_versions": [{"name": "comfy-kitchen", "installed": "0.2.45"},
                                   {"name": "comfy-aimdo", "installed": "0.6.2"}],
    }
    state.schemas = {
        "ModelAttentionBackend": {"input": {"required": {"attention": [["comfy kitchen attention"]]}}},
    }
    for kind, key, folder in (("UNETLoader", "unet_name", "diffusion_models"), ("CLIPLoader", "clip_name", "text_encoders"),
                              ("VAELoader", "vae_name", "vae"), ("LoraLoaderModelOnly", "lora_name", "loras")):
        names = [name for directory, name in bridge.MODEL_FILES.values() if directory == folder]
        state.schemas[kind] = {"input": {"required": {key: [names]}}}

    def git(command, *, cwd, **kwargs):
        assert command[0] == "git"
        state.git.append(command)
        stdout = (ACC if cwd == pack else CORE) if "rev-parse" in command else ""
        return subprocess.CompletedProcess(command, 0, stdout, "")

    def request(_client, path, payload=None, timeout=None):
        state.paths.append(path)
        if path == "/system_stats":
            if getattr(state, "fail_stats", False):
                state.fail_stats = False
                raise bridge.H3BridgeError("temporarily offline")
            return {"system": state.system}
        if path.startswith("/object_info/"):
            kind = path.rsplit("/", 1)[1]
            return {kind: state.schemas.get(kind, {})}
        if path == "/prompt":
            return {"prompt_id": payload["prompt_id"]}
        if path.startswith("/api/jobs/"):
            return {"status": "cancelled"}
        raise AssertionError(path)

    monkeypatch.setattr(bridge, "_READINESS_CACHE", None)
    monkeypatch.setattr(bridge, "_loopback_server_process", Mock(return_value=state.listener))
    monkeypatch.setattr("psutil.Process", lambda pid: state.listener)
    monkeypatch.setattr(bridge, "_local_commit_free_gib", lambda: state.commit)
    monkeypatch.setattr(bridge.ComfyH3Client, "_request_json", request)
    monkeypatch.setattr(bridge.union2_vae, "preferred_python", lambda root: Path("python"))
    candidate = runtime.candidate_runtime_root
    monkeypatch.setattr(runtime, "candidate_runtime_root", lambda repository=None: root if repository is None else candidate(repository))
    monkeypatch.setattr("modules_forge.minimax_h3_conditioning.install_conditioning", Mock())
    monkeypatch.setattr(subprocess, "run", git)
    monkeypatch.setattr(bridge, "pending_jobs", Mock())
    monkeypatch.setattr(bridge, "release_forge_vram", Mock())
    monkeypatch.setattr("modules_forge.gpu_residency.register", Mock())
    return state


def test_repeated_video_jobs_do_not_repeat_git_or_object_info(running_h3):
    state = running_h3
    request = bridge.H3Request("text", "waves", reuse_conditioning=False)
    for job in range(2):
        with pytest.raises(bridge.H3GenerationCancelled):
            list(bridge.run_generation(
                request, state.root, state.url, state.root, state.root, runtime_profile="fast", capture_handoff=False,
            ))
        assert len(state.git) == 7
        assert sorted(p for p in state.paths if p.startswith("/object_info/")) == sorted(
            f"/object_info/{kind}" for kind in bridge.REQUIRED_NODE_TYPES
        )
        assert state.paths.count("/system_stats") == 2 * (job + 1)
        assert bridge._loopback_server_process.call_count == 2 * (job + 1)
        assert state.paths.count("/prompt") == job + 1


@pytest.mark.parametrize("official", [False, True])
def test_image_jobs_validate_once_and_only_fetch_image_schemas(running_h3, monkeypatch, official):
    from modules_forge import local_assets, studio_checkpoints

    state = running_h3
    request = p_h3_image.PH3Request("waves", official=official, use_upsampler=False)
    graph = p_h3_image.build_workflow(request, {"images": []}, 42)
    monkeypatch.setattr(local_assets, "HASH_CACHE", state.root / "hashes.json")
    monkeypatch.setattr(p_h3_image, "compatible_checkpoint", lambda _: True)
    for kind, field, folder, key in (("UNETLoader", "unet_name", "diffusion_models", "model"),
                                     ("CLIPLoader", "clip_name", "text_encoders", "text_encoder"),
                                     ("VAELoader", "vae_name", "vae", "vae")):
        filename = request.model_names[key]
        (state.root / "models" / folder / filename).write_bytes(b"test")
        state.schemas[kind]["input"]["required"][field][0].append(filename)
    if not official:
        checkpoint = str(state.root / "models/diffusion_models" / request.model_names["model"])
        config = studio_checkpoints.write_comfy_config(state.root, checkpoint)
        state.system["argv"].extend(["--extra-model-paths-config", str(config)])
    state.schemas[graph["condition"]["class_type"]] = {"input": {"required": graph["condition"]["inputs"]}}
    with (
        patch.object(p_h3_image, "ensure_runtime", wraps=p_h3_image.ensure_runtime) as ensure,
        patch.object(p_h3_image, "check_nodes", wraps=p_h3_image.check_nodes) as check,
    ):
        for job in range(2):
            with pytest.raises(p_h3_image.PH3Cancelled):
                list(p_h3_image.run_generation(request, state.root, state.url, state.root, state.root))
            assert ensure.call_count == check.call_count == job + 1
            assert len(state.git) == 6
            assert sorted(p for p in state.paths if p.startswith("/object_info/")) == sorted(
                {"/object_info/" + node["class_type"] for node in graph.values()}
            )
            assert state.paths.count("/system_stats") == 2 * (job + 1)
            assert state.paths.count("/prompt") == job + 1
        # A valid cached schema must not conceal a model removed during preparation.
        def remove_vae(_request, root):
            (root / "models/vae" / request.model_names["vae"]).unlink()
            return {"images": []}

        monkeypatch.setattr(p_h3_image, "prepare_images", remove_vae)
        with pytest.raises(p_h3_image.PH3Error, match="モデルが不足"):
            list(p_h3_image.run_generation(request, state.root, state.url, state.root, state.root))
        assert state.paths.count("/prompt") == 2


def test_api_reuses_verified_installation_but_detects_new_process(running_h3, monkeypatch):
    from modules_forge import minimax_h3_api as api

    state = running_h3
    monkeypatch.setattr(api, "candidate_runtime_root", lambda: state.root)
    monkeypatch.setattr(api, "install_conditioning", Mock())
    monkeypatch.setattr(api, "runtime_manifest", lambda: {"models": [], "official_int8": []})
    bridge.ensure_ready(state.root, state.url, state.root)
    count = len(state.git)
    assert "hybrid_w4" in api.installed_profiles(state.root)
    assert len(state.git) == count
    state.created += 1
    assert "hybrid_w4" in api.installed_profiles(state.root)
    assert len(state.git) == count + 4


def test_balanced_server_is_reused_and_profile_switch_respects_external_ownership(running_h3, monkeypatch):
    state = running_h3
    state.system["argv"] = bridge._runtime_command(Path("python"), 8189, "low_commit")[1:]
    ready = bridge.ensure_ready(state.root, state.url, state.root, runtime_profile="low_commit")
    assert bridge.select_runtime_profile(bridge.H3Request("text", "waves"), state.root) == "low_commit"
    assert "コミット節約" in bridge.readiness_html(ready, "low_commit")
    monkeypatch.setattr(bridge, "_queue_counts", lambda _: (0, 0))
    with patch.object(bridge, "_stop_managed_runtime") as stop, pytest.raises(bridge.H3BridgeError, match="自動停止しません"):
        bridge.ensure_ready(state.root, state.url, state.root, runtime_profile="fast")
    stop.assert_not_called()


@pytest.mark.parametrize("busy", [True, False])
def test_auto_only_switches_an_idle_managed_server_and_keeps_extra_paths(running_h3, monkeypatch, busy):
    state = running_h3
    state.commit = 30.0
    config = str(state.root / "user.yaml")
    state.system["argv"].extend(["--extra-model-paths-config", config])
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(total=64 * 1024**3))
    monkeypatch.setattr(bridge, "_MANAGED_PROCESS", SimpleNamespace(pid=state.listener.pid, poll=lambda: None))
    monkeypatch.setattr(bridge, "_MANAGED_PROCESS_IDENTITY", (state.root, state.url))
    monkeypatch.setattr(bridge, "_queue_counts", lambda _: (int(busy), 0))

    def stopped(listener):
        assert listener is state.listener
        bridge._loopback_server_process.return_value = None

    def started(root, url, _log_directory, **options):
        assert options["runtime_profile"] == "low_commit"
        assert options["extra_model_configs"] == (config,)
        state.system["argv"].append("--disable-pinned-memory")
        state.created += 1
        bridge._loopback_server_process.return_value = state.listener
        return bridge.inspect_readiness(root, url)

    stop = Mock(side_effect=stopped)
    monkeypatch.setattr(bridge, "_stop_managed_runtime", stop)
    monkeypatch.setattr(bridge, "start_runtime", started)
    request = bridge.H3Request("text", "waves", reuse_conditioning=False)
    events = bridge.run_generation(request, state.root, state.url, state.root, state.root, capture_handoff=False)
    if busy:
        with pytest.raises(bridge.H3BridgeError, match="生成キュー"):
            list(events)
        stop.assert_not_called()
        assert "/prompt" not in state.paths
    else:
        with pytest.raises(bridge.H3GenerationCancelled):
            list(events)
        stop.assert_called_once()
        assert state.paths.count("/prompt") == 1


def test_listener_change_after_recheck_cannot_receive_the_prompt(running_h3, monkeypatch):
    state = running_h3

    def change_listener(_request, graph, *_args):
        state.listener.pid += 1
        return graph

    monkeypatch.setattr(bridge, "execution_workflow", change_listener)
    with pytest.raises(bridge.H3BridgeError, match="送信先processが変更"):
        list(bridge.run_generation(
            bridge.H3Request("text", "wind"), state.root, state.url, state.root, state.root,
            runtime_profile="fast", capture_handoff=False,
        ))
    assert "/prompt" not in state.paths
    bridge.pending_jobs.write.assert_not_called()


@pytest.mark.parametrize("change", ["pid", "created", "acceleration", "packages", "manual", "setup", "restart"])
def test_readiness_metadata_invalidated_before_reuse(running_h3, change):
    state = running_h3
    args = (state.root, state.url)
    ready = bridge.inspect_readiness(*args, refresh=False)
    assert ready.ready_for_fl2va
    count = len(state.git)
    # Public dictionaries must not give a consumer write access to the cache.
    ready.node_schemas["UNETLoader"]["input"].clear()
    ready.package_versions.clear()
    state.commit = 21.0
    state.system["ram_free"] = 0
    second = bridge.inspect_readiness(*args, refresh=False)
    assert second.ready_for_fl2va and second.package_versions["comfy-kitchen"] == "0.2.45"
    assert second.commit_free_gib == 21.0 and second.ram_free_gib == 0
    assert len(state.git) == count
    options = {"refresh": False}
    if change == "pid":
        state.listener.pid += 1
    elif change == "created":
        state.created += 1
    elif change == "acceleration":
        options["acceleration"] = bridge.H3Acceleration(attention="sol")
    elif change == "packages":
        state.system["comfy_package_versions"][0]["installed"] = "0.2.44"
    elif change == "manual":
        options.clear()  # Existing Studio rescan calls inspect_readiness directly.
    elif change == "setup":
        with patch.object(bridge, "server_runtime_root", return_value=None), bridge.runtime_setup_session(*args):
            assert bridge._READINESS_CACHE is None
    elif change == "restart":
        with patch.object(bridge, "server_runtime_root", return_value=None), patch.object(bridge, "start_runtime"):
            bridge._restart_runtime_locked(*args, state.root)
    refreshed = bridge.inspect_readiness(*args, **options)
    assert refreshed.connected
    assert len(state.git) == count * 2
    assert state.paths.count("/object_info/CLIPLoader") == 2
    if change == "acceleration":
        assert state.paths.count("/object_info/BlockSparseAttention") == 1
    if change == "packages":
        with pytest.raises(bridge.H3BridgeError, match="0.2.45"):
            bridge.validate_readiness(refreshed)


@pytest.mark.parametrize("change", ["pid", "created", "stats", "commit", "model", "argv"])
def test_submission_rechecks_process_stats_and_local_files(running_h3, change):
    state = running_h3
    events = bridge.run_generation(
        bridge.H3Request("text", "wind", reuse_conditioning=False), state.root, state.url, state.root, state.root,
        runtime_profile="fast", capture_handoff=False,
    )
    assert next(events)["stage"] == "runtime"
    assert next(events)["stage"] == "prepare"
    if change == "pid":
        state.listener.pid += 1
    elif change == "created":
        state.created += 1
    elif change == "stats":
        state.fail_stats = True
    elif change == "commit":
        state.commit = 0.092
    elif change == "model":
        (state.root / "models" / "text_encoders" / bridge.H3_TEXT_ENCODER).unlink()
    elif change == "argv":
        state.system["argv"].append("--cpu")
    if change in {"pid", "created", "stats"}:
        with pytest.raises(bridge.H3GenerationCancelled):
            list(events)
        assert state.paths.count("/object_info/CLIPLoader") == 2
        assert state.paths.count("/prompt") == 1
        assert bridge.pending_jobs.write.call_args.args[0]["server_process"] == {"pid": state.listener.pid, "created": state.created}
    else:
        with pytest.raises(bridge.H3BridgeError, match={"argv": "起動設定", "model": "FL2VA", "commit": "OS commit"}[change]):
            list(events)
        assert "/prompt" not in state.paths
        bridge.pending_jobs.write.assert_not_called()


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
