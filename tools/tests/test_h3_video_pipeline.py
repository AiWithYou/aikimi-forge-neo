"""H3 video graph, CPU-only conditioning and MP4 checks."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import av
import pytest

from modules_forge import minimax_h3_bridge as h3
from modules_forge.minimax_h3_acceleration import H3Acceleration
from tools.tests.media_fixtures import write_video


def nodes(graph, class_type):
    return [item["inputs"] for item in graph.values() if item["class_type"] == class_type]


@pytest.mark.parametrize("mode,media,route,lora,sampler,recipe", [
    ("text", {}, "t2v", "fl2v", "res_multistep", "Balanced"),
    ("keyframes", {"first_frame": "a.png"}, "i2v", "fl2v", "res_multistep", "Balanced"),
    ("keyframes", {"first_frame": "a.png", "last_frame": "b.png"}, "flf2v", "fl2v", "res_multistep", "Reference Cache Only"),
    ("references", {"reference_images": ("a.png", "b.png")}, "ref2v", "ref2v", "euler", "Balanced"),
])
def test_auto_graph(mode, media, route, lora, sampler, recipe):
    prompt = "<Picture 1> beside <Picture 2>" if mode == "references" else "waves"
    request = h3.H3Request(mode=mode, prompt=prompt, **media)
    graph = h3.build_workflow(request, {"images": media["reference_images"]} if mode == "references" else media)
    assert request.video_mode == route
    assert request.frame_count == 73 and request.steps == 8
    assert request.has_audio and request.reuse_conditioning
    assert request.dimensions == (864, 480)
    assert graph["1"]["inputs"]["unet_name"].endswith("b25-49_w4a8_mixed.safetensors")
    assert graph["2"]["inputs"]["clip_name"].endswith("_w4a8_g16.safetensors")
    assert graph["3"]["inputs"]["vae_name"] == "minimax_h3_lightvae_lite_vae_int8_convrot.safetensors"
    decoder = graph[graph["11"]["inputs"]["vae"][0]]
    assert decoder["inputs"]["vae_name"] == "minimax_h3_sol_vae_int8_convrot.safetensors"
    loader, = nodes(graph, "LoraLoaderModelOnly")
    assert lora in loader["lora_name"] and loader["strength_model"] == 1.0
    assert graph["7"]["inputs"]["sampler_name"] == sampler
    assert graph["8"]["inputs"]["steps"] == 8 and graph["8"]["inputs"]["scheduler"] == "simple"
    assert graph["9"]["class_type"] == "BasicGuider"
    assert graph["9"]["inputs"]["model"] == graph["8"]["inputs"]["model"]
    acc = graph[graph["9"]["inputs"]["model"][0]]
    assert acc["class_type"] == "MiniMaxH3Accelerator" and acc["inputs"]["preset"] == recipe
    shift, = nodes(graph, "MiniMaxH3SigmaShift")
    assert (shift["shift_video"], shift["shift_audio"]) == (12.0, 3.0)
    assert not nodes(graph, "BlockSparseAttention")


def test_optional_profile_and_off_do_not_stack_turbo():
    request = h3.H3Request("text", "clouds", acceleration=H3Acceleration(model_variant="official_int8"))
    graph = h3.build_workflow(request, {})
    assert graph["1"]["inputs"]["unet_name"] == "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    assert len(nodes(graph, "LoraLoaderModelOnly")) == 1
    graph = h3.build_workflow(replace(request, preset="standard_20step", steps=20), {})
    assert not nodes(graph, "MiniMaxH3Accelerator") and not nodes(graph, "LoraLoaderModelOnly")
    graph = h3.build_workflow(replace(request, acceleration=H3Acceleration(model_variant="fused_turbo")), {})
    assert not nodes(graph, "LoraLoaderModelOnly")


@pytest.mark.parametrize("preset", ["auto", "fast", "quality"])
@pytest.mark.parametrize("attention", ["sol", "sla"])
def test_reference_cache_conflicts_must_fail_before_submit(preset, attention):
    option = H3Acceleration(attention=attention)
    request = h3.H3Request("text", "sun", acceleration=option, preset=preset)
    with pytest.raises(h3.H3BridgeError, match="Reference Cache"):
        h3.validate_request(request)
    with pytest.raises(h3.H3BridgeError, match="Reference Cache"):
        h3.build_workflow(request, {})


def test_clip_cache_does_not_share_conditions_with_the_new_cache():
    req = h3.H3Request("text", "breeze")
    assert req.cache_enabled
    assert not replace(req, reuse_conditioning=False).cache_enabled
    assert not replace(req, acceleration=H3Acceleration(clip_cache="auto")).cache_enabled
    assert not replace(req, mode="references", reference_videos=("video.mp4",)).cache_enabled
    assert not replace(req, mode="references", reference_audios=("a.wav",)).cache_enabled


def test_cache_key_covers_every_encoding_input():
    from modules_forge.minimax_h3_conditioning import conditioning_key

    inputs = dict(prompt="waves", mode="ref2v", images=("a" * 64, "b" * 64), width=512, height=768,
                  frames=73, fps=24, te_sha256="c" * 64, vae_sha256="d" * 64, preprocessing="v1")
    key = conditioning_key(**inputs)
    assert key == conditioning_key(**inputs)
    for name, other in dict(prompt="Waves", mode="i2v", images=inputs["images"][::-1], width=768, height=512,
                            frames=90, fps=25, te_sha256="e" * 64, vae_sha256="a" * 64,
                            preprocessing="v2").items():
        assert key != conditioning_key(**{**inputs, name: other}), name


def test_cache_is_bounded_discards_corruption_and_never_shares_mutable_state():
    import torch

    from modules_forge.minimax_h3_conditioning import ConditionCache

    cache = ConditionCache(max_bytes=10000, max_entries=2)
    positive = [[torch.tensor([1, 2]), {"minimax_keyframes": [{"latent": torch.tensor([3])}]}]]
    cache.put("a", positive)
    positive[0][0][0] = -1
    restored = cache.get("a")
    assert restored[0][0][0] == 1
    restored[0][1]["minimax_keyframes"][0]["latent"][0] = -5
    assert cache.get("a")[0][1]["minimax_keyframes"][0]["latent"][0] == 3
    cache.put("b", positive)
    cache.get("a")
    cache.put("c", positive)
    assert cache.get("b") is None and cache.get("a") is not None
    cache.entries["a"] = (b"broken", "not the checksum")
    assert cache.get("a") is None and "a" not in cache.entries
    cache.put("large", [[torch.ones(10000), {}]])
    assert cache.get("large") is None
    cache.clear()
    assert cache.get("c") is None


def test_cache_key_uses_prepared_bytes_and_model_content_not_filename(tmp_path):
    from modules_forge.minimax_h3_conditioning import workflow_key

    req = h3.H3Request("keyframes", "wind", first_frame="a.png")
    prepared = {"first_frame": "forge_h3/a.png"}
    files = req.acceleration.model_files(h3.MODEL_FILES)
    image = tmp_path / "input" / prepared["first_frame"]
    image.parent.mkdir(parents=True)
    image.write_bytes(b"foo")
    paths = []
    for label in ("Qwen3-VL 32B", "Video VAE"):
        path = tmp_path / "models" / Path(*files[label])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"weights")
        paths.append(path)
    def key(request=req):
        return workflow_key(request, tmp_path, prepared, files)
    initial = key()
    assert key(replace(req, seed=42)) == initial
    for path in [image, *paths]:
        raw = path.read_bytes()
        path.write_bytes(b"updated")
        assert key() != initial
        path.write_bytes(raw)
    assert key() == initial


def test_silent_mp4_contains_the_original_video_packets(tmp_path):
    source = tmp_path / "source.mp4"
    write_video(source, width=448, height=448, frames=73, fps=24)
    req = h3.H3Request("text", "a", quality="draft", aspect="1:1", include_audio=False)
    assert not req.has_audio
    assert "audio" not in h3.build_workflow(req, {})["13"]["inputs"]
    ready = h3.RuntimeReadiness(tmp_path, h3.H3_SERVER_URL, connected=True)
    saved = h3.mirror_result(source, tmp_path / "outputs", req, "test", 42, ready)
    def packets(file, audio):
        with av.open(str(file)) as container:
            assert len(container.streams.audio) == audio
            return [hashlib.sha256(bytes(p)).digest() for p in container.demux(video=0) if p.size]
    assert packets(saved, 0) == packets(source, 1)
    assert json.loads(saved.with_suffix(".json").read_text("utf-8"))["include_audio"] is False


def test_studio_defaults_and_api_registration():
    from tools.tests.test_minimax_h3_studio import STUDIO_PATH, load_studio_module

    studio = load_studio_module()
    assert studio._initial_mode_slots()["normal"][2:4] == (3.0, 8)
    text = STUDIO_PATH.read_text("utf-8")
    assert "on_app_started" in text
    assert "音声を含める" in text and "条件を再利用" in text
    assert h3.generation_preset_values("recommended", "16:9")[1:3] == (3.0, 8)
    assert [h3.snap_h3_frames(n) for n in (3, 5, 15)] == [73, 124, 362]


def test_lazy_conditioning_clones_inputs_and_rebuilds_empty_latent(monkeypatch):
    import torch

    from modules_forge import minimax_h3_conditioning as cache

    monkeypatch.setattr(cache, "CACHE", cache.ConditionCache())
    monkeypatch.setattr(cache, "empty_latent", lambda *_: {"samples": "fresh"})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    node = cache.AikimiH3Conditioning()
    args = {"key": "c" * 64, "width": 512, "height": 768, "length": 73}
    assert set(node.check_lazy_status(**args)) == {"positive", "latent"}
    initial = [[torch.tensor([42]), {"tokens": torch.ones(1)}]]
    result = node.execute(**args, positive=initial, latent={"samples": 12})
    assert not result["ui"]["conditioning_cache_hit"][0]
    initial[0][0][0] = 0
    assert not node.check_lazy_status(**args)
    hit = node.execute(**args)
    assert hit["ui"]["conditioning_cache_hit"][0] is True
    assert hit["result"][0][0][0].item() == 42
    assert hit["result"][1] == {"samples": "fresh"}
    assert set(node.check_lazy_status(**{**args, "key": ""})) == {"positive", "latent"}


def test_conditioning_bundle_rejects_drift(tmp_path):
    from modules_forge.minimax_h3_conditioning import install_conditioning

    (tmp_path / "main.py").touch()
    with pytest.raises(ValueError):
        install_conditioning(tmp_path, verify_only=True)
    assert not (tmp_path / "custom_nodes").exists()
    pack = install_conditioning(tmp_path)
    assert pack == install_conditioning(tmp_path, verify_only=True)
    assert pack == install_conditioning(tmp_path)
    (pack / "__init__.py").write_bytes(b"changed")
    with pytest.raises(ValueError):
        install_conditioning(tmp_path)


def test_no_cache_crosses_between_start_and_end_only_images(tmp_path):
    from modules_forge.minimax_h3_conditioning import workflow_key

    req = h3.H3Request("keyframes", "wind", first_frame="a.png")
    files = req.acceleration.model_files(h3.MODEL_FILES)
    for label in ("Qwen3-VL 32B", "Video VAE"):
        path = tmp_path / "models" / Path(*files[label])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"weights")
    p = tmp_path / "input" / "forge_h3/a.png"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"image")
    assert workflow_key(req, tmp_path, {"first_frame": "forge_h3/a.png"}, files) != workflow_key(
        replace(req, first_frame=None, last_frame="a.png"), tmp_path, {"last_frame": "forge_h3/a.png"}, files)

def test_execution_wrapper_preserves_editable_workflow_and_truthful_receipt(tmp_path):
    import copy
    req = h3.H3Request("text", "hello", reuse_conditioning=False)
    workflow = h3.build_workflow(req, {})
    original = copy.deepcopy(workflow)
    wrapped = h3.execution_workflow(req, workflow, {}, tmp_path)
    assert workflow == original
    lazy = wrapped[wrapped["9"]["inputs"]["conditioning"][0]]
    assert lazy["class_type"] == "AikimiH3Conditioning"
    assert lazy["inputs"]["key"] == ""
    from modules_forge import minimax_h3_conditioning as cache
    prompt = wrapped[wrapped["5"]["inputs"]["prompt"][0]]
    assert prompt["class_type"] == "AikimiH3Prompt"
    assert cache.AikimiH3Prompt().execute(**prompt["inputs"]) == ("hello",)
    assert cache.AikimiH3Prompt.IS_CHANGED() != cache.AikimiH3Prompt.IS_CHANGED()
    assert not h3.execution_stats({}, "job")["conditioning_cache_hit"]
    receipt = {"job": {"outputs": {"53": {"conditioning_cache_hit": [True]}, "54": {"peak_vram_gib": [14.25]}}}}
    assert h3.execution_stats(receipt, "job") == {"conditioning_cache_hit": True, "peak_vram_gib": 14.25}
    assert not h3.execution_stats(receipt, "other")["conditioning_cache_hit"]

def test_api_output_drops_workflow_metadata_and_keeps_both_streams(tmp_path):
    source = tmp_path / "source.mp4"
    write_video(source, width=448, height=448, frames=73, fps=24)
    tagged = tmp_path / "tagged.mp4"
    with av.open(str(source)) as incoming, av.open(str(tagged), "w", options={"movflags": "use_metadata_tags"}) as output:
        output.metadata["prompt"] = "private-workflow"
        tracks = {stream.index: output.add_stream_from_template(stream) for stream in incoming.streams}
        for packet in incoming.demux():
            if packet.size:
                packet.stream = tracks[packet.stream.index]
                output.mux(packet)
    with av.open(str(tagged)) as container:
        assert container.metadata["prompt"] == "private-workflow"
    req = h3.H3Request("text", "private-workflow", aspect="1:1", quality="draft")
    saved = h3.mirror_result(tagged, tmp_path / "out", req, "job", 123,
                             h3.RuntimeReadiness(tmp_path, h3.H3_SERVER_URL, connected=True), public_video=True)

    def packets(path):
        with av.open(str(path)) as container:
            assert len(container.streams.video) == len(container.streams.audio) == 1
            return [(p.stream.type, hashlib.sha256(bytes(p)).digest()) for p in container.demux() if p.size]

    assert packets(saved) == packets(tagged)
    assert b"private-workflow" not in saved.read_bytes()
    assert h3._validate_video_result(saved, req)["audio_channels"] == 2


def test_cancel_during_first_model_hash_does_not_store_an_incomplete_identity(tmp_path, monkeypatch):
    from modules_forge import local_assets

    request = h3.H3Request("text", "clouds")
    files = request.acceleration.model_files(h3.MODEL_FILES)
    monkeypatch.setattr(local_assets, "HASH_CACHE", tmp_path / "hashes.json")
    for name in ("Qwen3-VL 32B", "Video VAE"):
        path = tmp_path / "models" / Path(*files[name])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(2 * 1024**2))
    calls = []

    def interrupted(identifier):
        calls.append(identifier)
        return len(calls) >= 3

    monkeypatch.setattr(h3, "_is_cancelled_job", interrupted)
    workflow = h3.build_workflow(request, {})
    with pytest.raises(h3.H3GenerationCancelled):
        h3.execution_workflow(request, workflow, {}, tmp_path, "my-job")
    assert calls == ["my-job"] * 3
    assert not local_assets.HASH_CACHE.exists()
    monkeypatch.setattr(h3, "_is_cancelled_job", lambda _: False)
    assert h3.execution_workflow(request, workflow, {}, tmp_path, "new-job")["53"]["inputs"]["key"]
