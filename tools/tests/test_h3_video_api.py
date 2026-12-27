"""Exercise authenticated H3 endpoints with a CPU-only bridge substitute."""

import base64
import io
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from modules_forge import minimax_h3_bridge as bridge

BASE = "/sdapi/v1/h3-video"
AUTH = ("client", "local-test")


def encoded():
    stream = io.BytesIO()
    Image.new("RGB", (18, 12), (21, 82, 92)).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode()


@pytest.fixture()
def server(tmp_path, monkeypatch):
    from modules_forge import minimax_h3_api as api

    opts = SimpleNamespace(api_auth="client:local-test", api_auth_file=None)
    monkeypatch.setitem(sys.modules, "modules.shared_cmd_options", SimpleNamespace(cmd_opts=opts))
    service = api.Service(outputs=tmp_path / "out", logs=tmp_path / "logs")
    monkeypatch.setattr(api, "SERVICE", service)
    monkeypatch.setattr(api, "installed_runtime_root", lambda: tmp_path)
    monkeypatch.setattr(api, "installed_profiles", lambda root: ["hybrid_w4", "official_int8"])
    app = FastAPI()
    api.register_api(app)
    with TestClient(app) as client:
        yield client, service


@pytest.mark.parametrize("method,route", [("GET", "/capabilities"), ("POST", "/jobs"), ("GET", "/jobs/no"),
                                            ("POST", "/jobs/no/cancel"), ("GET", "/jobs/no/video")])
def test_auth_every_route(server, method, route):
    client, _ = server
    response = client.request(method, BASE + route, json={})
    assert response.status_code == 401 and "Basic" in response.headers["WWW-Authenticate"]


def test_capabilities_and_unknown_job(server):
    client, _ = server
    client.auth = AUTH
    result = client.get(BASE + "/capabilities")
    assert result.status_code == 200
    body = result.json()
    assert body["ready"] and body["model_profiles"] == ["hybrid_w4", "official_int8"]
    assert body["defaults"]["frames"] == 73 and body["defaults"]["fps"] == 24
    assert body["defaults"]["runtime_profile"] == "auto"
    assert set(body["runtime_profiles"]) == {"auto", *bridge.RUNTIME_PROFILES}
    assert set(body["modes"]) == {"t2v", "i2v", "flf2v", "ref2v"}
    assert set(body["presets"]) == {"auto", "fast", "quality"}
    assert body["constraints"]["max_reference_images"] == 9
    for suffix in ("/jobs/no", "/jobs/no/video"):
        assert client.get(BASE + suffix).status_code == 404
    assert client.post(BASE + "/jobs/no/cancel").status_code == 404


@pytest.mark.parametrize("patch", [
    {"prompt": "  "}, {"mode": "other"}, {"preset": "turbo"}, {"width": 511}, {"height": True},
    {"runtime_profile": "--cpu"}, {"runtime_profile": None}, {"runtime_profile": 2},
    {"frames": 72}, {"frames": 379}, {"seed": -2}, {"seed": 2**63}, {"include_audio": "false"},
    {"reuse_conditioning": 1}, {"auto_tag_references": 0}, {"model_profile": "../../checkpoints"},
    {"path": "private"}, {"start_image": encoded()}, {"mode": "i2v"}, {"mode": "flf2v", "start_image": encoded()},
    {"mode": "ref2v", "reference_images": []}, {"mode": "ref2v", "reference_images": [encoded()] * 10},
    {"mode": "ref2v", "reference_images": [encoded()], "auto_tag_references": False},
    {"mode": "ref2v", "reference_images": [encoded()], "prompt": "<Picture 2> waves"},
    {"mode": "ref2v", "reference_images": [encoded()], "prompt": "<Actor 1> waves"},
    {"mode": "ref2v", "reference_images": [encoded()], "prompt": "<picture 1> waves"},
    {"mode": "ref2v", "reference_images": [encoded()], "prompt": "<Audio 1> waves"},
    {"mode": "ref2v", "reference_images": [encoded(), encoded()], "prompt": "<Picture 1> waves"},
    {"mode": "i2v", "start_image": "file:///private/secret.png"},
    {"mode": "i2v", "start_image": "https://invalid.invalid/secret.png"},
    {"mode": "i2v", "start_image": base64.b64encode(b"not an image").decode()},
    {"mode": "i2v", "start_image": "data:image/jpeg;base64," + encoded()},
    {"mode": "i2v", "start_image": encoded()[:-20]},
])
def test_reject_unsafe_or_invalid_body(server, patch):
    client, _ = server
    response = client.post(BASE + "/jobs", auth=AUTH, json={"mode": "t2v", "prompt": "waves", **patch})
    assert response.status_code == 422
    assert "secret.png" not in response.text and encoded() not in response.text


def wait_for_result(client, identifier):
    for _ in range(200):
        response = client.get(f"{BASE}/jobs/{identifier}").json()
        if response["status"] in {"complete", "error", "cancelled"}:
            return response
        time.sleep(0.01)
    pytest.fail("job did not finish")


@pytest.fixture()
def nvml_driver(monkeypatch):
    from modules_forge import minimax_h3_api as api

    def count(pointer):
        pointer._obj.value = 1
        return 0

    def device(index, pointer):
        assert index == 0
        pointer._obj.value = 7
        return 0

    samples = iter([21.625, 19.0])

    def memory(handle, pointer):
        assert handle.value == 7
        pointer._obj.used = int(next(samples) * 2**30)
        return 0

    driver = Mock()
    driver.nvmlInit_v2.return_value = 0
    driver.nvmlDeviceGetCount_v2.side_effect = count
    driver.nvmlDeviceGetHandleByIndex_v2.side_effect = device
    driver.nvmlDeviceGetMemoryInfo.side_effect = memory
    monkeypatch.setattr(api, "_open_nvml", lambda: driver)
    return driver


@pytest.mark.parametrize("problem", ["missing", "init", "multiple", "read"])
def test_device_peak_is_optional_and_does_not_guess_the_gpu(monkeypatch, nvml_driver, problem):
    from modules_forge import minimax_h3_api as api
    if problem == "missing":
        monkeypatch.setattr(api, "_open_nvml", Mock(side_effect=OSError))
    elif problem == "init":
        nvml_driver.nvmlInit_v2.return_value = 1
    elif problem == "multiple":
        def multiple(pointer):
            pointer._obj.value = 2
            return 0
        nvml_driver.nvmlDeviceGetCount_v2.side_effect = multiple
    else:
        nvml_driver.nvmlDeviceGetMemoryInfo.side_effect = OSError
    with api.device_meter() as sample:
        assert sample() is None
    assert nvml_driver.nvmlShutdown.call_count == int(problem in {"multiple", "read"})
    if problem == "multiple":
        nvml_driver.nvmlDeviceGetHandleByIndex_v2.assert_not_called()


@pytest.mark.parametrize(("profile", "commit", "expected"), [
    (None, 30.0, "low_commit"), ("auto", 80.0, "fast"), ("auto", None, "fast"),
    ("fast", 30.0, "fast"), ("low_commit", 80.0, "low_commit"), ("low_ram", 80.0, "low_ram"), ("ram", 80.0, "ram"),
])
def test_api_selects_or_forwards_runtime_profile(server, monkeypatch, profile, commit, expected):
    client, _ = server
    client.auth = AUTH
    monkeypatch.setattr(bridge, "_local_commit_free_gib", lambda: commit)
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(total=64 * 1024**3))
    generate = Mock(side_effect=bridge.H3GenerationCancelled("done"))
    monkeypatch.setattr(bridge, "run_generation", generate)
    payload = {"mode": "t2v", "prompt": "waves"}
    if profile is not None:
        payload["runtime_profile"] = profile
    response = client.post(BASE + "/jobs", json=payload)
    assert response.status_code == 202
    assert wait_for_result(client, response.json()["id"])["status"] == "cancelled"
    assert generate.call_args.kwargs["runtime_profile"] == expected
    assert generate.call_args.args[0].acceleration.clip_cache == ("auto" if expected == "ram" else "off")


def test_lifecycle_busy_auto_tags_and_authenticated_mp4(server, monkeypatch, nvml_driver):
    monkeypatch.setattr(bridge, "_local_commit_free_gib", lambda: None)
    client, service = server
    client.auth = AUTH
    seen = []
    gate = threading.Event()
    running = threading.Event()

    def generate(request, *args, **kwargs):
        assert kwargs["capture_handoff"] is False
        assert request.prompt == "<Picture 1> <Picture 2> waves"
        assert request.video_mode == "ref2v"
        seen.extend(Path(p) for p in request.reference_images)
        assert len(seen) == 2 and all(p.is_file() for p in seen)
        yield {"stage": "running", "progress": 0.5, "prompt_id": kwargs["submission_id"]}
        running.set()
        assert gate.wait(5)
        service.outputs.mkdir(exist_ok=True, parents=True)
        target = service.outputs / "generated.mp4"
        target.write_bytes(b"known-MP4")
        yield {"stage": "complete", "path": str(target), "progress": 1.0, "seed": 42,
               "conditioning_cache_hit": True, "peak_vram_gib": 13.5}

    monkeypatch.setattr(bridge, "run_generation", generate)
    payload = {"mode": "ref2v", "prompt": "waves", "seed": 42, "width": 512, "height": 768,
               "reference_images": [encoded(), "data:image/png;base64," + encoded()]}
    started = client.post(BASE + "/jobs", json=payload)
    assert started.status_code == 202
    identifier = started.json()["id"]
    try:
        assert running.wait(2)
        assert client.get(f"{BASE}/jobs/{identifier}/video").status_code == 404
        assert client.post(BASE + "/jobs", json=payload).status_code == 409
        assert client.post(BASE + "/jobs", json={}).status_code == 409
        assert client.get(f"{BASE}/jobs/{identifier}").json()["current"] > 0
    finally:
        gate.set()
    result = wait_for_result(client, identifier)
    assert result["status"] == "complete"
    assert set(result) == {"id", "status", "stage", "current", "total", "error", "metadata"}
    meta = result["metadata"]
    assert meta["elapsed_seconds"] >= 0
    assert meta == {"width": 512, "height": 768, "frames": 73, "fps": 24, "seed": 42,
                    "preset": "fast", "model_profile": "hybrid_w4", "runtime_profile": "fast", "include_audio": True,
                    "conditioning_cache_hit": True, "elapsed_seconds": meta["elapsed_seconds"],
                    "peak_vram_gib": 13.5, "device_peak_vram_gib": 21.625, "output_filename": "generated.mp4",
                    "video_url": f"{BASE}/jobs/{identifier}/video"}
    assert nvml_driver.nvmlDeviceGetMemoryInfo.call_count == 2
    nvml_driver.nvmlShutdown.assert_called_once_with()
    response = client.get(meta["video_url"])
    assert response.content == b"known-MP4" and response.headers["content-type"] == "video/mp4"
    assert not any(p.exists() for p in seen)
    (service.outputs / "generated.mp4").write_bytes(b"replaced")
    assert client.get(meta["video_url"]).status_code == 404
    (service.outputs / "generated.mp4").unlink()
    assert client.get(meta["video_url"]).status_code == 404


def test_cancellation_and_failure_cleanup(server, monkeypatch, nvml_driver):
    client, _ = server
    client.auth = AUTH
    started = threading.Event()
    cancelled = threading.Event()
    seen = []
    def generate(request, *args, **kwargs):
        seen.append(Path(request.first_frame))
        yield {"stage": "queued", "progress": 0.12, "prompt_id": kwargs["submission_id"]}
        if len(seen) > 1:
            raise OSError("local-secret-file")
        started.set()
        assert cancelled.wait(5)
        raise bridge.H3GenerationCancelled("interrupted")

    cancel = Mock(side_effect=lambda *_: cancelled.set())
    monkeypatch.setattr(bridge, "run_generation", generate)
    monkeypatch.setattr(bridge, "cancel_generation", cancel)
    payload = {"mode": "i2v", "prompt": "waves", "start_image": encoded()}
    identifier = client.post(BASE + "/jobs", json=payload).json()["id"]
    assert started.wait(2)
    assert client.post(f"{BASE}/jobs/{identifier}/cancel").status_code == 200
    assert wait_for_result(client, identifier)["status"] == "cancelled"
    cancel.assert_called_once_with(identifier, bridge.H3_SERVER_URL)
    second = client.post(BASE + "/jobs", json=payload).json()["id"]
    result = wait_for_result(client, second)
    assert result["status"] == "error" and result["error"]
    assert "local-secret" not in str(result)
    assert not any(p.exists() for p in seen)
    assert nvml_driver.nvmlShutdown.call_count == 2


def test_size_limits_auth_before_parsing_and_malformed_body(server, monkeypatch):
    from modules_forge import minimax_h3_api as api

    client, _ = server
    assert client.post(BASE + "/jobs", content=b"invalid").status_code == 401
    client.auth = AUTH
    assert client.post(BASE + "/jobs", content=b"invalid").status_code == 422
    payload = {"mode": "i2v", "prompt": "a", "start_image": encoded()}
    with monkeypatch.context() as limits:
        limits.setattr(api, "IMAGE_LIMIT", 20)
        assert client.post(BASE + "/jobs", json=payload).status_code == 422
    with monkeypatch.context() as limits:
        limits.setattr(api, "PIXEL_LIMIT", 100)
        assert client.post(BASE + "/jobs", json=payload).status_code == 422
    with monkeypatch.context() as limits:
        limits.setattr(api, "BODY_LIMIT", 20)
        assert client.post(BASE + "/jobs", json=payload).status_code == 422
    with monkeypatch.context() as limits:
        limits.setattr(api, "UPLOAD_LIMIT", len(base64.b64decode(encoded())))
        body = {"mode": "flf2v", "prompt": "a", "start_image": encoded(), "end_image": encoded()}
        assert client.post(BASE + "/jobs", json=body).status_code == 422


def test_malformed_references_and_uninstalled_profile(server, monkeypatch):
    from modules_forge import minimax_h3_api as api

    client, _ = server
    client.auth = AUTH
    monkeypatch.setattr(api, "installed_profiles", lambda root: [])
    assert not client.get(BASE + "/capabilities").json()["ready"]
    for prompt in ("<Picture 00>", "<Picture 1><Picture 2>", "<Picture 1", "word <tag>"):
        body = {"mode": "ref2v", "prompt": prompt, "reference_images": [encoded()]}
        assert client.post(BASE + "/jobs", json=body).status_code == 422
    assert client.post(BASE + "/jobs", json={"mode": "t2v", "prompt": "a"}).status_code == 503


def test_all_frame_counts_and_flags_preserve_values(tmp_path):
    from modules_forge import minimax_h3_api as api

    for frames in range(73, 363, 17):
        value = api.JobInput(mode="flf2v", prompt="a", frames=frames, start_image=encoded(), end_image=encoded(),
                             model_profile="official_int8", include_audio=False, reuse_conditioning=False)
        req = value.prepare(tmp_path)
        assert req.frame_count == frames and req.resolved_preset == "quality"
        assert req.acceleration.model_variant == "official_int8"
        assert not req.has_audio and not req.cache_enabled


def test_api_refuses_external_gpu_traffic(server):
    from modules_forge.gpu_ownership import GPUOwnership

    client, _ = server
    lease = GPUOwnership()
    assert lease.acquire()
    try:
        response = client.post(BASE + "/jobs", json={"mode": "t2v", "prompt": "a"}, auth=AUTH)
        assert response.status_code == 409
    finally:
        lease.release()


def test_studio_callback_registers_authenticated_routes(monkeypatch):
    from tools.tests.test_minimax_h3_studio import load_studio_module

    opts = SimpleNamespace(api_auth="client:local-test", api_auth_file=None)
    monkeypatch.setitem(sys.modules, "modules.shared_cmd_options", SimpleNamespace(cmd_opts=opts))
    studio = load_studio_module()
    studio.script_callbacks.on_app_started.assert_called_once_with(studio.app_started)
    app = FastAPI()
    studio.app_started(None, app)
    with TestClient(app) as client:
        assert client.get(BASE + "/capabilities").status_code == 401
        assert client.get(BASE + "/jobs/no", auth=AUTH).status_code == 404


def test_fault_while_finishing_does_not_leave_job_running(server, monkeypatch):
    client, service = server
    client.auth = AUTH

    def fail_release(ownership, _identifier):
        ownership.release()
        raise OSError("private runtime path")

    def fail_job(*args, **kwargs):
        raise OSError("private input path")

    monkeypatch.setattr(bridge, "run_generation", fail_job)
    monkeypatch.setattr(bridge, "release_generation_ownership", fail_release)
    identifier = client.post(BASE + "/jobs", json={"mode": "t2v", "prompt": "x"}).json()["id"]
    result = wait_for_result(client, identifier)
    assert result["status"] == "error" and "private" not in str(result)
    assert service.active is None
