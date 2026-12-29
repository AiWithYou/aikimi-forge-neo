"""Qwen Studio validation, process/GPU lifetime, and real Gradio event contracts."""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import gradio as gr
from PIL import Image

from modules import gradio_compat
from modules_forge.qwen_image21 import core, service

ROOT = Path(__file__).resolve().parents[2]


def installed_runtime(root):
    python = root / "worker-env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.write_bytes(b"test interpreter")
    model = root / "model"
    model.mkdir()
    core.atomic_json(model / "model_index.json", {"_class_name": "QwenImage21Pipeline"})
    files = []
    for component in ("transformer", "text_encoder", "vae"):
        relative = f"{component}/weights.safetensors"
        path = model / relative
        path.parent.mkdir()
        path.write_bytes(b"test weights")
        files.append({"path": relative, "size": path.stat().st_size, "sha256": "test"})
    core.atomic_json(root / "model-files.json", {"revision": core.MODEL_REVISION, "files": files})
    core.atomic_json(
        root / "runtime.json",
        {
            "schema": 1,
            "python": str(python),
            "model": str(model),
            "model_revision": core.MODEL_REVISION,
            "diffusers_revision": core.DIFFUSERS_REVISION,
        },
    )


def installed_official_runtime(root):
    from tools.tests.test_qwen21_official_turbo_assets import OfficialTurboAssetTests

    installed_runtime(root)
    (root / "model/transformer/weights.safetensors").unlink()
    inventory = core.read_json(root / "model-files.json")
    inventory["files"] = [item for item in inventory["files"] if not item["path"].startswith("transformer/")]
    core.atomic_json(root / "model-files.json", inventory)
    return OfficialTurboAssetTests().installed(root)[0]


def isolate_local_assets(test_case, directory):
    from modules_forge import local_assets

    assets = Path(directory) / "assets"
    test_case.enterContext(patch.object(local_assets, "LIBRARY", assets / "library.json"))
    test_case.enterContext(patch.object(local_assets, "HASH_CACHE", assets / "hashes.json"))


class Lease:
    def __init__(self):
        self.engine = None
        self.owned = False
        self.releases = 0

    def acquire(self, blocking=False):
        self.owned = True
        return True

    def release(self):
        self.owned = False
        self.releases += 1


class Residency:
    def __init__(self):
        self.resources = {}

    def register(self, name, cleanup, engine):
        self.resources[name] = cleanup

    def release_resource(self, name):
        if name in self.resources:
            self.resources[name]()
            self.resources.pop(name)


class FakeResident:
    def __init__(self, mode="complete"):
        self.mode = mode
        self.process = SimpleNamespace(pid=42, poll=lambda: self.returncode)
        self.returncode = None
        self.starts = 0
        self.polls = 0
        self.closed = threading.Event()
        self.started = threading.Event()
        self.close_attempt = threading.Event()
        self.allow_close = threading.Event()
        self.allow_close.set()

    def start(self, python, script, environment, payload, log_path):
        self.starts += 1
        self.returncode = None
        self.payload = payload
        self.started.set()
        if self.mode == "start-failure":
            raise OSError("injected startup failure after process creation")
        return self.starts > 1

    def result(self):
        self.polls += 1
        if self.mode == "wait":
            return None
        if self.mode == "error":
            return {"ok": False, "error": "injected inference error"}
        directory = Path(self.payload["job_dir"])
        request = core.read_json(directory / "request.json")
        output = directory / "output.png"
        Image.new("RGBA", (request["width"], request["height"]), (30, 60, 90, 80)).save(output)
        core.atomic_json(directory / "result.json", {"output_path": str(output), "metadata": {"seed": request["seed"]}})
        return {"ok": True}

    def close(self):
        self.close_attempt.set()
        if not self.allow_close.is_set():
            raise OSError("injected stop failure")
        self.returncode = 0
        self.closed.set()


class QwenCoreTests(unittest.TestCase):
    def test_official_turbo_sampling_and_prepare_contract(self):
        from modules_forge.qwen_image21.capabilities import quantization_precision, recommended_steps

        for quantization in ("int8", "w4a8", "bf16"):
            precision = f"turbo_official_{quantization}"
            with self.subTest(precision=precision):
                self.assertEqual(recommended_steps(precision), 8)
                self.assertEqual(quantization_precision(precision), quantization)
                self.assertEqual(core.Request("test", precision=precision, steps=8).resolved().steps, 8)
                for steps in (1, 4, 8, 40, 101, 1000):
                    self.assertEqual(core.Request("test", precision=precision, steps=steps).resolved().steps, steps)
                self.assertTrue(core.Request("test", precision=precision, steps=4, fun_acc=True).resolved().fun_acc)
                if quantization == "bf16":
                    with self.assertRaisesRegex(core.QwenImage21Error, "INT8.*W4A8"):
                        core.Request("prepare", precision=precision, steps=8, operation="prepare").resolved()
                else:
                    prepared = core.Request("prepare", precision=precision, operation="prepare").resolved()
                    self.assertEqual((prepared.operation, prepared.steps), ("prepare", 40))
        self.assertEqual(recommended_steps("turbo_bf16"), 4)
        self.assertEqual(recommended_steps("turbo_q4_k_m"), 4)
        self.assertEqual(recommended_steps("int8", fun_acc=True), 4)
        self.assertEqual(recommended_steps("turbo_official_int8", fun_acc=True), 4)
        self.assertIsNone(recommended_steps("int8"))
        self.assertEqual(quantization_precision("base_q4_k_m"), "base_q4_k_m")

    def test_rgba_reference_snapshots_preserve_pixels_and_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = root / "first.png", root / "second.png"
            Image.new("RGBA", (8, 6), (12, 34, 56, 78)).save(first)
            Image.new("RGB", (6, 8), (56, 34, 12)).save(second)
            output = root / "job"
            output.mkdir()
            paths = core.copy_inputs([second, first], output)
            self.assertEqual([Path(path).name for path in paths], ["reference-01.png", "reference-02.png"])
            with Image.open(paths[1]) as image:
                self.assertEqual(image.mode, "RGBA")
                self.assertEqual(image.getpixel((0, 0)), (12, 34, 56, 78))
            first.unlink()
            self.assertTrue(Path(paths[1]).is_file())

    def test_requests_reject_invalid_numbers_and_allow_all_official_sizes(self):
        for fields in (
            {"seed": float("nan")},
            {"steps": True},
            {"width": 513},
            {"transparent": "yes"},
            {"precision": "fp8"},
            {"rewrite_prompt": "yes"},
        ):
            with self.subTest(fields=fields), self.assertRaises(core.QwenImage21Error):
                core.Request("test", **fields).resolved()
        for width, height in (
            (2048, 2048),
            (2400, 1792),
            (1792, 2400),
            (2528, 1696),
            (1696, 2528),
            (2752, 1536),
            (1536, 2752),
        ):
            self.assertEqual(core.Request("test", width=width, height=height, seed=7).resolved().seed, 7)
        self.assertGreaterEqual(core.Request("test").resolved().seed, 0)

    def test_turbo_and_base_keep_the_requested_step_range(self):
        for precision in ("turbo_bf16", "turbo_q4_k_m"):
            with self.subTest(precision=precision):
                for steps in (1, 4, 8, 40, 101, 1000):
                    self.assertEqual(core.Request("test", precision=precision, steps=steps).resolved().steps, steps)
        self.assertEqual(core.Request("test", precision="int8", steps=40).resolved().steps, 40)
        self.assertEqual(core.Request("test", precision="base_q4_k_m", steps=40).resolved().steps, 40)

    def test_regular_gguf_uses_shared_assets_without_teacher_transformer(self):
        from modules_forge.qwen_image21 import regular_gguf

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            installed_runtime(root)
            (root / "model/transformer/weights.safetensors").unlink()
            inventory = core.read_json(root / "model-files.json")
            inventory["files"] = [item for item in inventory["files"] if not item["path"].startswith("transformer/")]
            core.atomic_json(root / "model-files.json", inventory)
            gguf = root / regular_gguf.FOLDER / regular_gguf.NAME
            gguf.parent.mkdir(parents=True)
            gguf.write_bytes(b"q4")
            with patch.object(regular_gguf, "SIZE", 2), patch.object(regular_gguf, "SHA256", "unused"):
                core.atomic_json(
                    root / regular_gguf.INVENTORY,
                    {
                        "model": regular_gguf.MODEL_ID,
                        "revision": regular_gguf.REVISION,
                        "file": regular_gguf.NAME,
                        "size": 2,
                        "sha256": "unused",
                    },
                )
                self.assertEqual(core.runtime_manifest(root, "base_q4_k_m")["model_revision"], core.MODEL_REVISION)
                with self.assertRaises(core.QwenImage21Error):
                    core.runtime_manifest(root, "int8")
                gguf.write_bytes(b"broken")
                with self.assertRaisesRegex(core.QwenImage21Error, "サイズ不一致"):
                    core.runtime_manifest(root, "base_q4_k_m")

    def test_turbo_can_use_shared_assets_without_teacher_transformer(self):
        from modules_forge.qwen_image21.turbo import GGUF_ID, GGUF_NAME, GGUF_REVISION

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            installed_runtime(root)
            (root / "model/transformer/weights.safetensors").unlink()
            inventory = core.read_json(root / "model-files.json")
            inventory["files"] = [item for item in inventory["files"] if not item["path"].startswith("transformer/")]
            core.atomic_json(root / "model-files.json", inventory)
            gguf = root / "turbo/gguf" / GGUF_NAME
            gguf.parent.mkdir(parents=True)
            gguf.write_bytes(b"q4")
            scheduler = root / "turbo/scheduler/scheduler_config.json"
            scheduler.parent.mkdir(parents=True)
            scheduler.write_bytes(b"{}")
            core.atomic_json(
                root / "turbo-files.json",
                {
                    "turbo_q4_k_m": {
                        "model": GGUF_ID,
                        "revision": GGUF_REVISION,
                        "files": {
                            f"gguf/{GGUF_NAME}": {"size": 2, "sha256": "unused"},
                            "scheduler/scheduler_config.json": {"size": 2, "sha256": "unused"},
                        },
                    }
                },
            )
            self.assertEqual(core.runtime_manifest(root, "turbo_q4_k_m")["model_revision"], core.MODEL_REVISION)
            with self.assertRaises(core.QwenImage21Error):
                core.runtime_manifest(root)
            gguf.write_bytes(b"broken")
            with self.assertRaisesRegex(core.QwenImage21Error, "サイズ不一致"):
                core.runtime_manifest(root, "turbo_q4_k_m")

    def test_runtime_checks_pinned_versions_and_weight_inventory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            installed_runtime(root)
            self.assertEqual(core.runtime_manifest(root)["model_revision"], core.MODEL_REVISION)
            weight = root / "model/transformer/weights.safetensors"
            weight.unlink()
            with self.assertRaisesRegex(core.QwenImage21Error, "不足"):
                core.runtime_manifest(root)
            weight.write_bytes(b"test weights")
            data = core.read_json(root / "runtime.json")
            data["diffusers_revision"] = "wrong"
            core.atomic_json(root / "runtime.json", data)
            with self.assertRaisesRegex(core.QwenImage21Error, "バージョン"):
                core.runtime_manifest(root)

    def test_image_limit_and_inventory_escape_rejected(self):
        with self.assertRaisesRegex(core.QwenImage21Error, "10"):
            core.validate_images(["unused"] * 11)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            installed_runtime(root)
            data = core.read_json(root / "model-files.json")
            data["files"][0]["path"] = "../../outside.safetensors"
            core.atomic_json(root / "model-files.json", data)
            with self.assertRaisesRegex(core.QwenImage21Error, "外側"):
                core.runtime_manifest(root)


class QwenServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        isolate_local_assets(self, self.root)
        self.runtime = self.root / "runtime"
        installed_runtime(self.runtime)
        self.lease = Lease()
        self.residency = Residency()
        self.worker = FakeResident()
        self.studio = service.Studio(
            self.runtime,
            self.root / "outputs",
            ownership_factory=lambda: self.lease,
            release_vram=lambda: None,
            worker_factory=lambda *_: self.worker,
            residency=self.residency,
            poll_interval=0.01,
            cancel_grace=0.02,
        )
        self.addCleanup(self.studio.shutdown)

    def request(self, **kwargs):
        return core.Request("test", width=256, height=256, seed=123, **kwargs)

    def wait_done(self, identifier, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.studio.status(identifier, "owner")
            if state["done"]:
                return state
            time.sleep(0.01)
        self.fail(f"job did not finish: {self.studio.status(identifier, 'owner')}")

    def test_success_reuses_worker_and_locks_runtime_until_eviction(self):
        first = self.studio.start(self.request(), "owner")
        self.assertEqual(self.wait_done(first)["state"], "complete")
        self.assertFalse(self.lease.owned)
        self.assertFalse(self.worker.closed.is_set())
        self.assertEqual(self.studio.artifact(first, "owner").name, "output.png")
        with self.assertRaises(core.QwenImage21Error):
            core.runtime_lock(self.runtime)
        second = self.studio.start(self.request(precision="bf16"), "owner")
        self.assertEqual(self.wait_done(second)["state"], "complete")
        self.assertEqual(self.worker.starts, 2)
        self.assertEqual(self.worker.payload["precision"], "bf16")
        self.assertTrue(self.studio.status(first, "owner")["done"])
        self.residency.release_resource(service.ENGINE)
        self.assertTrue(self.worker.closed.is_set())
        core.runtime_lock(self.runtime).close()

    def test_resident_progress_follows_service_debug_level(self):
        logger = logging.getLogger(service.__name__)
        self.addCleanup(logger.setLevel, logger.level)
        for level in (logging.INFO, logging.DEBUG):
            logger.setLevel(level)
            identifier = self.studio.start(self.request(), "owner")
            self.assertEqual(self.wait_done(identifier)["state"], "complete")
            self.assertIs(self.worker.payload.get("verbose_progress", False), level == logging.DEBUG)

    def test_generation_selection_is_saved_only_in_isolated_fixture(self):
        from modules_forge import local_assets

        identifier = self.studio.start(self.request(precision="bf16"), "owner")
        self.assertEqual(self.wait_done(identifier)["state"], "complete")
        self.assertTrue(local_assets.LIBRARY.is_relative_to(self.root))
        self.assertTrue(local_assets.HASH_CACHE.is_relative_to(self.root))
        self.assertEqual(local_assets.selection("qwen21")["precision"], "bf16")

    def test_outpaint_snapshots_are_owned_by_the_same_service(self):
        source = self.root / "outpaint-upload.png"
        Image.new("RGB", (224, 256), (14, 28, 42)).save(source)
        with patch("modules_forge.qwen_image21.outpaint_lora.installed", return_value={}):
            identifier = self.studio.start(
                self.request(input_images=(str(source),), outpaint_version="v2", outpaint_margins=(16, 0, 16, 0)),
                "owner",
            )
        source.unlink()
        self.assertEqual(self.wait_done(identifier)["state"], "complete")
        payload = core.read_json(self.root / "outputs" / identifier / "request.json")
        from modules_forge.qwen_image21.outpaint_native import validate_snapshot

        validate_snapshot(payload, self.root / "outputs" / identifier)
        self.assertEqual(len(payload["input_images"]), 1)
        self.assertEqual(Path(payload["input_images"][0]).name, "outpaint-reference.png")
        with self.assertRaises(service.JobNotFound):
            self.studio.artifact(identifier, "another-browser")

    def test_validation_happens_before_gpu_acquisition(self):
        with self.assertRaises(core.QwenImage21Error):
            self.studio.start(self.request(input_images=(str(self.root / "missing.png"),)), "owner")
        self.assertFalse(self.lease.owned)
        self.assertEqual(self.lease.releases, 0)
        self.assertFalse(self.worker.started.is_set())

    def test_lora_snapshot_is_fixed_before_runtime_lock(self):
        path = self.root / "style.safetensors"
        path.write_bytes(b"original weights")
        infos = [{"name": str(path), "path": str(path)}]

        def changed_lock(runtime):
            path.write_bytes(b"modified weights")
            return core.runtime_lock(runtime)

        with (
            patch("modules_forge.qwen_image21.style_lora.validate_installed", return_value=infos),
            patch.object(service, "runtime_lock", side_effect=changed_lock),
        ):
            with self.assertRaisesRegex(ValueError, "LoRA.*changed"):
                self.studio.start(self.request(style_loras=({"name": str(path), "strength": 0.5},)), "owner")
        self.assertFalse(self.worker.started.is_set())
        self.assertFalse(self.lease.owned)
        self.assertEqual(self.lease.releases, 1)

    def test_outpaint_feather_rejected_before_gpu_acquisition(self):
        source = self.root / "small-outpaint.png"
        for size, pads, feather in (
            ((32, 32), (112, 112, 112, 112), 32),
            ((256, 256), (32, 0, 0, 0), 128),
        ):
            with self.subTest(size=size, feather=feather):
                Image.new("RGB", size).save(source)
                request = core.Request(
                    "outpaint",
                    width=size[0] + pads[0] + pads[2],
                    height=size[1] + pads[1] + pads[3],
                    input_images=(str(source),),
                    outpaint_version="none",
                    outpaint_margins=pads,
                    outpaint_feather=feather,
                )
                with self.assertRaisesRegex(core.QwenImage21Error, "境界ぼかし"):
                    self.studio.start(request, "owner")
                self.assertFalse(self.lease.owned)
                self.assertEqual(self.lease.releases, 0)
                self.assertFalse(self.worker.started.is_set())

    def test_no_lora_outpaint_needs_no_installed_adapter(self):
        source = self.root / "upload.png"
        Image.new("RGB", (224, 256), "red").save(source)
        with patch("modules_forge.qwen_image21.outpaint_lora.installed", side_effect=AssertionError("No adapter")):
            identifier = self.studio.start(
                self.request(input_images=(str(source),), outpaint_version="none", outpaint_margins=(16, 0, 16, 0)),
                "owner",
            )
        final = self.wait_done(identifier)
        self.assertEqual(final["state"], "complete")
        self.assertIn("Outpaint LoRAなし", final["message"])
        payload = core.read_json(self.root / "outputs" / identifier / "request.json")
        from modules_forge.qwen_image21.outpaint_native import validate_snapshot

        validate_snapshot(payload, self.root / "outputs" / identifier)

    def test_fun_control_map_is_copied_into_job_before_worker_starts(self):
        from modules_forge.qwen_image21 import fun_controlnet

        control = self.root / "pose.png"
        Image.new("RGB", (32, 32), "white").save(control)
        with patch.object(fun_controlnet, "installed", return_value={"path": str(control)}):
            identifier = self.studio.start(self.request(control_kind="pose", control_image=str(control)), "owner")
        self.assertEqual(self.wait_done(identifier)["state"], "complete")
        snapshot = core.read_json(self.studio.outputs / identifier / "request.json")
        control.unlink()
        self.assertEqual(snapshot["control_kind"], "pose")
        self.assertTrue(Path(snapshot["control_image"]).is_file())
        self.assertEqual(Path(snapshot["control_image"]).name, "control-source.png")

    def test_rewriter_model_required_only_for_enabled_t2i(self):
        with patch.object(service, "rewriter_manifest", side_effect=core.QwenImage21Error("missing rewriter")) as check:
            with self.assertRaisesRegex(core.QwenImage21Error, "missing rewriter"):
                self.studio.start(self.request(rewrite_prompt=True), "owner")
            self.assertEqual(check.call_count, 1)
            self.assertEqual(self.worker.starts, 0)
        image = self.root / "edit.png"
        Image.new("RGB", (16, 16)).save(image)
        with patch.object(service, "rewriter_manifest") as check:
            identifier = self.studio.start(self.request(rewrite_prompt=True, input_images=(str(image),)), "owner")
            self.assertEqual(self.wait_done(identifier)["state"], "complete")
        check.assert_not_called()
        self.assertFalse(self.lease.owned)
        self.assertEqual(self.lease.releases, 1)

    def test_failed_input_snapshot_and_lock_close_still_return_unused_gpu(self):
        lock = Mock()
        lock.close.side_effect = OSError("injected lock close failure")
        with (
            patch.object(service, "runtime_lock", return_value=lock),
            patch.object(service, "copy_inputs", side_effect=OSError("injected disk failure")),
        ):
            with self.assertRaises(OSError):
                self.studio.start(self.request(), "owner")
        self.assertFalse(self.lease.owned)
        self.assertEqual(self.lease.releases, 1)
        self.assertFalse(self.worker.started.is_set())
        lock.close.side_effect = None

    def test_cancel_owner_and_confirmed_exit_before_gpu_release(self):
        self.worker.mode = "wait"
        self.worker.allow_close.clear()
        identifier = self.studio.start(self.request(), "owner")
        self.assertTrue(self.worker.started.wait(2))
        self.assertFalse(self.studio.cancel(identifier, "other"))
        with self.assertRaises(service.JobNotFound):
            self.studio.status(identifier, "other")
        self.assertTrue(self.studio.cancel(identifier, "owner"))
        try:
            self.assertTrue(self.worker.close_attempt.wait(2))
            self.assertTrue(self.lease.owned)
            self.assertFalse(self.studio.status(identifier, "owner")["done"])
            with self.assertRaises(core.QwenImage21Error):
                self.studio.start(self.request(), "owner")
        finally:
            self.worker.allow_close.set()
        self.assertEqual(self.wait_done(identifier)["state"], "cancelled")
        self.assertTrue(self.worker.closed.is_set())
        self.assertFalse(self.lease.owned)
        self.assertFalse(self.studio.cancel(identifier, "owner"))
        self.assertLess(self.worker.polls, 30)
        core.runtime_lock(self.runtime).close()

    def test_start_failure_after_process_creation_keeps_gpu_until_exit(self):
        self.worker.mode = "start-failure"
        self.worker.allow_close.clear()
        identifier = self.studio.start(self.request(), "owner")
        try:
            self.assertTrue(self.worker.close_attempt.wait(2))
            self.assertTrue(self.lease.owned)
            self.assertFalse(self.studio.status(identifier, "owner")["done"])
        finally:
            self.worker.allow_close.set()
        state = self.wait_done(identifier)
        self.assertEqual(state["state"], "failed")
        self.assertIn("startup failure", state["message"])
        self.assertTrue(self.worker.closed.is_set())
        self.assertFalse(self.lease.owned)

    def test_failed_inference_closes_worker_and_releases_runtime(self):
        self.worker.mode = "error"
        identifier = self.studio.start(self.request(), "owner")
        self.assertEqual(self.wait_done(identifier)["state"], "failed")
        self.assertTrue(self.worker.closed.is_set())
        self.assertFalse(self.lease.owned)
        core.runtime_lock(self.runtime).close()

    def test_cancel_accepted_during_output_validation_is_honored(self):
        original_open = Image.open

        def cancel_on_validation(path, *args, **kwargs):
            if Path(path).name == "output.png":
                self.assertTrue(self.studio.cancel(Path(path).parent.name, "owner"))
            return original_open(path, *args, **kwargs)

        with patch.object(service.Image, "open", side_effect=cancel_on_validation):
            identifier = self.studio.start(self.request(), "owner")
            self.assertEqual(self.wait_done(identifier)["state"], "cancelled")
        self.assertTrue(self.worker.closed.is_set())
        self.assertNotIn(service.ENGINE, self.residency.resources)

    def test_poll_cannot_report_running_and_done_from_different_snapshots(self):
        job = service.Job("job", "owner", self.root)
        job.final = {"state": "complete", "message": "complete"}
        job.done = Mock()
        job.done.is_set.side_effect = [False, True, True]
        self.studio._jobs["job"] = job
        state = self.studio.status("job", "owner")
        self.assertEqual((state["state"], state["done"]), ("running", False))
        job.done.is_set.assert_called_once()
        self.studio._jobs.clear()

    def test_real_resident_process_completes_without_browser_poll_and_reuses(self):
        from modules_forge.resident_worker import ResidentWorker

        engine = self.root / "dummy_engine.py"
        engine.write_text(
            "import json\nfrom pathlib import Path\nfrom PIL import Image\ncount=0\n"
            "def resident_run(payload):\n"
            " global count\n count+=1\n d=Path(payload['job_dir'])\n"
            " r=json.loads((d/'request.json').read_text())\n"
            " Image.new('RGBA',(r['width'],r['height']),(10,20,30,50)).save(d/'output.png')\n"
            " (d/'result.json').write_text(json.dumps({'output_path':str(d/'output.png'),'count':count}))\n",
            encoding="utf-8",
        )

        class LocalResident(ResidentWorker):
            def start(self, python, script, environment, payload, log_path):
                return super().start(sys.executable, engine, environment, payload, log_path)

        self.studio._worker_factory = LocalResident
        first = self.studio.start(self.request(), "owner")
        self.assertTrue(self.studio._jobs[first].done.wait(15))
        first_state = self.studio.status(first, "owner")
        self.assertEqual(first_state["state"], "complete", first_state)
        process = self.studio._resident.process
        second = self.studio.start(self.request(), "owner")
        second_state = self.wait_done(second)
        self.assertEqual(second_state["state"], "complete", second_state)
        self.assertEqual(self.studio._resident.process.pid, process.pid)
        second_path = self.studio.artifact(second, "owner")
        self.assertEqual(core.read_json(second_path.with_name("result.json"))["count"], 2)
        self.residency.release_resource(service.ENGINE)
        self.assertIsNotNone(process.poll())


def load_ui():
    package = ModuleType("modules")
    callbacks = ModuleType("modules.script_callbacks")
    callbacks.on_ui_tabs = Mock()
    paths = ModuleType("modules.paths")
    paths.data_path, paths.script_path = str(ROOT), str(ROOT)
    package.script_callbacks = callbacks
    package.gradio_compat = gradio_compat
    path = ROOT / "extensions-builtin/qwen-image21-studio/scripts/qwen_image21_studio.py"
    spec = importlib.util.spec_from_file_location("_test_qwen_image21_ui", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"modules": package, "modules.script_callbacks": callbacks, "modules.paths": paths}):
        spec.loader.exec_module(module)
    return module


class QwenUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ui = load_ui()

    def test_local_setup_never_selects_standard_denoiser_download(self):
        for components, expected in (("", "--components-only"), ("X:/shared", "--runtime-only")):
            process = Mock()
            process.stdout = iter(["prepared\n"])
            process.wait.return_value = 0
            process.__enter__ = Mock(return_value=process)
            process.__exit__ = Mock(return_value=False)
            with patch.object(self.ui.subprocess, "Popen", return_value=process) as popen:
                updates = list(self.ui.prepare_local_environment("X:/custom/model.gguf", components))
            self.assertIn(expected, popen.call_args.args[0])
            self.assertIn("完了", updates[-1][0])
            self.assertTrue(updates[-1][1]["interactive"])

    def test_fresh_official_only_install_is_selected_without_changing_normal_preference(self):
        from modules_forge.qwen_image21 import turbo

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            specs = installed_official_runtime(root)
            with patch.object(turbo, "OFFICIAL_FILES", specs), patch.object(self.ui, "RUNTIME", root):
                with self.subTest(source="official-only"):
                    self.assertEqual(self.ui.default_precision(), "turbo_official_int8")
                    with (
                        patch("modules_forge.local_assets.selection", return_value={}),
                        patch.object(self.ui, "saved_status", return_value="installed"),
                    ):
                        tab = self.ui.on_ui_tabs()[0][0]
                    props = {
                        item["props"].get("elem_id"): item["props"] for item in tab.get_config_file()["components"]
                    }
                    self.assertEqual(props["qwen21-precision"]["value"], "turbo_official_int8")
                    self.assertEqual((props["qwen21-steps"]["value"], props["qwen21-steps"]["interactive"]), (8, True))
                with self.subTest(source="normal-full-added"):
                    weights = root / "model/transformer/weights.safetensors"
                    weights.write_bytes(b"test weights")
                    inventory = core.read_json(root / "model-files.json")
                    inventory["files"].append(
                        {"path": "transformer/weights.safetensors", "size": weights.stat().st_size}
                    )
                    core.atomic_json(root / "model-files.json", inventory)
                    self.assertEqual(self.ui.default_precision(), "int8")

    def test_real_ui_builds_and_all_callbacks_are_private(self):
        tab, label, identifier = self.ui.on_ui_tabs()[0]
        self.assertEqual((label, identifier), ("Qwen Image 2.1", "qwen_image21_studio"))
        config = tab.get_config_file()
        for function in tab.fns.values():
            self.assertEqual(function.api_visibility, "private")
        props = {item["props"].get("elem_id"): item["props"] for item in config["components"]}
        self.assertEqual(props["qwen21-references"]["type"], "filepath")
        self.assertEqual(props["qwen21-references"]["sources"], ["upload", "clipboard"])
        component_types = {item["props"].get("elem_id"): item["type"] for item in config["components"]}
        self.assertEqual(component_types["qwen21-steps"], "number")
        self.assertEqual(props["qwen21-steps"]["minimum"], 1)
        self.assertIsNone(props["qwen21-steps"].get("maximum"))
        self.assertEqual(component_types["qwen21-control-strength"], "number")
        self.assertIsNone(props["qwen21-control-strength"].get("minimum"))
        self.assertIsNone(props["qwen21-control-strength"].get("maximum"))
        self.assertFalse(props["qwen21-reference-controls"]["visible"])
        output = next(component for component in tab.blocks.values() if isinstance(component, gr.Image))
        self.assertIsNone(output.image_mode)
        self.assertFalse(props["qwen21-stop"]["interactive"])
        self.assertFalse(props["qwen21-rewrite-prompt"]["value"])
        self.assertEqual(
            [value for _, value in props["qwen21-precision"]["choices"]],
            [
                "base_q4_k_m",
                "w4a8",
                "int8",
                "bf16",
                "turbo_official_w4a8",
                "turbo_official_int8",
                "turbo_official_bf16",
                "turbo_q4_k_m",
                "turbo_bf16",
            ],
        )
        labels = dict((value, label) for label, value in props["qwen21-precision"]["choices"])
        for precision in ("turbo_official_w4a8", "turbo_official_int8", "turbo_official_bf16"):
            self.assertIn("公式Turbo", labels[precision])
            self.assertIn("8 steps", labels[precision])
        self.assertIn("Viggle Turbo", labels["turbo_bf16"])
        self.assertIn("Viggle Turbo", labels["turbo_q4_k_m"])
        self.assertEqual(self.ui.profile_settings("turbo_q4_k_m", "int8")[0]["value"], 4)
        self.assertTrue(self.ui.profile_settings("turbo_q4_k_m", "int8")[2]["interactive"])
        self.assertEqual(self.ui.profile_settings("turbo_q4_k_m", "int8", True)[0]["value"], 4)
        self.assertNotIn("value", self.ui.profile_settings("turbo_q4_k_m", "int8", True)[2])
        self.assertTrue(self.ui.profile_settings("turbo_q4_k_m", "int8", True)[2]["interactive"])
        self.assertEqual(self.ui.fun_acc_settings(False, "turbo_q4_k_m", 31)[1]["value"], 31)
        self.assertTrue(self.ui.fun_acc_settings(False, "turbo_q4_k_m", 31)[1]["interactive"])
        self.assertNotIn("value", self.ui.profile_settings("bf16", "int8")[0])
        self.assertEqual(self.ui.profile_settings("int8", "turbo_q4_k_m")[0]["value"], 40)
        self.assertEqual(self.ui.profile_settings("base_q4_k_m", "turbo_q4_k_m")[0]["value"], 40)
        self.assertTrue(self.ui.profile_settings("base_q4_k_m", "turbo_q4_k_m")[2]["interactive"])
        links = "\n".join(item["props"].get("value", "") for item in config["components"] if item["type"] == "markdown")
        self.assertIn("https://huggingface.co/Viggle/Qwen-Image-2.1-viggle-turbo", links)
        self.assertIn("https://huggingface.co/Abiray/Qwen-Image-2.1-viggle-4-steps-turbo-GGUF", links)
        self.assertIn("https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo", links)
        self.assertFalse(props["qwen21-effective-prompt"]["interactive"])
        self.assertEqual(gr.utils.get_type_hints(self.ui.start)["request"], gr.Request)
        files = next(component for component in tab.blocks.values() if isinstance(component, gr.File))
        self.assertEqual(files.visible, "hidden")

    def test_official_turbo_callbacks_suggest_steps_without_locking_the_controls(self):
        browser = gr.Request(session_hash="official-turbo")
        for quantization in ("int8", "w4a8", "bf16"):
            precision = f"turbo_official_{quantization}"
            with self.subTest(precision=precision):
                steps, _, fun_acc = self.ui.profile_settings(precision, "int8", False)
                self.assertEqual(steps["value"], 8)
                self.assertTrue(steps["interactive"])
                self.assertNotIn("value", fun_acc)
                self.assertTrue(fun_acc["interactive"])
                self.assertNotIn("value", self.ui.profile_settings(precision, precision)[0])
                self.assertEqual(self.ui.fun_acc_settings(False, precision, 31)[1]["value"], 31)
                accelerated, _, fun_acc = self.ui.profile_settings(precision, "int8", True)
                self.assertEqual((accelerated["value"], accelerated["interactive"]), (4, False))
                self.assertTrue(fun_acc["interactive"])
                self.assertEqual(self.ui.profile_settings("int8", precision)[0]["value"], 40)
                with patch.object(self.ui, "saved_status", return_value="saved"):
                    _, button = self.ui.model_save_status(precision, "", browser)
                self.assertEqual(button["interactive"], quantization != "bf16")
        with (
            patch("modules_forge.local_assets.selection", return_value={"precision": "turbo_official_int8"}),
            patch.object(self.ui, "saved_status", return_value="saved"),
        ):
            tab = self.ui.on_ui_tabs()[0][0]
        props = {item["props"].get("elem_id"): item["props"] for item in tab.get_config_file()["components"]}
        self.assertEqual((props["qwen21-steps"]["value"], props["qwen21-steps"]["interactive"]), (8, True))
        self.assertTrue(props["qwen21-fun-acc"]["interactive"])
        for precision in ("int8", "turbo_official_int8", "turbo_q4_k_m"):
            accelerated = self.ui.fun_acc_settings(True, precision, 31)
            self.assertEqual((accelerated[1]["value"], accelerated[1]["interactive"]), (4, False))
            self.assertNotIn("value", accelerated[0])
            self.assertNotIn("value", accelerated[2])
            self.assertTrue(accelerated[2]["interactive"])

    def test_generation_summary_uses_the_requested_steps_except_for_fun_acc(self):
        for precision in (
            "turbo_official_int8",
            "turbo_official_w4a8",
            "turbo_official_bf16",
            "turbo_bf16",
            "turbo_q4_k_m",
        ):
            with self.subTest(precision=precision):
                self.assertIn("31 steps", self.ui.generation_summary(precision, 31, "1024x1024"))
                self.assertNotIn("value", self.ui.profile_settings(precision, precision)[0])
        self.assertIn("4 steps", self.ui.generation_summary("int8", 40, "1024x1024", fun_acc=True))
        self.assertIn("31 steps", self.ui.generation_summary("int8", 31, "1024x1024"))

    def test_remembered_step_state_survives_fun_acc_and_repeated_model_changes(self):
        tab = self.ui.on_ui_tabs()[0][0]
        remembered = next(
            function.fn
            for function in tab.fns.values()
            if len(function.inputs) == 3
            and [getattr(item, "elem_id", None) for item in function.inputs[:2]] == ["qwen21-steps", "qwen21-fun-acc"]
        )
        for requested_steps in (4, 31, 101):
            with self.subTest(steps=requested_steps):
                state = remembered(requested_steps, False, 40)
                self.assertEqual(state, requested_steps)
                accelerated_steps = self.ui.fun_acc_settings(True, "int8", state)[1]["value"]
                for precision in ("turbo_official_int8", "turbo_q4_k_m", "bf16", "bf16"):
                    state = remembered(accelerated_steps, True, state)
                    accelerated_steps = self.ui.profile_settings(precision, "int8", True)[0]["value"]
                    self.assertEqual((accelerated_steps, state), (4, requested_steps))
                restored = self.ui.fun_acc_settings(False, "bf16", state)[1]
                self.assertEqual((restored["value"], restored["interactive"]), (requested_steps, True))
                self.assertEqual(remembered(restored["value"], False, state), requested_steps)

    def test_sampling_recommendation_popup_does_not_stop_a_requested_generation(self):
        browser = gr.Request(session_hash="sampling-freedom")
        with (
            patch.object(self.ui.STUDIO, "start", return_value="job") as started,
            patch.object(self.ui, "sampling_recommendations", return_value=["推奨は8 stepsです。"]),
            patch.object(self.ui.gr, "Warning") as warning,
        ):
            result = self.ui.start("test", [], "1024x1024", False, "turbo_official_int8", "cpu_offload", 7, 31, browser)
        self.assertEqual(result[0], "job")
        self.assertEqual(started.call_args.args[0].steps, 31)
        warning.assert_called_once_with("推奨は8 stepsです。")

    def test_fun_acc_start_uses_four_steps_while_the_disabled_input_update_is_pending(self):
        browser = gr.Request(session_hash="sampling-freedom")
        with (
            patch.object(self.ui.STUDIO, "start", return_value="job") as started,
            patch.object(self.ui.gr, "Warning"),
        ):
            result = self.ui.start(
                "test", [], "1024x1024", False, "turbo_official_int8", "offload", 7, 31, browser, fun_acc=True
            )
        self.assertEqual(result[0], "job")
        self.assertEqual(started.call_args.args[0].steps, 4)
        self.assertTrue(started.call_args.args[0].fun_acc)

    def test_reorder_remove_and_owner_bound_result_reuse(self):
        gallery = [("first.png", None), ("second.png", None)]
        self.assertFalse(self.ui.reference_controls_visibility([])["visible"])
        self.assertTrue(self.ui.reference_controls_visibility(gallery)["visible"])
        update, selected = self.ui.move_reference(gallery, 1, -1)
        self.assertEqual(self.ui.reference_paths(update.constructor_args["value"]), ["second.png", "first.png"])
        self.assertEqual(selected, 0)
        update, selected, controls = self.ui.remove_reference(update.constructor_args["value"], selected)
        self.assertTrue(controls["visible"])
        self.assertEqual(self.ui.reference_paths(update.constructor_args["value"]), ["first.png"])
        request = SimpleNamespace(session_hash="session", username="user")
        with patch.object(self.ui.STUDIO, "artifact", return_value=Path("output.png")) as artifact:
            update, selected, controls = self.ui.use_result("job-id", update.constructor_args["value"], request)
        self.assertTrue(controls["visible"])
        artifact.assert_called_once_with("job-id", "user:session")
        self.assertEqual(self.ui.reference_paths(update.constructor_args["value"]), ["first.png", "output.png"])
        self.assertEqual(selected, 1)
        _, _, controls = self.ui.remove_reference([("only.png", None)], 0)
        self.assertFalse(controls["visible"])

    def test_invalid_start_does_not_reset_another_running_job(self):
        request = SimpleNamespace(session_hash="session", username=None)
        with patch.object(self.ui.STUDIO, "start", side_effect=core.QwenImage21Error("実行中")):
            result = self.ui.start("test", [], "1024x1024", False, "int8", "offload", "-1", 40, request)
        self.assertEqual(result[0], {"__type__": "update"})
        self.assertIn("実行中", result[1])
        self.assertNotIn("interactive", result[2])

    def test_completed_poll_reveals_both_downloads_and_stops_timer(self):
        request = SimpleNamespace(session_hash="session", username=None)
        output = Path("completed-job/output.png").resolve()
        state = {
            "done": True,
            "state": "complete",
            "message": "完了",
            "elapsed": 2.5,
            "effective_prompt": "Expanded scene",
            "output_path": str(output),
        }
        with (
            patch.object(self.ui.STUDIO, "status", return_value=state) as status,
            patch.object(self.ui.STUDIO, "artifact", return_value=output),
            patch.object(self.ui, "saved_status", return_value="saved") as saved,
        ):
            result = self.ui.poll_generation("completed-job", request, "preferred", "int8", [], [])
        status.assert_called_once_with("completed-job", ":session")
        saved.assert_called_once_with(self.ui.RUNTIME, "int8")
        self.assertIn('data-result="qwen21-output"', result[10])
        self.assertNotIn("Expanded scene", result[10])
        self.assertNotIn("output.png", result[10])
        self.assertEqual(result[13], "saved")
        self.assertEqual(result[4], {"__type__": "update", "value": str(output), "label": "生成結果"})
        self.assertEqual(
            result[5],
            {"__type__": "update", "visible": True, "value": [str(output), str(output.with_name("result.json"))]},
        )
        self.assertFalse(result[3]["active"])
        self.assertTrue(result[6]["interactive"])
        self.assertEqual(result[9]["value"], "Expanded scene")

    def test_saved_model_check_failure_does_not_lose_a_completed_image(self):
        state = {"done": True, "state": "complete", "message": "完了", "elapsed": 1}
        with (
            patch.object(self.ui.STUDIO, "status", return_value=state),
            patch.object(self.ui.STUDIO, "artifact", return_value=Path("job/output.png")),
            patch.object(self.ui, "saved_status", side_effect=OSError("確認失敗")),
        ):
            result = self.ui.poll_generation("job", gr.Request(session_hash="owner"), "preferred", "int8")
        self.assertFalse(result[3]["active"])
        self.assertTrue(result[5]["visible"])
        self.assertIn("確認失敗", result[13])

    def test_terminal_tick_stops_without_exposing_another_session_or_error_paths(self):
        request = gr.Request(username="user", session_hash="browser")
        for stage in ("failed", "cancelled", "missing"):
            state = {"done": True, "state": stage, "message": "停止 <report> /tmp/private/worker.log", "elapsed": 1}
            missing = service.JobNotFound("gone") if stage == "missing" else None
            with (
                self.subTest(stage=stage),
                patch.object(self.ui.STUDIO, "status", return_value=state, side_effect=missing) as status,
                patch.object(self.ui, "saved_status") as saved,
            ):
                result = self.ui.poll_generation("job", request, "preferred", "int8", [], [])
                status.assert_called_once_with("job", "user:browser")
                saved.assert_not_called()
                self.assertTrue(result[1]["interactive"])
                self.assertFalse(result[2]["interactive"])
                self.assertFalse(result[3]["active"])
                if missing:
                    self.assertEqual(result[0], "gone")
                    self.assertEqual(result[10], '<span data-state="idle"></span>')
                else:
                    self.assertIn(state["message"], result[0])
                    self.assertIn(f'data-state="{stage}"', result[10])
                    self.assertIn("&lt;report&gt;", result[10])
                    self.assertNotIn("worker.log", result[10])

    def test_new_generation_hides_downloads_without_unmounting(self):
        request = SimpleNamespace(session_hash="session", username=None)
        with patch.object(self.ui.STUDIO, "start", return_value="new-job"):
            result = self.ui.start("test", [], "1024x1024", False, "int8", "offload", "-1", 40, request)
        self.assertEqual(result[6], {"__type__": "update", "value": None, "visible": "hidden"})
        self.assertTrue(result[4]["active"])


if __name__ == "__main__":
    unittest.main()
