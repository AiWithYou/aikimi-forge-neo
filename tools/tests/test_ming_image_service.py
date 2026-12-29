import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from modules_forge.ming_image import core, inference, references, service
from modules_forge.ming_image.service import SERVICE
from tools.tests.test_moss_image_service import (
    check_invalid_references,
    check_snapshot_files,
    forbid_snapshot_reads,
    guard_reference_reads,
)


class ContractTests(unittest.TestCase):
    def test_snapshot_hashes_stripped_rgba_in_order_without_rereading(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source = Image.new("RGBA", (32, 16), (1, 2, 3, 4))
        source.putpixel((0, 0), (5, 6, 7, 0))
        source.getexif()[274] = 6
        source.info["icc_profile"] = b"input profile"
        expected = Image.new("RGBA", (16, 32), (1, 2, 3, 4))
        expected.putpixel((15, 0), (5, 6, 7, 0))
        second = Image.new("RGB", (16, 16), "blue")
        request = {"images": [source, second]}
        with forbid_snapshot_reads():
            references.snapshot(root, request)
        self.assertEqual(request["images"], ["reference-0.png", "reference-1.png"])
        check_snapshot_files(self, root, request, [expected, second.convert("RGBA")])
        self.assertEqual(source.info["icc_profile"], b"input profile")
        self.assertEqual(source.getpixel((0, 0)), (5, 6, 7, 0))

    def test_reference_pixels_are_loaded_only_before_generation(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        output = root / "public"
        reference = Image.new("RGBA", (32, 16), (1, 2, 3, 4))
        request = core.validate_request(
            dict(prompt="fox", mode="img2img", images=[reference], width=512, height=512, transparent=True)
        )
        references.snapshot(root, request)
        opened = []

        def generate(request, progress, check, images):
            self.assertEqual(images[0].getpixel((0, 0)), (1, 2, 3, 4))
            guard_reference_reads(self, opened)
            return Image.new("RGBA", (512, 512))

        with patch.object(core, "model_ready", return_value=True):
            inference.Runner(root, SimpleNamespace(generate=generate)).run(output, request, work_dir=root)
        self.assertEqual(opened, [(32, 16)])
        service.Service.validate_result(output, root, request)
        self.assertEqual(opened, [(32, 16)] * 2)

    def test_invalid_reference_snapshots_are_rejected(self):
        check_invalid_references(self, references, core.MingImageError)

    def test_rgb_snapshot_is_rejected_even_with_matching_hash(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "reference-0.png"
        Image.new("RGB", (16, 16)).save(path)
        request = {"images": [path.name], "reference_sha256": [hashlib.sha256(path.read_bytes()).hexdigest()]}
        with self.assertRaisesRegex(core.MingImageError, "RGBA"):
            references.load(root, request)
        with self.assertRaisesRegex(core.MingImageError, "RGBA"):
            references.verify(root, request)

    def test_unknown_job(self):
        assert SERVICE.poll("unknown") == {"status": "idle"}

    def test_cancel_before_worker_start_releases_lease_and_records_status(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            instance = service.Service(root=root, outputs=root / "outputs", worker_root=root / "cache")
            lease = Mock()
            with (
                patch("modules_forge.gpu_ownership.GPUOwnership", return_value=lease),
                patch.object(service, "model_ready", return_value=True),
                patch.object(service.threading.Thread, "start"),
            ):
                job = instance.start(dict(prompt="poster", profile="comfy_org_w4a8"))
            lease.acquire.assert_called_once_with(False)
            self.assertEqual(lease.engine, "ming-image")
            instance.cancel(job)
            instance.execute(instance.jobs[job], lease)
            self.assertEqual(instance.poll(job)["status"], "cancelled")
            lease.release.assert_called_once_with()
            self.assertFalse((root / "outputs" / job / "output.png").exists())

    def test_unresponsive_worker_stops_before_artifact_cleanup_and_unlock(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            instance = service.Service(outputs=root / "outputs", worker_root=root / "cache")
            lease = Mock()
            with (
                patch("modules_forge.gpu_ownership.GPUOwnership", return_value=lease),
                patch.object(service, "model_ready", return_value=True),
                patch.object(service.threading.Thread, "start"),
                patch.object(service.gpu_fault, "STATE") as fault,
                patch("modules_forge.gpu_ownership.release_forge_vram"),
                patch("modules_forge.gpu_residency.register"),
                patch.object(service, "CANCEL_GRACE_SECONDS", 0),
            ):
                instance.worker = Mock()
                fault.blocked.return_value = False
                job = instance.start(dict(prompt="api_key=dummy-secret", profile="comfy_org_w4a8"))
                directory = instance.outputs / job
                private = root / "cache/jobs" / job
                self.assertTrue((private / "request.json").is_file())
                self.assertFalse((directory / "request.json").exists())
                artifact = directory / "output.png"
                artifact.touch()
                instance.worker.start.side_effect = lambda *args: instance.cancel(job)
                instance.worker.result.side_effect = [None, None, AssertionError("cancel timed out")]
                events = []
                instance.worker.close.side_effect = lambda: events.append(("stop", artifact.exists()))

                def unlock(before_unlock):
                    events.append(("unlock", artifact.exists(), private.exists()))
                    before_unlock()

                lease.release.side_effect = unlock
                unlink = Path.unlink
                locked = True

                def transient_lock(path, **kwargs):
                    nonlocal locked
                    if path == artifact and locked:
                        locked = False
                        raise PermissionError("output still open")
                    unlink(path, **kwargs)

                with patch.object(Path, "unlink", transient_lock):
                    instance.execute(instance.jobs[job], lease)
                self.assertEqual(instance.poll(job)["status"], "cancelled")
                lease.release.assert_called_once()
                self.assertEqual(events, [("stop", True), ("unlock", False, False)])

    def test_worker_entrypoint_cleans_private_data_on_success_and_failure(self):
        from tools import ming_image_worker

        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                instance = service.Service(root=root, outputs=root / "outputs", worker_root=root / "cache")
                runtime = Mock()
                runtime.generate.return_value = Image.new("RGBA", (512, 512), (0, 0, 0, 255))
                if fail:
                    runtime.generate.side_effect = ValueError("private worker failure")
                with (
                    patch.object(service, "model_ready", return_value=True),
                    patch.object(core, "model_ready", return_value=True),
                    patch.object(service.threading.Thread, "start"),
                    patch.object(service.gpu_fault, "STATE") as fault,
                    patch("modules_forge.gpu_ownership.GPUOwnership") as ownership,
                    patch("modules_forge.gpu_ownership.release_forge_vram"),
                    patch("modules_forge.gpu_residency.register"),
                    patch.object(ming_image_worker, "_runner", inference.Runner(root, runtime)),
                    patch.object(ming_image_worker, "_root", root.resolve()),
                ):
                    instance.worker = Mock()
                    fault.blocked.return_value = False
                    instance.worker.start.side_effect = lambda python, script, env, payload, log: (
                        ming_image_worker.resident_run(payload)
                    )
                    instance.worker.result.return_value = {"ok": True}
                    job = instance.start(
                        dict(
                            profile="comfy_org_w4a8",
                            prompt="api_key=dummy-secret",
                            width=512,
                            height=512,
                            transparent=True,
                        )
                    )
                    instance.execute(instance.jobs[job], ownership.return_value)
                    record = instance.poll(job)
                    self.assertEqual(record["status"], "error" if fail else "complete")
                    self.assertFalse((root / "cache/jobs" / job).exists())
                    directory = instance.outputs / job
                    self.assertEqual(
                        {p.name for p in directory.iterdir()},
                        {"result.json"} if fail else {"output.png", "result.json"},
                    )
                    public = (directory / "result.json").read_text(encoding="utf-8")
                    self.assertNotIn("dummy-secret", public)
                    self.assertNotIn(root.as_posix(), public.replace("\\", "/"))
