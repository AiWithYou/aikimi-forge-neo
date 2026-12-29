"""Validate output pixels, reference hashes and header sizes before releasing the GPU lease."""

import hashlib
import json
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from PIL import Image, PngImagePlugin, UnidentifiedImageError

from modules_forge.flux3_klein import conditioning
from modules_forge.flux3_klein.core import Flux3Error, validate_request
from modules_forge.flux3_klein.service import Service
from tools.tests.test_moss_image_service import check_snapshot_files, forbid_snapshot_reads


def write_result(root, references, output_size, **options):
    paths = [str(path) for path in references]
    request = validate_request({"prompt": "a fox", "seed": 7, "images": paths, **options})
    request["reference_sha256"] = [hashlib.sha256(path.read_bytes()).hexdigest() for path in references]
    record = {key: request[key] for key in ("model", "precision", "steps", "cfg", "seed", "boxes")}
    record.update(
        input_prompt=request["prompt"],
        prompt=request["prompt"],
        reference_hashes=request["reference_sha256"],
        width=output_size[0],
        height=output_size[1],
        lora=None,
    )
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("flux3_klein", json.dumps(record))
    Image.new("RGB", output_size).save(root / "output.png", pnginfo=metadata)
    (root / "request.json").write_text(json.dumps(request), encoding="utf-8")
    record["image_path"] = str(root / "output.png")
    (root / "result.json").write_text(json.dumps(record), encoding="utf-8")


class ServiceTests(unittest.TestCase):
    def test_redirected_output_ancestor_is_rejected_before_acquiring_gpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            service = Service(root, outputs=root / "outputs")
            original = Path.lstat

            def redirected(path):
                return (
                    SimpleNamespace(st_mode=stat.S_IFDIR, st_reparse_tag=0xA0000003) if path == root else original(path)
                )

            with (
                patch.object(Path, "lstat", redirected),
                patch("modules_forge.flux3_klein.service.model_ready", return_value=True),
                patch("modules_forge.gpu_ownership.GPUOwnership") as ownership,
                patch("modules_forge.flux3_klein.service.threading.Thread"),
            ):
                with self.assertRaises(ValueError):
                    service.start({"prompt": "a fox"})
                ownership.assert_not_called()
            self.assertFalse(service.outputs.exists())

    def test_completion_during_poll_keeps_one_consistent_snapshot(self):
        from modules_forge.flux3_klein.api import public_result

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            service = Service(root)
            job = {"id": "job", "directory": str(root), "status": "running", "error": ""}
            service.jobs["job"] = job
            original = Path.read_text

            def finish_during_progress(path, *args, **kwargs):
                if path == root / "progress.json":
                    with service._guard:
                        job["status"] = "complete"
                    return json.dumps({"stage": "complete", "current": 1, "total": 1})
                return original(path, *args, **kwargs)

            with patch.object(Path, "read_text", finish_during_progress):
                result = service.poll("job")
            self.assertEqual(result["status"], "running")
            self.assertNotIn("files", result)
            self.assertEqual(public_result(result)["status"], "running")
            Image.new("RGB", (64, 64)).save(root / "output.png")
            (root / "result.json").write_text(
                json.dumps({"image_path": str(root / "output.png"), "width": 64, "height": 64}), encoding="utf-8"
            )
            self.assertIn("image", public_result(service.poll("job")))

    def test_transparent_reference_pixels_survive_until_stage_preprocessing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            service = Service(root, outputs=root / "outputs")
            lease = Mock()
            lease.acquire.return_value = True
            with (
                patch("modules_forge.flux3_klein.service.model_ready", return_value=True),
                patch("modules_forge.gpu_ownership.GPUOwnership", return_value=lease),
                patch("modules_forge.flux3_klein.service.threading.Thread"),
            ):
                identifier = service.start({"prompt": "a fox", "images": [Image.new("RGBA", (64, 64), (255, 0, 0, 0))]})
            request = json.loads((root / "outputs" / identifier / "request.json").read_text(encoding="utf-8"))
            with Image.open(request["images"][0]) as image:
                self.assertEqual(image.mode, "RGBA")
                self.assertEqual(image.getpixel((0, 0)), (255, 0, 0, 0))

    def test_snapshot_hashes_oriented_rgba_in_order_without_rereading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            service = Service(root, outputs=root / "outputs")
            lease = Mock()
            lease.acquire.return_value = True
            source = Image.new("RGB", (32, 16), "red")
            source.putpixel((0, 0), (0, 255, 0))
            source.getexif()[274] = 6
            source.info["icc_profile"] = b"input profile"
            expected = source.transpose(Image.Transpose.ROTATE_270).convert("RGBA")
            second = Image.new("RGBA", (16, 16), (0, 0, 255, 128))
            with (
                patch("modules_forge.flux3_klein.service.model_ready", return_value=True),
                patch("modules_forge.gpu_ownership.GPUOwnership", return_value=lease),
                patch("modules_forge.flux3_klein.service.threading.Thread"),
                forbid_snapshot_reads(),
            ):
                job = service.start({"prompt": "preserve order", "pup": False, "images": [source, second]})
            directory = service.outputs / job
            request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
            self.assertEqual(request["images"], [str(directory / f"reference-{i:02d}.png") for i in range(2)])
            check_snapshot_files(self, directory, request, [expected, second])
            self.assertEqual(source.getpixel((0, 0)), (0, 255, 0))

    def test_caller_paths_are_rejected_without_reading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            service = Service(root)
            with (
                patch("modules_forge.flux3_klein.service.Image.open") as opener,
                self.assertRaisesRegex(ValueError, "アップロード"),
            ):
                service.start({"prompt": "test", "images": ["C:/private.png"]})
            opener.assert_not_called()

    def test_spawn_failure_confirms_exit_before_releasing(self):
        events = []
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            service = Service(root)
            service.worker = Mock()
            service.worker.start.side_effect = RuntimeError("spawn failed")
            service.worker.close.side_effect = lambda: events.append("stopped")
            lease = Mock()
            lease.release.side_effect = lambda: events.append("released")
            job = {"id": "job", "directory": str(root), "status": "running", "error": ""}
            with patch("modules_forge.gpu_ownership.release_forge_vram"), patch("modules_forge.gpu_residency.register"):
                service.execute(job, lease)
            self.assertEqual(events, ["stopped", "released"])
            self.assertEqual(job["status"], "error")

    def test_success_requires_a_real_png_and_matching_dimensions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            service = Service(root)
            Image.new("RGB", (64, 64)).save(root / "output.png")
            (root / "result.json").write_text(
                json.dumps({"image_path": str(root / "output.png"), "width": 128, "height": 64}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "サイズ"):
                service.validate_result(root)

    def test_validation_reads_each_reference_once_and_only_decodes_the_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            references = [root / f"reference-{i:02d}.png" for i in range(2)]
            for path, size in zip(references, [(101, 75), (80, 64)], strict=True):
                Image.new("RGBA", size).save(path)
            original_open = Path.open
            streams = []

            def track_open(path, *args, **kwargs):
                stream = original_open(path, *args, **kwargs)
                if path in references:
                    streams.append(stream)
                return stream

            for count, output_size in ((1, (101, 75)), (2, (96, 64))):
                paths = references[:count]
                write_result(root, paths, output_size)
                streams.clear()
                with (
                    self.subTest(count=count),
                    patch.object(Path, "open", track_open),
                    patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digest,
                    patch.object(Image, "open", wraps=Image.open) as opened,
                    patch.object(Image.Image, "load", autospec=True, side_effect=Image.Image.load) as loaded,
                    patch.object(conditioning, "prepare_images", wraps=conditioning.prepare_images) as prepared,
                ):
                    self.assertEqual(Service.validate_result(root)["seed"], 7)
                    self.assertEqual([Path(stream.name) for stream in streams], paths)
                    self.assertEqual(digest.call_args_list, [call(stream, "sha256") for stream in streams])
                    sources = [entry.args[0] for entry in opened.call_args_list]
                    self.assertEqual(sources, [root / "output.png", *streams])
                    filenames = {getattr(args[0], "filename", "") for args, _ in loaded.call_args_list}
                    self.assertEqual(filenames, {str(root / "output.png")})
                    prepared.assert_not_called()

    def test_completion_rechecks_reference_content_and_redirects(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            reference = root / "reference-00.png"
            Image.new("RGB", (64, 64), "red").save(reference)
            write_result(root, [reference], (64, 64), width=64, height=64)
            self.assertEqual(Service.validate_result(root)["seed"], 7)
            original = Path.lstat

            def redirected(path):
                return SimpleNamespace(st_mode=stat.S_IFLNK) if path == reference else original(path)

            with self.subTest(mutation="redirect"), patch.object(Path, "lstat", redirected):
                with self.assertRaisesRegex(ValueError, "linked paths"):
                    Service.validate_result(root)
            Image.new("RGB", (64, 64), "blue").save(reference)
            with (
                self.subTest(mutation="pixels"),
                self.assertRaisesRegex(Flux3Error, "参照画像が元の入力と一致しません"),
            ):
                Service.validate_result(root)

    def test_validation_preserves_unreadable_and_non_image_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            reference = root / "reference-00.png"
            reference.write_bytes(b"not an image")
            write_result(root, [reference], (64, 64))
            with self.assertRaises(UnidentifiedImageError) as original:
                Image.open(reference)
            with self.assertRaises(UnidentifiedImageError) as invalid:
                Service.validate_result(root)
            self.assertEqual(invalid.exception.args, original.exception.args)
            reference.unlink()
            with self.assertRaises(FileNotFoundError):
                Service.validate_result(root)

    def test_validation_checks_exif_crop_and_explicit_output_dimensions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            reference = root / "reference-00.png"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (101, 75)).save(reference, exif=exif)
            write_result(root, [reference], (75, 101))
            self.assertEqual(Service.validate_result(root)["seed"], 7)
            for size, options in (((101, 75), {}), ((80, 112), {}), ((75, 101), {"width": 128, "height": 64})):
                with self.subTest(size=size, options=options):
                    write_result(root, [reference], size, **options)
                    with self.assertRaisesRegex(Flux3Error, "出力サイズが元の生成条件と一致しません"):
                        Service.validate_result(root)

    def test_worker_result_must_match_the_original_request(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            service = Service(root)
            request = {
                "prompt": "a fox",
                "model": "distilled",
                "precision": "int8",
                "steps": 16,
                "cfg": 1,
                "seed": 7,
                "images": [],
                "reference_sha256": [],
                "width": 64,
                "height": 64,
                "boxes": [],
            }
            record = {
                "input_prompt": "a fox",
                "prompt": "a fox",
                "model": "distilled",
                "precision": "int8",
                "steps": 16,
                "cfg": 1,
                "seed": 42,
                "width": 64,
                "height": 64,
                "boxes": [],
                "reference_hashes": [],
            }
            (root / "request.json").write_text(json.dumps(request), encoding="utf-8")
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("flux3_klein", json.dumps(record))
            Image.new("RGB", (64, 64)).save(root / "output.png", pnginfo=metadata)
            (root / "result.json").write_text(
                json.dumps({**record, "image_path": str(root / "output.png")}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "生成条件"):
                service.validate_result(root)
            record["seed"] = 7
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("flux3_klein", json.dumps(record))
            Image.new("RGB", (64, 64)).save(root / "output.png", pnginfo=metadata)
            (root / "result.json").write_text(
                json.dumps({**record, "image_path": str(root / "output.png")}), encoding="utf-8"
            )
            self.assertEqual(service.validate_result(root)["seed"], 7)
            (root / "result.json").write_text(
                json.dumps({"image_path": str(root.parent / "outside.png"), "width": 64, "height": 64}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "出力"):
                service.validate_result(root)

    def test_cancelled_job_is_not_published_as_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            service = Service(root)
            service.worker = Mock()
            (root / "cancel").touch()
            lease = Mock()
            job = {"id": "job", "directory": str(root), "status": "running", "error": ""}
            with patch("modules_forge.gpu_ownership.release_forge_vram"), patch("modules_forge.gpu_residency.register"):
                service.execute(job, lease)
            self.assertEqual(job["status"], "cancelled")
            service.worker.close.assert_called_once()
            lease.release.assert_called_once()

    def test_failure_to_write_error_record_still_returns_stopped_gpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            service = Service(root)
            service.worker = Mock()
            service.worker.start.side_effect = RuntimeError("spawn failed")
            lease = Mock()
            job = {"id": "job", "directory": str(root), "status": "running", "error": ""}
            with (
                patch("modules_forge.gpu_ownership.release_forge_vram"),
                patch("modules_forge.gpu_residency.register"),
                patch("modules_forge.flux3_klein.service.atomic_json", side_effect=OSError("disk unavailable")),
                self.assertRaises(OSError),
            ):
                service.execute(job, lease)
            service.worker.close.assert_called_once()
            lease.release.assert_called_once()
            self.assertEqual(job["status"], "error")

    def test_cancellation_during_worker_response_wins_before_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            service = Service(root)
            service.worker = Mock()
            job = {"id": "job", "directory": str(root), "status": "running", "error": ""}
            service.jobs["job"] = job

            def response():
                self.assertIn("中断", service.cancel("job"))
                return {"ok": True}

            service.worker.result.side_effect = response
            with (
                patch("modules_forge.gpu_ownership.release_forge_vram"),
                patch("modules_forge.gpu_residency.register"),
                patch.object(service, "validate_result", return_value={}),
            ):
                service.execute(job, Mock())
            self.assertEqual(job["status"], "cancelled")
            service.worker.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
