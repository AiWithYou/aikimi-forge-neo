"""Only active masks are submitted. Editing keeps both mask sources and all outside RGBA bytes."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import gradio as gr
from PIL import Image, ImageChops, ImageDraw, PngImagePlugin

from modules import file_identity
from modules_forge.forge_canvas.canvas import LogicalImage
from modules_forge.qwen_image21 import annotations, core, service
from tools.tests.test_qwen_image21_service import (
    FakeResident,
    Lease,
    Residency,
    installed_runtime,
    isolate_local_assets,
    load_ui,
)


class CanvasPreviewTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="qwen-preview-"))).resolve()
        self.enterContext(patch.dict(os.environ, GRADIO_TEMP_DIR=str(self.root / "cache")))
        self.shared_opts = SimpleNamespace(
            temp_dir="",
            forge_canvas_plain=False,
            forge_canvas_plain_color="#808080",
            forge_canvas_toolbar_always=False,
            forge_canvas_height=512,
            forge_canvas_consistent_brush=False,
        )
        shared_stub = SimpleNamespace(opts=self.shared_opts, demo=None)
        self.enterContext(patch.dict(sys.modules, {"modules.shared": shared_stub}))
        if (ui_tempdir := sys.modules.get("modules.ui_tempdir")) is not None:
            self.enterContext(patch.object(ui_tempdir, "_shared_module", return_value=shared_stub))
        isolate_local_assets(self, self.root)
        self.ui = load_ui()
        self.source = self.root / "source.png"
        with Image.new("RGBA", (32, 24), (12, 34, 56, 72)) as image:
            image.putpixel((0, 0), (98, 76, 54, 0))
            image.save(self.source, compress_level=0)
        self.preview = self.enterContext(
            patch.object(self.ui, "annotation_preview", wraps=annotations.annotation_preview)
        )
        self.save = self.enterContext(
            patch.object(gr.processing_utils, "save_pil_to_cache", wraps=gr.processing_utils.save_pil_to_cache)
        )

    def background(self):
        return self.ui.open_canvas([self.source], 0)[1]

    def test_guide_and_mask_share_one_png_and_reuse_it_when_switching_back(self):
        blocks = self.ui.on_ui_tabs()[0][0]
        guide, mask = (
            next(event.outputs[1] for event in blocks.fns.values() if event.fn is callback)
            for callback in (self.ui.open_canvas, self.ui.refresh_mask)
        )
        other = self.root / "other.png"
        with Image.new("RGB", (32, 24), "blue") as image:
            image.save(other)
        gallery = [str(self.source), str(other)]

        def select(index, previous):
            target, background, *_ = self.ui.open_canvas(gallery, index)
            guide_payload = guide.postprocess(background)
            mask_background = self.ui.refresh_mask(gallery, target, previous)[1]
            return guide_payload, mask.postprocess(mask_background)

        first, painted = select(0, "")
        self.assertEqual((self.preview.call_count, self.save.call_count), (1, 1))
        self.assertEqual(first, painted)
        self.assertTrue(first.startswith("forge-file:"))
        with annotations.annotation_preview(str(self.source)) as expected:
            for component in (guide, mask):
                with component.preprocess(first) as actual:
                    self.assertEqual(actual.mode, "RGBA")
                    self.assertEqual(actual.tobytes(), expected.tobytes())
        with self.assertRaisesRegex(ValueError, "cache file"):
            LogicalImage(numpy=False, file_transport=True).preprocess(first)
        self.assertNotEqual(select(1, gallery[0])[0], first)
        self.preview.reset_mock()
        self.save.reset_mock()
        reselected_guide, reselected_mask = select(0, gallery[1])
        self.assertEqual(reselected_guide, reselected_mask)
        self.assertNotEqual(reselected_guide, first)
        self.assertEqual(
            json.loads(reselected_guide.removeprefix("forge-file:"))["path"],
            json.loads(first.removeprefix("forge-file:"))["path"],
        )
        self.preview.assert_not_called()
        self.save.assert_not_called()

    def test_canvas_callbacks_share_the_file_while_editor_callbacks_return_pil_images(self):
        request = gr.Request(session_hash="browser")
        gallery = [str(self.source)]
        with patch.object(self.ui.STUDIO, "artifact", return_value=self.source):
            background = self.ui.refresh_canvas(gallery, "")[2]
            self.assertEqual(self.ui.continue_canvas("job", request)[4], background)
            self.assertEqual(self.background(), background)
            self.preview.assert_called_once_with(str(self.source))
            self.save.assert_called_once()
            with self.assertRaises(ValueError):
                self.save.call_args.args[0].getpixel((0, 0))
            for editor in (
                self.ui.open_annotation(gallery, 0)[1],
                self.ui.refresh_references(gallery, "")[2],
                self.ui.continue_edit("job", request)[4],
            ):
                with editor["value"] as image:
                    self.assertIsInstance(image, Image.Image)
                    self.assertEqual(image.mode, "RGBA")

    def test_same_size_and_mtime_replacement_invalidates_the_source(self):
        before = self.source.stat()
        old = self.background()
        with Image.new("RGBA", (32, 24), "blue") as image:
            image.save(self.source, compress_level=0)
        os.utime(self.source, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = self.source.stat()
        self.assertEqual((before.st_size, before.st_mtime_ns), (after.st_size, after.st_mtime_ns))
        new = self.background()
        self.assertNotEqual(old.path, new.path)
        with Image.open(new.path) as actual:
            self.assertEqual(actual.getpixel((0, 0)), (0, 0, 255, 255))

    def test_deleted_or_modified_cached_file_is_rebuilt(self):
        path = self.background().path
        expected = path.read_bytes()
        path.unlink()
        rebuilt = self.background().path
        self.assertEqual(rebuilt.read_bytes(), expected)
        before = rebuilt.stat()
        rebuilt.write_bytes(b"!" * before.st_size)
        os.utime(rebuilt, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(self.background().path.read_bytes(), expected)
        self.assertEqual((self.preview.call_count, self.save.call_count), (3, 3))

    def test_unreliable_source_or_output_identity_prevents_reuse(self):
        identity = file_identity.cache_file_identity
        for source, error in product((True, False), (True, False)):

            def unavailable(path, source=source, error=error):
                stamp = identity(path)
                if (Path(path) == self.source) != source:
                    return stamp
                if error:
                    raise OSError("identity unavailable")
                return (*stamp[:-1], None)

            with (
                self.subTest(source=source, error=error),
                patch.object(file_identity, "cache_file_identity", unavailable),
            ):
                self.save.reset_mock()
                self.assertTrue(self.background().path.is_file())
                self.assertTrue(self.background().path.is_file())
                self.assertEqual(self.save.call_count, 2)

    def test_source_changed_during_read_is_not_cached(self):
        identity = file_identity.cache_file_identity
        initial = identity(self.source)
        calls = 0

        def changed(path):
            nonlocal calls
            if Path(path) == self.source:
                calls += 1
                if calls == 2:
                    return (*initial[:-1], initial[-1] + 1)
            return identity(path)

        with patch.object(file_identity, "cache_file_identity", changed):
            self.background()
            self.background()
        self.assertEqual(self.save.call_count, 2)

    def test_cache_directory_follows_forge_settings_and_gradio_environment(self):
        original = self.background()
        self.assertTrue(original.path.is_relative_to(self.root / "cache"))
        os.environ["GRADIO_TEMP_DIR"] = str(self.root / "gradio")
        self.assertTrue(self.background().path.is_relative_to(self.root / "gradio"))
        self.shared_opts.temp_dir = str(self.root / "forge")
        self.assertTrue(self.background().path.is_relative_to(self.root / "forge"))
        self.shared_opts.temp_dir = ""
        os.environ["GRADIO_TEMP_DIR"] = str(self.root / "cache")
        self.assertEqual(self.background(), original)
        self.assertEqual(self.save.call_count, 3)

    def test_lru_retains_the_16_most_recently_used_backgrounds(self):
        paths = [self.root / f"image-{i}.png" for i in range(17)]
        for i, path in enumerate(paths):
            with Image.new("RGB", (8, 8), (i, 0, 0)) as image:
                image.save(path)
        for index in (*range(16), 0, 16, 0, 1):
            self.ui.open_canvas([paths[index]], 0)
        self.assertEqual(self.preview.call_args_list, [call(str(path)) for path in [*paths, paths[1]]])
        self.assertEqual(self.save.call_count, 18)

    def test_concurrent_requests_share_a_single_completed_png(self):
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = [executor.submit(self.background) for _ in range(4)]
        self.assertEqual(len({result.result().path for result in results}), 1)
        self.assertEqual((self.preview.call_count, self.save.call_count), (1, 1))

    def test_invalid_image_fails_in_the_callback_before_transport(self):
        broken = self.root / "broken.png"
        broken.write_bytes(b"broken")
        with patch.object(annotations, "MAX_IMAGE_PIXELS", 100):
            for path in (broken, self.source):
                with self.subTest(path=path, canvas="guide"), self.assertRaises(core.QwenImage21Error):
                    self.ui.open_canvas([path], 0)
                with self.subTest(path=path, canvas="mask"), self.assertRaises(core.QwenImage21Error):
                    self.ui.refresh_mask([path], str(path), "")
        self.save.assert_not_called()


class EditMaskTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="qwen-edit-mask-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        isolate_local_assets(self, self.root)
        self.original = self.root / "original.png"
        self.mask = self.root / "mask.png"
        with Image.new("RGBA", (256, 256), (12, 34, 56, 72)) as image:
            image.putpixel((0, 0), (98, 76, 54, 0))
            image.save(self.original)
        with Image.new("L", (256, 256), 0) as mask:
            ImageDraw.Draw(mask).rectangle((70, 60, 180, 170), fill=255)
            ImageDraw.Draw(mask).rectangle((95, 85, 110, 100), fill=0)
            mask.save(self.mask)

    def request(self, **changes):
        fields = {
            "width": 256,
            "height": 256,
            "input_images": (str(self.original),),
            "preserve_unmasked": True,
            "edit_mask_reference": 0,
            "edit_mask_path": str(self.mask),
        }
        fields.update(changes)
        return core.Request("Change the selected region.", **fields)

    @contextmanager
    def assert_single_decode(self):
        decoded = []
        load = PngImagePlugin.PngImageFile.load

        def track_load(image):
            # Pillow also calls load() on cached pixels after decoding the PNG tiles.
            if image.tile:
                decoded.append(Path(image.filename))
            return load(image)

        with (
            patch.object(Image, "open", wraps=Image.open) as opened,
            patch.object(PngImagePlugin.PngImageFile, "load", track_load),
        ):
            yield
        paths = [self.original, self.mask]
        self.assertCountEqual(decoded, paths)
        # Each file is opened once for verify() and once for decoding.
        self.assertCountEqual([Path(item.args[0]) for item in opened.call_args_list], paths * 2)

    def test_validate_edit_mask_checks_each_path_once_and_returns_path_and_bounds(self):
        original, mask = str(self.original), str(self.mask)
        with patch.object(annotations, "validate_images", wraps=core.validate_images) as validate:
            result = annotations.validate_edit_mask(original, mask, output_size=(256, 256))
        self.assertEqual(result, (mask, (70, 60, 181, 171)))
        self.assertEqual(validate.call_args_list, [call([original]), call([mask])])

    def test_snapshot_decodes_mask_once_and_preserves_pixels_and_metadata(self):
        with self.assert_single_decode():
            info = annotations.snapshot_edit_mask([str(self.original)], 0, str(self.mask), 5, self.root)
        destination = self.root / "edit-mask.png"
        self.assertEqual(
            info,
            {
                "reference_index": 1,
                "original_path": str(self.original),
                "mask_path": str(destination),
                "feather": 5.0,
                "bounds": [70, 60, 181, 171],
                "size": [256, 256],
            },
        )
        with Image.open(destination) as saved, Image.open(self.mask) as expected:
            self.assertEqual((saved.mode, saved.size), ("L", expected.size))
            self.assertEqual(saved.tobytes(), expected.tobytes())

    def test_worker_decodes_once_and_preserves_oriented_rgba_with_feather(self):
        original = Image.new("RGBA", (32, 48), (12, 34, 56, 72))
        original.putpixel((0, 0), (98, 76, 54, 0))
        coverage = Image.new("L", original.size)
        ImageDraw.Draw(coverage).rectangle((5, 6, 24, 40), fill=255)
        coverage.putpixel((9, 14), 0)
        coverage.putpixel((13, 23), 128)
        mask = Image.new("RGBA", original.size, "white")
        mask.putalpha(coverage)
        exif = Image.Exif()
        exif[274] = 6
        for image, path in ((original, self.original), (mask, self.mask)):
            image.transpose(Image.Transpose.ROTATE_90).save(path, exif=exif)
        info = {"original_path": str(self.original), "mask_path": str(self.mask), "feather": 3}
        request = {"preserve_unmasked": True, "edit_mask": info}
        generated = Image.new("RGBA", original.size, (220, 110, 22, 180))
        with self.assert_single_decode():
            result = annotations.save_preserved_output(request, generated, self.root)
        with (
            Image.open(result["preserved_output_path"]) as saved,
            annotations.composite_preserving_outside(original, generated, coverage, 3) as expected,
        ):
            self.assertEqual((saved.mode, saved.size), ("RGBA", original.size))
            self.assertEqual(saved.tobytes(), expected.tobytes())
            self.assertEqual(saved.getpixel((0, 0)), (98, 76, 54, 0))
            self.assertEqual(saved.getpixel((9, 14)), original.getpixel((9, 14)))
            self.assertNotEqual(saved.getpixel((5, 6)), generated.getpixel((5, 6)))

    def test_worker_revalidates_saved_mask_and_generated_size(self):
        info = annotations.snapshot_edit_mask([str(self.original)], 0, str(self.mask), 0, self.root)
        request = {"preserve_unmasked": True, "edit_mask": info}
        cases = (
            (
                (256, 256),
                0,
                (256, 256),
                "編集マスクが空です。変更する範囲を塗るか、白い編集領域のあるマスクを指定してください。",
            ),
            (
                (128, 256),
                255,
                (256, 256),
                "マスクと編集元のサイズが一致しません。同じ大きさのマスクを指定してください。",
            ),
            ((256, 256), 255, (256, 128), "マスク編集には編集元と同じ出力サイズ（256×256）を指定してください。"),
        )
        for mask_size, value, output_size, message in cases:
            with self.subTest(message=message):
                Image.new("L", mask_size, value).save(info["mask_path"])
                with self.assertRaises(core.QwenImage21Error) as error:
                    annotations.save_preserved_output(request, Image.new("RGBA", output_size), self.root)
                self.assertEqual(str(error.exception), message)
                self.assertFalse((self.root / "output-preserved.png").exists())
                self.assertFalse((self.root / "output-preserved.png.part").exists())

    def test_worker_releases_both_decoded_images_on_composite_error(self):
        info = {"original_path": str(self.original), "mask_path": str(self.mask)}
        request = {"preserve_unmasked": True, "edit_mask": info}
        generated = Image.new("RGBA", (256, 256))
        with patch.object(annotations, "composite_preserving_outside", side_effect=OSError) as composite:
            with self.assertRaises(OSError):
                annotations.save_preserved_output(request, generated, self.root)
        original, _, mask, _ = composite.call_args.args
        for image in (original, mask):
            with self.assertRaises(ValueError):
                image.getpixel((0, 0))
        self.assertEqual(generated.getpixel((0, 0)), (0, 0, 0, 0))

    def test_mask_requires_exact_original_output_size_and_nonempty_coverage(self):
        self.assertEqual(self.request().resolved().edit_mask_path, str(self.mask))
        with self.assertRaisesRegex(core.QwenImage21Error, "同じ出力サイズ"):
            self.request(width=512).resolved()
        Image.new("L", (128, 256), 255).save(self.mask)
        with self.assertRaisesRegex(core.QwenImage21Error, "サイズ"):
            self.request().resolved()
        Image.new("L", (256, 256), 0).save(self.mask)
        with self.assertRaisesRegex(core.QwenImage21Error, "空"):
            self.request().resolved()

    def test_disabled_mask_and_edit_rewrite_remain_optional(self):
        request = self.request(preserve_unmasked=False, edit_mask_path="missing.png").resolved()
        self.assertEqual((request.edit_mask_reference, request.edit_mask_path), (-1, ""))
        self.assertFalse(request.rewrite_edit_prompt)
        for fields in ({"preserve_unmasked": "yes"}, {"rewrite_edit_prompt": "yes"}, {"mask_feather": float("nan")}):
            with self.subTest(fields=fields), self.assertRaises(core.QwenImage21Error):
                self.request(**fields).resolved()

    def test_inside_feather_preserves_outside_hidden_rgb_alpha_and_holes_exactly(self):
        with Image.open(self.original) as original, Image.open(self.mask) as mask:
            generated = Image.new("RGBA", original.size, (210, 180, 90, 250))
            for feather in (0, 8):
                with self.subTest(feather=feather):
                    result = annotations.composite_preserving_outside(original, generated, mask, feather)
                    outside = mask.point(lambda value: 255 if value == 0 else 0)
                    for channel in ImageChops.difference(original, result).split():
                        self.assertIsNone(ImageChops.multiply(channel, outside).getbbox())
                    for x, y in ((0, 0), (69, 60), (180, 171), (100, 90), (255, 255)):
                        self.assertEqual(result.getpixel((x, y)), original.getpixel((x, y)))
                    self.assertEqual(result.mode, "RGBA")
                    self.assertEqual(result.getpixel((140, 130)), generated.getpixel((140, 130)))
                    self.assertNotEqual(result.getpixel((70, 60)), original.getpixel((70, 60)))
                    if feather:
                        self.assertNotEqual(result.getpixel((70, 60)), generated.getpixel((70, 60)))
            with self.assertRaisesRegex(core.QwenImage21Error, "サイズ"):
                annotations.composite_preserving_outside(original, Image.new("RGBA", (128, 256)), mask)

    def test_uploaded_transparent_pixels_never_become_edit_coverage(self):
        with Image.new("RGBA", (256, 256), (255, 255, 255, 0)) as image:
            image.putpixel((100, 100), (255, 255, 255, 255))
            image.putpixel((90, 90), (0, 0, 0, 255))
            image.save(self.mask)
        _, bounds = annotations.validate_edit_mask(str(self.original), str(self.mask))
        self.assertEqual(bounds, (100, 100, 101, 101))

    def test_transparent_boundaries_blend_premultiplied_colors_without_dark_fringes(self):
        cases = [
            ((0, 0, 0, 0), (255, 0, 0, 255), 128, (255, 0, 0, 128)),
            ((0, 255, 0, 0), (255, 0, 0, 255), 128, (255, 0, 0, 128)),
            ((0, 0, 255, 255), (255, 0, 0, 0), 128, (0, 0, 255, 127)),
            ((0, 0, 0, 0), (128, 67, 39, 1), 128, (128, 67, 39, 1)),
            ((10, 20, 30, 128), (220, 170, 120, 64), 128, (80, 70, 60, 96)),
            ((91, 72, 53, 0), (220, 170, 120, 64), 0, (91, 72, 53, 0)),
            ((91, 72, 53, 0), (128, 67, 39, 1), 255, (128, 67, 39, 1)),
            ((10, 20, 30, 128), (211, 73, 19, 0), 255, (211, 73, 19, 0)),
        ]
        original, generated, mask = (
            Image.new("RGBA", (len(cases), 1)),
            Image.new("RGBA", (len(cases), 1)),
            Image.new("L", (len(cases), 1)),
        )
        for index, (source, target, weight, _) in enumerate(cases):
            original.putpixel((index, 0), source)
            generated.putpixel((index, 0), target)
            mask.putpixel((index, 0), weight)
        result = annotations.composite_preserving_outside(original, generated, mask)
        for index, (*_, expected) in enumerate(cases):
            with self.subTest(index=index):
                self.assertEqual(result.getpixel((index, 0)), expected)

    def test_snapshot_and_worker_hook_keep_clean_original_and_raw_output(self):
        job = self.root / "job"
        job.mkdir()
        clean = core.copy_inputs([str(self.original)], job)
        info = annotations.snapshot_edit_mask(clean, 0, str(self.mask), 5, job)
        request = {"preserve_unmasked": True, "edit_mask": info}
        generated = Image.new("RGBA", (256, 256), (220, 110, 22, 180))
        raw = job / "output.png"
        generated.save(raw)
        raw_bytes = raw.read_bytes()
        self.original.unlink()
        self.mask.unlink()
        result = annotations.save_preserved_output(request, generated, job)
        self.assertEqual(raw.read_bytes(), raw_bytes)
        self.assertEqual(result["output_paths"], [str(job / "output-preserved.png"), str(raw)])
        with Image.open(result["preserved_output_path"]) as image:
            self.assertEqual(image.getpixel((0, 0)), (98, 76, 54, 0))
            self.assertEqual(image.getpixel((140, 130)), generated.getpixel((140, 130)))
        self.assertEqual(annotations.save_preserved_output({}, generated, job), {})
        with self.assertRaisesRegex(core.QwenImage21Error, "外側"):
            annotations.save_preserved_output(
                {"preserve_unmasked": True, "edit_mask": {**info, "original_path": str(self.root / "elsewhere.png")}},
                generated,
                job,
            )

    def test_guide_strokes_do_not_create_an_edit_mask(self):
        layer = self.root / "guide.png"
        Image.new("RGBA", (256, 256), (255, 0, 0, 100)).save(layer)
        request = core.Request(
            "edit", input_images=(str(self.original),), annotation_reference=0, annotation_layers=(str(layer),)
        ).resolved()
        self.assertFalse(request.preserve_unmasked)
        self.assertEqual(request.edit_mask_path, "")

    def studio(self, worker):
        runtime = self.root / "runtime"
        installed_runtime(runtime)
        studio = service.Studio(
            runtime,
            self.root / "outputs",
            ownership_factory=Lease,
            release_vram=lambda: None,
            worker_factory=lambda *_: worker,
            residency=Residency(),
            poll_interval=0.01,
        )
        self.addCleanup(studio.shutdown)
        return studio

    def test_service_snapshots_mask_and_returns_owned_raw_and_preserved_variants(self):
        class MaskResident(FakeResident):
            def result(self):
                response = super().result()
                directory = Path(self.payload["job_dir"])
                request = core.read_json(directory / "request.json")
                result = core.read_json(directory / "result.json")
                with Image.open(directory / "output.png") as image:
                    result.update(annotations.save_preserved_output(request, image, directory))
                core.atomic_json(directory / "result.json", result)
                return response

        studio = self.studio(MaskResident())
        guide = self.root / "guide.png"
        Image.new("RGBA", (256, 256), (255, 0, 0, 200)).save(guide)
        identifier = studio.start(self.request(annotation_reference=0, annotation_layers=(str(guide),)), "owner")
        self.assertTrue(studio._jobs[identifier].done.wait(5))
        state = studio.status(identifier, "owner")
        self.assertEqual(state["state"], "complete", state)
        paths = studio.artifacts(identifier, "owner")
        self.assertEqual([path.name for path in paths], ["output-preserved.png", "output.png"])
        self.assertEqual(studio.artifact(identifier, "owner", "original"), paths[1])
        self.assertEqual(state["output_path"], str(paths[0]))
        saved = core.read_json(paths[0].with_name("request.json"))
        self.assertEqual(saved["edit_mask_path"], str(paths[0].with_name("edit-mask.png")))
        self.assertEqual(saved["edit_mask"]["original_path"], saved["clean_input_images"][0])
        self.assertNotEqual(saved["input_images"][0], saved["clean_input_images"][0])
        with Image.open(paths[0]) as preserved:
            self.assertEqual(preserved.getpixel((0, 0)), (98, 76, 54, 0))
        with self.assertRaises(service.JobNotFound):
            studio.artifact(identifier, "another-owner", "original")

    def test_service_requires_requested_preserved_result(self):
        studio = self.studio(FakeResident())
        identifier = studio.start(self.request(), "owner")
        self.assertTrue(studio._jobs[identifier].done.wait(5))
        self.assertEqual(studio.status(identifier, "owner")["state"], "failed")

    def test_service_snapshots_inpainting_mask_without_post_composite(self):
        studio = self.studio(FakeResident())
        request = self.request(
            preserve_unmasked=False,
            control_inpaint=True,
            control_kind="canny",
            control_image=str(self.original),
            precision="int8",
        )
        with patch("modules_forge.qwen_image21.fun_controlnet.installed", return_value={}):
            identifier = studio.start(request, "owner")
        self.assertTrue(studio._jobs[identifier].done.wait(5))
        state = studio.status(identifier, "owner")
        self.assertEqual(state["state"], "complete", state)
        self.assertEqual([path.name for path in studio.artifacts(identifier, "owner")], ["output.png"])
        directory = Path(state["output_path"]).parent
        saved = core.read_json(directory / "request.json")
        self.assertEqual(saved["edit_mask"]["mask_path"], str(directory / "edit-mask.png"))
        self.assertEqual(saved["edit_mask"]["original_path"], saved["clean_input_images"][0])
        self.assertTrue(saved["control_inpaint"])

    def test_edit_rewriter_preflight_is_independent_and_before_gpu_lease(self):
        studio = self.studio(FakeResident())
        with (
            patch.object(
                service, "rewriter_manifest", side_effect=core.QwenImage21Error("missing edit model")
            ) as manifest,
            patch.object(studio, "_ownership_factory") as acquire,
        ):
            with self.assertRaisesRegex(core.QwenImage21Error, "missing edit model"):
                studio.start(self.request(rewrite_edit_prompt=True), "owner")
            manifest.assert_called_once_with(studio.runtime, editing=True)
            acquire.assert_not_called()

    def test_canvas_mask_and_edit_rewrite_reach_request_without_reusing_guide(self):
        ui = load_ui()
        background = annotations.annotation_preview(str(self.original))
        with Image.open(self.mask) as mask:
            foreground = Image.new("RGBA", mask.size, (0, 180, 220, 0))
            foreground.putalpha(mask)
        submitted = []

        def submit(request, owner):
            checked = request.resolved()
            submitted.append((checked, Path(checked.edit_mask_path).read_bytes()))
            return "accepted"

        with (
            patch.object(ui.STUDIO, "start", side_effect=submit),
            patch.object(Image.Image, "save", autospec=True, side_effect=Image.Image.save) as saved,
        ):
            result = ui.start_canvas(
                "edit",
                [str(self.original)],
                "reference",
                False,
                "int8",
                "offload",
                "1",
                2,
                gr.Request(session_hash="owner"),
                rewrite_edit_prompt=True,
                preserve_unmasked=True,
                mask_target=str(self.original),
                mask_background=background,
                mask_foreground=foreground,
            )
        self.assertEqual(result[0], "accepted", result)
        request, actual_mask = submitted[0]
        self.assertEqual([Path(item.args[1]).name for item in saved.call_args_list], ["mask.png"])
        self.assertEqual(actual_mask, self.mask.read_bytes())
        self.assertTrue(request.rewrite_edit_prompt)
        self.assertEqual(request.annotation_reference, -1)
        self.assertEqual((request.width, request.height), (256, 256))
        self.assertFalse(Path(request.edit_mask_path).exists())

    def test_canvas_painted_mask_errors_prevent_submission(self):
        ui = load_ui()
        background = annotations.annotation_preview(str(self.original))
        foreground = Image.new("RGBA", background.size, (20, 30, 40, 100))
        missing = "マスクで変更する範囲を塗ってください。"
        cases = (
            (None, foreground, "paint", missing),
            (background, None, "paint", missing),
            (background, background, "other", "マスクの指定方法が不正です。"),
            (
                background,
                Image.new("RGBA", background.size, (20, 30, 40, 0)),
                "paint",
                "編集マスクが空です。変更する範囲を塗ってください。",
            ),
            (
                background,
                Image.new("RGB", background.size),
                "paint",
                "描画レイヤーにはアルファチャンネルが必要です。描画対象を読み込み直してください。",
            ),
            (
                background,
                Image.new("RGBA", (10, 20), "red"),
                "paint",
                "描画レイヤーと参照画像のサイズが一致しません。対象を読み込み直してください。",
            ),
            (
                Image.new("RGBA", background.size, "red"),
                foreground,
                "paint",
                "描画対象の画像が変わりました。現在の参照画像を読み込み直してください。",
            ),
        )
        with patch.object(ui, "start") as start:
            for bg, fg, source, message in cases:
                with self.subTest(message=message):
                    result = ui.start_canvas(
                        "edit",
                        [str(self.original)],
                        "reference",
                        False,
                        "int8",
                        "offload",
                        "1",
                        2,
                        gr.Request(session_hash="owner"),
                        preserve_unmasked=True,
                        mask_target=str(self.original),
                        mask_background=bg,
                        mask_foreground=fg,
                        mask_source=source,
                    )
                    self.assertEqual(result[1], message)
            start.assert_not_called()

    def test_canvas_inpainting_uses_mask_without_post_composite(self):
        ui = load_ui()
        accepted = []

        def submit(request, owner):
            accepted.append(request.resolved())
            return "accepted"

        with patch.object(ui.STUDIO, "start", side_effect=submit):
            result = ui.start_canvas(
                "Turn the circle into copper",
                [str(self.original)],
                "reference",
                False,
                "int8",
                "offload",
                "1",
                2,
                gr.Request(session_hash="owner"),
                preserve_unmasked=False,
                control_inpaint=True,
                mask_target=str(self.original),
                mask_source="upload",
                mask_upload=str(self.mask),
                control_kind="canny",
                control_image=str(self.original),
            )
        self.assertEqual(result[0], "accepted", result)
        self.assertEqual(len(accepted), 1)
        self.assertTrue(accepted[0].control_inpaint)
        self.assertFalse(accepted[0].preserve_unmasked)
        self.assertEqual(accepted[0].edit_mask_reference, 0)

    def test_result_selection_does_not_reset_after_viewing_raw(self):
        ui = load_ui()
        state = {"done": True, "state": "complete", "preserved_output_path": "fixed.png"}
        with patch.object(ui.STUDIO, "status", return_value=state):
            first = ui.result_variants("job", gr.Request(session_hash="owner"))
            following = ui.result_variants("job", gr.Request(session_hash="owner"), "job")
        self.assertEqual(first[0]["value"], "preferred")
        self.assertTrue(first[0]["visible"])
        self.assertNotIn("value", following[0])

    def test_guide_and_mask_can_be_submitted_with_both_mask_applications(self):
        ui = load_ui()
        background = annotations.annotation_preview(str(self.original))
        guide = Image.new("RGBA", background.size, (0, 0, 0, 0))
        ImageDraw.Draw(guide).ellipse((30, 30, 80, 80), outline="red", width=3)
        accepted = []

        def submit(request, owner):
            accepted.append(request.resolved())
            return "accepted"

        with patch.object(ui.STUDIO, "start", side_effect=submit):
            result = ui.start_canvas(
                "Change the circled area",
                [str(self.original)],
                "reference",
                False,
                "int8",
                "offload",
                "1",
                2,
                gr.Request(session_hash="owner"),
                annotation_target=str(self.original),
                background=background,
                foreground=guide,
                preserve_unmasked=True,
                control_inpaint=True,
                mask_target=str(self.original),
                mask_source="upload",
                mask_upload=str(self.mask),
                control_kind="canny",
                control_image=str(self.original),
            )
        self.assertEqual(result[0], "accepted", result)
        request = accepted[0]
        self.assertTrue(request.preserve_unmasked and request.control_inpaint)
        self.assertEqual(request.annotation_reference, 0)
        self.assertEqual(len(request.annotation_layers), 1)
        self.assertEqual(request.edit_mask_reference, 0)

    def test_mask_surface_is_cleared_only_for_a_new_or_closed_reference(self):
        ui = load_ui()
        other = self.root / "other.png"
        Image.new("RGBA", (256, 256), "blue").save(other)
        paths = [str(self.original), str(other)]
        unchanged = ui.refresh_mask(list(reversed(paths)), str(self.original), str(self.original))
        self.assertNotIn("value", unchanged[2])
        changed = ui.refresh_mask(paths, str(other), str(self.original))
        self.assertEqual(changed[0], str(other))
        self.assertIsNone(changed[2])
        self.assertIsNone(changed[3])
        same = ui.refresh_mask(paths, str(other), str(other))
        self.assertEqual(same[0], str(other))
        for update in same[1:]:
            self.assertNotIn("value", update)
        self.assertEqual(ui.refresh_mask(paths, "", str(other)), ("", None, None, None))

    def test_mask_toggles_do_not_rebuild_the_file_backed_canvas(self):
        ui = load_ui()
        blocks = ui.on_ui_tabs()[0][0]
        events = blocks.get_config_file()["dependencies"]
        refresh = [dep for dep in events if blocks.fns[dep["id"]].fn is ui.refresh_mask]
        annotation_target = refresh[0]["inputs"][1]
        self.assertEqual([target for dep in refresh for target in dep["targets"]], [(annotation_target, "change")])

    def mask_submit_event(self):
        ui = load_ui()
        blocks = ui.on_ui_tabs()[0][0]
        config = blocks.get_config_file()
        ids = {item["props"].get("elem_id"): item["id"] for item in config["components"]}
        events = config["dependencies"]
        (generate,) = (dep for dep in events if (ids["qwen21-generate"], "click") in dep["targets"])
        self.assertIs(blocks.fns[generate["id"]].fn, ui.start_canvas)
        # Both canvases use the same labels, so identify the mask pair by its refresh event.
        refresh = next(dep for dep in events if blocks.fns[dep["id"]].fn is ui.refresh_mask)
        _, background, foreground, upload = refresh["outputs"]
        self.assertEqual(upload, ids["qwen21-mask-upload"])
        controls = [ids[f"qwen21-{name}"] for name in ("preserve-unmasked", "control-inpaint", "mask-source")]
        indices = [generate["inputs"].index(i) for i in (*controls, background, foreground, upload)]
        inputs = [blocks.blocks[i] for i in generate["inputs"]]
        return ui, generate["js"], inputs, indices

    def test_generate_js_indexes_only_the_six_mask_inputs(self):
        _, js, inputs, indices = self.mask_submit_event()
        self.assertIsInstance(js, str)
        self.assertEqual({int(i) for i in re.findall(r"(?:args|res)\[(\d+)\]", js)}, set(indices))
        self.assertFalse(any(isinstance(inputs[i], gr.State) for i in indices))

    def run_mask_submit_js(self, js, rows):
        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js is required to run the Gradio submit callback")
        script = f"""
            const submit = {js};
            const rows = JSON.parse(require("fs").readFileSync(0, "utf8"));
            const before = JSON.stringify(rows);
            const result = rows.map(args => submit(...args));
            require("assert").strictEqual(JSON.stringify(rows), before);
            process.stdout.write(JSON.stringify(result));
        """
        result = subprocess.run(  # noqa: S603 - local Gradio callback with fixture data on stdin
            [node, "-e", script], input=json.dumps(rows), capture_output=True, encoding="utf-8", timeout=10
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_generate_filters_mask_transport_before_preprocessing_and_preserves_validation(self):
        ui, js, inputs, (preserve, inpaint, source, bg, fg, upload) = self.mask_submit_event()
        inputs[bg].GRADIO_CACHE = str(self.root / "cache")
        args = [None if isinstance(component, gr.State) else i for i, component in enumerate(inputs)]
        with annotations.annotation_preview(str(self.original)) as preview, Image.open(self.mask) as mask:
            args[bg] = inputs[bg].postprocess(preview)
            preview.putalpha(mask)
            args[fg] = inputs[fg].postprocess(preview)
        args[upload] = {"path": str(self.mask)}

        def row(fixed, control, mode):
            values = args.copy()
            values[preserve], values[inpaint], values[source] = fixed, control, mode
            return values

        cases = []
        for fixed, control, mode in product((False, True), (False, True), ("paint", "upload", "other")):
            error = "マスクの指定方法が不正です。" if (fixed or control) and mode == "other" else ""
            cases.append((row(fixed, control, mode), error))
        with Image.new("RGBA", (256, 256), "red") as stale:
            args[bg] = inputs[bg].postprocess(stale)
        cases.append((row(True, False, "paint"), "画像が変わりました"))
        with Image.new("L", (256, 256)) as empty:
            empty.save(self.root / "empty.png")
        args[upload] = {"path": str(self.root / "empty.png")}
        cases.append((row(False, True, "upload"), "編集マスクが空です"))

        results = self.run_mask_submit_js(js, [values for values, _ in cases])
        open_image = Image.open
        for (original, error), sent in zip(cases, results, strict=True):
            fixed, control, mode = original[preserve], original[inpaint], original[source]
            with self.subTest(preserve=fixed, inpaint=control, source=mode, error=error):
                active = fixed or control
                keep_paint = active and mode != "upload"
                keep_upload = active and mode != "paint"
                expected = original.copy()
                if not keep_paint:
                    expected[bg] = expected[fg] = None
                if not keep_upload:
                    expected[upload] = None
                self.assertEqual(sent, expected)

                with (
                    ExitStack() as images,
                    patch("builtins.open", wraps=open) as files,
                    patch.object(base64, "b64decode", wraps=base64.b64decode) as decoded,
                    patch.object(Image, "open", side_effect=lambda fp: images.enter_context(open_image(fp))) as opened,
                ):
                    background = inputs[bg].preprocess(sent[bg])
                    foreground = inputs[fg].preprocess(sent[fg])
                    self.assertEqual(
                        (files.call_count, decoded.call_count, opened.call_count),
                        (1, 1, 2) if keep_paint else (0, 0, 0),
                    )
                    data = inputs[upload].data_model(**sent[upload]) if sent[upload] else None
                    uploaded = inputs[upload].preprocess(data)
                    self.assertEqual(files.call_count, int(keep_paint) + int(keep_upload))

                with patch.object(ui.STUDIO, "start", side_effect=lambda request, owner: request.resolved()):
                    result = ui.start_canvas(
                        "edit",
                        [str(self.original)],
                        "reference",
                        False,
                        "int8",
                        "offload",
                        "1",
                        2,
                        gr.Request(session_hash="owner"),
                        image_mode="img2img",
                        mask_target=str(self.original),
                        preserve_unmasked=sent[preserve],
                        control_inpaint=sent[inpaint],
                        mask_source=sent[source],
                        mask_background=background,
                        mask_foreground=foreground,
                        mask_upload=uploaded,
                        control_kind="canny" if control else "off",
                        control_image=str(self.original),
                    )
                if error:
                    self.assertIn(error, result[1])
                else:
                    self.assertIsInstance(result[0], core.Request, result)
                    self.assertEqual(result[0].edit_mask_reference, 0 if active else -1)
                    self.assertEqual(result[0].edit_mask_path == str(self.mask), active and mode == "upload")

    def test_uploaded_mask_uses_selected_reference_and_rejects_stale_paint_background(self):
        ui = load_ui()
        accepted = []

        def submit(request, owner):
            accepted.append(request.resolved())
            return "accepted"

        with patch.object(ui.STUDIO, "start", side_effect=submit):
            values = ui.start_canvas(
                "edit",
                [str(self.original)],
                "reference",
                False,
                "int8",
                "offload",
                "1",
                2,
                gr.Request(session_hash="owner"),
                preserve_unmasked=True,
                mask_target=str(self.original),
                mask_source="upload",
                mask_upload=str(self.mask),
            )
            self.assertEqual(values[0], "accepted", values)
            foreground = Image.new("RGBA", (256, 256), (255, 255, 255, 255))
            stale = ui.start_canvas(
                "edit",
                [str(self.original)],
                "reference",
                False,
                "int8",
                "offload",
                "1",
                2,
                gr.Request(session_hash="owner"),
                preserve_unmasked=True,
                mask_target=str(self.original),
                mask_background=Image.new("RGBA", (256, 256), "red"),
                mask_foreground=foreground,
            )
        self.assertEqual(len(accepted), 1)
        self.assertIn("画像が変わりました", stale[1])


if __name__ == "__main__":
    unittest.main()
