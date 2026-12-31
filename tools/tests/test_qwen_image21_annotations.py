"""Visual region guides must bind to their source and preserve clean snapshots."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import closing
from io import BytesIO
from pathlib import Path
from unittest.mock import call, patch
from zlib import crc32

from PIL import Image, ImageDraw

from modules_forge.qwen_image21 import annotations, core, service


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="qwen-annotations-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.first = self.root / "first.png"
        self.second = self.root / "second.png"
        self.background = self.root / "editor-background.png"
        self.layer = self.root / "layer.png"
        self.empty = self.root / "empty.png"
        Image.new("RGBA", (8, 6), (10, 20, 30, 255)).save(self.first)
        Image.new("RGBA", (8, 6), (80, 100, 120, 200)).save(self.second)
        Image.new("RGBA", (8, 6), (10, 20, 30, 255)).save(self.background)
        with Image.new("RGBA", (8, 6), (0, 0, 0, 0)) as layer:
            ImageDraw.Draw(layer).rectangle((2, 1, 5, 3), fill=(255, 0, 0, 128))
            layer.save(self.layer)
        Image.new("RGBA", (8, 6), (100, 100, 100, 0)).save(self.empty)
        self.paths = [str(self.first), str(self.second)]
        self.editor = {
            "background": str(self.background),
            "layers": [str(self.layer)],
            # The browser composite must never be trusted or opened.
            "composite": str(self.root / "nonexistent-untrusted-composite.png"),
        }

    def test_cached_background_matches_and_reorder_follows_source(self):
        index, layers = annotations.resolve_annotation(self.paths, str(self.first), self.editor)
        self.assertEqual(index, 0)
        self.assertEqual(layers, (str(self.layer),))
        index, _ = annotations.resolve_annotation(list(reversed(self.paths)), str(self.first), self.editor)
        self.assertEqual(index, 1)

    def test_missing_or_duplicated_target_with_strokes_is_rejected(self):
        for paths in ([str(self.second)], [str(self.first), str(self.first)]):
            with self.subTest(paths=paths), self.assertRaisesRegex(core.QwenImage21Error, "選択し直"):
                annotations.resolve_annotation(paths, str(self.first), self.editor)

    def test_result_moved_into_gradio_cache_matches_only_identical_file(self):
        cached = self.root / "cached-result.png"
        cached.write_bytes(self.first.read_bytes())
        index, _ = annotations.resolve_annotation([str(self.second), str(cached)], str(self.first), self.editor)
        self.assertEqual(index, 1)
        duplicate = self.root / "duplicate.png"
        duplicate.write_bytes(self.first.read_bytes())
        with self.assertRaisesRegex(core.QwenImage21Error, "複数"):
            annotations.reference_index([str(cached), str(duplicate)], str(self.first))

    def test_stale_editor_background_is_rejected(self):
        with Image.open(self.background) as image:
            image.putpixel((0, 0), (50, 20, 30, 255))
            image.save(self.background)
        with self.assertRaisesRegex(core.QwenImage21Error, "画像が変わり"):
            annotations.resolve_annotation(self.paths, str(self.first), self.editor)

    def test_transparent_hidden_rgb_does_not_make_source_stale(self):
        for path, color in ((self.first, (10, 20, 30, 0)), (self.background, (0, 0, 0, 0))):
            with Image.open(path) as image:
                image.putpixel((0, 0), color)
                image.save(path)
        self.assertEqual(annotations.resolve_annotation(self.paths, str(self.first), self.editor)[0], 0)

    def test_alpha_change_in_background_is_stale_even_with_same_rgb(self):
        with Image.open(self.background) as image:
            image.putpixel((0, 0), (10, 20, 30, 200))
            image.save(self.background)
        with self.assertRaisesRegex(core.QwenImage21Error, "画像が変わり"):
            annotations.resolve_annotation(self.paths, str(self.first), self.editor)

    def test_opaque_editor_preview_preserves_original_alpha_and_binds_to_source(self):
        original_bytes = self.second.read_bytes()
        with annotations.annotation_preview(str(self.second)) as preview:
            self.assertEqual(preview.getchannel("A").getextrema(), (255, 255))
            preview.save(self.background)
        with patch.object(annotations, "_rgba", wraps=annotations._rgba) as decoded:
            index, _ = annotations.resolve_annotation(self.paths, str(self.second), self.editor)
        self.assertEqual(decoded.call_args_list.count(call(str(self.second))), 1)
        self.assertEqual(index, 1)
        self.assertEqual(self.second.read_bytes(), original_bytes)
        with Image.open(self.background) as preview:
            preview.putpixel((0, 0), (20, 30, 40, 255))
            preview.save(self.background)
        with self.assertRaisesRegex(core.QwenImage21Error, "画像が変わり"):
            annotations.resolve_annotation(self.paths, str(self.second), self.editor)

    def test_in_memory_preview_is_borrowed_even_when_conversion_returns_the_input(self):
        target = str(self.second)
        convert = annotations._rgba_image

        def reuse_background(image, **kwargs):
            return image if image is background else convert(image, **kwargs)

        with (
            closing(annotations.annotation_preview(target)) as background,
            patch.object(annotations, "_rgba_image", side_effect=reuse_background),
        ):
            self.editor["background"] = background
            self.assertEqual(annotations.resolve_annotation(self.paths, target, self.editor), (1, (str(self.layer),)))
            red, green, blue, alpha = background.getpixel((0, 0))
            changed = (red + 1, green, blue, alpha)
            background.putpixel((0, 0), changed)
            with self.assertRaisesRegex(core.QwenImage21Error, "画像が変わり"):
                annotations.resolve_annotation(self.paths, target, self.editor)
            self.assertEqual(background.getpixel((0, 0)), changed)

    def test_in_memory_background_orients_rgb_without_modifying_the_input(self):
        with Image.new("RGB", (6, 8), (10, 20, 30)) as background:
            background.getexif()[274] = 6
            self.editor["background"] = background
            self.assertEqual(annotations.resolve_annotation(self.paths, str(self.first), self.editor)[0], 0)
            self.assertEqual(background.size, (6, 8))
            self.assertEqual(background.getexif()[274], 6)
            self.assertEqual(background.getpixel((0, 0)), (10, 20, 30))

    def test_in_memory_background_limits_pixels_before_decoding(self):
        with (
            Image.open(self.background) as background,
            patch.object(background, "_size", (8001, 5000)),
            patch.object(background, "load", side_effect=AssertionError("oversized image decoded")),
            self.assertRaisesRegex(core.QwenImage21Error, "4000万画素"),
        ):
            annotations.resolve_annotation(self.paths, str(self.first), {**self.editor, "background": background})

    def test_background_paths_are_validated_and_other_types_rejected(self):
        self.editor["background"] = self.background
        self.assertEqual(annotations.resolve_annotation(self.paths, str(self.first), self.editor)[0], 0)
        for value, message in ((self.root / "missing.png", "参照画像1"), (None, "背景画像"), ({}, "背景画像")):
            with self.subTest(value=value), self.assertRaisesRegex(core.QwenImage21Error, message):
                annotations.resolve_annotation(self.paths, str(self.first), {**self.editor, "background": value})

    def test_painted_mask_matches_flattened_preview_with_one_reference_decode(self):
        target = str(self.second)
        with (
            closing(annotations.annotation_preview(target)) as background,
            Image.open(self.layer) as foreground,
            patch.object(annotations, "_rgba", wraps=annotations._rgba) as decoded,
        ):
            index, alpha = annotations.resolve_painted_mask(self.paths, target, background, foreground)
            with closing(alpha):
                self.assertEqual(index, 1)
                self.assertEqual(alpha.mode, "L")
                self.assertEqual(alpha.tobytes(), foreground.getchannel("A").tobytes())
            decoded.assert_called_once_with(target)
            self.assertEqual(background.getpixel((0, 0))[3], 255)
            self.assertEqual(foreground.getpixel((2, 1))[3], 128)

    def test_painted_mask_orients_both_images_without_rotating_the_inputs(self):
        with Image.new("RGB", (6, 8), (10, 20, 30)) as background, Image.new("RGBA", (6, 8)) as foreground:
            background.getexif()[274] = foreground.getexif()[274] = 6
            foreground.putpixel((0, 1), (90, 10, 20, 127))
            _, alpha = annotations.resolve_painted_mask(self.paths, self.first, background, foreground)
            with closing(alpha):
                self.assertEqual(alpha.size, (8, 6))
                self.assertEqual(alpha.getbbox(), (6, 0, 7, 1))
                self.assertEqual(alpha.getpixel((6, 0)), 127)
            for image in (background, foreground):
                self.assertEqual(image.size, (6, 8))
                self.assertEqual(image.getexif()[274], 6)
            self.assertEqual(foreground.getpixel((0, 1))[3], 127)

    def test_painted_mask_accepts_palette_transparency_and_reuses_resolved_index(self):
        with (
            Image.open(self.background) as background,
            Image.new("P", (8, 6)) as foreground,
            patch.object(annotations, "reference_index") as match,
        ):
            foreground.info["transparency"] = 0
            foreground.putpixel((4, 3), 1)
            index, alpha = annotations.resolve_painted_mask(self.paths, self.first, background, foreground, index=0)
            with closing(alpha):
                self.assertEqual(index, 0)
                self.assertEqual(alpha.getbbox(), (4, 3, 5, 4))
            match.assert_not_called()

    def test_painted_mask_rejects_invalid_indices_and_non_images(self):
        with Image.open(self.background) as background, Image.open(self.layer) as foreground:
            for index in (-1, True, 2, "0"):
                with self.subTest(index=index), self.assertRaisesRegex(core.QwenImage21Error, "参照番号が不正"):
                    annotations.resolve_painted_mask(self.paths, self.first, background, foreground, index=index)
            for bg, fg in ((self.background, foreground), (background, self.layer)):
                with self.subTest(bg=type(bg)), self.assertRaisesRegex(core.QwenImage21Error, "描画データの形式が不正"):
                    annotations.resolve_painted_mask(self.paths, self.first, bg, fg)

    def test_painted_mask_limits_pixels_before_transposing_each_image(self):
        with Image.open(self.background) as background, Image.open(self.layer) as foreground:
            for image in (background, foreground):
                with (
                    self.subTest(image=image.filename),
                    patch.object(image, "_size", (8001, 5000)),
                    patch.object(image, "load", side_effect=AssertionError("oversized image decoded")),
                    self.assertRaisesRegex(core.QwenImage21Error, "^参照画像1: 画像は4000万画素以内にしてください。$"),
                ):
                    annotations.resolve_painted_mask(self.paths, self.first, background, foreground)

    def test_no_target_or_no_strokes_is_no_op(self):
        for target, editor in (
            (None, self.editor),
            (str(self.first), None),
            (str(self.first), {**self.editor, "layers": []}),
            (str(self.first), {**self.editor, "layers": [str(self.empty)]}),
        ):
            with self.subTest(target=target, editor=editor):
                self.assertEqual(annotations.resolve_annotation(self.paths, target, editor), (-1, ()))

    def test_layer_requires_alpha_same_size_and_bounded_count(self):
        wrong = self.root / "wrong.png"
        Image.new("RGB", (8, 6), "red").save(wrong)
        with self.assertRaisesRegex(core.QwenImage21Error, "アルファ"):
            annotations.resolve_annotation(self.paths, str(self.first), {**self.editor, "layers": [str(wrong)]})
        Image.new("RGBA", (6, 8), "red").save(wrong)
        with self.assertRaisesRegex(core.QwenImage21Error, "サイズ"):
            annotations.resolve_annotation(self.paths, str(self.first), {**self.editor, "layers": [str(wrong)]})
        with self.assertRaisesRegex(core.QwenImage21Error, "最大8"):
            annotations.resolve_annotation(
                self.paths, str(self.first), {**self.editor, "layers": [str(self.layer)] * 9}
            )

    def test_request_validates_annotation_pair_before_gpu_work(self):
        invalid = (
            {"annotation_reference": -1, "annotation_layers": (str(self.layer),)},
            {"annotation_reference": 0, "annotation_layers": ()},
            {"annotation_reference": 2, "annotation_layers": (str(self.layer),)},
            {"annotation_reference": True, "annotation_layers": (str(self.layer),)},
            {"annotation_reference": 0, "annotation_layers": (str(self.empty),)},
            {"annotation_reference": 0, "annotation_layers": "not-a-list"},
        )
        for fields in invalid:
            with self.subTest(fields=fields), self.assertRaises(core.QwenImage21Error):
                core.Request("edit", input_images=tuple(self.paths), **fields).resolved()
        with patch.object(
            annotations, "validate_annotation_layers", wraps=annotations.validate_annotation_layers
        ) as check:
            request = core.Request(
                "edit", input_images=tuple(self.paths), annotation_reference=0, annotation_layers=(str(self.layer),)
            ).resolved()
        check.assert_called_once_with(str(self.first), (str(self.layer),))
        self.assertEqual(request.annotation_reference, 0)
        self.assertEqual(request.annotation_layers, (str(self.layer),))

    def test_snapshot_replaces_only_target_and_survives_uploaded_file_removal(self):
        original_bytes = [Path(path).read_bytes() for path in self.paths]
        job = self.root / "job"
        job.mkdir()
        clean = core.copy_inputs(self.paths, job)
        with patch.object(annotations, "_rgba", wraps=annotations._rgba) as decode:
            model, suffix, info = annotations.snapshot_annotation(clean, 1, (str(self.layer),), job)
        self.assertEqual(decode.call_args_list, [call(clean[1]), call(str(self.layer), layer=True)])
        self.assertEqual(model[0], clean[0])
        self.assertEqual(model[1], str(job / "reference-02-annotated.png"))
        self.assertEqual(len(model), len(self.paths))
        self.assertIn("Image 2", suffix)
        self.assertIn("remove the annotation marks", suffix)
        saved_layer = job / "annotation-02-layer-01.png"
        self.assertEqual(
            info,
            {
                "reference_index": 2,
                "original_path": clean[1],
                "annotated_path": model[1],
                "layer_paths": [str(saved_layer)],
                "bounds": [2, 1, 6, 4],
            },
        )
        self.assertEqual(saved_layer.read_bytes(), self.layer.read_bytes())
        self.assertEqual([Path(path).read_bytes() for path in self.paths], original_bytes)
        with Image.open(clean[1]) as original, Image.open(self.layer) as layer:
            expected = Image.alpha_composite(original, layer)
            png = BytesIO()
            expected.save(png, format="PNG")
            self.assertEqual(Path(model[1]).read_bytes(), png.getvalue())
            with Image.open(model[1]) as generated:
                self.assertEqual(generated.mode, "RGBA")
                self.assertEqual(generated.tobytes(), expected.tobytes())
            self.assertEqual(original.getpixel((2, 1)), (80, 100, 120, 200))
        for path in (self.first, self.second, self.background, self.layer, self.empty):
            path.unlink()
        for path in [*model, info["original_path"], *info["layer_paths"]]:
            with Image.open(path) as image:
                image.load()
        self.assertEqual(annotations.snapshot_annotation(clean, -1, (), job), (clean, "", {}))

    def test_multiple_layers_keep_order_and_union_bounds(self):
        second_layer = self.root / "second-layer.png"
        with Image.new("RGBA", (8, 6), (0, 0, 0, 0)) as image:
            ImageDraw.Draw(image).rectangle((4, 2, 7, 5), fill=(0, 255, 0, 192))
            image.save(second_layer)
        job = self.root / "job"
        job.mkdir()
        clean = core.copy_inputs(self.paths, job)
        layers = (str(self.layer), str(second_layer))
        with patch.object(annotations, "_rgba", wraps=annotations._rgba) as decode:
            model, _, info = annotations.snapshot_annotation(clean, 0, layers, job)
        self.assertEqual(decode.call_args_list, [call(clean[0]), *(call(path, layer=True) for path in layers)])
        self.assertEqual([Path(p).read_bytes() for p in info["layer_paths"]], [Path(p).read_bytes() for p in layers])
        self.assertEqual(info["bounds"], [2, 1, 8, 6])
        with Image.open(clean[0]) as base, Image.open(self.layer) as first, Image.open(second_layer) as second:
            expected = Image.alpha_composite(Image.alpha_composite(base, first), second)
            png = BytesIO()
            expected.save(png, format="PNG")
            self.assertEqual(Path(model[0]).read_bytes(), png.getvalue())

    def test_snapshot_validates_target_and_layer_list_before_decoding(self):
        layers = (str(self.layer),)
        with patch.object(annotations, "_rgba") as decode:
            for index, values, message in (
                (-1, layers, "参照番号"),
                (True, layers, "参照番号"),
                (len(self.paths), layers, "参照番号"),
                (0, str(self.layer), "最大8"),
                (0, layers * 9, "最大8"),
                (0, (), "描画がありません"),
            ):
                with self.subTest(index=index, values=values), self.assertRaisesRegex(core.QwenImage21Error, message):
                    annotations.snapshot_annotation(self.paths, index, values, self.root)
            decode.assert_not_called()

    def _files(self):
        return {path.name: path.read_bytes() for path in self.root.iterdir()}

    def test_snapshot_rejects_invalid_layers_without_leaving_files(self):
        opaque, wrong, blank, broken = (self.root / name for name in ("rgb.png", "size.png", "blank.png", "broken.png"))
        Image.new("RGB", (8, 6), "red").save(opaque)
        Image.new("RGBA", (6, 8), "red").save(wrong)
        Image.new("RGBA", (6, 8)).save(blank)
        # Keep the PNG checksum valid so verification passes and decoding fails.
        data = bytearray(self.layer.read_bytes())
        start = data.index(b"IDAT")
        end = start + 4 + int.from_bytes(data[start - 4 : start])
        data[start + 4] = 0
        data[end : end + 4] = crc32(data[start:end]).to_bytes(4)
        broken.write_bytes(data)
        originals = self._files()
        for layers, message in (
            ((self.layer, opaque), "アルファ"),
            ((self.layer, wrong), "サイズが一致しません"),
            ((self.layer, broken), "描画画像を読み込めません"),
            ((self.empty, self.empty), "描画がありません"),
            ((self.empty, blank), "描画がありません"),
            ((wrong, opaque), "アルファ"),
            ((wrong, broken), "描画画像を読み込めません"),
        ):
            with self.subTest(layers=layers):
                with self.assertRaisesRegex(core.QwenImage21Error, message):
                    annotations.snapshot_annotation(self.paths, 0, tuple(map(str, layers)), self.root)
                self.assertEqual(self._files(), originals)

    def test_snapshot_preserves_references_and_error_priority_on_output_conflicts(self):
        layer = self.root / "annotation-01-layer-02.png"
        annotated = self.root / "reference-01-annotated.png"
        wrong = self.root / "size.png"
        Image.new("RGBA", (6, 8), "red").save(wrong)
        strokes = (self.layer, self.layer)
        for conflicts, layers, message in (
            ((layer,), strokes, "描画レイヤーと元の参照画像"),
            ((annotated,), strokes, "描画付き画像と元の参照画像"),
            ((layer, annotated), strokes, "描画付き画像と元の参照画像"),
            ((layer, annotated), (self.empty, self.empty), "描画がありません"),
            ((layer, annotated), (*strokes, wrong), "サイズが一致しません"),
        ):
            with self.subTest(conflicts=conflicts, layers=layers):
                for path in conflicts:
                    path.write_bytes(self.second.read_bytes())
                paths = [str(self.first), *map(str, conflicts)]
                originals = self._files()
                with self.assertRaisesRegex(core.QwenImage21Error, message):
                    annotations.snapshot_annotation(paths, 0, tuple(map(str, layers)), self.root)
                self.assertEqual(self._files(), originals)
                for path in conflicts:
                    path.unlink()

    def test_snapshot_removes_partial_files_on_interrupted_save(self):
        save = Image.Image.save
        originals = self._files()
        for name in ("annotation-01-layer-02.png", "reference-01-annotated.png"):

            def interrupted(image, path, *, format, target=name):
                if path.name == target:
                    path.write_bytes(b"partial")
                    raise KeyboardInterrupt
                save(image, path, format=format)

            with self.subTest(name=name), patch.object(Image.Image, "save", interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    annotations.snapshot_annotation(self.paths, 0, (str(self.layer),) * 2, self.root)
                self.assertEqual(self._files(), originals)

    def test_snapshot_rejects_clean_file_outside_job(self):
        job = self.root / "job"
        job.mkdir()
        with self.assertRaisesRegex(core.QwenImage21Error, "外側"):
            annotations.snapshot_annotation(self.paths, 0, (str(self.layer),), job)


class AnnotationServiceTests(unittest.TestCase):
    def setUp(self):
        from tools.tests.test_qwen_image21_service import isolate_local_assets

        temporary = tempfile.TemporaryDirectory(prefix="qwen-annotation-assets-")
        self.addCleanup(temporary.cleanup)
        isolate_local_assets(self, temporary.name)

    def test_service_archives_original_and_layers_before_worker_uses_annotated_reference(self):
        from tools.tests.test_qwen_image21_service import FakeResident, Lease, Residency, installed_runtime

        with tempfile.TemporaryDirectory(prefix="qwen-annotation-service-") as temporary:
            root = Path(temporary)
            runtime = root / "runtime"
            installed_runtime(runtime)
            original, layer = root / "upload.png", root / "strokes.png"
            Image.new("RGBA", (32, 32), (20, 30, 40, 200)).save(original)
            with Image.new("RGBA", (32, 32), (0, 0, 0, 0)) as image:
                ImageDraw.Draw(image).ellipse((8, 8, 22, 22), outline=(255, 0, 0, 255), width=2)
                image.save(layer)
            worker = FakeResident("wait")
            studio = service.Studio(
                runtime,
                root / "outputs",
                ownership_factory=Lease,
                release_vram=lambda: None,
                worker_factory=lambda *_: worker,
                residency=Residency(),
                poll_interval=0.01,
            )
            try:
                request = core.Request(
                    "Make the indicated object blue.",
                    width=256,
                    height=256,
                    input_images=(str(original),),
                    annotation_reference=0,
                    annotation_layers=(str(layer),),
                )
                identifier = studio.start(request, "owner")
                original.unlink()
                layer.unlink()
                saved = core.read_json(root / "outputs" / identifier / "request.json")
                self.assertEqual(saved["user_prompt"], request.prompt)
                self.assertTrue(saved["prompt"].startswith(request.prompt))
                self.assertIn("Image 1", saved["prompt"])
                self.assertEqual(saved["annotation_layers"], saved["annotation"]["layer_paths"])
                self.assertEqual(saved["input_images"], [saved["annotation"]["annotated_path"]])
                for path in [saved["annotation"]["original_path"], *saved["annotation_layers"], *saved["input_images"]]:
                    self.assertTrue(Path(path).is_file())
                    self.assertTrue(Path(path).is_relative_to(root / "outputs" / identifier))
                worker.mode = "complete"
                self.assertTrue(studio._jobs[identifier].done.wait(5))
                self.assertEqual(studio.status(identifier, "owner")["state"], "complete")
            finally:
                studio.shutdown()


if __name__ == "__main__":
    unittest.main()
