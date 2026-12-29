"""Batch img2img restores preferences and reuses directory listings for masks and ControlNet."""

from __future__ import annotations

import ast
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]


def load_functions(source, names, namespace):
    tree = ast.parse(source.read_text(encoding="utf-8"))
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(  # noqa: S102 - isolate repository functions from the UI and model loader
        compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace
    )


class BatchSettingsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.options = SimpleNamespace(
            infotext_styles="Apply if any",
            img2img_batch_use_original_name=False,
            img2img_batch_show_results_limit=10,
        )
        self.generation_settings = []
        self.p = SimpleNamespace(
            prompt="base",
            negative_prompt="negative",
            seed=10,
            cfg_scale=7.0,
            sampler_name="Euler",
            steps=20,
            override_settings={},
            n_iter=1,
            batch_size=1,
        )

        def generate(_p):
            self.generation_settings.append((self.p.prompt, self.options.infotext_styles))
            return SimpleNamespace(images=[Image.new("RGB", (64, 64))], infotexts=["fixture"])

        self.namespace = {
            "print": lambda *_args, **_kwargs: None,
            "os": os,
            "Path": Path,
            "processing": SimpleNamespace(fix_seed=lambda _p: None),
            "shared": SimpleNamespace(
                opts=self.options,
                walk_files=lambda *_args, **_kwargs: [str(self.root / "input.png")],
            ),
            "state": SimpleNamespace(skipped=False, interrupted=False, stopping_generation=False),
            "images": SimpleNamespace(
                read=lambda _path: Image.new("RGB", (64, 64)),
                read_info_from_image=lambda _image: ("metadata", {}),
            ),
            "ImageOps": ImageOps,
            "UnidentifiedImageError": UnidentifiedImageError,
            "_STEP": 8,
            "get_closet_checkpoint_match": lambda _name: None,
            "parse_generation_parameters": self.parse_success,
            "modules": SimpleNamespace(
                scripts=SimpleNamespace(scripts_img2img=SimpleNamespace(run=lambda *_args: None))
            ),
            "opts": self.options,
            "process_images": generate,
        }
        load_functions(ROOT / "modules/img2img.py", {"process_batch"}, self.namespace)
        self.process_batch = self.namespace["process_batch"]

    def parse_success(self, _info):
        self.assertEqual(self.options.infotext_styles, "Ignore")
        return {"Prompt": "source"}

    def run_batch(self):
        return self.process_batch(self.p, str(self.root), "", "", [], use_png_info=True, png_info_props=["Prompt"])

    def prepare_controlnet(self, directory):
        self.p.init_images = [Image.new("RGB", (8, 8))]
        self.p.resize_mode = 0
        self.namespace["re"] = re
        load_functions(ROOT / "modules/util.py", {"natural_sort_key", "walk_files"}, self.namespace)
        self.control_walk = Mock(wraps=self.namespace["walk_files"])
        self.logger = Mock()
        self.namespace.update(
            np=np,
            Image=Image,
            HWC3=lambda image: image,
            external_code=SimpleNamespace(
                resize_mode_from_value=lambda mode: mode, ResizeMode=SimpleNamespace(OUTER_FIT=2)
            ),
            ControlNetUiGroup=SimpleNamespace(GLOBAL_CONTROLNET_BATCH_DIR=str(directory)),
            util=SimpleNamespace(walk_files=self.control_walk),
            logger=self.logger,
        )
        load_functions(
            ROOT / "extensions-builtin/sd_forge_controlnet/scripts/controlnet.py", {"get_input_data"}, self.namespace
        )

    def control_pixel(self, index=0):
        script = SimpleNamespace(try_crop_image_with_a1111_mask=lambda _p, _unit, image, *_args: image)
        unit = SimpleNamespace(
            _idx=index,
            resize_mode=0,
            image=None,
            mask_image=None,
            image_fg=None,
            mask_image_fg=None,
            use_preview_as_input=False,
        )
        images, _ = self.namespace["get_input_data"](script, self.p, unit, None, 8, 8)
        return int(images[0][0][0, 0, 0])

    def make_control(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (value, 0, 0)).save(path)
        return str(path)

    def test_controlnet_reuses_normalized_input_directory_without_hidden_option(self):
        files = [self.make_control("frame2.png", 2), self.make_control("frame10.png", 10)]
        self.prepare_controlnet(os.path.join(str(self.root), "."))
        shared = self.namespace["shared"]
        shared.walk_files = Mock(return_value=files)
        self.control_walk.return_value = files
        pixels = []
        self.namespace["process_images"] = lambda _p: pixels.append(self.control_pixel())

        self.run_batch()

        shared.walk_files.assert_called_once()
        self.control_walk.assert_not_called()
        self.assertEqual(pixels, [2, 10])

    def test_controlnet_does_not_seed_directory_cache_from_uploads_or_ambiguous_paths(self):
        for source in ("", f"{self.root} ", [SimpleNamespace(name="uploaded.png")]):
            with self.subTest(source=source):
                self.run_batch()
                self.process_batch(self.p, source, "", "", [])
                self.assertFalse(getattr(self.p, "_batch_dir_files_cache", {}))

    def test_controlnet_walks_separate_directory_once_and_advances_each_unit_independently(self):
        self.options.list_hidden_files = False
        directory = self.root / "control"
        self.make_control("control/frame10.png", 10)
        self.make_control("control/frame2.png", 2)
        self.prepare_controlnet(directory)
        self.run_batch()
        self.control_walk.assert_not_called()

        self.assertEqual([self.control_pixel(i) for i in (0, 0, 1, 0, 1)], [2, 10, 2, 2, 10])
        self.assertEqual(self.p._cnet_batch_dir_idx, {0: 3, 1: 2})
        self.control_walk.assert_called_once_with(
            str(directory), allowed_extensions=(".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".avif")
        )

    def test_controlnet_matches_first_exact_stem_without_advancing_the_unit(self):
        self.options.list_hidden_files = False
        self.make_control("control/a/scene.png", 1)
        self.make_control("control/b/Scene.png", 2)
        self.make_control("control/c/Scene.png", 3)
        self.prepare_controlnet(self.root / "control")
        source = self.root / "Scene.jpg"
        source.touch()
        self.p.init_images[0].filename = str(source)

        self.assertEqual(self.control_pixel(), 2)
        self.logger.error.assert_not_called()
        self.assertIn("idx=None", self.logger.info.call_args.args[0])
        self.assertEqual(self.control_pixel(1), 2)
        self.p.init_images[0].filename = ""
        self.assertEqual(self.control_pixel(), 1)
        self.control_walk.assert_called_once()

    def test_controlnet_indexes_stems_only_once_after_a_source_file_is_available(self):
        self.prepare_controlnet(self.root)
        first = self.make_control("one.png", 1)
        second = self.make_control("two.png", 2)
        self.control_walk.return_value = [first, second]
        source = self.root / "two.jpg"
        self.p.init_images[0].filename = str(source)

        with patch.object(os.path, "splitext", wraps=os.path.splitext) as splitext:
            self.assertEqual(self.control_pixel(), 1)
            self.assertNotIn(call("one.png"), splitext.call_args_list)
            source.touch()
            self.assertEqual(self.control_pixel(), 2)
            self.assertEqual(self.control_pixel(), 2)
            self.assertEqual(splitext.call_args_list.count(call("one.png")), 1)

    def test_controlnet_refreshes_stems_between_batches_on_the_same_processing_object(self):
        self.options.list_hidden_files = False
        self.prepare_controlnet(self.root)
        first = self.make_control("a/scene.png", 1)
        second = self.make_control("b/scene.png", 2)
        self.namespace["shared"].walk_files = Mock(side_effect=[[first], [second]])
        pixels = []

        def generate(p):
            p.init_images[0].filename = first
            pixels.append(self.control_pixel())

        self.namespace["process_images"] = generate
        self.run_batch()
        self.run_batch()
        self.assertEqual(pixels, [1, 2])
        self.control_walk.assert_not_called()

    def test_controlnet_hidden_setting_separates_empty_and_populated_listings(self):
        self.make_control("control/.hidden/Scene.png", 4)
        self.prepare_controlnet(self.root / "control")
        source = self.root / "Scene.jpg"
        source.touch()
        self.p.init_images[0].filename = str(source)

        for hidden, expected in ((False, 0), (False, 0), (True, 4), (True, 4), (False, 0)):
            self.options.list_hidden_files = hidden
            self.assertEqual(self.control_pixel(), expected)
        self.assertEqual(self.control_walk.call_count, 2)

    def assert_inpaint_batch(self, inputs, masks, expected, missing=()):
        mask_dir = self.root / "masks"
        shared = self.namespace["shared"]
        shared.walk_files = lambda *_args, **_kwargs: [str(self.root / name) for name in inputs]
        shared.listfiles = Mock(return_value=[str(mask_dir / name) for name in masks])
        messages = []
        generated = []

        def read(path):
            image = Image.new("RGB", (64, 64))
            image.info["name"] = Path(path).name
            return image

        def generate(p):
            generated.append((p.init_images[0].info["name"], p.image_mask.info["name"]))

        self.namespace["print"] = messages.append
        self.namespace["images"].read = read
        self.namespace["process_images"] = generate
        with patch.object(Path, "glob") as glob, patch.object(os, "listdir", wraps=os.listdir) as listdir:
            self.process_batch(self.p, str(self.root), "", str(mask_dir), [])

        shared.listfiles.assert_called_once_with(str(mask_dir))
        glob.assert_not_called()
        listdir.assert_not_called()
        self.assertEqual(generated, expected)
        self.assertEqual(
            [message for message in messages if message.startswith("Warning:")],
            [f"Warning: mask is not found for {self.root / name} in {mask_dir}. Skipping it." for name in missing],
        )

    def test_masks_match_literal_stems_from_one_listing_and_skip_missing(self):
        self.assert_inpaint_batch(
            ["scene.jpg", "foo.png", "foo.bar.png", "missing.png", "photo_[1].png"],
            ["scene.webp", "foo.bar.mask.png", "photo_1.png", "photo_[1].jpg"],
            [
                ("scene.jpg", "scene.webp"),
                ("foo.png", "foo.bar.mask.png"),
                ("foo.bar.png", "foo.bar.mask.png"),
                ("photo_[1].png", "photo_[1].jpg"),
            ],
            missing=["missing.png"],
        )

    def test_dot_prefixed_inputs_lazily_index_hidden_masks_once(self):
        mask_dir = self.root / "masks"
        mask_dir.mkdir()
        for name in ("a.png", "b.png", ".photo.png", ".second.mask.png"):
            (mask_dir / name).touch()
        shared = self.namespace["shared"]
        inputs = ["a.jpg", ".photo.jpg", ".second.jpg", ".missing.jpg"]
        shared.walk_files = lambda *_args, **_kwargs: [str(self.root / name) for name in inputs]
        shared.listfiles = Mock(return_value=[str(mask_dir / "a.png"), str(mask_dir / "b.png")])
        messages = []
        generated = []

        def read(path):
            image = Image.new("RGB", (64, 64))
            image.info["name"] = Path(path).name
            return image

        def generate(p):
            generated.append((p.init_images[0].info["name"], p.image_mask.info["name"]))

        self.namespace["print"] = messages.append
        self.namespace["images"].read = read
        self.namespace["process_images"] = generate
        with patch.object(Path, "glob") as glob, patch.object(os, "listdir", wraps=os.listdir) as listdir:
            self.process_batch(self.p, str(self.root), "", str(mask_dir), [])

        shared.listfiles.assert_called_once_with(str(mask_dir))
        glob.assert_not_called()
        listdir.assert_called_once_with(str(mask_dir))
        self.assertEqual(
            generated,
            [("a.jpg", "a.png"), (".photo.jpg", ".photo.png"), (".second.jpg", ".second.mask.png")],
        )
        self.assertEqual(
            [message for message in messages if message.startswith("Warning:")],
            [f"Warning: mask is not found for {self.root / '.missing.jpg'} in {mask_dir}. Skipping it."],
        )

    def test_mask_matching_follows_platform_case_rules(self):
        matches = os.path.normcase("Scene") == os.path.normcase("SCENE")
        self.assert_inpaint_batch(
            ["Scene.png"],
            ["SCENE.jpg", "other.png"],
            [("Scene.png", "SCENE.jpg")] if matches else [],
            missing=[] if matches else ["Scene.png"],
        )

    def test_single_mask_is_shared_by_all_inputs(self):
        self.assert_inpaint_batch(
            ["a.png", "b.jpg"], ["shared.png"], [("a.png", "shared.png"), ("b.jpg", "shared.png")]
        )

    def test_duplicate_stems_use_first_mask_in_listfiles_order(self):
        self.assert_inpaint_batch(["a.png"], ["a.webp", "a.jpg"], [("a.png", "a.webp")])

    def test_success_restores_style_preference_before_generation(self):
        self.run_batch()
        self.assertEqual(self.options.infotext_styles, "Apply if any")
        self.assertEqual(self.generation_settings, [("base source", "Apply if any")])

    def test_failed_metadata_restores_preference_and_uses_default_prompt(self):
        def parse_failure(_info):
            self.assertEqual(self.options.infotext_styles, "Ignore")
            raise ValueError("invalid PNG metadata")

        self.namespace["parse_generation_parameters"] = parse_failure
        self.run_batch()
        self.assertEqual(self.options.infotext_styles, "Apply if any")
        self.assertEqual(self.generation_settings, [("base", "Apply if any")])

    def test_interruption_restores_preference_and_propagates(self):
        error = KeyboardInterrupt("cancelled")

        def interrupt(_info):
            self.assertEqual(self.options.infotext_styles, "Ignore")
            raise error

        self.namespace["parse_generation_parameters"] = interrupt
        with self.assertRaises(KeyboardInterrupt) as caught:
            self.run_batch()
        self.assertIs(caught.exception, error)
        self.assertEqual(self.options.infotext_styles, "Apply if any")
        self.assertEqual(self.generation_settings, [])


if __name__ == "__main__":
    unittest.main()
