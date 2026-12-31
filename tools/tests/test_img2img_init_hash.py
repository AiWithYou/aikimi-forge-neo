"""Exercise init image saving and grid metadata without loading a model."""

import hashlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

PACKAGES = Path(__file__).resolve().parents[2] / "modules_forge" / "packages"
with patch.object(sys, "argv", [sys.argv[0], "--cpu"]), patch.object(sys, "path", [str(PACKAGES), *sys.path]):
    from modules import shared, shared_init

    if shared.opts is None:
        shared_init.initialize()

    from modules import processing
    from scripts import xyz_grid


def digest(image):
    return hashlib.md5(image.tobytes(), usedforsecurity=False).hexdigest()


class InitImageHashTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(shared, "opts", processing.opts))
        self.enterContext(patch.object(processing.images, "opts", processing.opts))
        self.enterContext(
            patch.dict(
                processing.opts.data,
                save_init_img=True,
                outdir_init_images=str(self.directory),
                save_images_replace_action="Number Suffix",
                enable_pnginfo=True,
                grid_save=False,
                multiple_tqdm=False,
            )
        )
        model = SimpleNamespace(use_distilled_cfg_scale=False, use_shift=False, is_sd1=False)
        self.enterContext(patch.object(shared, "sd_model", model))
        self.enterContext(patch.object(processing.sd_samplers, "create_sampler"))
        self.enterContext(patch.object(processing.devices, "torch_gc"))
        self.enterContext(patch.object(processing, "images_tensor_to_samples", side_effect=lambda image, *_: image))
        self.image = Image.new("RGBA", (8, 8), (70, 110, 210, 128))
        self.p = processing.StableDiffusionProcessingImg2Img(
            sd_model=None, init_images=[self.image], width=8, height=8, sampler_name="Euler", scheduler="Simple",
        )
        self.p.img2img_image_conditioning = lambda *_: None
        self.p.all_prompts, self.p.all_negative_prompts = ["test"], [""]
        self.p.all_seeds, self.p.all_subseeds = [1], [2]

    def test_disabled_on_reuse_skips_source_bytes_and_hash_without_changing_pixels(self):
        self.p.init([], [], [])
        pixels = self.p.init_latent
        self.assertEqual(self.p.init_img_hash, digest(self.image))
        processing.opts.save_init_img = False
        with (
            patch.object(self.image, "tobytes", wraps=self.image.tobytes) as read,
            patch.object(processing, "hashlib", wraps=hashlib) as hashes,
        ):
            self.p.init([], [], [])
        read.assert_not_called()
        hashes.md5.assert_not_called()
        self.assertIsNone(self.p.init_img_hash)
        self.assertTrue(pixels.equal(self.p.init_latent))
        self.assertEqual(len(list(self.directory.iterdir())), 1)

    def test_enabled_uses_original_pixels_numbered_duplicates_and_last_image_in_infotext(self):
        last = Image.new("RGB", (16, 16), "red")
        last.info["source"] = "original"
        self.p.init_images = [self.image, self.image.copy(), last]
        self.p.batch_size = 3
        first_hash, last_hash = digest(self.image), digest(last)
        self.p.init([], [], [])
        self.assertEqual(
            {file.name for file in self.directory.iterdir()},
            {f"{first_hash}.png", f"{first_hash}-1.png", f"{last_hash}.png"},
        )
        with Image.open(self.directory / f"{last_hash}.png") as saved:
            self.assertEqual(saved.info["source"], "original")
            self.assertEqual(saved.size, last.size)
            self.assertEqual(saved.tobytes(), last.tobytes())
        self.assertEqual(self.p.init_img_hash, last_hash)
        text = processing.create_infotext(self.p, ["test"], [1], [2])
        self.assertIn(f"Init image hash: {last_hash}", text)

    def test_empty_input_clears_previous_hash(self):
        self.p.init_img_hash = "old"
        self.p.init_images = []
        self.p.init([], [], [])
        self.assertIsNone(self.p.init_img_hash)

    def test_setup_failure_clears_previous_hash(self):
        self.p.init_img_hash = "old"
        processing.sd_samplers.create_sampler.side_effect = ValueError("invalid sampler")
        with self.assertRaisesRegex(ValueError, "invalid sampler"):
            self.p.init([], [], [])
        self.assertIsNone(self.p.init_img_hash)

    def test_read_failure_does_not_retain_first_image_hash(self):
        second = self.image.copy()
        self.p.init_images = [self.image, second]
        self.p.batch_size = 2
        with (
            patch.object(second, "tobytes", side_effect=OSError("unreadable")),
            self.assertRaisesRegex(OSError, "unreadable"),
        ):
            self.p.init([], [], [])
        self.assertIsNone(self.p.init_img_hash)

    def test_disabled_between_images_does_not_retain_first_image_hash(self):
        def disable_saving(*args, **kwargs):
            processing.opts.save_init_img = False

        self.p.init_images = [self.image, self.image.copy()]
        self.p.batch_size = 2
        with patch.object(processing.images, "save_image", side_effect=disable_saving) as save:
            self.p.init([], [], [])
        save.assert_called_once()
        self.assertIsNone(self.p.init_img_hash)

    def test_disabled_during_read_skips_save_and_discards_hash(self):
        read = self.image.tobytes

        def disable_saving():
            processing.opts.save_init_img = False
            return read()

        with patch.object(self.image, "tobytes", side_effect=disable_saving):
            self.p.init([], [], [])
        self.assertEqual(list(self.directory.iterdir()), [])
        self.assertIsNone(self.p.init_img_hash)

    def test_xyz_grid_only_reports_saved_images_after_api_settings_are_restored(self):
        def process_cell(p):
            p.init([], [], [])
            return processing.Processed(p, [self.image], seed=1)

        script = xyz_grid.Script()
        script.current_axis_options = xyz_grid.axis_options
        self.enterContext(patch.object(processing, "manage_model_and_prompt_cache"))
        self.enterContext(patch.object(processing, "process_images_inner", side_effect=process_cell))
        self.enterContext(patch.object(xyz_grid, "refresh_loading_params_for_xyz_grid"))
        self.enterContext(patch.object(xyz_grid, "state", SimpleNamespace(stopping_generation=False)))
        self.enterContext(patch.object(xyz_grid, "opts", processing.opts))
        self.enterContext(patch.object(Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS))
        for save in (False, True):
            with self.subTest(save=save):
                self.p.override_settings = {"save_init_img": save}
                result = script.run(
                    self.p, 0, "", [], 0, "", [], 0, "", [], draw_legend=False, include_lone_images=False,
                    include_sub_grids=True, no_fixed_seeds=True, vary_seeds_x=False, vary_seeds_y=False,
                    vary_seeds_z=False, row_count=1, margin_size=0, csv_mode=False,
                )
                self.assertTrue(processing.opts.save_init_img)
                self.assertEqual(len(result.images), 2)
                grid, subgrid = result.infotexts[:2]
                for text in (grid, subgrid):
                    if save:
                        self.assertIn(f"Init image hash: {digest(self.image)}", text)
                    else:
                        self.assertNotIn("Init image hash", text)
                self.assertEqual(len(list(self.directory.iterdir())), int(save))
