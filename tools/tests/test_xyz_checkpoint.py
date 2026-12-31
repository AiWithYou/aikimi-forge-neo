"""Exercise the XYZ checkpoint override through process_images without loading weights."""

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
        with patch("modules.options.Options.load"):
            shared_init.initialize()

    from modules import processing, sd_models
    from modules_forge import main_entry
    from scripts import xyz_grid


class XYZCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        home, extra = self.root / "home", self.root / "extra"
        self.enterContext(patch.object(sd_models, "model_path", str(home)))
        self.enterContext(patch.object(sd_models.cmd_opts, "ckpt_dirs", [str(extra)]))
        self.enterContext(patch.object(sd_models, "checkpoints_list", {}))
        self.enterContext(patch.object(sd_models, "checkpoint_aliases", {}))
        self.a = self.register(home, "a" * 64)
        self.b = self.register(extra, "b" * 64)

        self.enterContext(patch.object(shared, "opts", processing.opts))
        self.enterContext(patch.object(xyz_grid, "opts", processing.opts))
        self.enterContext(
            patch.dict(
                processing.opts.data,
                sd_model_checkpoint=self.a.filename,
                forge_additional_modules=[],
                grid_save=False,
                multiple_tqdm=False,
                add_model_name_to_info=True,
                add_model_hash_to_info=True,
            )
        )
        model = SimpleNamespace(use_distilled_cfg_scale=False, use_shift=False, is_sd1=False)
        self.enterContext(patch.object(shared, "sd_model", model))
        self.enterContext(patch.object(xyz_grid, "state", SimpleNamespace(stopping_generation=False)))
        self.enterContext(patch.object(Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS))
        self.enterContext(patch.object(main_entry, "refresh_model_loading_parameters"))
        self.enterContext(patch.object(processing, "manage_model_and_prompt_cache"))
        self.enterContext(patch.object(processing, "process_images_inner", self.render_cell))
        self.selected = []
        self.overrides = []
        self.p = processing.StableDiffusionProcessing(
            sd_model=None, seed=1, width=8, height=8, sampler_name="Euler", scheduler="Simple",
        )
        self.p.all_prompts, self.p.all_negative_prompts = ["test"], [""]
        self.script = xyz_grid.Script()
        self.script.current_axis_options = xyz_grid.axis_options
        self.checkpoint = next(i for i, opt in enumerate(xyz_grid.axis_options) if opt.label == "Checkpoint name")

    def register(self, directory, digest):
        directory.mkdir()
        path = directory / "base.ckpt"
        path.touch()
        with patch.object(sd_models.hashes, "sha256_from_cache", return_value=digest):
            info = sd_models.CheckpointInfo(str(path))
        info.register()
        return info

    def render_cell(self, p):
        info = sd_models.select_checkpoint()
        self.selected.append(info)
        self.overrides.append(p.override_settings.get("sd_model_checkpoint"))
        p.all_seeds, p.all_subseeds = [p.seed], [p.subseed]
        p.sd_model_name, p.sd_model_hash = info.name_for_extra, info.shorthash
        text = processing.create_infotext(p, p.all_prompts, p.all_seeds, p.all_subseeds)
        return processing.Processed(p, [Image.new("RGB", (8, 8))], seed=p.seed, info=text)

    def grid(self, axis=None, titles=None, *, csv_value=None):
        axes = [(0, "", [])] * 3
        if axis:
            axes["XYZ".index(axis)] = (self.checkpoint, csv_value or "", titles or [])
        return self.script.run(
            self.p, *axes[0], *axes[1], *axes[2], draw_legend=False, include_lone_images=True,
            include_sub_grids=True, no_fixed_seeds=True, vary_seeds_x=False, vary_seeds_y=False,
            vary_seeds_z=False, row_count=1, margin_size=0, csv_mode=csv_value is not None,
        )

    def test_hashed_choices_select_the_right_files_on_each_axis_without_exposing_paths(self):
        choices = self.script.current_axis_options[self.checkpoint].choices()
        self.assertCountEqual(choices, [self.a.title, self.b.title])
        expected = [self.b, self.a, self.b]
        titles = [info.title for info in expected]
        for axis in "XYZ":
            with self.subTest(axis=axis), patch.object(xyz_grid, "draw_xyz_grid", wraps=xyz_grid.draw_xyz_grid) as draw:
                self.selected.clear()
                result = self.grid(axis, titles.copy())
                self.assertEqual(self.selected, expected)
                self.assertEqual(draw.call_args.kwargs[f"{axis.lower()}_labels"], titles)
                self.assertIn(f'{axis} Values: "{",".join(titles)}"', result.infotexts[0])
                for text in result.infotexts:
                    self.assertNotIn(self.root.name, text)
                for text, info in zip(result.infotexts[-len(expected):], expected, strict=True):
                    self.assertIn(f"Model hash: {info.shorthash}", text)
                self.assertEqual(shared.opts.sd_model_checkpoint, self.a.filename)
                self.assertEqual(self.p.override_settings, {})

    def test_explicit_csv_path_stays_in_grid_input_and_clearing_the_axis_restores_the_original(self):
        result = self.grid("X", csv_value=xyz_grid.list_to_csv_string([self.b.filename]))
        self.assertIn(self.root.name, result.infotexts[0])
        self.assertNotIn(self.root.name, result.infotexts[-1])
        self.grid()
        self.assertEqual(self.selected, [self.b, self.a])
        self.assertEqual(self.overrides, [self.b.filename, None])
        self.assertEqual(shared.opts.sd_model_checkpoint, self.a.filename)

    def test_registered_links_use_the_listed_filename_and_do_not_add_the_target_to_the_axes(self):
        for target_name in ("weights", "external.ckpt"):
            with self.subTest(target=target_name):
                target = self.root / target_name
                target.touch()
                link = Path(self.a.filename).with_name(target_name + "-alias.ckpt")
                try:
                    link.symlink_to(target)
                except OSError as exc:
                    self.skipTest(f"Symlinks unavailable: {exc}")
                with patch.object(sd_models.hashes, "sha256_from_cache", return_value="c" * 64):
                    model = sd_models.CheckpointInfo(str(link))
                model.register()
                choices = self.script.current_axis_options[self.checkpoint].choices
                before = list(choices())
                self.selected.clear()
                result = self.grid("X", [model.title])
                self.assertEqual(self.selected, [model])
                self.assertEqual(list(choices()), before)
                self.assertIsNone(sd_models.get_closet_checkpoint_match(str(target)))
                self.assertTrue(all(self.root.name not in text for text in result.infotexts))
                self.assertEqual(shared.opts.sd_model_checkpoint, self.a.filename)

    def test_duplicate_names_can_select_a_registered_link_without_registering_its_target(self):
        target = self.root / "payload"
        target.touch()
        link = Path(self.b.filename)
        link.unlink()
        try:
            link.symlink_to(target)
        except OSError as exc:
            self.skipTest(f"Symlinks unavailable: {exc}")
        result = self.grid("X", [self.b.title, self.a.title, self.b.title])
        self.assertEqual(self.selected, [self.b, self.a, self.b])
        self.assertTrue(all(self.root.name not in text for text in result.infotexts))
        self.assertEqual(shared.opts.sd_model_checkpoint, self.a.filename)

    def test_restoring_an_initial_link_keeps_the_original_cell_and_choices(self):
        for target_name in ("blob", "external.ckpt"):
            target = self.root / target_name
            target.touch()
            link = Path(self.b.filename)
            link.unlink()
            try:
                link.symlink_to(target)
            except OSError as exc:
                self.skipTest(f"Symlinks unavailable: {exc}")
            for initial in (self.b.filename, self.b.title):
                with self.subTest(target=target_name, initial=initial), patch.object(shared.opts, "save") as save:
                    shared.opts.data["sd_model_checkpoint"] = initial
                    choices = self.script.current_axis_options[self.checkpoint].choices
                    before = list(choices())
                    self.selected.clear()
                    result = self.grid("X", [self.a.title])
                    self.assertEqual(self.selected, [self.a])
                    self.assertIs(sd_models.select_checkpoint(), self.b)
                    self.assertEqual(shared.opts.sd_model_checkpoint, initial)
                    self.assertIn(f"Model hash: {self.a.shorthash}", result.infotexts[-1])
                    self.assertEqual(list(choices()), before)
                    self.assertIsNone(sd_models.get_closet_checkpoint_match(str(target)))
                    save.assert_not_called()

    def test_an_unchanged_title_allows_other_overrides_with_frozen_checkpoint(self):
        from modules.shared_cmd_options import cmd_opts

        shared.opts.data.update(sd_model_checkpoint=self.a.title, CLIP_stop_at_last_layers=2)
        self.p.override_settings.update(sd_model_checkpoint=self.a.title, CLIP_stop_at_last_layers=3)
        with patch.object(cmd_opts, "freeze_specific_settings", "sd_model_checkpoint"):
            processing.process_images(self.p)
        self.assertEqual(self.selected, [self.a])
        self.assertEqual(shared.opts.CLIP_stop_at_last_layers, 2)
        self.assertEqual(shared.opts.sd_model_checkpoint, self.a.title)

    def test_unchanged_frozen_selection_can_disappear_during_a_failed_generation(self):
        from modules.shared_cmd_options import cmd_opts

        shared.opts.data.update(sd_model_checkpoint=self.a.title, CLIP_stop_at_last_layers=2)
        self.p.override_settings.update(sd_model_checkpoint=self.a.filename, CLIP_stop_at_last_layers=3)

        def fail_after_removal(p):
            self.assertEqual(shared.opts.CLIP_stop_at_last_layers, 3)
            sd_models.checkpoint_aliases = {}
            raise RuntimeError("aborted after removal")

        with (
            patch.object(cmd_opts, "freeze_specific_settings", "sd_model_checkpoint"),
            patch.object(processing, "process_images_inner", fail_after_removal),
            self.assertRaisesRegex(RuntimeError, "aborted after removal"),
        ):
            processing.process_images(self.p)
        self.assertEqual(shared.opts.CLIP_stop_at_last_layers, 2)
        self.assertEqual(shared.opts.sd_model_checkpoint, self.a.title)

    def test_csv_can_use_an_already_registered_link_outside_the_model_roots(self):
        target = self.root / "weights"
        target.touch()
        link = self.root / "external.ckpt"
        try:
            link.symlink_to(target)
        except OSError as exc:
            self.skipTest(f"Symlinks unavailable: {exc}")
        with patch.object(sd_models.hashes, "sha256_from_cache", return_value="f" * 64):
            model = sd_models.CheckpointInfo(str(link))
        model.register()
        self.grid("X", csv_value=xyz_grid.list_to_csv_string([model.filename]))
        self.assertEqual(self.selected, [model])
        self.assertEqual(shared.opts.sd_model_checkpoint, self.a.filename)
        self.assertIsNone(sd_models.checkpoint_aliases.get(str(target)))

    def test_persistent_xyz_link_uses_its_unambiguous_title(self):
        self.p.override_settings_restore_afterwards = False
        for target_name in ("payload", "elsewhere.ckpt"):
            with self.subTest(target=target_name):
                target = self.root / target_name
                target.touch()
                link = Path(self.b.filename)
                link.unlink()
                try:
                    link.symlink_to(target)
                except OSError as exc:
                    self.skipTest(f"Symlinks unavailable: {exc}")
                shared.opts.data["sd_model_checkpoint"] = self.b.filename
                self.selected.clear()
                self.grid("X", [self.a.title, self.b.title])
                self.assertEqual(self.selected, [self.a, self.b])
                self.assertIs(sd_models.select_checkpoint(), self.b)
                self.assertIsNone(sd_models.checkpoint_aliases.get(str(target)))

    def test_csv_keeps_a_registered_unhashed_link_when_restore_is_off(self):
        self.p.override_settings_restore_afterwards = False
        root = self.root / "links"
        root.mkdir()
        link = root / "base.ckpt"
        self.enterContext(patch.object(sd_models.cmd_opts, "ckpt_dirs", [*sd_models.cmd_opts.ckpt_dirs, str(root)]))
        for target_name in ("payload", "elsewhere.ckpt"):
            with self.subTest(target=target_name):
                target = self.root / target_name
                target.touch()
                link.unlink(missing_ok=True)
                try:
                    link.symlink_to(target)
                except OSError as exc:
                    self.skipTest(f"Symlinks unavailable: {exc}")
                with (
                    patch.object(sd_models.hashes, "sha256_from_cache", return_value=None),
                    patch.object(sd_models, "model_hash", return_value="1234abcd"),
                ):
                    model = sd_models.CheckpointInfo(str(link))
                model.register()
                self.assertIsNone(sd_models.checkpoint_aliases.get(model.title))
                shared.opts.data["sd_model_checkpoint"] = model.hash
                self.selected.clear()
                self.grid("X", csv_value=xyz_grid.list_to_csv_string([model.filename]))
                self.assertEqual(self.selected, [model])
                self.assertEqual(shared.opts.sd_model_checkpoint, model.hash)
                with patch.object(shared.opts.data_labels["sd_model_checkpoint"], "onchange") as changed:
                    self.grid("X", csv_value=xyz_grid.list_to_csv_string([self.a.filename, model.filename]))
                self.assertEqual(changed.call_count, 2)
                self.assertEqual(self.selected, [model, self.a, model])
                self.assertIs(sd_models.select_checkpoint(), model)
                self.assertIsNone(sd_models.checkpoint_aliases.get(str(target)))

    def test_generation_notifies_extensions_before_sampling_and_after_restore(self):
        events = []

        def changed():
            events.append(("changed", sd_models.select_checkpoint()))

        def sample(p):
            events.append(("sample", sd_models.select_checkpoint()))
            return self.render_cell(p)

        with (
            patch.object(shared.opts.data_labels["sd_model_checkpoint"], "onchange", changed),
            patch.object(processing, "process_images_inner", sample),
        ):
            self.grid("X", [self.b.title])
        self.assertEqual(events, [("changed", self.b), ("sample", self.b), ("changed", self.a)])

    def test_selection_and_api_preserve_the_registered_link_including_extensionless_targets(self):
        from modules_forge import local_assets, model_catalog

        link = Path(self.b.filename)
        link.unlink()
        payload = self.root / "payload"
        payload.touch()
        try:
            link.symlink_to(payload)
        except OSError as exc:
            self.skipTest(f"Symlinks unavailable: {exc}")
        self.assertEqual(model_catalog.choice_labels([link])[0][1], str(payload))
        self.assertIn(self.b.filename, dict(sd_models.checkpoint_choices()).values())
        with (
            patch.object(local_assets, "LIBRARY", self.root / "local-library.json"),
            patch.object(shared.opts, "save"),
            patch.object(local_assets, "local_path", side_effect=AssertionError("already registered")),
        ):
            self.assertEqual(processing.set_config({"sd_model_checkpoint": self.b.title}, is_api=True), ["sd_model_checkpoint"])
            self.assertIs(sd_models.select_checkpoint(), self.b)
            main_entry.checkpoint_change(self.b.filename, "xl", refresh=False)
            self.assertEqual(local_assets.selection("forge")["checkpoints"]["xl"], self.b.filename)
            self.assertEqual(local_assets.library()["forge_checkpoint"], [self.b.filename])
            self.assertIsNone(sd_models.get_closet_checkpoint_match(str(payload)))

    def test_ambiguous_api_alias_does_not_apply_any_option(self):
        from modules.sysinfo import InvalidOptionTypeError

        self.assertIsNone(sd_models.checkpoint_aliases["base.ckpt"])
        before = shared.opts.CLIP_stop_at_last_layers
        with patch.object(shared.opts, "save"), self.assertRaises(InvalidOptionTypeError):
            processing.set_config({"CLIP_stop_at_last_layers": before + 1, "sd_model_checkpoint": "base.ckpt"}, is_api=True)
        self.assertEqual(shared.opts.CLIP_stop_at_last_layers, before)

    def test_failed_checkpoint_change_is_not_reported_as_applied(self):
        with (
            patch.object(shared.opts, "save"),
            patch.object(shared.opts, "set", return_value=False),
        ):
            self.assertEqual(processing.set_config({"sd_model_checkpoint": self.b.title}, is_api=True), [])
            self.assertEqual(shared.opts.sd_model_checkpoint, self.a.filename)
            main_entry.refresh_model_loading_parameters.assert_not_called()

    def test_persistent_override_keeps_the_regular_setting_path(self):
        self.p.override_settings.update(sd_model_checkpoint=self.b.title)
        self.p.override_settings_restore_afterwards = False
        with patch.object(main_entry, "checkpoint_change", wraps=main_entry.checkpoint_change) as change:
            processing.process_images(self.p)
        change.assert_called_once_with(self.b.title, preset=None, save=False, refresh=False)
        self.assertIs(sd_models.select_checkpoint(), self.b)

    def test_reassigned_title_cannot_redirect_restoration_to_another_file(self):
        shared.opts.data["sd_model_checkpoint"] = self.b.title
        self.p.override_settings["sd_model_checkpoint"] = self.a.filename

        def reassign_title(p):
            cell = self.render_cell(p)
            sd_models.checkpoint_aliases[self.b.title] = self.a
            return cell

        with patch.object(processing, "process_images_inner", reassign_title):
            processing.process_images(self.p)
        self.assertEqual(self.selected, [self.a])
        self.assertIs(sd_models.select_checkpoint(), self.b)

    def test_failed_generation_restores_the_captured_path_and_other_options_after_removal(self):
        shared.opts.data["sd_model_checkpoint"] = self.b.title
        shared.opts.data["img2img_fix_steps"] = False
        self.p.override_settings.update(sd_model_checkpoint=self.a.filename, img2img_fix_steps=True)

        def fail_after_removal(p):
            self.assertTrue(shared.opts.img2img_fix_steps)
            self.assertIs(sd_models.select_checkpoint(), self.a)
            sd_models.checkpoint_aliases = {}
            sd_models.checkpoints_list = {}
            self.a.register()
            raise RuntimeError("generation failed")

        with patch.object(processing, "process_images_inner", fail_after_removal):
            with self.assertRaisesRegex(RuntimeError, "generation failed"):
                processing.process_images(self.p)
        self.assertEqual(shared.opts.sd_model_checkpoint, self.b.filename)
        self.assertFalse(shared.opts.img2img_fix_steps)
        with self.assertRaises(FileNotFoundError):
            sd_models.select_checkpoint()

    def test_missing_after_confirmation_stops_before_changing_the_override(self):
        xyz_grid.confirm_checkpoints(self.p, [self.b.title])
        with patch.object(sd_models, "get_closet_checkpoint_match", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "Unknown Checkpoint"):
                xyz_grid.apply_checkpoint(self.p, self.b.title, [])
        self.assertEqual(self.p.override_settings, {})

    def test_ambiguous_name_is_rejected_before_generation(self):
        with self.assertRaisesRegex(RuntimeError, "Unknown Checkpoint"):
            self.grid("X", csv_value="base.ckpt")
        self.assertEqual(self.selected, [])
