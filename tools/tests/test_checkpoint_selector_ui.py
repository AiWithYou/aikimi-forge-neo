"""Checkpoint selectors share layout and state while keeping family loaders."""

import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr

from modules_forge import local_assets, model_catalog
from tools.tests.test_additional_module_identity import load_main_entry
from tools.tests.test_local_model_sources import qwen_fixture, qwen_transformer, tensor_file
from tools.tests.test_qwen_image21_service import load_ui as qwen_ui


def ancestors(config, identifier):
    def visit(node, parents):
        if node["id"] == identifier:
            return parents
        for child in node.get("children", []):
            found = visit(child, [*parents, node["id"]])
            if found is not None:
                return found
        return None

    return visit(config["layout"], [])


class CheckpointSelectorUiTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.enterContext(patch.object(local_assets, "LIBRARY", self.root / "library.json"))
        self.enterContext(patch.object(local_assets, "HASH_CACHE", self.root / "hashes.json"))
        self.enterContext(patch.object(local_assets, "ROOT", self.root))
        self.enterContext(patch.object(model_catalog, "ROOT", self.root))

    def assert_selector_visible(self, tab, elem_id):
        config = tab.get_config_file()
        components = {item["id"]: item for item in config["components"]}
        selector = next(item for item in components.values() if item["props"].get("elem_id") == elem_id)
        self.assertEqual(selector["props"]["label"], "チェックポイント")
        parents = ancestors(config, selector["id"])
        self.assertFalse(any(components[key]["type"] == "accordion" for key in parents if key in components))
        row = next(
            components[key] for key in reversed(parents) if key in components and components[key]["type"] == "row"
        )
        refresh = next(
            item
            for item in components.values()
            if item["type"] == "button" and item["props"].get("value") == "一覧を更新"
        )
        self.assertIn(row["id"], ancestors(config, refresh["id"]))
        self.assertTrue(tab.blocks[selector["id"]].do_not_save_to_config)
        self.assertIn(
            (selector["id"], "input"), [target for item in config["dependencies"] for target in item["targets"]]
        )

    def test_qwen_checkpoint_is_visible_with_refresh_and_details(self):
        ui = qwen_ui()
        with patch.object(ui, "RUNTIME", self.root / "runtime"):
            tab = ui.on_ui_tabs()[0][0]
        self.addCleanup(tab.close)
        self.assert_selector_visible(tab, "qwen21-local-model")
        config = tab.get_config_file()
        self.assertFalse(any(item["props"].get("label") == "探索フォルダー" for item in config["components"]))


    def test_qwen_catalog_accepts_bundles_and_excludes_their_parts_and_lora(self):
        ui = qwen_ui()
        managed = self.root / "models/Qwen-Image-2.1/checkpoints"
        bundle = qwen_fixture(managed / "日本語 bundle")
        weights = qwen_transformer(managed / "standalone") / "diffusion_pytorch_model.safetensors"
        lora = tensor_file(managed / "lora.safetensors")
        missing = self.root / "outside/missing.safetensors"
        with patch.object(local_assets, "file_identity", side_effect=AssertionError("discovery must not hash")):
            choices = ui.model_choices(current=str(missing))
        values = [value for _, value in choices]
        self.assertIn(str(bundle.resolve()), values)
        self.assertNotIn(str(bundle / "transformer"), values)
        self.assertNotIn(str(bundle / "text_encoder/model.safetensors"), values)
        self.assertNotIn(str(lora), values)
        self.assertIn(str(weights.parent.resolve()), values)
        self.assertIn(str(missing.resolve()), values)
        self.assertNotIn(str(self.root), " ".join(label for label, _ in choices))


    def test_qwen_input_selection_restores_latest_library_without_writing(self):
        ui = qwen_ui()
        selected = qwen_transformer(self.root / "FT") / "diffusion_pytorch_model.safetensors"
        local_assets.save_selection("qwen21", {"directory": "old external root"})
        ui.save_model_selection(str(selected), "", "bf16", [], [])
        self.assertEqual(local_assets.selection("qwen21")["local_model"], str(selected.resolve()))
        self.assertNotIn("directory", local_assets.selection("qwen21"))
        before = local_assets.LIBRARY.read_bytes()
        with patch.object(local_assets, "save_selection", side_effect=AssertionError("load must be read-only")):
            view = ui.load_model_selection()
        self.assertEqual(view[0]["value"], str(selected.resolve()))
        self.assertEqual(view[2]["value"], "bf16")
        self.assertEqual(local_assets.LIBRARY.read_bytes(), before)

    def test_managed_discovery_ignores_remembered_models_but_keeps_current_path(self):
        for engine, ui, make in (
            ("qwen21", qwen_ui(), qwen_transformer),
        ):
            with self.subTest(engine=engine):
                current = make(self.root / engine / "selected")
                ignored = make(self.root / engine / "remembered")
                local_assets.remember(engine + "_model", [str(ignored)])
                choices = ui.model_choices(current=str(current))
                self.assertIn(str(current.resolve()), [value for _, value in choices])
                self.assertNotIn(str(ignored.resolve()), [value for _, value in choices])


    def test_lora_discovery_ignores_remembered_external_but_keeps_current(self):
        from modules_forge.qwen_image21 import style_lora

        current = tensor_file(self.root / "selected/style.safetensors")
        ignored = tensor_file(self.root / "remembered/style.safetensors")
        local_assets.remember("qwen21_lora", [str(ignored)])
        self.assertNotIn(str(ignored), style_lora.inventory(self.root))
        qwen = qwen_ui()
        with patch.object(qwen, "RUNTIME", self.root):
            choices = qwen.refresh_loras([str(current)])["choices"]
        self.assertIn(str(current), [value for _, value in choices])

    def test_qwen_lora_restore_keeps_empty_strength_table_mounted(self):
        ui = qwen_ui()
        for loras in ([], [{"name": "custom.safetensors", "strength": 0.5}]):
            with self.subTest(loras=loras):
                local_assets.save_selection("qwen21", {"style_loras": loras})
                table = ui.load_model_selection()[-1]
                self.assertEqual(table["visible"], True if loras else "hidden")
                self.assertEqual(table["value"], [[item["name"], item["strength"]] for item in loras])






    def test_forge_library_selection_uses_exact_path_and_restores_without_writing(self):
        ui, opts, _ = load_main_entry()
        left = self.root / "left/model.safetensors"
        right = self.root / "right/model.safetensors"
        tensor_file(left)
        tensor_file(right)
        records = {
            str(path): SimpleNamespace(
                filename=str(path), name=f"{path.parent.name}/model.safetensors", register=lambda: None
            )
            for path in (left, right)
        }
        opts.sd_model_checkpoint = str(left)
        ui.sd_models.get_closet_checkpoint_match = lambda value: next(
            (info for path, info in records.items() if value in (path, info.name)), None
        )
        ui.sd_models.CheckpointInfo = lambda value: records[value]
        ui.sd_models.checkpoint_choices = lambda current="": [
            (f"{path.parent.name}/model.safetensors", str(path)) for path in (left, right)
        ]
        with patch.object(ui, "refresh_model_loading_parameters"):
            ui.checkpoint_change(str(right), "krea", refresh=False)
        self.assertEqual(local_assets.selection("forge")["checkpoints"]["krea"], str(right))
        before = local_assets.LIBRARY.read_bytes()
        with patch.object(local_assets, "save_selection", side_effect=AssertionError("restore must be read-only")):
            view = ui.preset_checkpoint_selection("krea")
        self.assertEqual(view["value"], str(right))
        self.assertEqual(local_assets.LIBRARY.read_bytes(), before)

    def test_reselecting_a_rehashed_model_corrects_its_old_title_without_reloading(self):
        selected = str(tensor_file(self.root / "selected/model.safetensors"))
        for save in (True, False):
            with self.subTest(save=save):
                ui, opts, _ = load_main_entry()
                opts.sd_model_checkpoint = "model.safetensors [0123456789]"
                opts.data["forge_checkpoint_xl"] = selected
                current = SimpleNamespace(filename=selected)
                ui.sd_models.get_closet_checkpoint_match = lambda value, current=current: current
                with patch.object(ui, "refresh_model_loading_parameters") as refresh:
                    self.assertFalse(ui.checkpoint_change(selected, "xl", save=save, refresh=False))
                self.assertEqual(opts.data.get("sd_model_checkpoint"), selected)
                self.assertEqual(opts.save_calls, ["config.json"] if save else [])
                refresh.assert_called_once_with(refresh=False)

    def test_relative_registration_cannot_overwrite_an_absolute_choice_with_another_alias(self):
        relative = str(Path("models") / "model.safetensors")
        selected = str(tensor_file(self.root / relative))
        other = str(tensor_file(self.root / "models" / relative))
        with chdir(self.root):
            for collision in (True, False):
                for save in (True, False):
                    with self.subTest(collision=collision, save=save):
                        ui, opts, _ = load_main_entry()
                        opts.sd_model_checkpoint = selected
                        opts.data.update(sd_model_checkpoint=selected, forge_checkpoint_xl=selected)
                        aliases = {selected: SimpleNamespace(filename=relative)}
                        if collision:
                            aliases[relative] = SimpleNamespace(filename=other)
                        ui.sd_models.get_closet_checkpoint_match = aliases.get
                        with patch.object(ui, "refresh_model_loading_parameters"):
                            changed = ui.checkpoint_change(selected, "xl", save=save, refresh=False)
                        self.assertEqual(opts.data["sd_model_checkpoint"], selected)
                        self.assertEqual(opts.data["forge_checkpoint_xl"], selected)
                        self.assertIs(aliases.get(opts.data["sd_model_checkpoint"]), aliases[selected])
                        self.assertFalse(changed)
                        self.assertFalse(opts.save_calls)

    def test_forge_can_select_again_after_empty_or_missing_checkpoint(self):
        selected = tensor_file(self.root / "selected/model.safetensors")
        for previous in ("", str(self.root / "missing.safetensors")):
            ui, opts, _ = load_main_entry()
            opts.sd_model_checkpoint = previous
            info = SimpleNamespace(filename=str(selected), name="selected/model.safetensors")
            ui.sd_models.get_closet_checkpoint_match = lambda value, info=info: info if value == str(selected) else None
            with patch.object(ui, "refresh_model_loading_parameters") as refresh:
                self.assertTrue(ui.checkpoint_change(str(selected), "xl"))
            self.assertEqual(opts.data["sd_model_checkpoint"], str(selected))
            self.assertEqual(local_assets.selection("forge")["checkpoints"]["xl"], str(selected))
            refresh.assert_called_once()

    def test_only_checkpoint_input_imports_a_new_file_and_reselection_uses_the_registered_path(self):
        ui, opts, _ = load_main_entry(case=self)
        path = str(tensor_file(self.root / "outside/draft.safetensors").resolve())
        registered = dict(ui.sd_models.checkpoints_list)
        ui.sd_models.get_closet_checkpoint_match = registered.get
        info = SimpleNamespace(filename=path, register=lambda: registered.update({path: info}))
        ui.sd_models.CheckpointInfo = lambda value: info if value == path else self.fail(value)
        with patch.object(ui, "refresh_model_loading_parameters"), gr.Blocks() as tab:
            ui.make_checkpoint_manager_ui()
            self.addCleanup(tab.close)
            event, = [fn for fn in tab.fns.values() if fn.inputs == [ui.ui_checkpoint, ui.ui_forge_preset]]
            with self.assertRaisesRegex(ValueError, "not available"):
                ui.checkpoint_change(path, None, save=False)
            self.assertNotIn(path, registered)
            with patch.object(local_assets, "local_path", wraps=local_assets.local_path) as validate:
                self.assertIsNone(event.fn(f'"{path}"', "xl"))
                self.assertIsNone(event.fn(path, "xl"))
                validate.assert_called_once()
        self.assertEqual(opts.data["sd_model_checkpoint"], path)
        self.assertEqual(local_assets.library()["forge_checkpoint"], [path])
        self.assertEqual(local_assets.selection("forge")["checkpoints"]["xl"], path)

    def test_forge_checkpoint_ui_is_visible_and_excludes_config_defaults(self):
        ui, _, _ = load_main_entry(case=self)
        with patch.object(ui, "refresh_models", return_value=([], [])), gr.Blocks() as tab:
            ui.make_checkpoint_manager_ui()
        self.addCleanup(tab.close)
        self.assert_selector_visible(tab, "setting_sd_model_checkpoint")

    def test_forge_header_groups_have_distinct_layout_hooks(self):
        ui, _, _ = load_main_entry(case=self)
        with patch.object(ui, "refresh_models", return_value=([], [])), gr.Blocks() as tab:
            ui.make_checkpoint_manager_ui()
        self.addCleanup(tab.close)
        config = tab.get_config_file()
        components = {item["id"]: item for item in config["components"]}
        by_name = {item["props"].get("elem_id"): item for item in components.values()}
        selector = by_name["forge_checkpoint_selector"]
        details = by_name["forge_model_details"]
        self.assertEqual(selector["type"], "row")
        self.assertEqual(details["type"], "accordion")
        self.assertIn(selector["id"], ancestors(config, by_name["setting_sd_model_checkpoint"]["id"]))
        self.assertNotIn("forge-search-directory", by_name)
        self.assertIn(details["id"], ancestors(config, by_name["setting_sd_modules"]["id"]))
        refresh = by_name["forge_refresh_checkpoint"]
        self.assertIn(selector["id"], ancestors(config, refresh["id"]))
        self.assertEqual(refresh["props"]["scale"], 0)
        self.assertEqual(refresh["props"]["min_width"], 105)


if __name__ == "__main__":
    unittest.main()
