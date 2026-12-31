"""Exercise the wired checkpoint editor callbacks with temporary models and previews."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gradio as gr
from PIL import Image

from tools.tests.test_additional_module_identity import load_checkpoint_editor
from tools.tests.test_extra_network_preview_boundaries import load_boundaries


class CheckpointEditorTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.a, self.b = (self.root / folder / "same.safetensors" for folder in ("a", "b"))
        self.registry = {}
        for model in (self.b, self.a):
            model.parent.mkdir()
            self.register(model)
            model.with_suffix(".json").write_text('{"notes":"original"}', encoding="utf-8")
            Image.new("RGB", (2, 2), "blue").save(model.with_suffix(".png"))
        self.page = SimpleNamespace(
            name="checkpoints", extra_networks_tabname="checkpoints", lister=Mock(),
            allowed_directories_for_previews=lambda: [str(self.root)], find_preview=lambda _: None,
        )
        self.show(self.a)
        self.before = self.files()
        main = SimpleNamespace(
            sd_models=SimpleNamespace(checkpoints_list=self.registry),
            PresetArch=SimpleNamespace(choices=lambda: ["xl"]),
            checkpoint_module_snapshot=lambda _: ({}, [], {}),
        )
        ns = load_boundaries()
        self.ui = ns["ui_extra_networks"]
        self.ui.allowed_preview_extensions = lambda: {"png"}
        self.images = ns["images"]
        editor_type = load_checkpoint_editor(
            main, ui_extra_networks=self.ui, images=self.images, infotext_utils=ns["infotext_utils"],
            errors=ns["errors"], sysinfo=ns["sysinfo"],
        )
        self.editor = editor = editor_type(None, "txt2img", self.page)
        editor.button_edit, editor.button_save, editor.button_replace_preview = Mock(), Mock(), Mock()
        editor.create_default_buttons = Mock()
        self.gallery = object()
        with gr.Blocks() as block:
            editor.edit_name_input = gr.Textbox(visible=False)
            editor.create_editor()
            editor.setup_ui(self.gallery)
        self.addCleanup(block.close)
        self.edit = editor.button_edit.click.call_args.kwargs
        self.save = editor.button_save.click.call_args.kwargs
        self.preview = editor.button_replace_preview.click.call_args.kwargs

    def register(self, model):
        model.touch()
        self.registry[model] = SimpleNamespace(filename=str(model))

    def show(self, model):
        self.item = dict(name=model.stem, filename=str(model), local_preview=str(model.with_suffix(".png")),
                         user_metadata={"description": model.parent.name, "extra": 1})
        self.page.items = {model.stem: self.item}

    def files(self):
        return {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file() and p.suffix not in (".ckpt", ".safetensors")}

    def open(self, model, name="same"):
        self.assertEqual(self.edit["inputs"], [self.editor.edit_name_input, self.editor.edit_path])
        values = self.edit["fn"](name, str(model))
        return dict(zip(self.edit["outputs"], values, strict=True))

    def submit(self, event, form, model):
        e = self.editor
        data = {**form, e.edit_name_input: "same", e.edit_notes: "edited", e.select_vae: [], e.sd_version: "xl",
                self.gallery: [Image.new("RGB", (3, 3), "red")], e.edit_path: str(model)}
        args = [data[component] for component in event["inputs"]]
        if event is self.preview:
            args[0] = 0
        return event["fn"](*args)

    def assert_blocked(self, form, model):
        metadata = self.item["user_metadata"].copy()
        for event in (self.save, self.preview):
            with self.subTest(action=event["fn"].__name__), self.assertRaises(gr.Error):
                self.submit(event, form, model)
            self.assertEqual(self.files(), self.before)
            self.assertEqual(self.item["user_metadata"], metadata)
            self.page.lister.update_file_entry.assert_not_called()

    def test_delayed_submission_carries_the_id_that_arrived_with_the_form(self):
        form = self.open(self.a)
        self.show(self.b)
        other = self.open(self.b)
        self.assert_blocked(form, self.b)
        e = self.editor
        self.assertNotEqual(form[e.loaded_id], other[e.loaded_id])
        for field in (e.edit_path, e.loaded_id):
            self.assertIsInstance(field, gr.Textbox)
            self.assertFalse(field.visible)
            self.assertTrue(field.do_not_save_to_config)
            self.assertIn(field, self.save["inputs"])
            self.assertIn(field, self.preview["inputs"])
        self.assertEqual(e.edit_path.elem_id, f"{e.id_part}_path")
        e.button_replace_preview.click.return_value.success.assert_called_once()
        e.button_replace_preview.click.return_value.then.assert_not_called()
        self.assert_blocked({**other, e.loaded_id: ""}, self.b)

    def test_reordered_registration_and_other_tab_rebuild_require_the_displayed_file(self):
        form = self.open(self.a)
        self.registry[self.b] = self.registry.pop(self.b)
        self.show(self.b)
        self.page.items["alias"] = self.item
        for path, name in ((self.a, "same"), ("", "same"), ("same", "same"), (self.b, "alias")):
            with self.subTest(path=path, name=name), self.assertRaises(gr.Error):
                self.open(path, name)
        self.assert_blocked(form, self.a)
        self.show(self.a)
        self.submit(self.save, form, self.a)
        self.submit(self.preview, form, self.a)
        metadata = json.loads(self.a.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(metadata, {"description": "a", "extra": 1, "notes": "edited", "vae_te": [], "sd_arch": "xl"})
        with Image.open(self.a.with_suffix(".png")) as image:
            self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual({p for p, data in self.files().items() if data != self.before[p]},
                         {self.a.with_suffix(".json"), self.a.with_suffix(".png")})

    def test_removed_replaced_or_ambiguous_files_cannot_receive_updates(self):
        form = self.open(self.a)

        def unavailable():
            with self.assertRaises(gr.Error):
                self.open(self.a)
            self.assert_blocked(form, self.a)

        registered = self.registry.pop(self.a)
        unavailable()
        self.registry[self.a] = registered
        duplicate = self.a.with_suffix(".ckpt")
        self.register(duplicate)
        unavailable()
        del self.registry[duplicate]
        self.a.unlink()
        unavailable()
        self.a.write_bytes(b"replacement")
        self.assert_blocked(form, self.a)

    def test_a_rebuild_while_reading_cannot_return_a_mixed_form(self):
        original = self.item
        original["preview"] = "a.png"

        def refresh():
            self.show(self.b)
            self.item["preview"] = "b.png"
            return [str(self.root)]

        self.page.allowed_directories_for_previews = refresh
        with self.assertRaises(gr.Error):
            self.open(self.a)

    def test_shared_sidecar_via_a_directory_alias_is_also_ambiguous(self):
        alias = self.root / "alias"
        try:
            alias.symlink_to(self.a.parent, target_is_directory=True)
        except OSError:
            self.skipTest("Directory symlinks are unavailable")
        self.register(alias / "same.ckpt")
        with self.assertRaises(gr.Error):
            self.open(self.a)

    def test_rejects_a_different_preview_path_even_in_an_allowed_folder(self):
        for preview in (self.b.with_suffix(".png"), self.a.with_suffix(".json"), self.a):
            self.item["local_preview"] = str(preview)
            form = self.open(self.a)
            with self.subTest(preview=preview), self.assertRaises(gr.Error):
                self.submit(self.preview, form, self.a)
            self.assertEqual(self.files(), self.before)
        self.page.lister.update_file_entry.assert_not_called()

    def test_sidecar_links_cannot_overwrite_another_file_in_the_model_directory(self):
        for suffix in (".json", ".png"):
            output = self.a.with_suffix(suffix)
            other = output.rename(output.with_stem("other"))
            try:
                output.symlink_to(other)
            except OSError:
                self.skipTest("File symlinks are unavailable")
        self.before = self.files()
        self.assert_blocked(self.open(self.a), self.a)

    def test_check_again_after_path_validation_and_temporary_writes(self):
        contains = self.ui.path_is_parent
        encode = self.images.save_image_with_geninfo

        def swap(*args):
            self.show(self.b)
            return contains(*args)

        def switch_after_encoding(*args):
            encode(*args)
            self.show(self.b)

        for event, change in (
            (self.save, patch.object(self.ui, "path_is_parent", swap)),
            (self.preview, patch.object(self.ui, "path_is_parent", swap)),
            (self.save, patch("modules.atomic_file.os.fsync", lambda _: self.show(self.b))),
            (self.preview, patch.object(self.images, "save_image_with_geninfo", switch_after_encoding)),
        ):
            self.show(self.a)
            original = self.item
            del original["user_metadata"]
            form = self.open(self.a)
            with self.subTest(action=event["fn"].__name__), change, self.assertRaises(gr.Error):
                self.submit(event, form, self.a)
            self.assertEqual(self.files(), self.before)
            self.assertNotIn("user_metadata", original)
            self.page.lister.update_file_entry.assert_not_called()

    def test_image_failure_cannot_truncate_the_previous_preview(self):
        def interrupted(_image, _info, filename, *args, **kwargs):
            Path(filename).write_bytes(b"partial")
            raise OSError("encoding failed")

        form = self.open(self.a)
        with patch.object(self.images, "save_image_with_geninfo", interrupted), self.assertRaises(OSError):
            self.submit(self.preview, form, self.a)
        self.assertEqual(self.files(), self.before)
        self.page.lister.update_file_entry.assert_not_called()
