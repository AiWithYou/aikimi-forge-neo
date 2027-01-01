"""Exercise the wired checkpoint editor callbacks with temporary models and previews."""

import json
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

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
            metadata = {"description": model.parent.name, "extra": 1, "notes": "original"}
            model.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
            Image.new("RGB", (2, 2), "blue").save(model.with_suffix(".png"))
        self.page = SimpleNamespace(
            name="checkpoints", extra_networks_tabname="checkpoints", lister=Mock(),
            allowed_directories_for_previews=lambda: [str(self.root)], find_preview=lambda _: None,
            find_description=lambda _: "text",
        )
        self.show(self.a)
        self.before = self.files()
        main = SimpleNamespace(
            sd_models=SimpleNamespace(checkpoints_list=self.registry, _checkpoint_lock=threading.Lock()),
            PresetArch=SimpleNamespace(choices=lambda: ["xl"]),
            checkpoint_module_snapshot=lambda _: ({}, [], {}),
        )
        self.models = main.sd_models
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

    def test_open_reads_the_current_json_once_after_a_stale_list_is_published(self):
        e = self.editor
        sidecar = self.a.with_suffix(".json")
        latest = {"description": "new", "notes": "saved", "sd_arch": "xl", "extra": 2}
        sidecar.write_text(json.dumps(latest), encoding="utf-8")
        self.show(self.a)
        with patch("json.load", wraps=json.load) as read:
            form = self.open(self.a)
        self.assertEqual(read.call_count, 1)
        self.assertEqual((form[e.edit_description], form[e.edit_notes], form[e.sd_version]), ("new", "saved", "xl"))
        self.submit(self.save, form, self.a)
        self.submit(self.preview, form, self.a)
        self.assertEqual(json.loads(sidecar.read_text(encoding="utf-8"))["extra"], 2)

    def test_open_rejects_a_metadata_change_during_form_assembly(self):
        sidecar = self.a.with_suffix(".json")
        with patch.object(self.editor, "get_card_html", side_effect=lambda *a, **kw: sidecar.write_text("{}", encoding="utf-8")):
            with self.assertRaises(gr.Error):
                self.open(self.a)

    def test_open_rechecks_metadata_after_waiting_for_save(self):
        sidecar = self.a.with_suffix(".json")
        busy = MagicMock()
        busy.__enter__.side_effect = lambda: sidecar.write_text('{"description":"latest","tags":["keep"]}', encoding="utf-8")
        with patch.dict(self.editor._target.__globals__, _save_lock=busy), self.assertRaises(gr.Error):
            self.open(self.a)
        self.submit(self.save, self.open(self.a), self.a)
        saved = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertEqual((saved["description"], saved["tags"], saved["notes"]), ("latest", ["keep"], "edited"))

    def test_save_merges_only_editable_fields_after_an_older_list_replaces_the_row(self):
        sidecar = self.a.with_suffix(".json")
        sidecar.write_text('{"extra":2,"tags":["keep"]}', encoding="utf-8")
        form = self.open(self.a)
        self.show(self.a)
        self.item["user_metadata"]["sd_version_str"] = self.item["sd_version_str"] = "removed"
        with (
            patch("json.load", wraps=json.load) as read,
            patch.object(self.editor, "_target", wraps=self.editor._target) as target,
            patch("os.scandir", wraps=os.scandir) as scan,
        ):
            self.submit(self.save, form, self.a)
        saved = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertEqual(saved, {"extra": 2, "tags": ["keep"], "description": "", "notes": "edited", "vae_te": [], "sd_arch": "xl"})
        self.assertEqual(self.item["user_metadata"], saved)
        self.assertNotIn("sd_version_str", self.item)
        self.assertEqual((read.call_count, target.call_count, scan.call_count), (1, 3, 1))

    def test_save_does_not_overwrite_json_changed_during_flush(self):
        form = self.open(self.a)
        sidecar = self.a.with_suffix(".json")
        for before, after in ((None, b"{}"), (b"{}", None), (b'{"n":1}', b'{"n":2}')):
            sidecar.unlink(missing_ok=True)
            if before is not None:
                sidecar.write_bytes(before)

            def change(_, after=after):
                if after is None:
                    sidecar.unlink()
                else:
                    stamp = sidecar.stat() if sidecar.exists() else None
                    sidecar.write_bytes(after)
                    if stamp:
                        os.utime(sidecar, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

            with self.subTest(after=after), patch("os.fsync", change), self.assertRaises(gr.Error):
                self.submit(self.save, form, self.a)
            self.assertEqual(sidecar.read_bytes() if sidecar.exists() else None, after)
            self.assertFalse(list(self.a.parent.glob(".aikimi-*")))
        self.page.lister.update_file_entry.assert_not_called()

    def test_overlapping_previews_invalidate_old_reads_until_the_last_cache_update(self):
        form = self.open(self.a)
        counts = []

        def update(path):
            counts.append(self.item.get("_checkpoint_previews", 0))
            if len(counts) == 1:
                self.submit(self.preview, form, self.a)
                self.submit(self.save, form, self.a)
                counts.append(self.item.get("_checkpoint_previews", 0))
                raise OSError("cache unavailable")

        self.page.lister.update_file_entry.side_effect = update
        with self.assertRaises(OSError):
            self.submit(self.preview, form, self.a)
        self.assertEqual(counts, [1, 2, 1, 1])
        self.assertFalse(self.item.get("_checkpoint_previews"))
        self.page.lister.reset.assert_called_once()

    def test_open_does_not_reuse_a_removed_or_unreadable_json(self):
        sidecar = self.a.with_suffix(".json")
        self.item["description"] = "removed"
        self.item["user_metadata"]["notes"] = "removed"
        sidecar.unlink()
        form = self.open(self.a)
        self.assertEqual((form[self.editor.edit_description], form[self.editor.edit_notes]), ("text", ""))
        for invalid in ("{", "[]"):
            sidecar.write_text(invalid, encoding="utf-8")
            with self.subTest(invalid=invalid), self.assertRaises(gr.Error):
                self.open(self.a)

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

    def test_unlisted_checkpoint_added_during_save_cannot_share_the_output(self):
        form = self.open(self.a)
        encode = self.images.save_image_with_geninfo
        for ext in (".ckpt", ".gguf", ".CkPt"):
            sibling = self.a.with_suffix(ext)

            def write_image(*args, sibling=sibling):
                encode(*args)
                sibling.touch()

            for event, change in (
                (self.save, patch("modules.atomic_file.os.fsync", lambda _, file=sibling: file.touch())),
                (self.preview, patch.object(self.images, "save_image_with_geninfo", write_image)),
            ):
                with self.subTest(ext=ext, action=event["fn"].__name__), change:
                    with self.assertRaises(gr.Error):
                        self.submit(event, form, self.a)
                    sibling.unlink()
                    self.assertEqual(self.files(), self.before)
        self.page.lister.update_file_entry.assert_not_called()

    def test_disambiguate_case_using_the_actual_model_directory(self):
        alias = self.a.with_stem("SAME")
        sibling = alias.with_suffix(".ckpt")
        form = self.open(self.a)
        sibling.touch()
        if alias.exists():
            # A case-insensitive volume can also have a case-preserving normcase.
            with patch.object(os.path, "normcase", lambda path: os.fspath(path)):
                self.assert_blocked(form, self.a)
                self.register(sibling)
                with self.assertRaises(gr.Error):
                    self.open(self.a)
        else:
            self.register(sibling)
            self.submit(self.save, form, self.a)
            self.submit(self.preview, form, self.a)
            self.assertFalse(alias.with_suffix(".json").exists())
            self.assertFalse(alias.with_suffix(".png").exists())

    def test_cleanup_leaves_another_folders_files_alone(self):
        form = self.open(self.a)
        replace = self.editor._replace
        moved = self.root / "moved"
        unrelated = []

        def change_folder(name, item, check, temporary, output, stamp, registry):
            self.a.parent.rename(moved)
            other = Path(temporary)
            other.parent.mkdir(parents=True)
            other.write_bytes(b"unrelated")
            unrelated.append(other)
            replace(name, item, check, temporary, output, stamp, registry)

        for event in (self.preview, self.save):
            with self.subTest(action=event["fn"].__name__), patch.object(self.editor, "_replace", change_folder):
                with self.assertRaises(gr.Error):
                    self.submit(event, form, self.a)
                different = self.a.parent.rename(self.root / event["fn"].__name__)
                moved.rename(self.a.parent)
                self.assertEqual((different / unrelated[-1].relative_to(self.a.parent)).read_bytes(), b"unrelated")
                for suffix in (".png", ".json"):
                    path = self.a.with_suffix(suffix)
                    self.assertEqual(path.read_bytes(), self.before[path])
        self.page.lister.update_file_entry.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "Windows DACL")
    def test_replacement_retains_an_explicit_protected_dacl(self):
        import ctypes

        api = ctypes.WinDLL("advapi32", use_last_error=True)
        sd = ctypes.c_void_p()
        # Protected ACL, full access to the owner only.
        self.assertTrue(api.ConvertStringSecurityDescriptorToSecurityDescriptorW("D:P(A;;FA;;;OW)", 1, ctypes.byref(sd), None))
        self.addCleanup(ctypes.windll.kernel32.LocalFree, sd)

        def permissions(output):
            descriptor = ctypes.create_string_buffer(4096)
            size = ctypes.c_ulong()
            self.assertTrue(api.GetFileSecurityW(str(output), 4, descriptor, len(descriptor), ctypes.byref(size)))
            return descriptor.raw[:size.value]

        stage = self.editor._write_output

        def stage_with_check(name, item, check, destination, write):
            def checked_write(file):
                self.assertEqual(file.tell(), 0)
                self.assertEqual(permissions(file.name), permissions(destination))
                write(file)

            stage(name, item, check, destination, checked_write)

        for event, suffix in ((self.preview, ".png"), (self.save, ".json")):
            with self.subTest(suffix=suffix):
                output = self.a.with_suffix(suffix)
                inherited = permissions(output)
                self.assertTrue(api.SetFileSecurityW(str(output), 4, sd))
                before = permissions(output)
                self.assertFalse(before == inherited)
                with patch.object(self.editor, "_write_output", stage_with_check):
                    self.submit(event, self.open(self.a), self.a)
                self.assertNotEqual(output.read_bytes(), self.before[output])
                self.assertTrue(permissions(output) == before, "The replacement lost its protected DACL")

    @unittest.skipUnless(os.name == "nt", "Windows read-only attribute")
    def test_failed_replacement_of_read_only_files_leaves_no_temporary_data(self):
        for event, suffix in ((self.preview, ".png"), (self.save, ".json")):
            with self.subTest(suffix=suffix):
                output = self.a.with_suffix(suffix)
                output.chmod(0o444)
                try:
                    with self.assertRaises(PermissionError):
                        self.submit(event, self.open(self.a), self.a)
                    self.assertEqual(self.files(), self.before)
                finally:
                    output.chmod(0o600)

    @unittest.skipIf(os.name == "nt", "POSIX mode")
    def test_preview_retains_permission_bits(self):
        preview = self.a.with_suffix(".png")
        preview.chmod(0o640)
        self.submit(self.preview, self.open(self.a), self.a)
        self.assertEqual(preview.stat().st_mode & 0o777, 0o640)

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

    def test_replacing_parent_with_another_hard_link_changes_the_edit_target(self):
        self.b.unlink()
        try:
            os.link(self.a, self.b)
        except OSError:
            self.skipTest("Hard links are unavailable")
        del self.registry[self.b]
        form = self.open(self.a)
        self.a.parent.rename(self.root / "previous")
        self.b.parent.rename(self.a.parent)
        self.before = self.files()
        self.assert_blocked(form, self.a)

        fresh = self.open(self.a)
        (self.a.parent / "another.txt").touch()
        for event in (self.save, self.preview):
            previous = self.files()
            self.submit(event, fresh, self.a)
            self.assertNotEqual(self.files(), previous)

    def test_missing_parent_identity_cannot_authorize_a_save(self):
        form = self.open(self.a)
        real_stat = Path.stat

        def weak_parent(path, *args, **kwargs):
            if path == self.a.parent:
                return SimpleNamespace(st_dev=0, st_ino=0)
            return real_stat(path, *args, **kwargs)

        with patch.object(Path, "stat", weak_parent):
            with self.assertRaises(gr.Error):
                self.open(self.a)
            with self.assertRaises(gr.Error):
                self.submit(self.save, form, self.a)
        self.assertEqual(self.files(), self.before)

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

    def test_preview_checks_current_directories_before_encoding_and_before_replacement(self):
        form = self.open(self.a)
        encode = self.images.save_image_with_geninfo
        for allowed_calls in (1, 2):
            with self.subTest(allowed_calls=allowed_calls):
                self.page.allowed_directories_for_previews = Mock(side_effect=[[str(self.root)]] * allowed_calls + [[]])
                with patch.object(self.images, "save_image_with_geninfo", wraps=encode) as writer:
                    with self.assertRaises(gr.Error):
                        self.submit(self.preview, form, self.a)
                    self.assertEqual(writer.call_count, allowed_calls - 1)
                self.assertEqual(self.files(), self.before)
                self.page.lister.update_file_entry.assert_not_called()

    def test_preview_keeps_dotted_model_names_and_extension_spelling(self):
        model = self.a.with_name("sample.v2.safetensors")
        self.register(model)
        self.show(model)
        preview = model.with_suffix(".PNG")
        self.item["local_preview"] = str(preview)
        form = self.open(model, model.stem)
        self.editor.save_preview(0, [Image.new("RGB", (3, 3), "red")], model.stem, str(model), form[self.editor.loaded_id])
        self.assertIn(preview.name, [f.name for f in model.parent.iterdir()])
        with Image.open(preview) as image:
            self.assertEqual(image.size, (3, 3))
        self.assertFalse(model.with_name("sample.PNG").exists())

    def test_regular_file_check_reuses_the_file_stamp_stat(self):
        from modules.file_identity import cache_file_identity

        del self.registry[self.b]
        with patch("os.stat", wraps=os.stat) as calls:
            self.editor._target("same", str(self.a))
        paths = [os.fspath(call.args[0]) for call in calls.call_args_list if call.args]
        self.assertEqual(paths.count(str(self.a)), 1)
        self.assertEqual(paths.count(str(self.a.parent)), 1)

        self.assertIsNotNone(cache_file_identity(self.a.parent))
        with self.assertRaises(OSError):
            cache_file_identity(self.a.parent, require_regular=True)

    def test_form_rejects_a_missing_change_stamp(self):
        with patch("modules.file_identity.cache_file_identity", return_value=("unknown", None)), self.assertRaises(gr.Error):
            self.open(self.a)

    def test_in_place_change_with_the_same_size_and_mtime_invalidates_the_form(self):
        self.a.write_bytes(b"AAAA")
        stamp = self.a.stat()
        form = self.open(self.a)
        self.a.write_bytes(b"BBBB")
        os.utime(self.a, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(self.a.stat().st_mtime_ns, stamp.st_mtime_ns)
        self.assert_blocked(form, self.a)

    def test_preview_does_not_replace_the_other_models_alternate_image(self):
        model = self.a.with_name("same.preview.safetensors")
        self.register(model)
        self.show(model)
        preview = model.with_suffix(".png")
        Image.new("RGB", (2, 2), "blue").save(preview)
        form = self.open(model, model.stem)
        with self.assertRaises(gr.Error):
            self.editor.save_preview(0, [Image.new("RGB", (3, 3), "red")], model.stem, str(model), form[self.editor.loaded_id])
        with Image.open(preview) as image:
            self.assertEqual(image.size, (2, 2))
        self.editor.save_user_metadata(model.stem, "new", "", [], "xl", str(model), form[self.editor.loaded_id])
        self.assertEqual(json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))["description"], "new")

    def test_same_path_rebuilt_during_json_flush_cannot_leave_the_editor_stale(self):
        form = self.open(self.a)
        with patch("modules.atomic_file.os.fsync", lambda _: self.show(self.a)), self.assertRaises(gr.Error):
            self.submit(self.save, form, self.a)
        self.assertEqual(self.files(), self.before)
        self.page.lister.update_file_entry.assert_not_called()

    def test_registry_published_during_final_file_check_stops_the_write(self):
        form = self.open(self.a)
        editor = self.editor
        read_target = editor._target
        ready = False
        encode = self.images.save_image_with_geninfo

        def mark_temporary(*_args):
            nonlocal ready
            ready = True

        def finish_image(*args):
            encode(*args)
            mark_temporary()

        def swap_registry(*args, **kwargs):
            result = read_target(*args, **kwargs)
            if ready:
                self.models.checkpoints_list = {self.b: self.registry[self.b]}
            return result

        for event, change in (
            (self.save, patch("modules.atomic_file.os.fsync", mark_temporary)),
            (self.preview, patch.object(self.images, "save_image_with_geninfo", finish_image)),
        ):
            self.models.checkpoints_list = self.registry
            ready = False
            with self.subTest(action=event["fn"].__name__), patch.object(editor, "_target", swap_registry):
                with change, self.assertRaises(gr.Error):
                    self.submit(event, form, self.a)
                self.assertEqual(self.files(), self.before)
                self.page.lister.update_file_entry.assert_not_called()

    def test_lister_failure_does_not_undo_a_successful_save(self):
        self.page.lister.update_file_entry.side_effect = PermissionError
        with patch.object(gr, "Warning") as warn:
            self.submit(self.save, self.open(self.a), self.a)
        warn.assert_called_once()
        self.page.lister.reset.assert_called_once()
        self.assertEqual(self.item["user_metadata"]["notes"], "edited")
        self.assertEqual(json.loads(self.a.with_suffix(".json").read_text(encoding="utf-8")), self.item["user_metadata"])

    def test_supplied_json_guard_always_decides_whether_to_replace(self):
        class RefuseSave:
            def __bool__(self):
                return False

            def __call__(self, destination, *, final=True):
                raise gr.Error("Model changed")

        with self.assertRaises(gr.Error):
            self.editor.write_user_metadata("same", {"notes": "stale"}, filename=str(self.a), item=self.item, check=RefuseSave())
        self.assertEqual(self.files(), self.before)
        self.page.lister.update_file_entry.assert_not_called()

    def test_replacement_while_waiting_for_publication_invalidates_the_form(self):
        lock = self.models._checkpoint_lock
        waiting = threading.Event()

        class ObservedLock:
            def acquire(self, blocking=True):
                if lock.acquire(blocking=False):
                    return True
                if not blocking:
                    return False
                waiting.set()
                return lock.acquire(timeout=5)

            def __enter__(self):
                if not self.acquire():
                    raise TimeoutError

            def __exit__(self, *args):
                lock.release()

            release = lock.release

        self.models._checkpoint_lock = ObservedLock()
        with ThreadPoolExecutor(max_workers=1) as worker:
            for event in (self.save, self.preview):
                with self.subTest(action=event["fn"].__name__):
                    self.a.write_bytes(b"AAAA")
                    stamp = self.a.stat()
                    form = self.open(self.a)
                    waiting.clear()
                    with lock:
                        result = worker.submit(self.submit, event, form, self.a)
                        self.assertTrue(waiting.wait(5))
                        self.assertFalse(list(self.a.parent.glob(".aikimi-*")))
                        self.a.write_bytes(b"BBBB")
                        os.utime(self.a, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                    with self.assertRaises(gr.Error):
                        result.result(timeout=5)
                    self.assertEqual(self.files(), self.before)
                    self.page.lister.update_file_entry.assert_not_called()
                    self.assertFalse(lock.locked())

    def test_a_different_file_cannot_be_removed_before_waiting(self):
        form = self.open(self.a)
        lock = self.models._checkpoint_lock = MagicMock()

        def replace(*, blocking):
            self.assertFalse(blocking)
            (staged,) = self.a.parent.glob(".aikimi-*")
            staged.rename(self.root / ("parked" + staged.suffix))
            staged.write_bytes(b"unrelated")
            return False

        lock.acquire.side_effect = replace
        for event in (self.save, self.preview):
            lock.reset_mock()
            with self.subTest(action=event["fn"].__name__):
                with self.assertRaises(gr.Error):
                    self.submit(event, form, self.a)
                (staged,) = self.a.parent.glob(".aikimi-*")
                self.assertEqual(staged.read_bytes(), b"unrelated")
                staged.unlink()
                (self.root / ("parked" + staged.suffix)).unlink()
                lock.__enter__.assert_not_called()
                self.assertEqual(self.files(), self.before)
                self.page.lister.update_file_entry.assert_not_called()

    def test_publication_wait_cannot_commit_overwritten_temporary_bytes(self):
        form = self.open(self.a)
        locks = self.editor._write_output.__globals__
        for event, ext, wait_for_save in ((self.save, ".json", False), (self.preview, ".png", False), (self.preview, ".png", True)):
            expected = []

            def acquire(*, blocking, expected=expected):
                self.assertFalse(blocking)
                if expected:
                    return True
                (pending,) = self.a.parent.glob(".aikimi-*")
                stamp = pending.stat()
                expected.append(pending.read_bytes())
                pending.write_bytes(b"?" * stamp.st_size)
                os.utime(pending, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                return False

            lock = MagicMock()
            lock.acquire.side_effect = acquire
            lock.__enter__.side_effect = lambda: self.assertFalse(list(self.a.parent.glob(".aikimi-*")))
            wait = patch.dict(locks, _save_lock=lock) if wait_for_save else patch.object(self.models, "_checkpoint_lock", lock)
            with self.subTest(ext=ext, wait_for_save=wait_for_save), wait:
                self.submit(event, form, self.a)
                self.assertEqual(lock.acquire.call_count, 2)
                # One wait, plus a short registry lock when the preview cache update finishes.
                self.assertEqual(lock.__enter__.call_count, 2 if event is self.preview and not wait_for_save else 1)
                self.assertEqual(self.a.with_suffix(ext).read_bytes(), expected[0])
                self.assertFalse(list(self.a.parent.glob(".aikimi-*")))

    def test_two_different_busy_locks_cannot_prolong_the_retry(self):
        form = self.open(self.a)
        save, publish = MagicMock(), MagicMock()
        save.acquire.side_effect = [False, True]
        publish.acquire.return_value = False
        with patch.dict(self.editor._write_output.__globals__, _save_lock=save), patch.object(self.models, "_checkpoint_lock", publish):
            with self.assertRaises(gr.Error):
                self.submit(self.preview, form, self.a)
        save.__enter__.assert_called_once()
        publish.__enter__.assert_not_called()
        self.assertEqual(self.files(), self.before)

    def test_stale_sidecar_does_not_even_stage_the_notes(self):
        import tempfile

        form = self.open(self.a)
        path = self.a.with_suffix(".json")
        other = path.rename(path.with_stem("old"))
        try:
            path.symlink_to(other)
        except OSError:
            self.skipTest("File symlinks are unavailable")
        with patch.object(tempfile, "NamedTemporaryFile", wraps=tempfile.NamedTemporaryFile) as stage:
            with self.assertRaises(gr.Error):
                self.submit(self.save, form, self.a)
            stage.assert_not_called()
        self.assertEqual(other.read_bytes(), self.before[path])

    def test_preview_encoder_writes_to_the_original_open_file(self):
        import piexif.helper

        save = self.images.save_image_with_geninfo
        save.__globals__["piexif"] = piexif
        save.__globals__["opts"].webp_lossless = True
        ui = self.ui
        ui.allowed_preview_extensions = lambda: {"jpg", "webp", "png"}
        image = Image.new("RGB", (4, 3), "red")
        image.info["parameters"] = "prompt 日本語"
        for ext in (".png", ".jpg", ".webp"):
            preview = self.a.with_suffix(ext)
            self.item["local_preview"] = str(preview)
            form = self.open(self.a)
            with self.subTest(ext=ext), patch.object(self.images, "save_image_with_geninfo", wraps=save) as encode:
                self.editor.save_preview(0, [image], "same", str(self.a), form[self.editor.loaded_id])
                with Image.open(preview) as saved:
                    self.assertEqual(saved.size, image.size)
                    if ext == ".png":
                        info = saved.info["parameters"]
                    else:
                        comment = piexif.load(saved.info["exif"])["Exif"][piexif.ExifIFD.UserComment]
                        info = piexif.helper.UserComment.load(comment)
                    self.assertEqual(info, image.info["parameters"])
                self.assertTrue(hasattr(encode.call_args.args[2], "write"))

    def test_image_failure_cannot_truncate_the_previous_preview(self):
        def interrupted(_image, _info, filename, *args, **kwargs):
            filename.write(b"partial")
            raise OSError("encoding failed")

        form = self.open(self.a)
        with patch.object(self.images, "save_image_with_geninfo", interrupted), self.assertRaises(OSError):
            self.submit(self.preview, form, self.a)
        self.assertEqual(self.files(), self.before)
        self.page.lister.update_file_entry.assert_not_called()
