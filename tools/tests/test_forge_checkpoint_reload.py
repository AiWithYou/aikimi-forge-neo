"""Forge must validate actual checkpoint files before reusing loaded weights."""

from __future__ import annotations

import ast
import logging
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from modules.file_identity import cache_file_identity
from modules_forge import local_assets
from tools.tests.test_additional_module_identity import load_main_entry, stub_modules

ROOT = Path(__file__).resolve().parents[2]


class ForgeCheckpointReloadTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.enterContext(patch.object(local_assets, "LIBRARY", self.root / "library.json"))
        self.enterContext(patch.object(local_assets, "HASH_CACHE", self.root / "hashes.json"))
        self.ui, self.opts, self.shared = load_main_entry()
        self.source = self.root / "checkpoint.ckpt"
        self.source.write_bytes(bytes(3 * 1024 * 1024))
        self.opts.sd_model_checkpoint = str(self.source)
        self.opts.forge_unet_storage_dtype = None
        self.opts.forge_checkpoint_sd = str(self.source)
        self.data = SimpleNamespace(
            forge_loading_parameters={},
            forge_hash="",
            sd_model=object(),
            forge_loading=False,
            last_load_seconds=None,
            last_load_error=None,
        )
        tree = ast.parse((ROOT / "modules/sd_models.py").read_text(encoding="utf-8"))
        names = {
            "CheckpointInfo",
            "_CheckpointList",
            "_checkpoint_index",
            "_strip_checkpoint_checksum",
            "get_closet_checkpoint_match",
            "_match_checkpoint",
            "CheckpointSelection",
            "model_hash",
            "select_checkpoint",
            "loading_file_identity",
            "forge_model_reload",
        }
        nodes = [node for node in tree.body if getattr(node, "name", None) in names]
        self.hash_records = {}
        self.namespace = {
            "os": os,
            "logging": logging,
            "cmd_opts": SimpleNamespace(ckpt_dirs=[]),
            "model_path": str(self.root),
            "hashes": SimpleNamespace(sha256_from_cache=lambda *_args: None),
            "cache": SimpleNamespace(cache=lambda _: self.hash_records),
            "_checkpoint_lock": threading.Lock(),
            "_pending_registrations": None,
            "checkpoints_list": {},
            "checkpoint_aliases": {},
            "shared": self.shared,
            "model_data": self.data,
            "torch": SimpleNamespace(inference_mode=lambda: lambda fn: fn),
            "_forge_model_reload": self.fake_load,
            "dynamic_args": SimpleNamespace(),
        }
        exec(  # noqa: S102 - exercise repository loader entry with a CPU-only model loader
            compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT / "modules/sd_models.py"), "exec"),
            self.namespace,
        )
        hashes = self.namespace["hashes"]
        hashes.sha256_with_identity = lambda path, key: (hashes.sha256(path, key), cache_file_identity(path))
        self.calls = []
        self.info = self.namespace["CheckpointInfo"](str(self.source))
        self.info.register()
        self.data.forge_loading_parameters = {
            "checkpoint_info": self.info,
            "additional_modules": [],
            "unet_storage_dtype": None,
        }
        self.sd_models = ModuleType("modules.sd_models")
        for name, value in self.namespace.items():
            setattr(self.sd_models, name, value)
        self.ui.sd_models = self.sd_models

    def fake_load(self, key, parameters, selection):
        self.calls.append(key)
        self.data.sd_model = SimpleNamespace(load_number=len(self.calls))
        self.data.forge_hash = key
        return self.data.sd_model, True

    def rewrite_outside_legacy_hash(self, path):
        before = path.stat()
        with path.open("r+b") as stream:
            stream.seek(2 * 1024 * 1024)
            stream.write(b"updated")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(path.stat().st_size, before.st_size)
        self.assertEqual(path.stat().st_mtime_ns, before.st_mtime_ns)

    def reload(self, **kwargs):
        modules = ModuleType("modules")
        modules.sd_models = self.sd_models
        with (
            stub_modules(
                {"modules": modules, "modules.sd_models": self.sd_models, "modules_forge.main_entry": self.ui}
            ),
            patch.object(self.ui, "print_json"),
        ):
            return self.namespace["forge_model_reload"](**kwargs)

    def configure_encoder(self):
        component = self.root / "encoder.ckpt"
        component.write_bytes(b"encoder")
        self.opts.data["forge_additional_modules"] = [str(component)]
        self.opts.forge_unet_storage_dtype = "float8-e4m3fn"
        dtype = self.ui.forge_unet_storage_dtype_options[self.opts.forge_unet_storage_dtype][0]
        self.data.forge_loading_parameters.update(additional_modules=[str(component)], unet_storage_dtype=dtype)
        return component, dtype

    def refresh(self):
        tree = ast.parse((ROOT / "modules_forge/main_entry.py").read_text(encoding="utf-8"))
        manager = next(node for node in tree.body if getattr(node, "name", None) == "make_checkpoint_manager_ui")
        callback = next(node for node in manager.body if getattr(node, "name", None) == "refresh_model_list")

        def rebuild():
            self.namespace["checkpoint_aliases"].clear()
            self.namespace["checkpoints_list"].clear()
            if self.source.is_file():
                self.namespace["CheckpointInfo"](str(self.source)).register()
            return [], []

        scope = {
            "refresh_models": rebuild,
            "shared": self.shared,
            "gr": self.ui.gr,
            "header_module_selection": self.ui.header_module_selection,
            "preset_checkpoint_selection": lambda _preset: {"choices": [], "value": str(self.source)},
            "refresh_model_loading_parameters": self.ui.refresh_model_loading_parameters,
        }
        exec(  # noqa: S102 - invoke the real refresh callback without constructing GPU components
            compile(ast.Module(body=[callback], type_ignores=[]), str(ROOT / "modules_forge/main_entry.py"), "exec"),
            scope,
        )
        modules = ModuleType("modules")
        modules.sd_models = self.sd_models
        with (
            stub_modules({"modules": modules, "modules.sd_models": self.sd_models}),
            patch.object(self.ui, "print_json"),
        ):
            return scope["refresh_model_list"]()

    def install_loader(self, release):
        loader = ModuleType("backend.loader")
        loader.forge_loader = Mock(side_effect=RuntimeError("stop before loading weights"))
        path = ROOT / "modules/sd_models.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tree.body = [node for node in tree.body if getattr(node, "name", None) == "_forge_model_reload"]
        self.namespace.update(
            Timer=Mock(), dynamic_args=SimpleNamespace(), memory_management=Mock(), FakeInitialModel=Mock(),
            _release_checkpoint=release,
        )
        self.namespace["cmd_opts"].embeddings_dir = ""
        exec(compile(tree, str(path), "exec"), self.namespace)  # noqa: S102
        return loader

    def test_changing_ui_parameters_during_unload_cannot_redirect_the_in_progress_load(self):
        component, dtype = self.configure_encoder()
        other = self.root / "other.ckpt"
        other.touch()
        updated = {"checkpoint_info": self.namespace["CheckpointInfo"](str(other)), "additional_modules": [], "unet_storage_dtype": None}
        loader = self.install_loader(lambda: setattr(self.data, "forge_loading_parameters", updated))
        with stub_modules({"backend.loader": loader}), self.assertRaisesRegex(RuntimeError, "stop before loading weights"):
            self.reload()
        loader.forge_loader.assert_called_once_with(str(self.source), additional_state_dicts=[str(component)])
        self.assertIs(self.namespace["dynamic_args"].forge_unet_storage_dtype, dtype)
        self.assertIs(self.data.forge_loading_parameters, updated)

    def test_temporary_load_does_not_rewrite_the_ui_parameters_or_lose_the_gguf_mode(self):
        checkpoint = self.root / "alternate.gguf"
        checkpoint.touch()
        self.namespace["CheckpointInfo"](str(checkpoint)).register()
        selection = self.namespace["CheckpointSelection"](str(checkpoint))
        ui_parameters = self.data.forge_loading_parameters.copy()
        self.reload(selection=selection, additional_modules=[])
        self.assertEqual(self.data.forge_loading_parameters, ui_parameters)
        self.assertEqual(self.opts.sd_model_checkpoint, str(self.source))
        self.assertTrue(self.namespace["dynamic_args"].online_lora)
        self.assertIn("alternate.gguf", self.calls[-1])
        self.reload()
        self.assertFalse(self.namespace["dynamic_args"].online_lora)
        self.assertEqual(self.data.forge_hash, str(self.data.forge_loading_parameters))

    def test_gguf_mode_is_untouched_when_the_ui_refreshes_during_unload(self):
        checkpoint = self.root / "alternate.gguf"
        checkpoint.touch()
        self.namespace["CheckpointInfo"](str(checkpoint)).register()
        selection = self.namespace["CheckpointSelection"](str(checkpoint))
        loader = self.install_loader(self.ui.refresh_model_loading_parameters)
        with (
            patch.object(self.ui, "dynamic_args", self.namespace["dynamic_args"], create=True),
            stub_modules({"backend.loader": loader}),
            self.assertRaisesRegex(RuntimeError, "stop before loading weights"),
        ):
            self.reload(selection=selection)
        self.assertTrue(self.namespace["dynamic_args"].online_lora)
        self.assertIs(self.data.forge_loading_parameters["checkpoint_info"], self.info)

    def load_temporary(self, selection, digest):
        loader = self.install_loader(Mock())
        loader.forge_loader.side_effect = None
        self.namespace.update(script_callbacks=Mock(), processing=SimpleNamespace())
        self.namespace["hashes"].sha256 = Mock(return_value=digest)
        self.hash_records[self.info.cache_key(self.info.filename)] = {"sha256": digest, "file_identity": self.info.file_version()}
        self.data.set_sd_model = Mock()
        with stub_modules({"backend.loader": loader}):
            self.reload(selection=selection)

    def test_temporary_load_captures_the_first_hash_after_the_selected_entry_was_refreshed(self):
        selection = self.namespace["CheckpointSelection"](str(self.source))
        current = self.namespace["CheckpointInfo"](str(self.source))
        current.register()
        self.load_temporary(selection, "a" * 64)
        self.data.set_sd_model.assert_called_once()
        self.namespace["hashes"].sha256.return_value = "b" * 64
        current.calculate_shorthash()
        with self.assertRaises(ValueError):
            selection.current()

    def test_reusing_resident_weights_confirms_the_digest_of_a_refreshed_entry(self):
        selection = self.namespace["CheckpointSelection"](str(self.source))
        current = self.namespace["CheckpointInfo"](str(self.source))
        current.register()
        self.load_temporary(self.namespace["CheckpointSelection"](str(self.source)), "a" * 64)
        self.data.sd_model = self.data.set_sd_model.call_args.args[0]
        resident, reloaded = self.reload(selection=selection)
        self.assertFalse(reloaded)
        self.assertIs(resident.sd_checkpoint_info, current)
        self.namespace["hashes"].sha256.return_value = "b" * 64
        current.calculate_shorthash()
        with self.assertRaises(ValueError):
            selection.current()

    def test_temporary_load_does_not_publish_a_different_digest(self):
        self.namespace["hashes"].sha256 = Mock(return_value="a" * 64)
        self.info.calculate_shorthash()
        selection = self.namespace["CheckpointSelection"](str(self.source))
        self.rewrite_outside_legacy_hash(self.source)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.load_temporary(selection, "a" * 10 + "b" * 54)
        self.data.set_sd_model.assert_not_called()
        self.namespace["script_callbacks"].model_loaded_callback.assert_not_called()
        self.assertEqual(self.data.forge_hash, "")

    def test_unhashed_selection_cannot_be_replaced_before_loading_without_a_rescan(self):
        target = self.namespace["CheckpointSelection"](str(self.source))
        self.source.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.load_temporary(target, None)
        self.data.set_sd_model.assert_not_called()

    def test_hashing_another_file_on_the_same_entry_cannot_retarget_a_selection(self):
        target = self.namespace["CheckpointSelection"](str(self.source))
        self.source.write_bytes(b"different")
        self.namespace["hashes"].sha256 = Mock(return_value="b" * 64)
        self.info.calculate_shorthash()
        with self.assertRaisesRegex(ValueError, "changed"):
            target.current()
        self.assertIs(self.namespace["CheckpointSelection"](str(self.source)).current(), self.info)

    def test_a_write_during_loading_or_hashing_cannot_publish_the_model_or_poison_a_retry(self):
        for stage in ("load", "hash"):
            with self.subTest(stage=stage):
                self.source.write_bytes(b"original")
                target = self.namespace["CheckpointSelection"](str(self.source))
                loader = self.install_loader(Mock())
                self.namespace.update(script_callbacks=Mock(), processing=SimpleNamespace())
                self.data.set_sd_model = Mock()

                def replace(*args, stage=stage, **kwargs):
                    self.source.write_bytes(b"replacement")
                    return Mock() if stage == "load" else "b" * 64

                loader.forge_loader.side_effect = replace if stage == "load" else None
                self.namespace["hashes"].sha256 = Mock(side_effect=replace if stage == "hash" else None, return_value="b" * 64)
                with stub_modules({"backend.loader": loader}):
                    for _ in range(2):
                        with self.assertRaisesRegex(ValueError, "changed"):
                            self.reload(selection=target)
                loader.forge_loader.assert_called_once()
                self.data.set_sd_model.assert_not_called()
                self.namespace["script_callbacks"].model_loaded_callback.assert_not_called()
                self.assertEqual(self.data.forge_hash, "")

    def test_temporary_file_replaced_while_unloading_is_rejected_before_loading(self):
        selection = self.namespace["CheckpointSelection"](str(self.source))
        loader = self.install_loader(lambda: self.rewrite_outside_legacy_hash(self.source))
        with stub_modules({"backend.loader": loader}), self.assertRaisesRegex(ValueError, "changed during loading"):
            self.reload(selection=selection)
        loader.forge_loader.assert_not_called()
        self.assertEqual(self.data.forge_hash, "")

    def test_unchanged_file_reuses_the_loaded_model(self):
        loaded, first = self.reload()
        reused, second = self.reload()
        self.assertTrue(first)
        self.assertFalse(second)
        self.assertIs(reused, loaded)
        self.assertEqual(len(self.calls), 1)

    def test_same_size_overwrite_outside_partial_hash_reloads_without_ui_refresh(self):
        self.reload()
        old_hash = self.namespace["model_hash"](str(self.source))
        self.rewrite_outside_legacy_hash(self.source)
        self.assertEqual(self.namespace["model_hash"](str(self.source)), old_hash)
        loaded, changed = self.reload()
        self.assertTrue(changed)
        self.assertEqual(loaded.load_number, 2)
        self.assertNotEqual(self.calls[0], self.calls[1])

    def test_additional_component_overwrite_also_reloads(self):
        component = self.root / "encoder.ckpt"
        component.write_bytes(bytes(3 * 1024 * 1024))
        self.data.forge_loading_parameters["additional_modules"] = [str(component)]
        self.reload()
        self.rewrite_outside_legacy_hash(component)
        self.assertTrue(self.reload()[1])
        self.assertEqual(len(self.calls), 2)

    def test_missing_encoder_fails_on_consecutive_attempts(self):
        component, _ = self.configure_encoder()
        self.reload()
        component.unlink()
        for _ in range(2):
            with self.assertRaises(FileNotFoundError):
                self.reload()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.opts.forge_additional_modules, [str(component)])
        self.assertEqual(self.opts.forge_unet_storage_dtype, "float8-e4m3fn")

    def test_restored_encoder_keeps_selected_components_and_dtype(self):
        component, dtype = self.configure_encoder()
        self.reload()
        component.unlink()
        with self.assertRaises(FileNotFoundError):
            self.reload()
        component.write_bytes(b"restored encoder")
        self.assertTrue(self.reload()[1])
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.data.forge_loading_parameters["additional_modules"], [str(component)])
        self.assertIs(self.data.forge_loading_parameters["unet_storage_dtype"], dtype)

    def test_deleted_selected_file_never_reuses_loaded_weights_before_refresh(self):
        self.reload()
        self.source.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "selected checkpoint"):
            self.reload()
        self.assertEqual(self.data.forge_loading_parameters, {})
        self.assertEqual(self.data.forge_hash, "")
        self.assertIn(str(self.source), self.data.last_load_error)
        self.assertEqual(len(self.calls), 1)

    def test_deleted_selected_file_refresh_clears_state_and_load_is_explicit_error(self):
        self.reload()
        self.source.unlink()
        self.refresh()
        self.assertEqual(self.data.forge_loading_parameters, {})
        self.assertEqual(self.data.forge_hash, "")
        with self.assertRaisesRegex(FileNotFoundError, "selected checkpoint"):
            self.reload()
        self.assertEqual(len(self.calls), 1)

    def test_refresh_replaces_stale_checkpoint_record(self):
        self.refresh()
        refreshed = self.data.forge_loading_parameters["checkpoint_info"]
        self.assertIsNot(refreshed, self.info)
        self.assertEqual(refreshed.filename, str(self.source))

    def test_selecting_same_canonical_path_refreshes_loading_parameters(self):
        with patch.object(self.ui, "refresh_model_loading_parameters") as refresh:
            changed = self.ui.checkpoint_change(str(self.source), "sd", save=False)
        self.assertFalse(changed)
        refresh.assert_called_once_with(refresh=True)


if __name__ == "__main__":
    unittest.main()
