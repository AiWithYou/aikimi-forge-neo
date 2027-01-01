from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import os
import sys
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import ModuleType, SimpleNamespace
from unittest import mock

from gradio.state_holder import SessionState

ROOT = Path(__file__).resolve().parents[2]
MAIN_ENTRY = ROOT / "modules_forge" / "main_entry.py"
INFOTEXT_UTILS = ROOT / "modules" / "infotext_utils.py"
PROCESSING = ROOT / "modules" / "processing.py"
CHECKPOINT_METADATA = ROOT / "modules" / "ui_extra_networks_checkpoints_user_metadata.py"


@contextmanager
def stub_modules(stubs):
    """Restore only stubbed names; native imports must remain registered."""
    missing = object()
    originals = {name: sys.modules.get(name, missing) for name in stubs}
    sys.modules.update(stubs)
    try:
        yield
    finally:
        for name, original in originals.items():
            if original is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


class FakeOptions:
    def __init__(self):
        self.data = {
            "forge_additional_modules": [],
            "forge_additional_modules_xl": [],
            "forge_additional_modules_krea": [],
        }
        self.set_calls = []
        self.save_calls = []
        self.sd_model_checkpoint = "model.safetensors"
        self.forge_preset = "xl"
        self.sd_checkpoint_dropdown_use_short = False

    def __getattr__(self, name):
        try:
            return self.data[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def set(self, name, value, **kwargs):
        self.set_calls.append((name, value, kwargs))
        changed = self.data.get(name) != value
        self.data[name] = value
        return changed

    def save(self, filename):
        self.save_calls.append(filename)


def load_main_entry(*, case=None):
    backend = ModuleType("backend")
    memory_management = ModuleType("backend.memory_management")
    memory_management.bnb_enabled = lambda: False
    backend.memory_management = memory_management

    backend_args = ModuleType("backend.args")
    backend_args.dynamic_args = SimpleNamespace()
    backend_logging = ModuleType("backend.logging")
    backend_logging.setup_logger = lambda _logger: None

    modules = ModuleType("modules")
    modules.__path__ = []
    module_stubs = {}
    for name in (
        "infotext_utils",
        "paths",
        "processing",
        "sd_models",
        "shared",
        "shared_items",
        "ui_common",
    ):
        stub = ModuleType(f"modules.{name}")
        setattr(modules, name, stub)
        module_stubs[f"modules.{name}"] = stub

    opts = FakeOptions()
    shared = module_stubs["modules.shared"]
    shared.opts = opts
    shared.cmd_opts = SimpleNamespace(
        vae_dirs=[],
        text_encoder_dirs=[],
        freeze_settings=False,
        freeze_specific_settings=None,
        webui_is_non_local=False,
    )
    shared.config_filename = "config.json"
    module_stubs["modules.paths"].models_path = "models"
    sd_models = module_stubs["modules.sd_models"]
    sd_models.get_closet_checkpoint_match = lambda value: (
        SimpleNamespace(name=value, filename=value, short_title=value.removesuffix(".safetensors"))
        if value in {"model.safetensors", "other.safetensors"}
        else None
    )
    sd_models.checkpoint_tiles = lambda short=False: (
        ["model", "other"] if short else ["model.safetensors", "other.safetensors"]
    )
    sd_models.checkpoints_list = {
        name: sd_models.get_closet_checkpoint_match(name) for name in sd_models.checkpoint_tiles()
    }
    sd_models.checkpoint_choices = lambda current="": [
        *sd_models.checkpoints_list,
        *(
            [(f"Unavailable: {current}", current)]
            if current and current not in sd_models.checkpoints_list
            else []
        ),
    ]

    presets = ModuleType("modules_forge.presets")

    class PresetArch:
        krea = SimpleNamespace(name="krea")

        @staticmethod
        def choices():
            return ["xl", "krea"]

    presets.PresetArch = PresetArch
    presets.DEFAULT_CHECKPOINTS = {}
    presets.use_shift = lambda _preset: False

    stubs = {
        "backend": backend,
        "backend.memory_management": memory_management,
        "backend.args": backend_args,
        "backend.logging": backend_logging,
        "modules": modules,
        "modules_forge.presets": presets,
        **module_stubs,
    }
    module_name = "_test_additional_module_main_entry"
    spec = importlib.util.spec_from_file_location(module_name, MAIN_ENTRY)
    module = importlib.util.module_from_spec(spec)
    # Gradio looks up the component's source module again when building Blocks config.
    if case is not None:
        case.enterContext(stub_modules({module_name: module}))
    with stub_modules(stubs), mock.patch("gradio.component_meta.create_or_modify_pyi"):
        assert spec.loader is not None
        spec.loader.exec_module(module)
    return module, opts, shared


def load_infotext_module_helper(main_entry, opts):
    tree = ast.parse(INFOTEXT_UTILS.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_resolve_additional_module_parameters"
    )
    namespace = {
        "Any": object,
        "main_entry": main_entry,
        "shared": SimpleNamespace(opts=opts),
    }
    exec(  # noqa: S102 - execute only the extracted repository helper in isolation
        compile(
            ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
            filename=str(INFOTEXT_UTILS),
            mode="exec",
        ),
        namespace,
    )
    return namespace["_resolve_additional_module_parameters"]


def load_checkpoint_editor(main_entry, **dependencies):
    def load(path):
        spec = importlib.util.spec_from_file_location(f"_test_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module

    modules = SimpleNamespace(
        sd_models=main_entry.sd_models, errors=None, images=None, infotext_utils=None, sysinfo=None, ui_extra_networks=None
    )
    vars(modules).update(dependencies)
    stubs = {
        "modules": modules,
        "modules.ui_components": SimpleNamespace(ToolButton=lambda *_: mock.Mock()),
        "modules_forge": SimpleNamespace(main_entry=main_entry, presets=main_entry),
    }
    with stub_modules(stubs):
        modules.ui_extra_networks_user_metadata = load(CHECKPOINT_METADATA.with_name("ui_extra_networks_user_metadata.py"))
        return load(CHECKPOINT_METADATA).CheckpointUserMetadataEditor


class ModuleStubIsolationTests(unittest.TestCase):
    def test_stub_restore_keeps_new_dependency_imports_even_after_error(self):
        existing_name = "_aikimi_test_existing_module"
        absent_name = "_aikimi_test_absent_module"
        dependency_name = "_aikimi_test_imported_dependency"
        original = ModuleType(existing_name)
        replacement = ModuleType(existing_name)
        dependency = ModuleType(dependency_name)
        sys.modules[existing_name] = original
        for name in (existing_name, absent_name, dependency_name):
            self.addCleanup(sys.modules.pop, name, None)

        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            with stub_modules({existing_name: replacement, absent_name: ModuleType(absent_name)}):
                self.assertIs(sys.modules[existing_name], replacement)
                sys.modules[dependency_name] = dependency
                raise RuntimeError("fixture failure")

        self.assertIs(sys.modules[existing_name], original)
        self.assertNotIn(absent_name, sys.modules)
        self.assertIs(sys.modules[dependency_name], dependency)


class CheckpointManagerStartupTests(unittest.TestCase):
    def setUp(self):
        self.ui, self.opts, _ = load_main_entry(case=self)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(mock.patch.object(self.ui.local_assets, "LIBRARY", self.root / "library.json"))
        self.enterContext(mock.patch.object(self.ui.model_catalog, "ROOT", self.root))
        self.ui.paths.models_path = str(self.root / "models")
        self.ui.sd_models.list_models = mock.Mock()
        self.ui.shared_items.refresh_checkpoints = lambda: self.ui.sd_models.list_models()
        self.ui.shared_items.list_checkpoint_tiles = mock.Mock(wraps=self.ui.sd_models.checkpoint_tiles)

    def build_header(self):
        with self.ui.gr.Blocks() as block:
            self.ui.make_checkpoint_manager_ui()
        self.addCleanup(block.close)
        return block

    def module_input(self):
        self.enterContext(mock.patch.object(self.ui, "refresh_model_loading_parameters"))
        block = self.build_header()
        return next(event for event in block.fns.values() if (self.ui.ui_vae._id, "input") in event.targets)

    def module_session(self, *, local=False):
        self.ui.shared.cmd_opts.webui_is_non_local = not local
        self.enterContext(mock.patch.object(self.ui, "refresh_model_loading_parameters"))
        block = self.build_header()
        save = next(event for event in block.fns.values() if event.fn is self.ui.modules_from_input)
        return block, SessionState(block), save

    def test_late_initial_response_keeps_refreshed_module_choices_and_allows_the_next_input(self):
        folder = self.root / "models/VAE"
        folder.mkdir(parents=True)
        for name in ("a.sft", "b.sft", "c.sft"):
            (folder / name).touch()
        block, state, save = self.module_session()
        initial = next(event for event in block.fns.values() if (block._id, "load") in event.targets)
        delayed = initial.fn()
        (folder / "d.sft").touch()
        update = asyncio.run(block.process_api(self.ui._event_refresh["id"], [], state=state))["data"][1]
        choices = dict(update["choices"])
        asyncio.run(block.process_api(save, [[choices["d.sft"]], "xl"], state=state))
        asyncio.run(block.postprocess_data(initial, delayed, state))
        self.assertEqual(dict(state[self.ui.ui_vae._id].choices), choices)
        selected = [choices["d.sft"], choices["b.sft"]]
        result = asyncio.run(block.process_api(save, [selected, "xl"], state=state))["data"][0]
        self.assertCountEqual(result["value"], selected)
        expected = [str((folder / name).resolve()) for name in ("b.sft", "d.sft")]
        self.assertEqual(self.opts.forge_additional_modules, expected)
        self.assertEqual(len(self.opts.save_calls), 2)

    def test_other_session_can_restore_a_module_without_stale_choice_warnings(self):
        path = self.root / "models/text_encoder/d.gguf"
        path.parent.mkdir(parents=True)
        path.touch()
        block, state, save = self.module_session()
        selected = [dict(self.ui.ui_vae.choices)[path.name]]
        refresh = self.ui._event_refresh["id"]
        path.unlink()
        asyncio.run(block.process_api(refresh, [], state=state))
        self.assertEqual(state[self.ui.ui_vae._id].choices, [])
        path.touch()
        asyncio.run(block.process_api(refresh, [], state=SessionState(block)))
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*not in the list of choices.*")
            asyncio.run(block.process_api(save, [selected, "xl"], state=state))
        self.assertEqual(self.opts.forge_additional_modules_xl, [str(path.resolve())])
        self.assertEqual(state[self.ui.ui_vae._id].choices, self.ui.ui_vae.choices)
        path.unlink()
        asyncio.run(block.process_api(refresh, [], state=SessionState(block)))
        with self.assertRaises(self.ui.gr.Error):
            asyncio.run(block.process_api(save, [selected, "xl"], state=state))
        self.assertEqual(len(self.opts.save_calls), 1)

    def test_remote_module_input_rejects_malformed_or_unlisted_values_without_clearing(self):
        path = self.root / "models/VAE/chosen.sft"
        path.parent.mkdir(parents=True)
        path.touch()
        saved = [str(path.resolve())]
        self.opts.data.update(forge_additional_modules=saved, forge_additional_modules_xl=saved)
        block, state, save = self.module_session()
        selected = self.ui.ui_vae.value[0]
        self.assertTrue(save.preprocess)
        self.assertEqual(save.api_visibility, "private")
        unknown = [self.ui._UNRESOLVED_MODULE_PREFIX + "000000000000"]
        for payload in (None, selected, 1, {}, [None], [[]], [selected, 1], [path.name], saved, ["module:unknown"], unknown):
            with self.subTest(payload=payload):
                with self.assertRaises(self.ui.gr.Error) as caught:
                    asyncio.run(block.process_api(save, [payload, "xl"], state=state))
                self.assertNotIn(selected, str(caught.exception))
                self.assertNotIn(path.name, str(caught.exception))
        self.assertEqual(self.opts.forge_additional_modules, saved)
        self.assertEqual(self.opts.save_calls, [])
        asyncio.run(block.process_api(save, [[], "xl"], state=state))
        self.assertEqual(self.opts.forge_additional_modules, [])
        self.assertEqual(self.opts.forge_additional_modules_xl, [])
        self.assertEqual(len(self.opts.save_calls), 1)

    def test_remote_unresolved_module_can_be_displayed_but_not_saved_as_a_path(self):
        self.opts.data["forge_additional_modules_xl"] = ["missing.sft"]
        block, state, save = self.module_session()
        dropdown = self.ui.ui_vae
        self.assertTrue(dropdown.value[0].startswith(self.ui._UNRESOLVED_MODULE_PREFIX))
        self.assertEqual(dropdown.preprocess(dropdown.value), dropdown.value)
        with self.assertRaises(self.ui.ModuleResolutionError):
            asyncio.run(block.process_api(save, [dropdown.value, "xl"], state=state))
        self.assertEqual(self.opts.save_calls, [])
        self.assertEqual(self.opts.forge_additional_modules_xl, ["missing.sft"])

    def test_module_dropdown_keeps_config_initial_value_and_local_path_input(self):
        block, state, save = self.module_session(local=True)
        dropdown = self.ui.ui_vae
        config = next(item for item in block.get_config_file()["components"] if item["id"] == dropdown._id)
        self.assertEqual((config["type"], config["props"]["name"]), ("dropdown", "dropdown"))
        self.assertIn("model_selection", config["props"]["elem_classes"])
        self.assertTrue(config["props"]["multiselect"])
        self.assertTrue(config["props"]["allow_custom_value"])
        self.assertEqual(config["props"]["value"], [])
        self.assertEqual(config["api_info"]["type"], "array")
        self.assertEqual(type(dropdown)(["first"], multiselect=True).choices, [("first", "first")])
        path = self.root / "external.gguf"
        path.touch()
        result = asyncio.run(block.process_api(save, [[str(path)], "xl"], state=state))["data"][0]
        self.assertEqual(self.opts.forge_additional_modules, [str(path.resolve())])
        self.assertEqual(result["value"], [dict(result["choices"])[path.name]])

    def preset_events(self):
        self.enterContext(mock.patch.object(self.ui, "refresh_model_loading_parameters"))
        with (
            self.ui.gr.Blocks() as block,
            mock.patch.object(self.ui, "get_a1111_ui_component", side_effect=lambda *_: self.ui.gr.Textbox()),
        ):
            self.addCleanup(block.close)
            self.ui.make_checkpoint_manager_ui()
            self.ui.forge_main_entry()
        return block, next(e for e in block.fns.values() if e.queue and e.inputs == [self.ui.ui_forge_preset])

    def test_latest_module_input_and_explicit_restores_use_one_serial_queue(self):
        block, preset = self.preset_events()
        events = list(block.fns.values())
        save = next(event for event in events if event.fn is self.ui.modules_from_input)
        self.assertEqual(save.trigger_mode, "always_last")
        button = next(component for component in block.blocks.values() if component.elem_id == "forge_refresh_checkpoint")
        refresh = next(event for event in events if (button._id, "click") in event.targets)
        self.assertEqual(preset.targets, [(self.ui.ui_forge_preset._id, "input")])
        self.assertEqual(preset.trigger_mode, "multiple")
        self.assertFalse(any((self.ui.ui_forge_preset._id, "change") in e.targets for e in events))
        (failure,) = (e for e in events if e.trigger_after == preset._id and e.trigger_only_on_failure)
        self.assertIs(failure.fn, self.ui.recover_preset_ui)
        self.assertEqual(block.forge_restore_ids, [refresh._id, preset._id, failure._id])
        initial = next(e for e in events if e.fn is self.ui.on_preset_change and (block._id, "load") in e.targets)
        self.assertEqual(preset.outputs, initial.outputs)
        self.assertNotIn(self.ui.ui_forge_preset, preset.outputs)
        self.assertEqual(failure.outputs, [self.ui.ui_forge_preset, *initial.outputs])
        for parent in (preset, failure):
            (success,) = (e for e in events if e.trigger_after == parent._id and e.trigger_only_on_success)
            self.assertIsNone(success.fn)
            self.assertEqual(success.js, "clickLoraRefresh")
        initial.fn("xl")
        failure.fn()
        self.assertEqual(self.opts.save_calls, [])
        for event in (save, refresh, preset, failure):
            self.assertTrue(event.queue)
            self.assertEqual(event.concurrency_id, save.concurrency_id)
            self.assertEqual(event.concurrency_limit, 1)

    def test_manual_preset_saves_the_displayed_values_in_the_input_callback(self):
        installed = self.root / "models/VAE/chosen.safetensors"
        installed.parent.mkdir(parents=True)
        installed.touch()
        self.opts.data.update(
            forge_checkpoint_krea="other.safetensors",
            forge_additional_modules_krea=[str(installed.resolve())],
            forge_unet_storage_dtype_krea="float8-e4m3fn",
            krea_t2i_step=0,
            krea_i2i_batch_size=3,
        )
        _, preset = self.preset_events()
        expected = self.ui.on_preset_change("krea")
        with mock.patch.object(self.ui, "on_preset_change", wraps=self.ui.on_preset_change) as read:
            result = preset.fn("krea")
        self.assertEqual(self.opts.save_calls, ["config.json"])
        read.assert_called_once_with("krea")
        self.assertEqual(result, expected)
        self.assertEqual(self.opts.data["forge_preset"], "krea")
        self.assertEqual(self.opts.data["sd_model_checkpoint"], os.path.abspath(expected[0]["value"]))
        self.assertEqual(self.opts.forge_additional_modules, self.ui.resolve_loading_modules(expected[1]["value"]))
        self.assertEqual(self.opts.forge_unet_storage_dtype, expected[2]["value"])

    def test_manual_preset_rejects_incomplete_or_invalid_updates_before_any_setting_changes(self):
        _, preset = self.preset_events()
        self.opts.set_calls.clear()
        updates = self.ui.on_preset_change("krea")
        with mock.patch.object(self.ui, "on_preset_change", return_value=updates[:-1]), self.assertRaises(ValueError):
            preset.fn("krea")
        for index, bad_values in enumerate(((None, "missing"), (None, ["module:stale"]), (None, "invalid"))):
            for update in (self.ui.gr.skip(), *(self.ui.gr.update(value=v) for v in bad_values)):
                invalid = updates.copy()
                invalid[index] = update
                with (
                    self.subTest(index=index, update=update),
                    mock.patch.object(self.ui, "on_preset_change", return_value=invalid),
                    self.assertRaises(ValueError),
                ):
                    preset.fn("krea")
        with self.assertRaises(ValueError):
            preset.fn(None)
        self.assertEqual(self.opts.set_calls, [])
        self.assertEqual(self.opts.save_calls, [])

    def test_remote_preset_requires_registered_module_ids_even_for_installed_names(self):
        path = self.root / "models/VAE/chosen.sft"
        path.parent.mkdir(parents=True)
        path.touch()
        self.opts.data["forge_additional_modules_krea"] = [str(path.resolve())]
        self.ui.shared.cmd_opts.webui_is_non_local = True
        _, preset = self.preset_events()
        updates = self.ui.on_preset_change("krea")
        updates[1]["value"] = [path.name]
        with mock.patch.object(self.ui, "on_preset_change", return_value=updates), self.assertRaises(self.ui.gr.Error):
            preset.fn("krea")
        self.assertEqual(self.opts.save_calls, [])
        preset.fn("krea")
        self.assertEqual(self.opts.forge_additional_modules, [str(path.resolve())])

    def test_failed_preset_save_recovers_previous_settings_but_a_late_refresh_error_keeps_the_save(self):
        del self.opts.forge_preset, self.opts.sd_model_checkpoint
        self.opts.data.update(
            forge_preset="xl", sd_model_checkpoint="model.safetensors", forge_checkpoint_krea="other.safetensors",
        )
        _, preset = self.preset_events()
        before = self.opts.data.copy()
        with mock.patch.object(self.opts, "save", side_effect=OSError("read-only")), self.assertRaises(OSError):
            preset.fn("krea")
        self.assertEqual(self.opts.data, before)
        self.assertEqual(self.ui.recover_preset_ui()[0]["value"], "xl")

        def fail_refresh(*, refresh=True):
            if refresh:
                raise RuntimeError("reload")

        self.ui.refresh_model_loading_parameters.side_effect = fail_refresh
        with self.assertRaisesRegex(RuntimeError, "reload"):
            preset.fn("krea")
        self.assertEqual(self.opts.save_calls, ["config.json"])
        self.assertEqual(self.ui.recover_preset_ui()[0]["value"], "krea")

    def test_preset_checks_effective_values_when_an_option_callback_rejects_a_change(self):
        from tools.tests.test_api_public_state import load_isolated_options_module

        options = load_isolated_options_module()
        defaults = {
            "forge_preset": "xl",
            "sd_model_checkpoint": "model.safetensors",
            "forge_checkpoint_krea": "model.safetensors",
            "forge_unet_storage_dtype": "Automatic",
            "forge_unet_storage_dtype_krea": "Automatic",
            "forge_additional_modules": ["old.sft"],
            "forge_additional_modules_krea": ["old.sft"],
        }
        for key in defaults:
            for explicit in (True, False):
                labels = {k: options.OptionInfo(v) for k, v in defaults.items()}
                labels[key].onchange = mock.Mock(side_effect=ValueError("rejected"))
                opts = options.Options(labels, restricted_opts=set())
                if not explicit:
                    opts.data.clear()
                before = opts.data.copy()
                with (
                    self.subTest(key=key, explicit=explicit),
                    mock.patch.object(self.ui.shared, "opts", opts),
                    mock.patch.object(options.errors, "display"),
                    mock.patch.object(opts, "save") as save,
                    mock.patch.object(self.ui, "refresh_model_loading_parameters"),
                ):
                    with self.assertRaises(ValueError):
                        self.ui._load_presets("other.safetensors", [], "float8-e4m3fn", "krea")
                    labels[key].onchange.assert_called_once()
                    save.assert_not_called()
                    self.assertEqual(opts.data, before)

    def test_preset_callback_cannot_mutate_the_expected_or_previous_module_list(self):
        previous = ["old.sft"]
        self.opts.data["forge_additional_modules"] = previous
        self.opts.data["forge_additional_modules_krea"] = ["other.sft"]
        original_set = self.opts.set

        def mutate(key, value):
            result = original_set(key, value)
            if key == "forge_additional_modules":
                previous.clear()
                value.append("unexpected.sft")
            return result

        with (
            mock.patch.object(self.opts, "set", side_effect=mutate),
            mock.patch.object(self.ui, "refresh_model_loading_parameters"),
            self.assertRaises(ValueError),
        ):
            self.ui._load_presets("other.safetensors", [], "Automatic", "krea")
        self.assertEqual(self.opts.forge_additional_modules, ["old.sft"])
        self.assertEqual(self.opts.save_calls, [])

    def test_frozen_module_change_cannot_partially_apply_a_preset(self):
        installed = self.root / "models" / "VAE" / "chosen.safetensors"
        installed.parent.mkdir(parents=True)
        installed.touch()
        self.module_input()
        self.opts.set_calls.clear()
        self.opts.save_calls.clear()
        self.ui.shared.cmd_opts.freeze_specific_settings = "forge_additional_modules_krea"
        before = self.opts.data.copy()
        with self.assertRaisesRegex(ValueError, "frozen"):
            self.ui._load_presets("other.safetensors", [installed.name], "Automatic", "krea")
        self.assertEqual(self.opts.set_calls, [])
        self.assertEqual(self.opts.data, before)
        self.assertEqual(self.opts.save_calls, [])
        self.opts.data["forge_additional_modules_krea"] = [str(installed.resolve())]
        self.ui._load_presets("other.safetensors", [installed.name], "Automatic", "krea")
        self.assertEqual(self.opts.data["forge_additional_modules"], [str(installed.resolve())])
        self.assertEqual(len(self.opts.save_calls), 1)

    def test_existing_module_input_returns_the_saved_value_without_repeating_choices(self):
        installed = self.root / "models" / "VAE" / "chosen.safetensors"
        installed.parent.mkdir(parents=True)
        installed.touch()
        event = self.module_input()
        selected = dict(self.ui.ui_vae.choices)[installed.name]
        self.assertNotEqual(selected, installed.name)
        with mock.patch.object(self.ui, "module_dropdown_choices", side_effect=AssertionError("unneeded choices")):
            self.assertEqual(event.fn([selected], "xl"), self.ui.gr.update(value=[selected]))
            self.assertEqual(event.fn([], "xl"), self.ui.gr.update(value=[]))

    def test_deferred_input_keeps_the_original_file_and_resends_new_choices(self):
        root = self.root.resolve()
        first = root / "models/VAE/same.safetensors"
        first.parent.mkdir(parents=True)
        second, third = root / first.name, first.with_name("third.gguf")
        for file in (first, second, third):
            file.touch()
        event = self.module_input()
        original = dict(self.ui.ui_vae.choices)
        previous = [original[first.name], str(second)]
        with mock.patch.object(self.ui.local_assets, "remember", wraps=self.ui.local_assets.remember) as remember:
            event.fn(previous, "xl")  # Superseded response does not reach the browser.
            result = event.fn([*previous, original[third.name]], "xl")
            remember.assert_called_once()
        self.assertEqual(set(self.opts.forge_additional_modules), {str(first), str(second), str(third)})
        self.assertEqual(set(result["value"]), {value for _, value in result["choices"]})
        self.assertNotIn(str(root), repr(result))
        self.assertEqual(self.ui.resolve_loading_modules([original[first.name]]), [str(first)])
        restored = self.ui.on_preset_change("xl")[1]
        self.assertEqual(restored["value"], result["value"])
        self.assertEqual(restored["choices"], result["choices"])
        self.ui._load_presets("other.safetensors", restored["value"], "Automatic", "xl")
        self.assertEqual(set(self.opts.forge_additional_modules), {str(first), str(second), str(third)})
        first.unlink()
        self.ui.refresh_module_registry()
        before = self.opts.save_calls.copy()
        with self.assertRaises(self.ui.ModuleResolutionError):
            event.fn([original[first.name]], "xl")
        self.assertEqual(self.opts.save_calls, before)

    def test_selection_is_committed_before_another_scan_can_relabel_it(self):
        installed = self.root / "models/VAE/chosen.safetensors"
        installed.parent.mkdir(parents=True)
        installed.touch()
        event = self.module_input()
        selected = dict(self.ui.ui_vae.choices)[installed.name]
        with mock.patch.object(self.opts, "save", side_effect=lambda _: self.assertTrue(self.ui._module_scan_lock.locked())):
            event.fn([selected], "xl")

    def test_applying_modules_cannot_import_an_unregistered_file(self):
        external = self.root / "external.safetensors"
        external.touch()
        with self.assertRaises(self.ui.ModuleResolutionError):
            self.ui.modules_change([str(external)], None, save=False, refresh=False)
        self.assertFalse(self.opts.set_calls)
        self.assertFalse(self.ui.local_assets.library())

    def test_module_input_registers_once_and_relabels_both_files_when_names_collide(self):
        root = self.root.resolve()
        installed = root / "models/VAE/same.safetensors"
        installed.parent.mkdir(parents=True)
        installed.touch()
        external = root / installed.name
        external.touch()
        event = self.module_input()
        self.assertEqual(event.api_visibility, "private")
        self.assertTrue(self.ui.ui_vae.allow_custom_value)
        with (
            mock.patch.object(self.ui.local_assets, "remember", wraps=self.ui.local_assets.remember) as remember,
            mock.patch.object(self.ui, "_scan_module_registry", wraps=self.ui._scan_module_registry) as rebuild,
        ):
            with self.assertRaises(self.ui.ModuleResolutionError):
                event.fn([str(external), "unknown.safetensors"], "krea")
            remember.assert_not_called()
            updated = event.fn([installed.name, str(installed), f'"{external}"', str(external)], "krea")
            self.assertEqual(event.outputs, [self.ui.ui_vae])
            self.assertEqual(set(self.opts.forge_additional_modules), {str(installed), str(external)})
            self.assertEqual(self.opts.forge_additional_modules_krea, self.opts.forge_additional_modules)
            self.assertEqual(self.ui.resolve_loading_modules(updated["value"]), self.opts.forge_additional_modules)
            self.assertEqual([label for label, _ in updated["choices"]], self.ui.module_dropdown_choices())
            event.fn(updated["value"], "krea")
            remember.assert_called_once_with("forge_module", [str(external)])
            rebuild.assert_called_once()
            self.assertEqual(self.opts.save_calls, ["config.json"])

    def test_remote_module_input_only_uses_registered_choices_without_probing_supplied_paths(self):
        cmd = self.ui.shared.cmd_opts
        cmd.webui_is_non_local = True
        root = self.root.resolve()
        vae, encoder, saved = root / "vae/a.pt", root / "encoder/b.bin", root / "saved.gguf"
        for path in (vae, encoder, saved):
            path.parent.mkdir(exist_ok=True)
            path.touch()
        cmd.vae_dirs, cmd.text_encoder_dirs = [vae.parent], [encoder.parent]
        self.ui.local_assets.remember("forge_module", [str(saved)])
        event = self.module_input()
        event.fn([vae.name, encoder.name, saved.name], "xl")
        self.assertEqual(set(self.opts.forge_additional_modules), {str(vae), str(encoder), str(saved)})
        with (
            mock.patch.object(os.path, "realpath", side_effect=AssertionError("unexpected path resolution")),
            mock.patch.object(os.path, "isfile", side_effect=AssertionError("unexpected file lookup")),
            mock.patch.object(Path, "is_file", side_effect=AssertionError("unexpected file lookup")),
        ):
            self.assertFalse(self.ui.modules_change(self.opts.forge_additional_modules, "xl"))
            for value in (str(root / "other.gguf"), "../other.gguf"):
                with self.assertRaises(self.ui.ModuleResolutionError):
                    event.fn([vae.name, value], "xl")
        self.assertFalse(self.ui.ui_vae.allow_custom_value)
        self.assertNotIn("フルパス", self.ui.ui_vae.label)
        self.assertEqual(self.ui.local_assets.library()["forge_module"], [str(saved)])

    def test_module_import_requires_every_selected_file_to_survive_the_scan(self):
        selected, new = self.root / "extra/old.ckpt", self.root / "new.gguf"
        selected.parent.mkdir()
        selected.touch()
        new.touch()
        self.ui.shared.cmd_opts.vae_dirs = [selected.parent]
        event = self.module_input()
        self.ui.shared.cmd_opts.vae_dirs = []
        with self.assertRaises(self.ui.ModuleResolutionError):
            event.fn([selected.name, str(new)], "xl")
        self.assertFalse(self.ui.local_assets.library())
        self.assertFalse(self.opts.forge_additional_modules)
        self.assertEqual(self.ui.module_dropdown_choices(), [selected.name])

    def test_module_input_checks_registered_targets_before_restricting_new_file_types(self):
        registered = self.root.resolve() / "models/VAE/legacy.pt"
        registered.parent.mkdir(parents=True)
        registered.touch()
        alias = self.root / "alias.pt"
        try:
            alias.symlink_to(registered)
        except OSError as exc:
            self.skipTest(f"Symlinks unavailable: {exc}")
        with mock.patch.object(self.ui, "refresh_model_loading_parameters"):
            updated = self.ui.modules_from_input([str(alias), registered.name], "xl")
            unsupported = self.root / "unlisted.bin"
            unsupported.touch()
            misleading = self.root / "alias.gguf"
            misleading.symlink_to(unsupported)
            with self.assertRaises(ValueError):
                self.ui.modules_from_input([str(misleading)], "xl")
        self.assertEqual(self.ui.resolve_loading_modules(updated["value"]), [str(registered)])
        self.assertEqual(self.opts.forge_additional_modules, [str(registered)])
        self.assertFalse(self.ui.local_assets.library())

    def test_invalid_or_frozen_module_input_leaves_the_library_and_settings_unchanged(self):
        new, unsupported = self.root / "new.gguf", self.root / "unlisted.pt"
        new.touch()
        unsupported.touch()
        event = self.module_input()
        directory = self.root / "directory.gguf"
        directory.mkdir()
        for invalid in (str(unsupported), "relative/new.gguf", str(self.root / "missing.gguf"), str(directory)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                event.fn([str(new), invalid], "xl")
        cmd = self.ui.shared.cmd_opts
        for option, value in (("freeze_settings", True), ("freeze_specific_settings", "other, forge_additional_modules_xl")):
            with mock.patch.object(cmd, option, value), self.assertRaises(ValueError):
                event.fn([str(new)], "xl")
        self.assertFalse(self.ui.local_assets.library())
        self.assertFalse(self.opts.forge_additional_modules)
        self.assertFalse(self.opts.forge_additional_modules_xl)
        self.assertFalse(self.opts.save_calls)

    def build_editor(self, metadata=None, tab="txt2img"):
        model = self.root / tab / "model.safetensors"
        model.parent.mkdir(exist_ok=True)
        if not model.exists():
            model.touch()
        self.ui.sd_models.checkpoints_list[tab] = SimpleNamespace(filename=str(model))
        sidecar = model.with_suffix(".json")
        metadata = metadata if metadata is not None else {"description": "old"}
        sidecar.write_text(json.dumps(metadata), encoding="utf-8")
        page = SimpleNamespace(
            name="checkpoints",
            extra_networks_tabname="checkpoints",
            items={"model": {"filename": str(model), "user_metadata": metadata}},
        )
        editor = load_checkpoint_editor(self.ui)(None, tab, page)
        editor.get_metadata_table = mock.Mock(return_value=[])
        editor.get_card_html = mock.Mock(return_value="")

        def write(_, edits, **kwargs):
            source = json.loads(sidecar.read_text(encoding="utf-8"))
            sidecar.write_text(json.dumps(source | edits), encoding="utf-8")
            return source

        editor.write_user_metadata = mock.Mock(side_effect=write)
        editor.button_edit = mock.Mock()
        editor.button_save = mock.Mock()
        editor.create_default_buttons = mock.Mock()
        with self.ui.gr.Blocks() as block:
            editor.create_editor()
        editor.edit_path.value = str(model)
        self.addCleanup(block.close)
        return editor

    def open_editor(self, editor):
        event = editor.button_edit.click.call_args.kwargs
        values = event["fn"]("model", editor.edit_path.value)
        editor.loaded_id.value = values[event["outputs"].index(editor.loaded_id)]
        return values[5]

    def save_editor(self, editor, desc, notes, selected, arch):
        save = editor.button_save.click.call_args.kwargs["fn"]
        save("model", desc, notes, selected, arch, editor.edit_path.value, editor.loaded_id.value)

    def refresh_editor(self, editor):
        click = editor.refresh.click.call_args.kwargs
        self.assertEqual(click["inputs"], [editor.edit_generation])
        payload = click["fn"]("current")
        self.assertEqual(payload["generation"], "current")
        self.assertNotIn("value", payload)
        return {"choices": payload["choices"], "value": None}

    def dropdown(self, update):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*value.*not in the list of choices.*")
            dropdown = self.ui.gr.Dropdown(choices=update["choices"], value=update["value"], multiselect=True)
        self.assertEqual(dropdown.preprocess(update["value"]), update["value"])
        return dict(dropdown.choices)

    def test_editors_build_no_choices_until_open_and_share_the_first_scan(self):
        vae = self.root / "models/VAE/selected.safetensors"
        vae.parent.mkdir(parents=True)
        vae.touch()
        with (
            mock.patch.object(self.ui, "_rebuild_module_registry", wraps=self.ui._rebuild_module_registry) as rebuild,
            mock.patch.object(self.ui, "initialize_module_options", wraps=self.ui.initialize_module_options) as initialize,
            mock.patch.object(self.ui, "module_dropdown_choices", wraps=self.ui.module_dropdown_choices) as choices,
        ):
            first = self.build_editor({"vae": vae.name})
            second = self.build_editor({"vae_te": [str(vae)]}, tab="img2img")
            for editor in (first, second):
                self.assertEqual(editor.select_vae.choices, [])
                self.assertFalse(editor.select_vae.value)
                self.assertTrue(getattr(editor.select_vae, "do_not_save_to_config", False))
            rebuild.assert_not_called()
            initialize.assert_not_called()
            choices.assert_not_called()
            view = self.open_editor(first)
            self.assertEqual(view, self.open_editor(second))
            self.assertEqual(self.build_editor().select_vae.choices, [])
            rebuild.assert_called_once()
        self.ui.sd_models.list_models.assert_not_called()
        options = self.dropdown(view)
        self.assertEqual(list(options), ["Built in", vae.name])
        self.assertEqual(view["value"], [options[vae.name]])
        self.assertNotEqual(options[vae.name], vae.name)
        self.assertNotIn(str(self.root), repr(view))
        with self.assertRaises(self.ui.ModuleResolutionError):
            self.ui.resolve_generation_module_values(view["value"])

    def test_refresh_checks_the_current_opening_in_the_browser_without_a_second_request(self):
        editor = self.build_editor()
        event = editor.button_edit.click.call_args.kwargs
        scan = editor.refresh.click
        self.assertIs(event["outputs"][-1], editor.edit_generation)
        first, second = (event["fn"]("model", editor.edit_path.value)[-1] for _ in range(2))
        self.assertTrue(first)
        self.assertNotEqual(first, second)
        self.assertFalse(editor.edit_generation.visible)
        self.assertFalse(editor.refresh_result.visible)
        self.assertTrue(editor.edit_generation.do_not_save_to_config)
        self.assertTrue(editor.refresh_result.do_not_save_to_config)
        self.assertEqual(scan.call_args.kwargs["outputs"], [editor.refresh_result])
        self.assertEqual(scan.call_args.kwargs["fn"](first)["generation"], first)
        apply = scan.return_value.success.call_args.kwargs
        self.assertIsNone(apply["fn"])
        self.assertEqual(apply["js"], "checkpointModuleChoices")
        self.assertEqual(apply["inputs"], [editor.refresh_result, editor.edit_generation, editor.select_vae])
        self.assertEqual(apply["outputs"], [editor.select_vae])

    def test_checkpoint_save_validates_dynamic_choices_and_radio_without_stale_preprocessing(self):
        editor = self.build_editor()
        self.open_editor(editor)
        save = editor.button_save.click.call_args.kwargs
        self.assertIs(save["preprocess"], False)
        for selected, arch in (([{}], "xl"), ({"unknown": True}, "xl"), (42, "xl"), ([], "unregistered"), ([], ["xl"])):
            with self.subTest(selected=selected, arch=arch), self.assertRaises(self.ui.gr.Error):
                self.save_editor(editor, "edited", "", selected, arch)
        editor.write_user_metadata.assert_not_called()

    def test_editor_refresh_rescans_only_modules_and_keeps_missing_preset_choices(self):
        removed = self.root / "models/VAE/removed.safetensors"
        removed.parent.mkdir(parents=True)
        removed.touch()
        self.opts.data["forge_additional_modules_xl"] = [str(removed)]
        editor = self.build_editor()
        selected = [self.dropdown(self.open_editor(editor))[removed.name]]
        removed.unlink()
        added = removed.with_name("added.safetensors")
        added.touch()
        external = self.root / "external.gguf"
        external.touch()
        self.ui.local_assets.remember("forge_module", [str(external)])
        with (
            mock.patch.object(self.ui, "_rebuild_module_registry", wraps=self.ui._rebuild_module_registry) as rebuild,
            mock.patch.object(self.ui, "refresh_model_loading_parameters") as update_loading,
        ):
            result = self.refresh_editor(editor)

        self.ui.sd_models.list_models.assert_not_called()
        self.ui.shared_items.list_checkpoint_tiles.assert_not_called()
        update_loading.assert_not_called()
        rebuild.assert_called_once()
        options = self.dropdown(result)
        self.assertEqual(list(options)[:3], ["Built in", added.name, external.name])
        self.assertNotIn(selected[0], options.values())
        with self.assertRaises(self.ui.gr.Error):
            self.save_editor(editor, "edited", "", selected, "xl")
        self.assertIn(f"{removed.name} (missing; reselect)", repr(self.ui.module_dropdown_choices()))
        self.assertNotIn(str(self.root), repr(result))

    def test_unsaved_id_survives_new_duplicate_and_return_to_unique_label(self):
        vae = self.root / "models/VAE/shared.safetensors"
        encoder = self.root / "encoders" / vae.name
        vae.parent.mkdir(parents=True)
        vae.touch()
        self.ui.shared.cmd_opts.text_encoder_dirs = [str(encoder.parent)]
        editor = self.build_editor()
        original = self.dropdown(self.open_editor(editor))
        selected = [original[vae.name]]

        encoder.parent.mkdir()
        encoder.touch()
        update = self.refresh_editor(editor)
        options = self.dropdown(update)
        self.assertIn(selected[0], options.values())
        self.assertEqual(len(set(options.values())), 3)
        self.assertNotIn(vae.name, options)
        with self.assertRaises(self.ui.ModuleResolutionError):
            self.ui.resolve_module_value(vae.name)
        with (
            mock.patch.object(self.ui, "resolve_module_value", side_effect=AssertionError("selector lookup")),
            mock.patch.object(self.ui, "_canonical_module_path", side_effect=AssertionError("repeated realpath")),
        ):
            self.save_editor(editor, "edited", "notes", selected, "xl")
        self.assertEqual(editor.write_user_metadata.call_args.args[1]["vae_te"], [str(vae.resolve())])

        encoder.unlink()
        restored = self.refresh_editor(editor)
        self.assertEqual(self.dropdown(restored), original)
        self.assertEqual(self.dropdown(restored)[vae.name], selected[0])
        self.assertEqual(self.ui.resolve_module_value(vae.name), str(vae.resolve()))

    def test_module_deleted_without_a_refresh_cannot_be_saved(self):
        old = self.root / "models/VAE/old.safetensors"
        old.parent.mkdir(parents=True)
        old.touch()
        editor = self.build_editor({"vae_te": [str(old)]})
        selected = self.open_editor(editor)["value"]
        old.unlink()
        with self.assertRaises(self.ui.gr.Error):
            self.save_editor(editor, "edited", "", selected, "xl")
        editor.write_user_metadata.assert_not_called()

    def test_late_scan_cannot_replace_the_newer_editors_module_registry(self):
        # The model scan expands temporary-directory aliases such as RUNNER~1 on Windows.
        vae_root = self.root.resolve() / "models/VAE"
        first = vae_root / "a/shared.safetensors"
        second = vae_root / "b/shared.safetensors"
        first.parent.mkdir(parents=True)
        second.parent.mkdir(parents=True)
        first.touch()
        editor = self.build_editor({"vae_te": [str(first)]})
        selected = self.open_editor(editor)["value"]
        scan = self.ui.find_files_with_extensions
        enumerated, queued, resume = Event(), Event(), Event()

        def pause_first(root, extensions):
            files = scan(root, extensions)
            if str(first) in files:
                enumerated.set()
                self.assertTrue(resume.wait(10))
            return files

        def refresh_second():
            queued.set()
            self.ui.refresh_module_registry()

        with mock.patch.object(self.ui, "find_files_with_extensions", pause_first), ThreadPoolExecutor(max_workers=2) as pool:
            previous = pool.submit(self.ui.refresh_module_registry)
            try:
                self.assertTrue(enumerated.wait(5))
                first.unlink()
                second.touch()
                later = pool.submit(refresh_second)
                self.assertTrue(queued.wait(5))
                # Readers keep the prior list while only the two filesystem scans serialize.
                self.assertTrue(self.ui._module_scan_lock.locked())
                self.assertFalse(later.done())
                self.assertIn(selected[0], self.ui.checkpoint_module_snapshot()[0])
            finally:
                resume.set()
            previous.result(timeout=5)
            later.result(timeout=5)

        current = self.ui.checkpoint_module_snapshot()[0]
        self.assertEqual({path for _, path in current.values()}, {str(second)})
        with self.assertRaises(self.ui.gr.Error):
            self.save_editor(editor, "edited", "", selected, "xl")
        editor.write_user_metadata.assert_not_called()
        self.save_editor(editor, "edited", "", list(current), "xl")
        self.assertEqual(editor.write_user_metadata.call_args.args[1]["vae_te"], [str(second)])

    def test_same_name_replacement_cannot_be_saved_after_another_tab_refreshes(self):
        original = self.root / "models/VAE/first/shared.safetensors"
        replacement = self.root / "models/VAE/second" / original.name
        original.parent.mkdir(parents=True)
        original.touch()
        metadata = {"description": "original", "notes": "original", "sd_arch": "Unknown"}
        before = metadata.copy()
        editor = self.build_editor(metadata)
        selected = [self.dropdown(self.open_editor(editor))[original.name]]
        original.unlink()
        replacement.parent.mkdir()
        replacement.touch()
        self.ui.refresh_module_choices()
        self.assertEqual(self.ui.resolve_module_value(original.name), str(replacement.resolve()))

        def reject_stale_selection():
            with self.assertRaises(self.ui.gr.Error):
                self.save_editor(editor, "edited", "edited", selected, "xl")
            editor.write_user_metadata.assert_not_called()
            self.assertEqual(metadata, before)

        reject_stale_selection()
        refreshed = self.refresh_editor(editor)
        options = self.dropdown(refreshed)
        self.assertNotIn(selected[0], options.values())
        self.assertNotEqual(options[original.name], selected[0])
        reject_stale_selection()
        self.save_editor(editor, "edited", "edited", [options[original.name]], "xl")
        self.assertEqual(editor.write_user_metadata.call_args.args[1]["vae_te"], [str(replacement.resolve())])

    def test_external_root_order_can_swap_labels_but_not_the_saved_path(self):
        first = self.root / "first/same.safetensors"
        second = self.root / "second/same.safetensors"
        for file in (first, second):
            file.parent.mkdir()
            file.touch()
        self.ui.shared.cmd_opts.vae_dirs = [str(first.parent), str(second.parent)]
        editor = self.build_editor({"vae_te": str(first)})
        opened = self.open_editor(editor)
        selected = opened["value"]
        old_label = next(label for label, key in opened["choices"][1:] if key == selected[0])
        self.ui.shared.cmd_opts.vae_dirs.reverse()
        self.ui.refresh_module_choices()
        self.assertEqual(self.ui.resolve_module_value(old_label), str(second.resolve()))
        self.save_editor(editor, "edited", "notes", selected, "xl")
        self.assertEqual(editor.write_user_metadata.call_args.args[1]["vae_te"], [str(first.resolve())])
        refreshed = self.refresh_editor(editor)
        self.assertIn(selected[0], self.dropdown(refreshed).values())
        self.assertNotEqual(self.dropdown(refreshed)[old_label], selected[0])

    def test_legacy_missing_ambiguous_and_mixed_built_in_require_reselection(self):
        vae = self.root / "models/VAE/shared.safetensors"
        encoder = self.root / "models/text_encoder" / vae.name
        for file in (vae, encoder):
            file.parent.mkdir(parents=True)
            file.touch()
        metadata = {"vae_te": [vae.name, str(vae.with_name("removed.safetensors"))], "notes": "original"}
        editor = self.build_editor(metadata)
        self.ui.ensure_module_registry()
        header_choices = self.ui.module_dropdown_choices()
        view = self.open_editor(editor)
        options = self.dropdown(view)
        self.assertEqual(self.ui.module_dropdown_choices(), header_choices)
        self.assertIn("ambiguous", repr(view))
        self.assertIn("missing", repr(view))
        self.assertNotIn(str(self.root), repr(view))
        valid = next(value for label, value in options.items() if "[VAE:" in label)
        for selected in (view["value"], ["Built in", valid], ["Built in", "Built in"], [str(vae)], [vae.name]):
            with self.subTest(selected=selected), self.assertRaises(self.ui.gr.Error):
                self.save_editor(editor, "edited", "edited", selected, "xl")
        self.assertEqual(metadata["notes"], "original")
        self.assertNotIn("description", metadata)
        editor.write_user_metadata.assert_not_called()
        for selected in (["Built in"], []):
            self.assertIn("Built in", self.dropdown(self.refresh_editor(editor)))
            self.save_editor(editor, "edited", "edited", selected, "xl")
            self.assertEqual(editor.write_user_metadata.call_args.args[1]["vae_te"], selected)
            self.assertEqual(self.open_editor(editor)["value"], selected)

    def test_existing_paths_round_trip_and_only_checkpoint_success_closes_popup(self):
        vae = self.root / "models/VAE/shared.safetensors"
        encoder = self.root / "models/text_encoder" / vae.name
        for file in (vae, encoder):
            file.parent.mkdir(parents=True)
            file.touch()
        metadata = {"vae_te": [str(vae), str(encoder)], "extra": "retained"}
        editor = self.build_editor(metadata)
        selected = self.open_editor(editor)["value"]
        self.assertEqual(len(set(selected)), 2)
        save = editor.button_save.click
        save.return_value.success.assert_called_once()
        save.return_value.then.assert_not_called()
        self.save_editor(editor, "edited", "notes", selected + selected, "xl")
        expected = sorted([str(vae.resolve()), str(encoder.resolve())], key=os.path.normcase)
        self.assertEqual(
            metadata,
            {"vae_te": expected, "description": "edited", "notes": "notes", "sd_arch": "xl", "extra": "retained"},
        )
        editor.write_user_metadata.assert_called_once()
        self.assertEqual(editor.write_user_metadata.call_args.args, ("model", {k: v for k, v in metadata.items() if k != "extra"}))
        before = metadata.copy()
        editor.write_user_metadata.side_effect = OSError("cannot write metadata")
        with self.assertRaises(OSError):
            self.save_editor(editor, "lost", "lost", [], "Unknown")
        self.assertEqual(metadata, before)

        button = mock.Mock()
        editor.setup_save_handler(button, mock.Mock(), [])
        button.click.return_value.then.assert_called_once()
        button.click.return_value.success.assert_not_called()
        self.assertIs(button.click.call_args.kwargs.get("preprocess", True), True)

    def test_header_reuses_checkpoints_and_restores_selected_model_and_modules(self):
        self.opts.sd_model_checkpoint = "other.safetensors"
        vae = self.root / "models/VAE/selected.safetensors"
        vae.parent.mkdir(parents=True)
        vae.touch()
        self.opts.data["forge_additional_modules_xl"] = [vae.name]
        self.opts.data["forge_additional_modules_krea"] = ["missing.safetensors"]
        self.build_header()
        self.ui.sd_models.list_models.assert_not_called()
        self.assertEqual(self.ui.ui_checkpoint.choices, [(name, name) for name in self.ui.sd_models.checkpoint_tiles()])
        self.assertEqual(self.ui.ui_checkpoint.value, "other.safetensors")
        self.assertEqual(self.ui.ui_vae.value, [dict(self.ui.ui_vae.choices)[vae.name]])
        self.assertEqual(self.ui.resolve_loading_modules(self.ui.ui_vae.value), [str(vae.resolve())])
        self.assertEqual(self.opts.forge_additional_modules_xl, [str(vae.resolve())])
        self.assertEqual(self.opts.save_calls, ["config.json"])
        self.assertEqual(
            [label for label, _ in self.ui.ui_vae.choices], [vae.name, "missing.safetensors (missing; reselect)"]
        )

    def test_header_lists_once_when_no_checkpoint_has_been_scanned_or_selected(self):
        checkpoints = self.ui.sd_models.checkpoints_list
        files = checkpoints.copy()
        checkpoints.clear()
        self.ui.sd_models.list_models.side_effect = lambda: checkpoints.update(files)
        del self.opts.sd_model_checkpoint
        self.opts.data["sd_model_checkpoint"] = ""
        self.build_header()
        self.ui.sd_models.list_models.assert_called_once_with()
        self.assertEqual(self.ui.ui_checkpoint.value, "model.safetensors")

    def test_header_refresh_rescans_checkpoints_and_modules(self):
        self.build_header()
        self.ui.sd_models.list_models.reset_mock()
        checkpoints = self.ui.sd_models.checkpoints_list

        def rescan():
            del checkpoints["other.safetensors"]
            checkpoints["new.safetensors"] = SimpleNamespace(name="new.safetensors")

        self.ui.sd_models.list_models.side_effect = rescan
        vae = self.root / "models/VAE/new.safetensors"
        vae.parent.mkdir(parents=True)
        vae.touch()
        with (
            mock.patch.object(self.ui, "_rebuild_module_registry", wraps=self.ui._rebuild_module_registry) as rebuild,
            mock.patch.object(self.ui, "refresh_model_loading_parameters") as update_loading,
        ):
            checkpoint, modules = self.ui._event_refresh.fn()
        self.ui.sd_models.list_models.assert_called_once_with()
        self.ui.shared_items.list_checkpoint_tiles.assert_not_called()
        rebuild.assert_called_once()
        update_loading.assert_called_once_with()
        self.assertEqual(checkpoint["choices"], ["model.safetensors", "new.safetensors"])
        self.assertEqual(checkpoint["value"], "model.safetensors")
        self.assertEqual([label for label, _ in modules["choices"]], [vae.name])
        self.assertEqual(self.ui.resolve_loading_modules([modules["choices"][0][1]]), [str(vae.resolve())])


class AdditionalModuleIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main_entry, cls.opts, cls.shared = load_main_entry()

    def setUp(self):
        from modules_forge import local_assets

        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(mock.patch.object(local_assets, "LIBRARY", Path(directory) / "library.json"))
        self.opts.data = {
            "forge_additional_modules": [],
            "forge_additional_modules_xl": [],
            "forge_additional_modules_krea": [],
        }
        self.opts.set_calls.clear()
        self.opts.save_calls.clear()
        self.opts.sd_model_checkpoint = "model.safetensors"
        self.opts.forge_preset = "xl"
        self.opts.sd_checkpoint_dropdown_use_short = False
        self.main_entry.module_list.clear()
        self.main_entry._module_path_to_selector.clear()
        self.main_entry._module_selector_to_kind.clear()
        self.main_entry._module_selector_to_infotext.clear()
        self.main_entry._module_basename_to_selectors.clear()
        self.main_entry._module_infotext_to_selectors.clear()
        self.main_entry._unresolved_module_choices.clear()
        self.main_entry._module_registry_initialized = False
        self.main_entry._legacy_module_migration_complete = False

    def build_registry(self, root_a: Path, root_b: Path):
        self.main_entry._rebuild_module_registry([("VAE", str(root_a)), ("text_encoder", str(root_b))])

    def test_duplicate_basenames_keep_distinct_safe_selectors_and_exact_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            vae.mkdir()
            encoder.mkdir()
            vae_module = vae / "shared.safetensors"
            encoder_module = encoder / "shared.safetensors"
            vae_module.touch()
            encoder_module.touch()

            self.build_registry(vae, encoder)

            selectors = sorted(self.main_entry.module_list)
            self.assertEqual(len(selectors), 2)
            self.assertNotEqual(selectors[0], selectors[1])
            self.assertTrue(all(selector.startswith("shared [") for selector in selectors))
            self.assertNotIn(str(root), repr(self.main_entry.module_dropdown_choices()))
            self.assertEqual(
                {self.main_entry.resolve_module_value(selector) for selector in selectors},
                {str(vae_module.resolve()), str(encoder_module.resolve())},
            )
            self.assertEqual(
                {self.main_entry.module_kind(selector) for selector in selectors},
                {"VAE", "text_encoder"},
            )
            with self.assertRaisesRegex(
                self.main_entry.ModuleResolutionError,
                "matches multiple files",
            ):
                self.main_entry.resolve_module_value("shared.safetensors")

    def test_discovery_is_repeatable_and_uses_real_casefolded_suffixes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            (vae / "z").mkdir(parents=True)
            encoder.mkdir()
            (vae / "UPPER.SAFETENSORS").touch()
            (vae / "not-a-real-safetensors").touch()
            (vae / "z" / "same.safetensors").touch()
            (encoder / "same.safetensors").touch()

            self.build_registry(vae, encoder)
            first = dict(self.main_entry.module_list)
            self.main_entry._rebuild_module_registry([("VAE", str(vae)), ("text_encoder", str(encoder))])

            self.assertEqual(first, self.main_entry.module_list)
            self.assertTrue(any(selector.casefold() == "upper.safetensors" for selector in first))
            self.assertFalse(any("not-a-real-safetensors" in selector for selector in first))

    def test_registry_resolves_unchanged_discovered_and_remembered_paths_once(self):
        ui = self.main_entry
        root = ui.local_assets.LIBRARY.parent.resolve()
        discovered = root / "vae" / "found.sft"
        remembered = root / "saved.sft"
        discovered.parent.mkdir()
        discovered.touch()
        remembered.touch()
        ui.local_assets.remember("forge_module", [str(remembered)])

        with mock.patch.object(ui, "_canonical_module_path", wraps=ui._canonical_module_path) as resolve:
            ui._rebuild_module_registry([("VAE", str(discovered.parent))])

        files = (discovered, remembered)
        self.assertEqual(resolve.call_args_list, [mock.call(str(p)) for p in (discovered.parent, *files)])
        self.assertEqual(ui.module_list, {p.name: str(p) for p in files})
        self.assertEqual(ui._module_path_to_selector, {os.path.normcase(str(p)): p.name for p in files})

    def test_registry_only_checks_unseen_remembered_files(self):
        ui = self.main_entry
        root = ui.local_assets.LIBRARY.parent.resolve()
        discovered = root / "found.sft"
        missing = root / "missing.sft"
        discovered.touch()
        ui.local_assets.remember("forge_module", [str(discovered), str(missing)])

        with mock.patch.object(os.path, "isfile", wraps=os.path.isfile) as isfile:
            ui._rebuild_module_registry([("VAE", str(root))])

        isfile.assert_called_once_with(str(missing))
        self.assertEqual(ui.module_list, {discovered.name: str(discovered)})

    def test_registry_keeps_first_path_but_resolves_changed_paths_again_for_the_key(self):
        ui = self.main_entry
        # Even a case-only change can be followed by a different link target.
        paths = {"a.sft": "A.sft", "A.sft": "first.sft", "alias.sft": "B.sft", "B.sft": "second.sft"}
        ui.local_assets.remember("forge_module", ["alias.sft"])
        with (
            mock.patch.object(ui, "find_files_with_extensions", return_value=["a.sft"]),
            mock.patch.object(ui, "_canonical_module_path", side_effect=lambda path: paths.get(path, path)),
            mock.patch.object(os.path, "isfile", return_value=True) as isfile,
        ):
            ui._rebuild_module_registry([("VAE", ".")])
            self.assertEqual(ui.module_values_to_ui_selectors(["A.sft", "B.sft"]), ["A.sft", "B.sft"])
            selection = ui.header_module_selection(["A.sft", "B.sft"])
            self.assertEqual(dict(selection["choices"]), dict(zip(["A.sft", "B.sft"], selection["value"], strict=True)))
            self.assertEqual(ui.resolve_loading_modules(selection["value"]), ["A.sft", "B.sft"])

        isfile.assert_called_once_with("B.sft")
        self.assertEqual(ui.module_list, {"A.sft": "A.sft", "B.sft": "B.sft"})
        self.assertEqual(ui._module_path_to_selector, {"first.sft": "A.sft", "second.sft": "B.sft"})

    def test_registry_propagates_resolution_and_unseen_file_check_errors(self):
        ui = self.main_entry
        ui.local_assets.remember("forge_module", ["saved.sft"])
        with (
            mock.patch.object(ui, "_canonical_module_path", side_effect=["alias.sft", OSError("resolve")]),
            self.assertRaisesRegex(OSError, "resolve"),
        ):
            ui._rebuild_module_registry([])
        with (
            mock.patch.object(os.path, "isfile", side_effect=OSError("check")),
            self.assertRaisesRegex(OSError, "check"),
        ):
            ui._rebuild_module_registry([])

    def test_registry_persists_the_canonical_path_instead_of_a_short_alias(self):
        short_root = os.fspath(Path("RUNNER~1") / "modules")
        canonical_root = os.fspath(Path("runneradmin") / "modules")
        short_file = os.fspath(Path(short_root) / "encoder.safetensors")
        canonical_file = os.fspath(Path(canonical_root) / "encoder.safetensors")

        def canonicalize(value):
            return {
                short_root: canonical_root,
                short_file: canonical_file,
            }.get(os.fspath(value), os.fspath(value))

        with (
            mock.patch.object(
                self.main_entry,
                "find_files_with_extensions",
                return_value=[short_file],
            ),
            mock.patch.object(
                self.main_entry,
                "_canonical_module_path",
                side_effect=canonicalize,
            ),
        ):
            self.main_entry._rebuild_module_registry([("text_encoder", short_root)])

        self.assertEqual(
            self.main_entry.module_list,
            {"encoder.safetensors": canonical_file},
        )

    def test_exact_saved_path_is_remapped_when_a_new_duplicate_appears(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            vae.mkdir()
            encoder.mkdir()
            saved_path = vae / "shared.safetensors"
            saved_path.touch()
            self.build_registry(vae, encoder)
            self.assertEqual(
                self.main_entry.module_values_to_ui_selectors([str(saved_path)]),
                ["shared.safetensors"],
            )

            (encoder / "shared.safetensors").touch()
            self.build_registry(vae, encoder)
            remapped = self.main_entry.module_values_to_ui_selectors([str(saved_path)])

            self.assertEqual(len(remapped), 1)
            self.assertNotEqual(remapped, ["shared.safetensors"])
            self.assertEqual(
                self.main_entry.resolve_module_values(remapped),
                [str(saved_path.resolve())],
            )

    def test_modules_change_persists_exact_path_and_fails_atomically(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            vae.mkdir()
            encoder.mkdir()
            selected_path = vae / "shared.safetensors"
            selected_path.touch()
            (encoder / "shared.safetensors").touch()
            self.build_registry(vae, encoder)
            selected = self.main_entry.module_values_to_ui_selectors([str(selected_path)])[0]

            changed = self.main_entry.modules_change([selected], "krea", save=False, refresh=False)

            expected = [str(selected_path.resolve())]
            self.assertTrue(changed)
            self.assertEqual(self.opts.data["forge_additional_modules"], expected)
            self.assertEqual(self.opts.data["forge_additional_modules_krea"], expected)

            before = dict(self.opts.data)
            calls_before = list(self.opts.set_calls)
            with self.assertRaises(self.main_entry.ModuleResolutionError):
                self.main_entry.modules_change(["shared.safetensors"], "krea", save=True, refresh=True)
            self.assertEqual(self.opts.data, before)
            self.assertEqual(self.opts.set_calls, calls_before)
            self.assertEqual(self.opts.save_calls, [])

    def test_generation_override_accepts_only_safe_selectors_or_unique_basenames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            vae.mkdir()
            encoder.mkdir()
            duplicate = vae / "shared.safetensors"
            unique = vae / "unique.safetensors"
            duplicate.touch()
            unique.touch()
            (encoder / "shared.safetensors").touch()
            self.build_registry(vae, encoder)
            duplicate_selector = self.main_entry.module_values_to_ui_selectors([str(duplicate)])[0]

            resolved = self.main_entry.resolve_generation_module_values([duplicate_selector, "unique.safetensors"])

            self.assertEqual(
                resolved,
                sorted(
                    [str(duplicate.resolve()), str(unique.resolve())],
                    key=self.main_entry._normalize_module_path,
                ),
            )

    def test_generation_override_rejects_paths_ambiguous_unknown_and_unresolved_values(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            vae.mkdir()
            encoder.mkdir()
            unique = vae / "unique.safetensors"
            unique.touch()
            (vae / "shared.safetensors").touch()
            (encoder / "shared.safetensors").touch()
            self.build_registry(vae, encoder)
            unresolved = self.main_entry.module_values_to_ui_selectors(["missing.safetensors"])[0]

            for value, reason in (
                (str(unique.resolve()), "path"),
                ("vae/unique.safetensors", "path"),
                ("vae\\unique.safetensors", "path"),
                ("shared.safetensors", "ambiguous"),
                ("missing.safetensors", "missing"),
                (unresolved, "missing"),
            ):
                with self.subTest(value=value, reason=reason):
                    with self.assertRaises(self.main_entry.ModuleResolutionError) as caught:
                        self.main_entry.resolve_generation_module_values([value])
                    self.assertEqual(caught.exception.reason, reason)

    def test_hires_uses_registered_modules_without_importing_files(self):
        from modules_forge import local_assets

        with TemporaryDirectory() as directory:
            models = Path(directory) / "models"
            vae = models / "VAE"
            vae.mkdir(parents=True)
            known = vae / "selected.safetensors"
            other = models.parent / "other.safetensors"
            known.touch()
            other.touch()
            resolve = self.main_entry.resolve_loading_modules
            with (
                mock.patch.object(self.main_entry.paths, "models_path", str(models)),
                mock.patch.object(local_assets, "remember") as remember,
            ):
                self.assertEqual(resolve([]), [])
                with self.subTest("startup"):
                    self.assertEqual(resolve([known.name]), [str(known.resolve())])
                self.main_entry.ensure_module_registry()
                self.assertEqual(resolve([f'"{known.resolve()}"']), [str(known.resolve())])
                with self.assertRaises(self.main_entry.ModuleResolutionError):
                    resolve([str(other.resolve())])
                remember.assert_not_called()
            self.assertFalse(self.opts.set_calls)
            self.assertFalse(self.opts.save_calls)

    def test_generation_override_lazily_builds_registry_for_api_only_startup_once(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            vae = models / "VAE"
            encoder = models / "text_encoder"
            vae.mkdir(parents=True)
            encoder.mkdir()
            selected = encoder / "api-only.safetensors"
            selected.touch()

            with (
                mock.patch.object(self.main_entry.paths, "models_path", str(models)),
                mock.patch.object(
                    self.main_entry,
                    "_rebuild_module_registry",
                    wraps=self.main_entry._rebuild_module_registry,
                ) as rebuild,
                mock.patch.object(
                    self.main_entry.shared_items,
                    "refresh_checkpoints",
                    create=True,
                ) as refresh_checkpoints,
            ):
                first = self.main_entry.resolve_generation_module_values([selected.name])
                second = self.main_entry.resolve_generation_module_values([selected.name])

            self.assertEqual(first, [str(selected.resolve())])
            self.assertEqual(second, first)
            rebuild.assert_called_once()
            refresh_checkpoints.assert_not_called()
            self.assertEqual(self.opts.save_calls, [])

    def test_preset_load_validates_modules_before_changing_any_setting(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            vae.mkdir()
            encoder.mkdir()
            (vae / "shared.safetensors").touch()
            (encoder / "shared.safetensors").touch()
            self.build_registry(vae, encoder)
            before = dict(self.opts.data)

            with self.assertRaises(self.main_entry.ModuleResolutionError):
                self.main_entry._load_presets(
                    "other.safetensors",
                    ["shared.safetensors"],
                    "float8-e4m3fn",
                    "krea",
                )

            self.assertEqual(self.opts.data, before)
            self.assertEqual(self.opts.set_calls, [])
            self.assertEqual(self.opts.save_calls, [])

    def test_preset_load_validates_checkpoint_before_changing_any_setting(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            vae.mkdir()
            encoder.mkdir()
            (vae / "unique.safetensors").touch()
            self.build_registry(vae, encoder)
            before = dict(self.opts.data)

            with self.assertRaisesRegex(ValueError, "checkpoint is not available"):
                self.main_entry._load_presets(
                    "missing.safetensors",
                    ["unique.safetensors"],
                    "float8-e4m3fn",
                    "krea",
                )

            self.assertEqual(self.opts.data, before)
            self.assertEqual(self.opts.set_calls, [])
            self.assertEqual(self.opts.save_calls, [])

    def test_preset_load_passes_prevalidated_exact_module_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            vae.mkdir()
            encoder.mkdir()
            selected = vae / "unique.safetensors"
            selected.touch()
            self.build_registry(vae, encoder)

            ui = self.main_entry
            selected_ids = ui.header_module_selection([str(selected)])["value"]

            def checked(callback):
                def call(*args):
                    self.assertTrue(ui._module_scan_lock.locked())
                    return callback(*args)
                return call

            with (
                mock.patch.object(ui, "resolve_loading_modules", side_effect=checked(ui.resolve_loading_modules)) as resolve,
                mock.patch.object(self.opts, "save", side_effect=checked(self.opts.save)),
                mock.patch.object(ui, "refresh_model_loading_parameters") as refresh,
            ):
                self.main_entry._load_presets(
                    "other.safetensors",
                    selected_ids,
                    "float8-e4m3fn",
                    "krea",
                )

            resolve.assert_called_once_with(selected_ids)
            self.assertEqual(
                self.opts.data["forge_additional_modules"],
                [str(selected.resolve())],
            )
            self.assertEqual(self.opts.data["forge_unet_storage_dtype"], "float8-e4m3fn")
            self.assertEqual(self.opts.data["forge_preset"], "krea")
            self.assertEqual(self.opts.data["sd_model_checkpoint"], os.path.abspath("other.safetensors"))
            self.assertEqual(self.opts.save_calls, ["config.json"])
            self.assertEqual(
                refresh.call_args_list,
                [mock.call(refresh=False), mock.call(refresh=False), mock.call(refresh=False), mock.call()],
            )

    def test_preset_ui_update_does_not_persist_before_validated_load(self):
        tree = ast.parse(MAIN_ENTRY.read_text(encoding="utf-8"))
        function = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "on_preset_change"
        )
        mutations = [
            node.attr for node in ast.walk(function) if isinstance(node, ast.Attribute) and node.attr in {"set", "save"}
        ]

        self.assertEqual(mutations, [])

    def test_unset_preset_checkpoint_uses_the_current_checkpoint(self):
        self.opts.data["forge_checkpoint_krea"] = None

        updates = self.main_entry.on_preset_change("krea")

        self.assertEqual(updates[0]["value"], "model.safetensors")

    def test_preset_checkpoint_alias_uses_the_displayed_dropdown_value(self):
        self.opts.data["forge_checkpoint_krea"] = "model.safetensors"
        self.opts.sd_checkpoint_dropdown_use_short = True
        update = self.main_entry.on_preset_change("krea")[0]
        self.assertEqual(update["value"], "model.safetensors")
        self.assertIn(update["value"], update["choices"])
        self.assertEqual(self.opts.set_calls, [])

    def test_missing_checkpoint_recovers_only_to_the_installed_preset_default(self):
        self.opts.data["forge_checkpoint_krea"] = "deleted.safetensors"
        from enum import Enum

        arch = Enum("Arch", ["krea"])
        with (
            mock.patch.object(self.main_entry, "DEFAULT_CHECKPOINTS", {arch.krea: "other.safetensors"}),
            mock.patch.object(self.main_entry.gr, "Warning") as warning,
        ):
            update = self.main_entry.on_preset_change("krea")[0]
        self.assertEqual(update["value"], "other.safetensors")
        self.assertEqual(self.opts.set_calls, [])
        warning.assert_called_once()

    def test_available_saved_checkpoint_is_not_replaced_by_the_preset_default(self):
        self.opts.data["forge_checkpoint_krea"] = "model.safetensors"
        from enum import Enum

        arch = Enum("Arch", ["krea"])
        with (
            mock.patch.object(self.main_entry, "DEFAULT_CHECKPOINTS", {arch.krea: "other.safetensors"}),
            mock.patch.object(self.main_entry.gr, "Warning") as warning,
        ):
            update = self.main_entry.on_preset_change("krea")[0]
        self.assertEqual(update["value"], "model.safetensors")
        warning.assert_not_called()

    def test_missing_checkpoint_never_substitutes_an_unrelated_current_model(self):
        self.opts.data["forge_checkpoint_krea"] = "deleted.safetensors"
        update = self.main_entry.on_preset_change("krea")[0]
        self.assertEqual(update["value"], "deleted.safetensors")
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*value.*not in the list of choices.*")
            dropdown = self.main_entry.gr.Dropdown(choices=update["choices"], value=update["value"])
        self.assertEqual(dropdown.preprocess(update["value"]), "deleted.safetensors")
        before = dict(self.opts.data)
        with self.assertRaisesRegex(ValueError, "checkpoint is not available"):
            self.main_entry._load_presets(update["value"], [], "Automatic", "krea")
        self.assertEqual(self.opts.data, before)

    def test_active_preset_checkpoint_display_matches_the_actual_model(self):
        self.opts.forge_preset = "krea"
        self.opts.data["forge_checkpoint_krea"] = "other.safetensors"
        before = dict(self.opts.data)

        update = self.main_entry.on_preset_change("krea")[0]

        self.assertEqual(update["value"], "model.safetensors")
        self.assertEqual(self.opts.data, before)
        self.assertEqual(self.opts.set_calls, [])

    def test_switching_preset_still_displays_its_saved_checkpoint(self):
        self.opts.forge_preset = "xl"
        self.opts.data["forge_checkpoint_krea"] = "other.safetensors"

        update = self.main_entry.on_preset_change("krea")[0]

        self.assertEqual(update["value"], "other.safetensors")
        self.assertEqual(self.opts.set_calls, [])

    def test_checkpoint_selection_saves_the_preset_when_active_model_is_unchanged(self):
        self.opts.data["forge_checkpoint_krea"] = "deleted.safetensors"
        with mock.patch.object(self.main_entry, "refresh_model_loading_parameters") as refresh:
            changed = self.main_entry.checkpoint_change("model.safetensors", "krea")
        self.assertTrue(changed)
        self.assertEqual(self.opts.data["forge_checkpoint_krea"], os.path.abspath("model.safetensors"))
        self.assertEqual(self.opts.save_calls, ["config.json"])
        refresh.assert_not_called()

    def test_invalid_checkpoint_selection_does_not_mutate_settings(self):
        before = dict(self.opts.data)
        with self.assertRaisesRegex(ValueError, "checkpoint is not available"):
            self.main_entry.checkpoint_change("deleted.safetensors", "krea")
        self.assertEqual(self.opts.data, before)
        self.assertEqual(self.opts.save_calls, [])

    def test_failed_preset_load_recovers_the_committed_preset_ui(self):
        self.opts.forge_preset = "anima"
        self.opts.data["forge_checkpoint_anima"] = None

        updates = self.main_entry.recover_preset_ui()

        self.assertEqual(updates[0]["value"], "anima")
        self.assertEqual(updates[1]["value"], "model.safetensors")

    def test_unique_legacy_values_migrate_once_but_ambiguous_values_do_not(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            vae.mkdir()
            encoder.mkdir()
            unique = vae / "unique.safetensors"
            unique.touch()
            (vae / "shared.safetensors").touch()
            (encoder / "shared.safetensors").touch()
            self.build_registry(vae, encoder)
            self.opts.data["forge_additional_modules_krea"] = ["unique.safetensors"]
            self.opts.data["forge_additional_modules_xl"] = ["shared.safetensors"]

            self.main_entry._migrate_legacy_module_options_once()
            self.main_entry._migrate_legacy_module_options_once()

            self.assertEqual(
                self.opts.data["forge_additional_modules_krea"],
                [str(unique.resolve())],
            )
            self.assertEqual(
                self.opts.data["forge_additional_modules_xl"],
                ["shared.safetensors"],
            )
            self.assertEqual(self.opts.save_calls, ["config.json"])

            unresolved = self.main_entry.module_values_to_ui_selectors(["shared.safetensors"])
            self.assertTrue(unresolved[0].startswith(self.main_entry._UNRESOLVED_MODULE_PREFIX))
            choices = self.main_entry.module_dropdown_choices()
            self.assertIn("ambiguous; reselect", repr(choices))
            self.assertNotIn(str(root), repr(choices))
            with warnings.catch_warnings(record=True) as caught:
                dropdown = self.main_entry.gr.Dropdown(
                    choices=choices,
                    value=unresolved,
                    multiselect=True,
                )
            self.assertEqual(dropdown.value, unresolved)
            self.assertFalse(
                any("not in the list of choices" in str(item.message) for item in caught),
                [str(item.message) for item in caught],
            )

    def test_active_preset_uses_exact_current_paths_to_migrate_legacy_names(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            vae.mkdir()
            encoder.mkdir()
            active = vae / "shared.safetensors"
            active.touch()
            (encoder / "shared.safetensors").touch()
            self.build_registry(vae, encoder)
            self.opts.data["forge_additional_modules"] = [str(active.resolve())]
            self.opts.data["forge_additional_modules_xl"] = ["shared.safetensors"]

            self.main_entry._migrate_legacy_module_options_once()

            self.assertEqual(
                self.opts.data["forge_additional_modules_xl"],
                [str(active.resolve())],
            )
            self.assertEqual(self.opts.save_calls, ["config.json"])

    def test_failed_legacy_migration_save_rolls_back_without_breaking_startup(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            vae.mkdir()
            encoder.mkdir()
            (vae / "unique.safetensors").touch()
            self.build_registry(vae, encoder)
            self.opts.data["forge_additional_modules_krea"] = ["unique.safetensors"]

            with (
                mock.patch.object(
                    self.opts,
                    "save",
                    side_effect=OSError("read-only config"),
                ),
                mock.patch.object(self.main_entry.logger, "exception") as reported,
            ):
                self.main_entry._migrate_legacy_module_options_once()

            self.assertEqual(
                self.opts.data["forge_additional_modules_krea"],
                ["unique.safetensors"],
            )
            reported.assert_called_once()

    def test_duplicate_infotext_and_hires_references_round_trip_exactly(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            vae.mkdir()
            encoder.mkdir()
            vae_module = vae / "shared.safetensors"
            encoder_module = encoder / "shared.safetensors"
            vae_module.touch()
            encoder_module.touch()
            self.build_registry(vae, encoder)

            vae_ref = self.main_entry.module_infotext_reference(str(vae_module))
            encoder_ref = self.main_entry.module_infotext_reference(str(encoder_module))
            self.assertNotEqual(vae_ref, encoder_ref)
            self.assertIsNone(self.main_entry.module_selector_from_infotext("shared"))

            resolve_parameters = load_infotext_module_helper(self.main_entry, self.opts)
            parameters = {
                "Module 1": vae_ref,
                "Hires Module 1": encoder_ref,
            }
            resolve_parameters(parameters)

            self.assertEqual(
                self.main_entry.resolve_module_values(parameters["VAE/TE"]),
                [str(vae_module.resolve())],
            )
            self.assertEqual(
                self.main_entry.resolve_module_values(parameters["Hires VAE/TE"]),
                [str(encoder_module.resolve())],
            )

    def test_infotext_distinguishes_different_extensions_with_the_same_stem(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            vae = root / "vae"
            encoder = root / "encoder"
            vae.mkdir()
            encoder.mkdir()
            bin_module = vae / "encoder.bin"
            safetensors_module = encoder / "encoder.safetensors"
            bin_module.touch()
            safetensors_module.touch()
            self.build_registry(vae, encoder)

            bin_reference = self.main_entry.module_infotext_reference(str(bin_module))
            safetensors_reference = self.main_entry.module_infotext_reference(str(safetensors_module))

            self.assertEqual(bin_reference, "encoder.bin")
            self.assertEqual(safetensors_reference, "encoder.safetensors")
            self.assertEqual(
                self.main_entry.module_selector_from_infotext(bin_reference),
                "encoder.bin",
            )
            self.assertEqual(
                self.main_entry.module_selector_from_infotext(safetensors_reference),
                "encoder.safetensors",
            )
            self.assertIsNone(self.main_entry.module_selector_from_infotext("encoder"))

    def test_hires_built_in_marker_survives_parameter_consumption(self):
        resolve_parameters = load_infotext_module_helper(self.main_entry, self.opts)
        parameters = {"Hires Module 1": "Built-in"}

        resolve_parameters(parameters)

        self.assertEqual(parameters["Hires VAE/TE"], [])
        self.assertNotIn("Hires Module 1", parameters)

    def test_processing_writes_safe_module_references_for_both_passes(self):
        source = PROCESSING.read_text(encoding="utf-8")
        self.assertEqual(
            source.count("main_entry.module_infotext_reference(m)"),
            2,
        )


if __name__ == "__main__":
    unittest.main()
