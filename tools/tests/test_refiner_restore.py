"""Refiner settings persist only on change, and restoration handles an offloaded UNet."""

import ast
import sys
import unittest
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from tools.tests.test_runtime_efficiency import load_definitions

ROOT = Path(__file__).resolve().parents[2]
FAST_REFINER = {"_RefinerRestore", "_unload_refiner_unet", "_read_refiner_weights", "_copy_refiner_weights"}


def load_refiner_method(name, **namespace):
    path = ROOT / "modules/processing_scripts/refiner.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ScriptRefiner")
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == name)
    method.decorator_list = []
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    return namespace[name]


class RefinerSetupTests(unittest.TestCase):
    key = "refiner_lora_replacement"

    def setUp(self):
        self.opts = Mock(data={self.key: "a=b"})
        self.opts.set.side_effect = self.set_option
        shared = SimpleNamespace(opts=self.opts, config_filename="config.json")
        self.setup = load_refiner_method("setup", shared=shared)

    def set_option(self, key, value):
        if self.opts.data.get(key) == value:
            return False
        self.opts.data[key] = value
        return True

    def test_unchanged_replacements_skip_save_and_keep_refiner_settings(self):
        for _ in range(10):
            p = SimpleNamespace()
            self.setup(None, p, True, "refiner", 0.75, 6.0, " a=b\n")
            self.assertEqual((p.refiner_checkpoint, p.refiner_switch_at, p.refiner_cfg), ("refiner", 0.75, 6.0))
        self.opts.save.assert_not_called()

    def test_changed_replacements_save_once(self):
        p = SimpleNamespace()
        self.setup(None, p, True, "refiner", 0.75, 0.5, " a=c\n")
        self.assertIsNone(p.refiner_cfg)
        self.assertEqual(self.opts.data[self.key], "a=c")
        self.opts.save.assert_called_once_with("config.json")
        self.setup(None, p, True, "refiner", 0.75, 0.5, "a=c")
        self.opts.save.assert_called_once_with("config.json")

    def test_rejected_change_skips_save(self):
        self.opts.set = Mock(return_value=False)
        self.setup(None, SimpleNamespace(), True, "refiner", 0.75, 6.0, "a=c")
        self.opts.set.assert_called_once_with(self.key, "a=c")
        self.opts.save.assert_not_called()

    def test_disabled_or_unselected_refiner_leaves_options_untouched(self):
        for enabled, checkpoint in ((False, "refiner"), (True, None), (True, ""), (True, "None")):
            with self.subTest(enabled=enabled, checkpoint=checkpoint):
                p = SimpleNamespace(refiner_checkpoint="old", refiner_switch_at=0.5)
                self.setup(None, p, enabled, checkpoint, 0.75, 6.0, "a=c")
                self.assertIsNone(p.refiner_checkpoint)
                self.assertIsNone(p.refiner_switch_at)
                self.opts.set.assert_not_called()
                self.opts.save.assert_not_called()

    def test_save_failure_restores_previous_state_and_retries(self):
        for previous in ({self.key: "a=b"}, {self.key: None}, {}):
            with self.subTest(previous=previous):
                self.opts.data = previous.copy()
                self.opts.save.reset_mock()
                self.opts.save.side_effect = [OSError("save failed"), None]
                p = SimpleNamespace()
                with self.assertRaisesRegex(OSError, "save failed"):
                    self.setup(None, p, True, "refiner", 0.75, 6.0, "a=c")
                self.assertEqual(self.opts.data, previous)
                self.setup(None, p, True, "refiner", 0.75, 6.0, "a=c")
                self.assertEqual(self.opts.save.call_count, 2)
                self.assertEqual(self.opts.data[self.key], "a=c")


class RefinerRestoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.postprocess = staticmethod(load_refiner_method("postprocess"))

    def run_restore(self, residents, *, checkpoint="original.safetensors", bake_error=None):
        original = ModuleType("sd_samplers_common")
        model = Mock()
        unet = SimpleNamespace(model=SimpleNamespace(diffusion_model=model, gguf_baked=True))
        version = (1, 2, 3, 4)
        owner = Mock(forge_objects=SimpleNamespace(unet=unet), loaded_checkpoint=(None, version))
        owner.sd_checkpoint_info.filename = checkpoint
        self.data = SimpleNamespace(sd_model=owner, forge_hash="base")
        self.cfg = Mock()
        original.sd_models = SimpleNamespace(model_data=self.data)
        original.main_entry = Mock()
        original.weakref = weakref
        load_definitions("modules/sd_samplers_common.py", FAST_REFINER, vars(original))
        original.ORIGINAL_CHECKPOINT = original._RefinerRestore(owner, self.cfg) if checkpoint else None
        weights, metadata = {"weight": "original"}, {"format": "fixture"}
        restore = Mock()
        load = Mock(return_value=(weights, metadata))
        bake = Mock(side_effect=bake_error or (lambda value: value))
        dependencies = {
            "modules": SimpleNamespace(sd_samplers_common=original),
            "huggingface_guess": SimpleNamespace(guess=lambda value: SimpleNamespace(unet_key_prefix="unet.")),
            "backend.loader": SimpleNamespace(preprocess_state_dict=lambda value: value),
            "backend.memory_management": SimpleNamespace(
                LoadedModel=object, current_loaded_models=residents, bake_gguf_model=bake
            ),
            "backend.patcher.unet": SimpleNamespace(UnetPatcher=FixtureUnet),
            "backend.state_dict": SimpleNamespace(
                convert_quantization=lambda state, meta: (state, meta),
                load_state_dict=restore,
                try_filter_state_dict=lambda state, prefix: state,
            ),
            "backend.utils": SimpleNamespace(load_torch_file=load),
            "modules_forge.local_assets": SimpleNamespace(file_version=lambda filename: version),
        }
        self.original = original
        with patch.dict(sys.modules, dependencies):
            self.postprocess(SimpleNamespace())
        return original, model, weights, restore, load, bake

    def test_restore_without_any_resident_model(self):
        original, model, weights, restore, _, _ = self.run_restore([])
        restore.assert_called_once_with(model, weights, ignore_start="llm")
        self.assertIsNone(original.ORIGINAL_CHECKPOINT)

    def test_non_unet_resident_is_not_removed_or_unloaded(self):
        other = SimpleNamespace(model=object(), model_unload=Mock())
        residents = [other]
        _, _, _, restore, _, _ = self.run_restore(residents)
        self.assertEqual(residents, [other])
        other.model_unload.assert_not_called()
        restore.assert_called_once()

    def test_resident_unet_is_unloaded_before_restoration(self):
        other = SimpleNamespace(model=FixtureUnet(False), model_unload=Mock())
        unet = SimpleNamespace(model=FixtureUnet(), model_unload=Mock())
        residents = [other, unet]
        original, _, _, restore, _, _ = self.run_restore(residents)
        self.assertEqual(residents, [other])
        unet.model_unload.assert_called_once_with()
        other.model_unload.assert_not_called()
        restore.assert_called_once()
        self.assertIsNone(original.ORIGINAL_CHECKPOINT)

    def test_offloaded_gguf_is_restored_and_rebaked(self):
        original, _, _, restore, _, bake = self.run_restore([], checkpoint="original.GGUF")
        restore.assert_called_once()
        bake.assert_called_once()
        self.assertFalse(bake.call_args.args[0].gguf_baked)
        self.assertIsNone(original.ORIGINAL_CHECKPOINT)

    def test_failed_gguf_rebake_discards_restore_and_invalidates_sampler(self):
        with self.assertRaisesRegex(RuntimeError, "rebake"):
            self.run_restore([], checkpoint="original.gguf", bake_error=RuntimeError("rebake"))
        self.assertEqual(self.data.forge_hash, "")
        self.assertIs(self.cfg._refiner_checkpoint_changed, True)
        self.assertIsNone(self.original.ORIGINAL_CHECKPOINT)

    def test_no_refiner_switch_does_not_load_weights(self):
        _, _, _, restore, load, _ = self.run_restore([], checkpoint=None)
        restore.assert_not_called()
        load.assert_not_called()


class FixtureUnet:
    def __init__(self, matches=True):
        self.matches = matches

    def is_clone(self, unet):
        return self.matches


if __name__ == "__main__":
    unittest.main()
