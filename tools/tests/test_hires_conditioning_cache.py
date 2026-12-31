"""Exercise the Hires conditioning caches across real reload keys on CPU."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from modules_forge import local_assets

ROOT = Path(__file__).resolve().parents[2]


def _extract(filename, names, **scope):
    path = ROOT / "modules" / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    exec(compile(ast.Module(nodes, []), str(path), "exec"), scope)  # noqa: S102 - selected repository functions
    return {name: scope[name] for name in names}


class HiresConditioningCacheTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(local_assets, "HASH_CACHE", self.root / "hashes.json"))
        for name in ("A", "B", "C"):
            (self.root / name).write_bytes(name.encode())
        self.data = SimpleNamespace(forge_hash="")
        self.reload = _extract(
            "sd_models.py",
            {"loading_file_identity", "forge_model_reload"},
            model_data=self.data,
            dynamic_args=SimpleNamespace(),
            select_checkpoint=lambda: self.data.forge_loading_parameters["checkpoint_info"],
            torch=SimpleNamespace(inference_mode=lambda: lambda fn: fn),
            _forge_model_reload=self.load_model,
        )["forge_model_reload"]

        self.encode = Mock(side_effect=lambda model, prompts, *_: (model.tag, prompts[0]))
        methods = _extract(
            "processing.py",
            {"cached_params", "get_conds_with_caching", "calculate_hr_conds"},
            shared=self.data,
            sd_models=SimpleNamespace(model_data=self.data),
            args=SimpleNamespace(dynamic_args=SimpleNamespace(last_extra_generation_params={})),
            opts=Mock(CLIP_stop_at_last_layers=1),
            sd_samplers=SimpleNamespace(find_sampler_config=lambda _: None),
            prompt_parser=SimpleNamespace(
                SdConditioning=_extract("prompt_parser.py", {"SdConditioning"})["SdConditioning"],
                get_learned_conditioning=self.encode,
                get_multicond_learned_conditioning=self.encode,
            ),
            uses_prompt_only_conditioning_cache=lambda _: False,
            StableDiffusionProcessingImg2Img=type(None),
        )
        self.p = type("Processing", (SimpleNamespace,), methods)(
            hr_prompts=["positive"], hr_negative_prompts=["negative"], hr_extra_network_data={},
            hr_upscale_to_x=1024, hr_upscale_to_y=1024, width=512, height=512,
            firstpass_steps=20, hr_second_pass_steps=10, hr_sampler_name="test", hr_cfg=7,
            distilled_cfg_scale=3, hr_distilled_cfg=3,
            cached_c=[None] * 3, cached_uc=[None] * 3, cached_hr_c=[None] * 3, cached_hr_uc=[None] * 3,
        )

    def load_model(self, key, parameters, selection):
        path = parameters["checkpoint_info"].filename
        self.data.sd_model = SimpleNamespace(tag=path.read_bytes(), extra_generation_params={}, set_clip_skip=Mock())
        self.data.forge_hash = key
        return self.data.sd_model, True

    def parameters(self, name):
        return dict(
            checkpoint_info=SimpleNamespace(filename=self.root / name), additional_modules=[], unet_storage_dtype=None
        )

    def generate(self, first, hires):
        self.data.forge_loading_parameters = self.parameters(first)
        self.reload()
        # Use the second model without modifying the configured first-pass settings.
        params = self.parameters(hires)
        selection = SimpleNamespace(
            current=lambda: params["checkpoint_info"], verify_file=lambda info: self.assertIs(info, params["checkpoint_info"])
        )
        entry = SimpleNamespace(model_loading_parameters=lambda info, modules: dict(params, checkpoint_info=info))
        with patch.dict("sys.modules", {"modules_forge.main_entry": entry}):
            self.reload(selection=selection)
        self.assertEqual(self.data.forge_loading_parameters["checkpoint_info"].filename, self.root / first)
        return self.conditions()

    def conditions(self):
        self.p.hr_c = self.p.hr_uc = None
        self.p.calculate_hr_conds()
        return self.p.hr_c, self.p.hr_uc

    def test_switching_hires_checkpoint_recomputes_both_conditions(self):
        self.assertEqual(self.generate("A", "B"), ((b"B", "positive"), (b"B", "negative")))
        self.assertEqual(self.generate("A", "C"), ((b"C", "positive"), (b"C", "negative")))
        self.assertEqual(self.encode.call_count, 4)

    def test_repeating_the_same_pair_reuses_both_conditions(self):
        first = self.generate("A", "B")
        self.assertEqual(self.generate("A", "B"), first)
        self.assertEqual(self.encode.call_count, 2)

    def test_identical_files_at_different_paths_still_have_distinct_load_keys(self):
        (self.root / "C").write_bytes((self.root / "B").read_bytes())
        first = self.generate("A", "B")
        key = self.data.forge_hash
        self.assertEqual(self.generate("A", "C"), first)
        self.assertNotEqual(self.data.forge_hash, key)
        self.assertEqual(self.encode.call_count, 4)

    def test_replacing_the_hires_file_at_the_same_path_invalidates_both_conditions(self):
        self.generate("A", "B")
        key = self.data.forge_hash
        (self.root / "B").write_bytes(b"updated")
        result = self.generate("A", "B")
        self.assertNotEqual(self.data.forge_hash, key)
        self.assertEqual(result, ((b"updated", "positive"), (b"updated", "negative")))
        self.assertEqual(self.encode.call_count, 4)

    def test_same_loaded_model_keeps_different_first_pass_settings_separate(self):
        # Simulate conditioning that also depends on first-pass state.
        self.encode.side_effect = lambda _, prompts, *_args: (
            self.data.forge_loading_parameters["checkpoint_info"].filename.name, prompts[0]
        )
        self.assertEqual(self.generate("A", "B"), (("A", "positive"), ("A", "negative")))
        key = self.data.forge_hash
        second = self.generate("C", "B")
        self.assertEqual(self.data.forge_hash, key)
        self.assertEqual(second, (("C", "positive"), ("C", "negative")))
        self.assertEqual(self.encode.call_count, 4)

    def test_missing_and_empty_load_keys_reuse_the_same_configuration(self):
        self.generate("A", "B")
        del self.data.forge_hash
        first = self.conditions()
        self.encode.reset_mock()
        for key in (None, ""):
            self.data.forge_hash = key
            self.assertEqual(self.conditions(), first)
        self.encode.assert_not_called()
