"""Check applied LoRA revisions through both txt2img conditioning passes on CPU."""

import unittest
from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import Mock

from modules.extra_networks import parse_prompts
from tools.tests.test_runtime_efficiency import load_definitions


class LoraConditioningCacheTests(unittest.TestCase):
    def setUp(self):
        self.opts = Mock(CLIP_stop_at_last_layers=1, hires_fix_use_firstpass_conds=False, forge_additional_modules=["TE"])
        self.data = SimpleNamespace(forge_loading_parameters={}, forge_hash="base")
        self.metadata = {}
        self.model = SimpleNamespace(current_lora_hash="A1", extra_generation_params={}, set_clip_skip=Mock())
        self.versions = {"A": "A1", "B": "B1"}
        self.networks = SimpleNamespace(activate=self.activate)
        self.encode = Mock(side_effect=lambda model, prompts, *_: (prompts[0], model.current_lora_hash))
        parser = load_definitions("modules/prompt_parser.py", {"SdConditioning"}, {})
        scope = load_definitions("modules/processing.py", {"StableDiffusionProcessing", "StableDiffusionProcessingTxt2Img"}, {
            "__name__": __name__, "dataclass": dataclass, "field": field, "logger": Mock(),
            "shared": SimpleNamespace(sd_model=self.model, opts=self.opts), "opts": self.opts,
            "sd_models": SimpleNamespace(model_data=self.data),
            "args": SimpleNamespace(dynamic_args=SimpleNamespace(last_extra_generation_params=self.metadata)),
            "sd_samplers": SimpleNamespace(find_sampler_config=lambda _: None),
            "devices": SimpleNamespace(autocast=nullcontext),
            "extra_networks": self.networks,
            "prompt_parser": SimpleNamespace(
                SdConditioning=parser["SdConditioning"], get_learned_conditioning=self.encode,
                get_multicond_learned_conditioning=self.encode,
            ),
            "uses_prompt_only_conditioning_cache": lambda _: False, "StableDiffusionProcessingImg2Img": type(None),
        })
        self.p = scope["StableDiffusionProcessingTxt2Img"](enable_hr=True, hr_cfg=7)
        self.p.prompts, self.p.extra_network_data = parse_prompts(["base<lora:A:1>"])
        self.p.hr_prompts, self.p.hr_extra_network_data = parse_prompts(["hires<lora:B:1>"])
        self.p.negative_prompts = self.p.hr_negative_prompts = ["negative"]

    def activate(self, p, data):
        self.model.current_lora_hash = self.versions[data["lora"][0].items[0]]

    def hires(self):
        self.p._prepare_hr_pass_conds()
        return self.p.hr_c, self.p.hr_uc

    def test_same_tags_refresh_only_the_changed_pass_across_batches(self):
        for base, hires, encodes in [("A1", "B1", 4), ("A2", "B1", 6), ("A2", "B2", 8), ("A2", "B2", 8)]:
            with self.subTest(base=base, hires=hires):
                self.versions.update(A=base, B=hires)
                self.activate(self.p, self.p.extra_network_data)
                self.p.setup_conds()
                self.assertEqual(self.p.get_conds(), (("base", base), ("negative", base)))
                self.assertEqual(self.hires(), (("hires", hires), ("negative", hires)))
                self.assertEqual(self.encode.call_count, encodes)

    def test_first_pass_uses_the_restored_lora_after_precomputation(self):
        self.p.hr_extra_network_data = self.p.extra_network_data
        self.p.setup_conds()
        for initial, restored in [("no LoRA", "A1"), ("A1", "A2"), ("A2", "no LoRA")]:
            with self.subTest(initial=initial, restored=restored):
                self.model.current_lora_hash = initial
                self.versions["A"] = restored
                self.p.setup_conds()
                self.assertEqual(self.p.get_conds(), (("base", restored), ("negative", restored)))
                self.assertEqual(self.hires(), (("hires", restored), ("negative", restored)))

    def test_failed_activations_can_have_different_fallbacks(self):
        # A success between two failed loads can change the fallback weights.
        self.encode.side_effect = lambda model, prompts, *_: (prompts[0], model.clip)
        self.model.current_lora_hash, self.model.clip = None, "previous"
        self.versions["A"] = None

        def apply(p, data):
            self.activate(p, data)
            self.model.clip = self.model.current_lora_hash or "original"

        self.networks.activate = apply
        self.p.setup_conds()
        self.assertEqual(self.p.get_conds(), (("base", "original"), ("negative", "original")))

        self.p.hr_c = None
        self.p.calculate_hr_conds()
        self.model.clip = "replacement"
        self.p.calculate_hr_conds()
        self.assertEqual((self.p.hr_c, self.p.hr_uc), (("hires", "replacement"), ("negative", "replacement")))

    def test_hires_recovers_from_skipped_lora_during_precomputation(self):
        self.versions["B"] = "no LoRA"
        self.p.setup_conds()
        self.assertEqual(self.p.hr_c, ("hires", "no LoRA"))
        self.versions["B"] = "B1"
        self.assertEqual(self.hires(), (("hires", "B1"), ("negative", "B1")))
        self.assertEqual(self.encode.call_count, 6)

    def test_replacement_after_precomputation_with_cfg_one(self):
        self.p.hr_cfg = 1
        self.p.setup_conds()
        self.versions["B"] = "B2"
        self.assertEqual(self.hires(), (("hires", "B2"), None))
        self.assertEqual(self.encode.call_count, 4)

    def test_hires_keeps_first_pass_networks_when_requested(self):
        self.opts.hires_fix_use_firstpass_conds = True
        self.p.setup_conds()
        self.assertEqual(self.hires(), (("hires", "A1"), ("negative", "A1")))
        self.assertEqual(self.encode.call_count, 4)

    def test_module_switch_encodes_after_reload_and_samples_with_hires_lora(self):
        def encode(model, prompts, *_):
            self.metadata["TI" if prompts.is_negative_prompt else "Emphasis"] = self.data.forge_hash
            return prompts[0], self.data.forge_hash, model.current_lora_hash

        self.encode.side_effect = encode
        for firstpass, modules, lora in [(False, ["other TE"], "B1"), (True, [], "A1")]:
            with self.subTest(firstpass=firstpass):
                self.opts.hires_fix_use_firstpass_conds = firstpass
                self.p.hr_loading_modules = modules
                self.data.forge_hash = "base"
                self.activate(self.p, self.p.extra_network_data)
                self.p.setup_conds()
                self.assertIsNone(self.p.hr_c)
                self.assertIsNone(self.p.hr_uc)

                self.data.forge_hash = "switched"
                self.model.current_lora_hash = "no LoRA"
                self.model.extra_generation_params.clear()
                self.p.extra_generation_params.clear()
                self.assertEqual(self.hires(), (("hires", "switched", lora), ("negative", "switched", lora)))
                self.assertEqual(self.model.current_lora_hash, "B1")
                self.assertEqual(self.p.extra_generation_params, {"TI": "switched", "Emphasis": "switched"})

    def test_firstpass_network_data_keys_precomputed_conditions_even_with_the_same_hash(self):
        self.opts.hires_fix_use_firstpass_conds = True
        self.p.hr_loading_modules = ["TE"]
        self.versions["alias"] = "A1"
        for name, count in [("A", 4), ("alias", 8), ("alias", 8)]:
            self.p.prompts, self.p.extra_network_data = parse_prompts([f"base<lora:{name}:1>"])
            self.activate(self.p, self.p.extra_network_data)
            self.p.setup_conds()
            self.assertEqual(self.p.hr_c, ("hires", "A1"))
            self.assertEqual(self.encode.call_count, count)

    def test_module_switch_never_activates_disabled_networks(self):
        self.p.hr_loading_modules = []
        self.p.disable_extra_networks = True
        self.networks.activate = Mock()
        for firstpass in (False, True):
            self.opts.hires_fix_use_firstpass_conds = firstpass
            self.p.setup_conds()
            self.hires()
        self.networks.activate.assert_not_called()

    def test_quickbutton_does_not_reencode_the_unused_first_pass(self):
        self.p.firstpass_image = object()
        self.versions["A"] = "A2"
        self.p.setup_conds()
        self.assertEqual(self.model.current_lora_hash, "A2")
        self.assertEqual(self.hires(), (("hires", "B1"), ("negative", "B1")))
        self.assertEqual(self.encode.call_count, 4)

    def test_no_reactivation_keeps_precomputed_conditions(self):
        self.p.disable_extra_networks = True
        self.p.setup_conds()
        prepared = self.p.hr_c, self.p.hr_uc
        self.assertEqual(self.hires(), prepared)
        self.assertEqual(self.encode.call_count, 4)
