"""Exercise both Refiner paths and the real conditioning cache without loading weights."""

import re
import sys
import unittest
import weakref
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import Mock, patch

from modules.extra_networks import ExtraNetworkParams, parse_prompts
from modules_forge.krea2_highres import uses_prompt_only_conditioning_cache
from tools.tests.test_refiner_restore import FAST_REFINER
from tools.tests.test_runtime_efficiency import load_definitions


class FixtureModel(SimpleNamespace):
    """A weak-referenceable model for the in-place switch."""


class RefinerLoraCacheTests(unittest.TestCase):
    def setUp(self):
        self.opts = Mock(
            CLIP_stop_at_last_layers=1, persistent_cond_cache=True,
            refiner_use_steps=False, refiner_lora_replacement="high_noise=low_noise",
        )
        model = FixtureModel(
            sd_checkpoint_info=SimpleNamespace(filename="base"), forge_objects=Mock(),
            extra_generation_params={}, set_clip_skip=Mock(), current_lora_hash=str([]), loaded_checkpoint=(None, (1, 2, 3, 4)),
        )
        self.data = SimpleNamespace(opts=self.opts, sd_model=model, forge_loading_parameters={})
        self.activate = Mock(side_effect=lambda p, data: self.assertIs(p.extra_network_data, data))
        self.encode = Mock(side_effect=lambda model, prompts, *_: (prompts[0], self.names()))
        parser = load_definitions("modules/prompt_parser.py", {"SdConditioning"}, {})
        dynamic_args = SimpleNamespace(last_extra_generation_params={})
        self.scope = dict(
            __name__=__name__, dataclass=dataclass, field=field, re=re, lru_cache=lru_cache,
            opts=self.opts, shared=self.data, dynamic_args=dynamic_args, args=SimpleNamespace(dynamic_args=dynamic_args),
            sd_models=SimpleNamespace(
                model_data=self.data, forge_model_reload=self.load_refiner,
            ),
            extra_networks=SimpleNamespace(
                parse_prompts=parse_prompts, ExtraNetworkParams=ExtraNetworkParams, activate=self.activate,
            ),
            prompt_parser=SimpleNamespace(
                SdConditioning=parser["SdConditioning"], get_learned_conditioning=self.encode,
                get_multicond_learned_conditioning=self.encode,
            ),
            uses_prompt_only_conditioning_cache=uses_prompt_only_conditioning_cache,
            StableDiffusionProcessingImg2Img=type(None),
            sd_samplers=SimpleNamespace(find_sampler_config=lambda _: None),
            main_entry=Mock(), sampling_prepare=Mock(), sampling_cleanup=Mock(), weakref=weakref,
        )
        load_definitions("modules/processing.py", {"StableDiffusionProcessing"}, self.scope)
        load_definitions("modules/sd_samplers_common.py", {
            *FAST_REFINER, "_parse_replacements", "apply_lora_for_refiner", "_activate_refiner_extra_networks", "apply_refiner",
        }, self.scope)

    def load_refiner(self, *, selection):
        self.assertIs(selection, self.p.refiner_selection)
        self.data.forge_hash = "refiner"
        return SimpleNamespace(sd_checkpoint_info=selection.current()), True

    def names(self):
        return tuple(lora.items[0] for lora in self.p.extra_network_data.get("lora", []))

    def start(self, tags="<lora:high_noise:0.7>"):
        # Each generation starts on the base model with the previous condition slots.
        if hasattr(self, "p"):
            self.p.close()
        self.data.forge_hash = "base"
        self.scope["ORIGINAL_CHECKPOINT"] = None
        self.p = self.scope["StableDiffusionProcessing"](steps=20, refiner_switch_at=0.5)
        target = self.p.refiner_checkpoint_info = SimpleNamespace(filename="refiner", infotext_title=lambda: "refiner")
        self.p.refiner_selection = SimpleNamespace(
            current=lambda: target, is_loaded=lambda model: False, verify_file=lambda info: self.assertIs(info, target),
            verify_switch=Mock(),
        )
        self.p.prompts, self.p.negative_prompts = ["positive" + tags], ["negative"]
        self.p.parse_extra_network_prompts()
        self.p.setup_conds()
        return self.p.extra_network_data

    def switch(self, fast):
        self.opts.refiner_fast_sd = fast
        dependencies = {
            "huggingface_guess": Mock(),
            "backend.loader": Mock(),
            "backend.memory_management": SimpleNamespace(LoadedModel=object, current_loaded_models=[Mock()]),
            "backend.patcher.unet": SimpleNamespace(UnetPatcher=Mock),
            "backend.state_dict": Mock(convert_quantization=lambda state, meta: (state, meta)),
            "backend.utils": Mock(load_torch_file=Mock(return_value=({}, {}))),
        }
        with patch.dict(sys.modules, dependencies):
            self.assertTrue(self.scope["apply_refiner"](Mock(p=self.p, model_wrap=None), None, 0.25))

    def test_fast_switch_rejects_a_stale_hash_before_unloading(self):
        self.start()
        self.p.refiner_selection.verify_switch.side_effect = ValueError("changed before unloading")
        with self.assertRaisesRegex(ValueError, "before unloading"):
            self.switch(fast=True)
        self.assertIsNone(self.scope["ORIGINAL_CHECKPOINT"])
        self.assertEqual(self.data.forge_hash, "base")
        self.activate.assert_not_called()

    def test_fast_switch_invalidates_written_weights_if_the_source_changed_during_copy(self):
        self.start()
        self.p.refiner_selection.verify_file = Mock(side_effect=[None, None, ValueError("changed during copy")])
        with self.assertRaisesRegex(ValueError, "during copy"):
            self.switch(fast=True)
        self.assertIsNone(self.scope["ORIGINAL_CHECKPOINT"])
        self.assertEqual(self.data.forge_hash, "")
        self.activate.assert_not_called()

    def test_fast_switch_rejects_a_replaced_diffusion_model_before_copy(self):
        self.start()

        def replace_target(info):
            self.data.sd_model.forge_objects.unet.model.diffusion_model = Mock()

        self.p.refiner_selection.verify_file = replace_target
        with self.assertRaisesRegex(ValueError, "model changed"):
            self.switch(fast=True)
        self.assertIsNone(self.scope["ORIGINAL_CHECKPOINT"])
        self.activate.assert_not_called()

    def test_repeated_fast_switches_reuse_both_base_conditions(self):
        for _ in range(4):
            self.start()
            self.switch(fast=True)
        self.assertEqual(self.encode.call_count, 2)

    def test_refiner_name_as_next_input_recomputes_both_conditions(self):
        self.start()
        self.switch(fast=True)
        self.start("<lora:low_noise:0.7>")
        self.assertEqual(self.p.get_conds(), (("positive", ("low_noise",)), ("negative", ("low_noise",))))
        self.assertEqual(self.encode.call_count, 4)

    def test_both_paths_preserve_base_keys_and_activate_ordered_replacements(self):
        self.opts.refiner_lora_replacement += "\n-drop\nadded+0.2"
        for fast in (True, False):
            with self.subTest(fast=fast):
                data = self.start("<lora:high_noise:0.7:unet=0.4><lora:drop:1><other:x>")
                original = data["lora"][0]
                keys = self.p.cached_c[0], self.p.cached_uc[0]
                self.activate.reset_mock()
                self.switch(fast)
                updated = self.p.extra_network_data
                self.activate.assert_called_once_with(self.p, updated)
                self.assertIsNot(updated, data)
                self.assertIsInstance(updated, defaultdict)
                self.assertIs(updated.default_factory, list)
                self.assertEqual(list(updated), ["other", "lora"])
                self.assertIs(updated["other"], data["other"])
                first, added = updated["lora"]
                self.assertEqual(first.positional, ["low_noise", "0.7"])
                self.assertEqual(first.named, {"unet": "0.4"})
                self.assertEqual(added.items, ["added", 0.2])
                self.assertIsNot(first.items, original.items)
                self.assertEqual(original.items, ["high_noise", "0.7", "unet=0.4"])
                for key in keys:
                    self.assertEqual([lora.items[0] for lora in key[3]["lora"]], ["high_noise", "drop"])
                if not fast:
                    self.assertEqual(self.p.c[1], ("low_noise", "added"))
                    self.assertEqual(self.p.uc[1], ("low_noise", "added"))

    def test_failed_normal_activation_keeps_base_conditions_valid(self):
        self.start()
        self.activate.side_effect = RuntimeError("activation failed")
        with self.assertRaisesRegex(RuntimeError, "activation failed"):
            self.switch(fast=False)
        self.start()
        self.assertEqual(self.encode.call_count, 2)

    def test_absent_lora_and_disabled_networks(self):
        self.opts.refiner_lora_replacement = "added+0.2"
        for fast in (True, False):
            with self.subTest(fast=fast):
                data = self.start("<other:x>")
                self.switch(fast)
                self.assertEqual(self.p.extra_network_data.get("lora"), [])
                self.assertNotIn("lora", data)
                self.activate.reset_mock()
                data = self.start()
                self.p.disable_extra_networks = True
                self.switch(fast)
                self.activate.assert_not_called()
                self.assertIs(self.p.extra_network_data, data)
