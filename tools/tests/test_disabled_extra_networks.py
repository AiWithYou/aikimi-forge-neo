"""Exercise API and script network switches through the CPU generation loop."""

import unittest
from contextlib import closing
from copy import copy
from unittest.mock import Mock, patch

import torch
from PIL import Image

from tools.tests import test_refiner_sampler as runtime
from tools.tests.test_refiner_sampler import processing


class DisabledExtraNetworkTests(unittest.TestCase):
    def setUp(self):
        fixture = runtime.RefinerSamplerTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.options = dict(fixture.options, refiner_checkpoint=None, refiner_switch_at=None, n_iter=1,
                            width=32, height=32, prompt="cat<lora:X:1>")
        self.enterContext(patch.dict(processing.opts.data, persistent_cond_cache=True, hires_fix_use_firstpass_conds=False))
        self.enterContext(patch.multiple(processing.StableDiffusionProcessing, cached_c=[None] * 3, cached_uc=[None] * 3))
        self.enterContext(patch.multiple(processing.StableDiffusionProcessingTxt2Img, cached_hr_c=[None] * 3, cached_hr_uc=[None] * 3))
        self.network = Mock(spec=["activate", "deactivate"])
        self.enterContext(patch.dict(processing.extra_networks.extra_network_registry, {"lora": self.network}, clear=True))
        processing.manage_model_and_prompt_cache(fixture.p)
        self.model = fixture.p.sd_model
        self.saved = self.model.forge_objects_original.shallow_copy()
        self.saved.unet = copy(self.saved.unet)
        self.saved.clip = 1
        self.model.forge_objects_after_applying_lora = self.saved
        self.model.current_lora_hash = "X"
        self.encoded, self.samples = [], []
        self.model.get_learned_conditioning = self.encode

    def encode(self, prompts):
        value = self.model.forge_objects.clip or 0
        self.encoded.append(value)
        return torch.full((len(prompts), 1, 1), float(value))

    def sample(self, p, c, uc, **kwargs):
        self.samples.append((p.sd_model.forge_objects.unet is self.saved.unet,
                             c.batch[0][0].schedules[0].cond.item(), uc[0][0].cond.item()))

    def request(self, mode="hr", disabled=True, **kwargs):
        options = dict(self.options, disable_extra_networks=disabled, **kwargs)
        if mode == "img":
            p = processing.StableDiffusionProcessingImg2Img(**options, init_images=[Image.new("RGB", (32, 32))])
        else:
            p = processing.StableDiffusionProcessingTxt2Img(**options, enable_hr=mode == "hr", hr_cfg=2)
        p.is_api = True
        p.scripts = processing.scripts.ScriptRunner()
        p.scripts.process_before_every_sampling = self.sample
        return p

    @staticmethod
    def generate(p):
        from modules.api.api import _run_api_processing

        with closing(p):
            return _run_api_processing(p, p.scripts, None, [0])

    def test_disabled_request_uses_originals_without_displacing_shared_conditions(self):
        for mode, passes in (("txt", 1), ("img", 1), ("hr", 2)):
            with self.subTest(mode=mode):
                self.generate(self.request(mode, disabled=False))
                self.samples.clear()
                self.network.activate.reset_mock()
                self.generate(self.request(mode))
                self.network.activate.assert_not_called()
                self.assertEqual(self.samples, [(False, 0, 0)] * passes)
                self.assertIs(self.model.forge_objects_after_applying_lora, self.saved)
                self.encoded.clear()
                self.generate(self.request(mode, disabled=False))
                self.assertEqual(self.encoded, [])
                self.assertEqual(self.samples[passes:], [(True, 1, 1)] * passes)

    def test_script_disable_keeps_its_own_patches_and_refreshes_each_batch(self):
        p = self.request(disabled=False, n_iter=3)
        p.scripts.setup_scripts = lambda p, **kw: setattr(p, "disable_extra_networks", True)

        def before_batch(p, **kw):
            if p.iteration == 2:
                p.disable_extra_networks = False
            self.saved.clip = (2, 3, 1)[p.iteration]

        p.scripts.before_process_batch = before_batch
        self.generate(p)
        self.assertEqual(self.samples, [(True, value, value) for value in (2, 3, 1) for _ in range(2)])

    def test_api_switch_after_parsing_uses_the_same_weights_for_encoding_and_sampling(self):
        p = self.request("txt", n_iter=3)

        def change(p, **kw):
            p.disable_extra_networks = p.iteration != 1
            p.prompts = [str(p.iteration)]

        p.scripts.process_batch = change
        self.generate(p)
        self.assertEqual(self.samples, [(False, 0, 0), (True, 1, 1), (False, 0, 0)])

    def test_script_can_disable_further_activation_during_hires_precomputation(self):
        p = self.request(disabled=False, hr_prompt="dog<lora:Y:1>")
        second = self.saved.shallow_copy()
        second.unet, second.clip = copy(self.saved.unet), 2

        def activate(p, items):
            name = items[0].positional[0]
            state = second if name == "Y" else self.saved
            self.model.forge_objects.unet, self.model.forge_objects.clip = state.unet, state.clip
            self.model.forge_objects_after_applying_lora = state
            self.model.current_lora_hash = name
            self.model._applied_lora_targets = [name]

        def after_activation(p, **kw):
            if self.network.activate.call_count == 2:
                p.disable_extra_networks = True

        self.network.activate.side_effect = activate
        p.scripts.after_extra_networks_activate = after_activation
        self.generate(p)
        self.assertEqual(self.network.activate.call_count, 2)
        self.assertEqual(self.samples, [(True, 1, 1)] * 2)
        self.assertIs(self.model.forge_objects_after_applying_lora, self.saved)
        self.assertEqual(self.model.current_lora_hash, "X")
        self.assertEqual(self.model._applied_lora_targets, ["X"])

    def test_hires_activation_switch_preserves_the_script_patch(self):
        p = self.request(disabled=False)
        patch = self.saved.shallow_copy()
        patch.unet, patch.clip = copy(self.saved.unet), 3

        def after_activation(p, **kw):
            if self.network.activate.call_count == 2:
                self.model.forge_objects_after_applying_lora = patch
                p.disable_extra_networks = True

        p.scripts.after_extra_networks_activate = after_activation
        self.generate(p)
        self.assertEqual(self.samples, [(False, 3, 3)] * 2)
        self.assertIs(self.model.forge_objects_after_applying_lora, patch)

    def test_api_reenabled_then_disabled_by_hires_activation(self):
        for activation in (2, 4):
            with self.subTest(activation=activation):
                self.samples.clear()
                self.network.activate.reset_mock()
                p = self.request()
                p.scripts.setup_scripts = lambda p, **kw: setattr(p, "disable_extra_networks", False)

                def after_activation(p, activation=activation, **kw):
                    if self.network.activate.call_count == activation:
                        p.disable_extra_networks = True

                p.scripts.after_extra_networks_activate = after_activation
                p.scripts.before_hr = lambda p: setattr(p, "disable_extra_networks", False)
                self.generate(p)
                self.assertEqual(self.network.activate.call_count, activation)
                first = (False, 0, 0) if activation == 2 else (True, 1, 1)
                self.assertEqual(self.samples, [first, (False, 0, 0)])

    def test_before_hr_switch_does_not_mix_a_previous_lora_with_prepared_conditions(self):
        for initial in (True, False):
            with self.subTest(disabled=initial):
                self.samples.clear()
                p = self.request(disabled=initial, prompt="cat")
                p.scripts.before_hr = lambda p, initial=initial: setattr(p, "disable_extra_networks", not initial)
                self.generate(p)
                value = int(not initial)
                self.assertEqual(self.samples, [(not initial, value, value)] * 2)

    def test_reenabled_hires_does_not_use_disabled_precomputed_conditions(self):
        p = self.request()

        def sample(p, **kw):
            self.sample(p, **kw)
            p.disable_extra_networks = False

        p.scripts.process_before_every_sampling = sample
        self.generate(p)
        self.assertEqual(self.samples, [(False, 0, 0), (True, 1, 1)])

    def test_nested_failure_restores_only_unchanged_parent(self):
        def nested(p, **kwargs):
            parent = self.model.forge_objects
            for changed in (False, True):
                child = self.request("txt")

                def fail(p, changed=changed, **kw):
                    if changed:
                        self.saved.clip = 2
                    raise RuntimeError("sampling failed")

                child.scripts.process_before_every_sampling = fail
                with self.assertRaisesRegex(RuntimeError, "sampling failed"):
                    self.generate(child)
                self.assertEqual(self.model.forge_objects is parent, not changed)

        outer = self.request("txt", disabled=False)
        outer.scripts.process_before_every_sampling = nested
        self.generate(outer)
