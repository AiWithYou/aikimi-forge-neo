"""Exercise the txt2img Hires cache lifecycle without loading Forge models."""

from __future__ import annotations

import ast
import unittest
import weakref
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


class _Condition:
    pass


def load_txt2img(opts, model, params):
    # Keep the dataclasses and inheritance intact so __post_init__ and super().close() run.
    path = Path(__file__).resolve().parents[2] / "modules/processing.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"StableDiffusionProcessing", "StableDiffusionProcessingTxt2Img"}
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    scope = dict(
        __name__=__name__, dataclass=dataclass, field=field, opts=opts, shared=SimpleNamespace(sd_model=model),
        args=SimpleNamespace(dynamic_args=SimpleNamespace(last_extra_generation_params=params)),
    )
    exec(compile(tree, str(path), "exec"), scope)  # noqa: S102
    txt2img = scope["StableDiffusionProcessingTxt2Img"]
    txt2img.cached_params = lambda _self, prompt, *_: prompt
    return txt2img


class HiresConditioningCloseTests(unittest.TestCase):
    def setUp(self):
        self.opts = SimpleNamespace(persistent_cond_cache=False, CLIP_stop_at_last_layers=1)
        self.model = SimpleNamespace(extra_generation_params={}, set_clip_skip=Mock())
        self.params = {}
        self.txt2img = load_txt2img(self.opts, self.model, self.params)
        self.p = self.txt2img()
        self.encodes = []

    def encode(self, model, prompt, *_):
        self.encodes.append(prompt)
        self.params["Emphasis"] = prompt
        return _Condition()

    def condition(self, p, prompt):
        cache = p.cached_hr_uc if prompt == "negative" else p.cached_hr_c
        return p.get_conds_with_caching(self.encode, prompt, 8, [cache], {})

    def test_failed_capture_keeps_the_shared_hires_entry_reusable(self):
        other = copy(self.p)
        self.model.get_conditioning_cache_state = lambda prompt: [prompt]
        first = self.condition(self.p, "first")

        def fail_capture(prompt):
            self.params["TI"] = prompt
            raise RuntimeError("capture failed")

        self.model.get_conditioning_cache_state = fail_capture
        with self.assertRaisesRegex(RuntimeError, "capture failed"):
            self.condition(other, "second")
        self.assertEqual(self.p.cached_hr_c, ["first", first, {"Emphasis": "first"}, ["first"]])
        self.assertEqual(self.model.extra_generation_params, {"Emphasis": "first"})
        self.assertEqual(self.params, {})

        self.model.extra_generation_params.clear()
        self.model.restore_conditioning_cache_state = Mock()
        self.assertIs(self.condition(other, "first"), first)
        self.model.restore_conditioning_cache_state.assert_called_once_with("first", ["first"])
        self.assertEqual(self.model.extra_generation_params, {"Emphasis": "first"})
        self.assertEqual(self.encodes, ["first", "second"])

    def test_failed_encode_does_not_leak_metadata_into_the_next_condition(self):
        def fail_encode(*_args):
            self.params["TI"] = "partial"
            raise RuntimeError("encode failed")

        with self.assertRaisesRegex(RuntimeError, "encode failed"):
            self.p.get_conds_with_caching(fail_encode, "failed", 8, [self.p.cached_hr_c], {})
        self.assertEqual(self.params, {})
        self.condition(self.p, "next")
        self.assertEqual(self.model.extra_generation_params, {"Emphasis": "next"})

    def test_retained_processing_releases_both_conditions_and_resets_independent_slots(self):
        self.model.get_conditioning_cache_state = lambda prompt: [_Condition()] if prompt == "positive" else None
        self.p.hr_uc = self.condition(self.p, "negative")
        self.p.hr_c = self.condition(self.p, "positive")
        refs = [weakref.ref(value) for value in (self.p.hr_uc, self.p.hr_c, self.p.cached_hr_c[3][0])]
        self.p.close()
        self.assertTrue(all(ref() is None for ref in refs))
        slots = [self.p.cached_hr_uc, self.p.cached_hr_c, self.txt2img.cached_hr_uc, self.txt2img.cached_hr_c]
        self.assertEqual(slots, [[None, None, None]] * 4)
        self.assertEqual(len({id(slot) for slot in slots}), 4)

    def test_other_processing_can_still_use_the_shared_lists(self):
        other = self.txt2img()
        saved = self.p.cached_hr_uc, self.p.cached_hr_c
        results = [self.condition(self.p, prompt) for prompt in ("negative", "positive")]
        self.p.close()
        self.assertIs(other.cached_hr_uc, saved[0])
        self.assertIs(other.cached_hr_c, saved[1])
        self.assertEqual([self.condition(other, prompt) for prompt in ("negative", "positive")], results)
        self.assertEqual(len(self.encodes), 2)

    def test_next_processing_restores_metadata_and_krea_style_state_on_hit(self):
        self.p.close()
        p = self.txt2img()
        for prompt, state in (("negative", None), ("positive", [_Condition()])):
            with self.subTest(prompt=prompt):
                self.model.get_conditioning_cache_state = Mock(return_value=state)
                self.model.restore_conditioning_cache_state = Mock()
                first = self.condition(p, prompt)
                self.model.extra_generation_params.clear()
                self.assertIs(self.condition(p, prompt), first)
                self.assertEqual(self.model.extra_generation_params, {"Emphasis": prompt})
                self.model.restore_conditioning_cache_state.assert_called_once_with(prompt, state)
        self.assertEqual(len(self.encodes), 2)

    def test_next_processing_restores_metadata_without_model_hooks(self):
        self.p.close()
        p = self.txt2img()
        for prompt in ("negative", "positive"):
            with self.subTest(prompt=prompt):
                first = self.condition(p, prompt)
                self.model.extra_generation_params.clear()
                self.assertIs(self.condition(p, prompt), first)
                self.assertEqual(self.model.extra_generation_params, {"Emphasis": prompt})

    def test_reusing_closed_processing_reencodes_once_per_prompt(self):
        for _ in range(2):
            for prompt in ("negative", "positive"):
                first = self.condition(self.p, prompt)
                self.assertIs(self.condition(self.p, prompt), first)
            self.p.close()
        self.assertEqual(self.encodes, ["negative", "positive"] * 2)

    def test_persistent_cache_survives_close_for_existing_and_new_processing(self):
        self.opts.persistent_cond_cache = True
        self.p.hr_uc = self.condition(self.p, "negative")
        self.p.hr_c = self.condition(self.p, "positive")
        saved = self.p.cached_hr_uc, self.p.cached_hr_c
        self.p.close()
        self.assertIsNone(self.p.hr_uc)
        self.assertIsNone(self.p.hr_c)
        for p in (self.p, self.txt2img()):
            self.assertIs(p.cached_hr_uc, saved[0])
            self.assertIs(p.cached_hr_c, saved[1])
            self.assertIs(self.condition(p, "negative"), saved[0][1])
            self.assertIs(self.condition(p, "positive"), saved[1][1])
        self.assertEqual(len(self.encodes), 2)
