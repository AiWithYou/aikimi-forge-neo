"""Exercise prompt parsing and LoRA activation without loading a model."""

import os
import re
import sys
import unittest
from dataclasses import dataclass, field
from functools import lru_cache
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

import modules
from modules import errors, extra_networks
from tools.tests import test_runtime_efficiency as runtime_tests
from tools.tests.test_runtime_efficiency import ROOT, load_definitions


class DefaultLoraTests(unittest.TestCase):
    def setUp(self):
        self.opts = SimpleNamespace(
            sd_lora="A", extra_networks_default_multiplier=1.0, lora_add_hashes_to_infotext=False,
            enable_prompt_comments=True, save_prompt_comments=True,
        )
        styles = SimpleNamespace(
            apply_styles_to_prompt=lambda text, _: text, apply_negative_styles_to_prompt=lambda text, _: text,
        )
        shared = Mock(opts=self.opts, prompt_styles=styles)
        entries = {name: SimpleNamespace(filename=f"{name}.safetensors") for name in ("A", "B")}
        self.networks = SimpleNamespace(
            available_networks=entries,
            available_network_aliases={**entries, "alias": SimpleNamespace(filename="./A.safetensors")},
            forbidden_network_aliases=set(), load_networks=Mock(return_value={}),
        )
        with patch.multiple(modules, scripts=SimpleNamespace(Script=object), shared=shared, create=True):
            self.comments = SimpleNamespace(**run_path(str(ROOT / "modules/processing_scripts/comments.py")))
        self.enterContext(patch.dict(sys.modules, {"modules.processing_scripts.comments": self.comments}))
        scope = dict(
            __name__=__name__, dataclass=dataclass, field=field, re=re, os=os, lru_cache=lru_cache,
            errors=errors, extra_networks=extra_networks, networks=self.networks, shared=shared, opts=self.opts,
        )
        load_definitions("extensions-builtin/sd_forge_lora/extra_networks_lora.py", {"ExtraNetworkLora"}, scope)
        self.enterContext(patch.dict(extra_networks.extra_network_registry, {"lora": scope["ExtraNetworkLora"]()}, clear=True))
        load_definitions("modules/processing.py", {"StableDiffusionProcessing", "StableDiffusionProcessingTxt2Img"}, scope)
        self.processing = scope["StableDiffusionProcessingTxt2Img"]
        self.scope = scope

    def parse(self, p, iteration=0, prompts=None):
        p.iteration = iteration
        p.prompts = p.all_prompts[iteration * p.batch_size : (iteration + 1) * p.batch_size] if prompts is None else prompts
        p.parse_extra_network_prompts()

    def test_reactivation_does_not_change_other_batches_or_override_zero(self):
        self.opts.extra_networks_default_multiplier = 0.75
        p = self.processing(prompt=["cat", "dog<lora:A:0>", "fox"], n_iter=3, enable_hr=True)
        p.setup_prompts()
        for i, expected in enumerate(["cat<lora:A:0.75>", "dog<lora:A:0>", "fox<lora:A:0.75>"]):
            self.parse(p, i)
            for data in (p.extra_network_data, p.hr_extra_network_data, p.extra_network_data, p.hr_extra_network_data):
                extra_networks.activate(p, data)
                weight = 0.0 if i == 1 else 0.75
                self.networks.load_networks.assert_called_with(["A"], [weight], [weight], on_restore=ANY)
            self.assertEqual(p.all_prompts[i], expected)
            self.assertEqual(p.all_hr_prompts[i], expected)
            self.assertEqual(p.all_prompts[i + 1 :], p.prompt[i + 1 :])
            self.assertEqual(p.main_prompt, "cat<lora:A:0.75>")

    def test_repeated_read_errors_keep_restored_weights_but_unknown_names_clear_them(self):
        from modules_forge import local_assets

        fixture = runtime_tests.LoraTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.ns.update(update_available_networks_by_names=Mock(), list_available_networks=Mock())
        self.opts.sd_lora = "a"
        self.networks.available_networks = fixture.ns["available_networks"]
        self.networks.load_networks = Mock(wraps=fixture.ns["load_networks"])
        applied = object(), object()
        fixture.patcher.side_effect = lambda *_args, **_kwargs: applied
        model = fixture.model
        original = model.forge_objects_original
        p = self.processing(prompt="cat", enable_hr=True)
        p.setup_prompts()
        self.parse(p)
        extra_networks.activate(p, p.extra_network_data)

        locked = PermissionError("locked")
        with patch.object(errors, "display") as report:
            with patch.object(local_assets, "file_version", side_effect=locked):
                for data in (p.extra_network_data, p.hr_extra_network_data):
                    model.forge_objects = original.shallow_copy()
                    extra_networks.activate(p, data)
                    for objects in (model.forge_objects, model.forge_objects_after_applying_lora):
                        self.assertEqual((objects.unet, objects.clip), applied)
                    self.assertIsNone(model.current_lora_hash)
                    self.assertIs(report.call_args.args[0], locked)
            self.assertEqual(report.call_count, 2)
            _, unknown = extra_networks.parse_prompt("<lora:missing:1>")
            extra_networks.activate(p, unknown)
            self.assertIsInstance(report.call_args.args[0], ValueError)
            self.assertEqual(self.networks.load_networks.call_args.args[0], [])
            for objects in (model.forge_objects, model.forge_objects_after_applying_lora):
                self.assertEqual((objects.unet, objects.clip), (original.unet, original.clip))

    def test_per_row_storage_and_independent_first_row_conditions_including_partial_batch(self):
        p = self.processing(
            prompt=["cat", "dog<lora:A:0>", "fox<lora:A:0.25>"], batch_size=2, n_iter=2, enable_hr=True,
            hr_prompt=["hi<lora:A:te=0.4:unet=0>", "lo", "last"],
        )
        p.setup_prompts()
        self.parse(p)
        self.assertEqual(p.prompts, ["cat", "dog"])
        self.assertEqual(p.hr_prompts, ["hi", "lo"])
        self.assertEqual(p.all_prompts, ["cat<lora:A:1.0>", "dog<lora:A:0>", "fox<lora:A:0.25>"])
        self.assertEqual(p.all_hr_prompts, ["hi<lora:A:te=0.4:unet=0>", "lo<lora:A:1.0>", "last"])
        extra_networks.activate(p, p.extra_network_data)
        self.networks.load_networks.assert_called_with(["A"], [1.0], [1.0], on_restore=ANY)
        extra_networks.activate(p, p.hr_extra_network_data)
        self.networks.load_networks.assert_called_with(["A"], [0.4], [0.0], on_restore=ANY)
        self.parse(p, 1)
        self.assertEqual(p.all_hr_prompts[-1], "last<lora:A:1.0>")
        self.assertEqual(p.extra_network_data["lora"][0].positional, ["A", "0.25"])

    def test_aliases_respect_file_identity_explicit_duplicates_and_forbidden_names(self):
        self.networks.available_network_aliases["B"] = self.networks.available_networks["A"]
        self.networks.forbidden_network_aliases.add("b")
        for prompt, names, te, unet in (
            ("<lora:alias:0>", ["alias"], [0.0], [0.0]),
            ("<lora:alias:0.6>", ["alias"], [0.6], [0.6]),
            ("<lora:alias:0.6><lora:A:0.2:0.3>", ["alias", "A"], [0.6, 0.2], [0.6, 0.3]),
            ("<lora:B:0.5>", ["B", "A"], [0.5, 1.0], [0.5, 1.0]),
        ):
            with self.subTest(prompt=prompt):
                p = self.processing(prompt=prompt)
                p.setup_prompts()
                self.parse(p)
                extra_networks.activate(p, p.extra_network_data)
                self.networks.load_networks.assert_called_with(names, te, unet, on_restore=ANY)
                self.assertEqual(p.all_prompts[0], prompt + ("<lora:A:1.0>" if names[0] == "B" else ""))

    def test_comments_preserve_order_on_paste_and_ignore_commented_tags(self):
        for suffix in (" # note", " // <lora:A:0>", " /* // */ # note", "/* x\ny */ // note", "\n# last"):
            with self.subTest(suffix=suffix):
                p = self.processing(prompt="cat<lora:B:0.5>" + suffix)
                p.setup_prompts()
                self.comments.ScriptComments().process(p)
                self.parse(p)
                raw = p._all_prompts_c[0]
                self.assertEqual(raw.replace("<lora:A:1.0>", ""), p.prompt)
                pasted = self.comments.strip_comments(raw)
                self.assertEqual(pasted, self.comments.strip_comments(p.prompt) + "<lora:A:1.0>")
                self.assertEqual(extra_networks.parse_prompt(pasted)[1], p.extra_network_data)

    def test_before_batch_changes_replace_stale_prompt_and_grid_tags(self):
        for current in ("cat", "cat<lora:B:0.5>", "cat<lora:A:0.6>"):
            with self.subTest(current=current):
                p = self.processing(prompt="cat/* keep */<lora:A:0> # note")
                p.setup_prompts()
                self.comments.ScriptComments().process(p)
                self.parse(p, prompts=[current])
                expected = current if "lora:A" in current else current + "<lora:A:1.0>"
                self.assertEqual(p.all_prompts, [expected])
                self.assertEqual(p.main_prompt, expected)
                self.assertEqual(p._all_prompts_c, [expected.replace("cat", "cat/* keep */") + " # note"])

    def test_edits_keep_block_comments_outside_tags_and_line_comments_on_their_lines(self):
        for source, changed, expected in (
            ("cat /*before*/<lora:A:0>/*after*/", "cat", "cat/*before*/<lora:A:1.0>/*after*/"),
            ("cat /*before*/<lora:A:0>/*after*/", "cat<lora:A:0.5>", "cat/*before*/<lora:A:0.5>/*after*/"),
            ("cat/*first*/<lora:B:0>/*last*/", "cat<lora:B:0.5>", "cat/*first*/<lora:B:0.5><lora:A:1.0>/*last*/"),
            ("cat<lora:A:0> # keep\ndog", "cat<lora:B:0.5>\ndog", "cat<lora:B:0.5> # keep\ndog<lora:A:1.0>"),
            ("cat<lora:A:0> // keep\ndog", "cat<lora:B:0.5>\ndog", "cat<lora:B:0.5> // keep\ndog<lora:A:1.0>"),
            ("cat<lora:A:0> # keep\ndog\n", "cat<lora:B:0.5>\ndog", "cat<lora:B:0.5> # keep\ndog<lora:A:1.0>"),
            ("cat<lora:A:0> // keep\ndog # tail\n\n", "cat<lora:B:0.5>\ndog", "cat<lora:B:0.5> // keep\ndog<lora:A:1.0> # tail"),
            ("cat # keep\n/* open\ndog\t // tail\n", "cat\n/* open\ndog", "cat # keep\n/* open\ndog<lora:A:1.0>\t // tail"),
            ("cat <lora:A:0> # x\ndog # keep", "cat \ndog", "cat \ndog<lora:A:1.0> # keep"),
            ("dog // keep\ncat <lora:A:0> // x", "dog<lora:A:0.3>\ncat ", "dog<lora:A:0.3> // keep\ncat "),
            (
                "fox/*1*//*2*/ # keep\ncat\t<lora:A:0> // x\ndog/*a\nb*/ // keep\n",
                "fox\ncat\t\ndog<lora:A:0.3>\n",
                "fox/*1*//*2*/ # keep\ncat\t\ndog<lora:A:0.3>/*a\nb*/ // keep\n",
            ),
            (
                "cat/* note\n# still block */<lora:A:0> // keep\ndog # yes\nfox",
                "cat<lora:B:0.5>\nwolf\nbird",
                "cat/* note\n# still block */<lora:B:0.5> // keep\nwolf # yes\nbird<lora:A:1.0>",
            ),
        ):
            with self.subTest(source=source):
                p = self.processing(prompt=source)
                p.setup_prompts()
                self.comments.ScriptComments().process(p)
                self.parse(p, prompts=[changed])
                self.assertEqual(p._all_prompts_c, [expected])
                active = self.comments.strip_comments(p._all_prompts_c[0])
                self.assertEqual(active, p.main_prompt)
                self.assertEqual(extra_networks.parse_prompt(active)[1], p.extra_network_data)

    def test_replacing_a_line_break_does_not_hide_the_new_prompt_inside_an_old_comment(self):
        p = self.processing(prompt="cat # note\n")
        p.setup_prompts()
        self.comments.ScriptComments().process(p)
        self.parse(p, prompts=["cat"])
        self.assertEqual(p._all_prompts_c, ["cat<lora:A:1.0> # note"])
        self.assertEqual(self.comments.strip_comments(p._all_prompts_c[0]), "cat<lora:A:1.0>")

    def test_comments_follow_text_when_tag_only_lines_are_inserted_or_removed(self):
        for source, edited, expected in (
            ("<lora:A:0>\ncat # keep", "cat", "cat<lora:A:1.0> # keep"),
            ("cat # one\n<lora:A:0>\ndog // two", "cat\ndog", "cat # one\ndog<lora:A:1.0> // two"),
            ("cat # keep\n<lora:A:0>", "cat", "cat<lora:A:1.0> # keep"),
            ("cat # keep", "<lora:A:0>\ncat", "<lora:A:0>\ncat # keep"),
            ("cat # one\ndog // two", "cat\n<lora:B:0.5>\ndog", "cat # one\n<lora:B:0.5>\ndog<lora:A:1.0> // two"),
            ("cat # keep", "cat\n<lora:A:0>", "cat # keep\n<lora:A:0>"),
            ("<lora:A:0>\ncat # keep", "cat\n<lora:A:0>", "cat # keep\n<lora:A:0>"),
            ("<lora:A:0>\ncat # keep\n# last", "cat\n", "cat # keep\n<lora:A:1.0># last"),
            ("cat # keep\n# last", "<lora:A:0>\ncat\n", "<lora:A:0>\ncat # keep\n# last"),
            ("cat # keep\n# next\n# last\n", "cat\n\n", "cat # keep\n# next\n<lora:A:1.0># last"),
            (
                "<lora:A:0> # drop\n<lora:B:0.5> # other\ncat # keep",
                "<lora:B:0.5>\ncat",
                "<lora:B:0.5> # other\ncat<lora:A:1.0> # keep",
            ),
            (
                "cat # keep\n<lora:A:0>\n<lora:B:0.5> // other",
                "cat\n<lora:B:0.5>",
                "cat # keep\n<lora:B:0.5><lora:A:1.0> // other",
            ),
        ):
            with self.subTest(source=source, edited=edited):
                p = self.processing(prompt=source)
                p.setup_prompts()
                self.comments.ScriptComments().process(p)
                self.parse(p, prompts=[edited])
                self.assertEqual(p._all_prompts_c, [expected])
                active = self.comments.strip_comments(expected)
                self.assertEqual(active, p.main_prompt)
                self.assertEqual(extra_networks.parse_prompt(active)[1], p.extra_network_data)

    def test_tag_replacement_keeps_trailing_block_and_line_comments(self):
        for suffix in ("/*keep*/", "/*first*//*second*/ # note", "/* // */ /* # */ // note", "/*1*/ /*2*/", "/*1*/\n// note"):
            with self.subTest(suffix=suffix):
                p = self.processing(prompt="cat/*before*/<lora:A:0>" + suffix)
                p.setup_prompts()
                self.comments.ScriptComments().process(p)
                changed = p.all_prompts[0].replace("<lora:A:0>", "<lora:B:0.5><lora:A:0.6>")
                self.parse(p, prompts=[changed])
                raw = p._all_prompts_c[0]
                self.assertEqual(raw, "cat/*before*/<lora:B:0.5><lora:A:0.6>" + suffix)
                self.assertEqual(self.comments.strip_comments(raw), p.main_prompt)
                self.assertEqual(extra_networks.parse_prompt(self.comments.strip_comments(raw))[1], p.extra_network_data)

    def test_replacing_whitespace_between_blocks_preserves_both_comments_and_tag_order(self):
        p = self.processing(prompt="cat<lora:A:0>/*one*/ /*two*/")
        p.setup_prompts()
        self.comments.ScriptComments().process(p)
        self.parse(p, prompts=["cat<lora:B:0.5>"])
        self.assertEqual(p._all_prompts_c, ["cat<lora:B:0.5><lora:A:1.0>/*one*//*two*/"])
        self.assertEqual(self.comments.strip_comments(p._all_prompts_c[0]), p.main_prompt)

    def test_direct_parsing_without_initialized_or_full_storage(self):
        for stored in (None, [], ["cat"]):
            with self.subTest(stored=stored):
                p = self.scope["StableDiffusionProcessing"](batch_size=2)
                p.all_prompts = None if stored is None else stored.copy()
                p._all_prompts_c = []
                p.prompts = ["cat<lora:A:0>", "dog"]
                p.parse_extra_network_prompts()
                self.assertEqual(p.prompts, ["cat", "dog"])
                self.assertEqual(p.extra_network_data["lora"][0].items, ["A", "0"])
                self.assertEqual(p.all_prompts, ["cat<lora:A:0>"] if stored else stored)
                self.assertEqual(p._all_prompts_c, [])
                _, data = extra_networks.parse_prompts(["hi"], p=p, is_hr=True)
                self.assertEqual(data["lora"][0].items, ["A", "1.0"])

        p = self.processing(enable_hr=True)
        p.prompts = ["cat"]
        p.parse_extra_network_prompts()
        self.assertEqual(p.extra_network_data["lora"][0].items, ["A", "1.0"])
        self.assertEqual(p.hr_prompts, [])

    def test_only_reparsing_the_same_batch_output_retains_explicit_zero(self):
        p = self.processing(prompt=["cat<lora:A:0>", "dog<lora:B:0.5>", "cat", "dog"], batch_size=2, n_iter=2)
        p.setup_prompts()
        self.parse(p)
        p.parse_extra_network_prompts()
        self.assertEqual(p.extra_network_data["lora"][0].items, ["A", "0"])
        self.assertEqual(p.all_prompts[:2], ["cat<lora:A:0>", "dog<lora:B:0.5><lora:A:1.0>"])
        p.prompts[1] = "fox"
        p.parse_extra_network_prompts()
        self.assertEqual(p.all_prompts[:2], ["cat<lora:A:0>", "fox<lora:A:1.0>"])
        p.iteration = 1
        p.parse_extra_network_prompts()
        self.assertEqual(p.all_prompts[2:], ["cat<lora:A:1.0>", "fox<lora:A:1.0>"])
        self.parse(p)
        self.parse(p, prompts=["cat", "fox"])
        self.assertEqual(p.extra_network_data["lora"][0].items, ["A", "1.0"])
        self.assertEqual(p.all_prompts[0], "cat<lora:A:1.0>")

    def test_reparse_refreshes_both_passes_after_default_changes(self):
        p = self.processing(prompt="cat # keep", hr_prompt="dog", enable_hr=True)
        p.setup_prompts()
        self.comments.ScriptComments().process(p)
        self.parse(p)
        for name, weight, disabled, tag in (
            ("B", 1.0, False, "<lora:B:1.0>"),
            ("B", 0.0, False, "<lora:B:0.0>"),
            ("None", 1.0, False, ""),
            ("A", 0.5, False, "<lora:A:0.5>"),
            ("A", 0.5, True, ""),
            ("B", 0.75, False, "<lora:B:0.75>"),
            ("missing", 1.0, False, ""),
        ):
            with self.subTest(name=name, weight=weight, disabled=disabled):
                self.opts.sd_lora = name
                self.opts.extra_networks_default_multiplier = weight
                p.disable_extra_networks = disabled
                p.parse_extra_network_prompts()
                self.assertEqual(p.extra_network_data, extra_networks.parse_prompt(tag)[1])
                self.assertEqual(p.hr_extra_network_data, p.extra_network_data)
                self.assertEqual(p.all_prompts, ["cat" + tag])
                self.assertEqual(p.main_prompt, "cat" + tag)
                self.assertEqual(p._all_prompts_c, ["cat" + tag + " # keep"])
                self.assertEqual(p.all_hr_prompts, ["dog" + tag])

    def test_reparse_respects_edited_rows_explicit_weights_and_other_batches(self):
        p = self.processing(prompt=["cat<lora:A:0>", "fox", "cat"], hr_prompt=["dog<lora:A:0.3>", "owl", "dog"],
                            enable_hr=True, batch_size=2, n_iter=2)
        p.setup_prompts()
        self.parse(p)
        self.opts.sd_lora = "B"
        self.parse(p)
        self.assertEqual(p.all_prompts, ["cat<lora:A:0><lora:B:1.0>", "fox<lora:B:1.0>", "cat"])
        self.assertEqual(p.all_hr_prompts, ["dog<lora:A:0.3><lora:B:1.0>", "owl<lora:B:1.0>", "dog"])
        p.prompts[0] = "cat<lora:B:0.4>"
        p.all_hr_prompts[0] = "dog<lora:B:0.8>"
        p.parse_extra_network_prompts()
        self.assertEqual(p.extra_network_data["lora"][0].items, ["B", "0.4"])
        self.assertEqual(p.hr_extra_network_data["lora"][0].items, ["B", "0.8"])
        p.all_hr_prompts[0] = "dog"
        p.disable_extra_networks = True
        self.parse(p, prompts=["cat", "fox"])
        self.assertEqual(p.all_prompts[:2], ["cat", "fox"])
        self.assertEqual(p.all_hr_prompts[:2], ["dog", "owl"])
        p.disable_extra_networks = False
        self.parse(p, prompts=["cat", "fox"])
        self.assertEqual(p.all_prompts[0], "cat<lora:B:1.0>")
        self.assertEqual(p.all_hr_prompts[0], "dog<lora:B:1.0>")
        self.opts.sd_lora = "A"
        self.parse(p, 1)
        self.assertEqual(p.all_prompts[-1], "cat<lora:A:1.0>")
        self.assertEqual(p.all_hr_prompts[-1], "dog<lora:A:1.0>")

    def test_empty_activation_and_refiner_changes_do_not_reintroduce_default(self):
        load_definitions("modules/sd_samplers_common.py", {
            "_parse_replacements", "apply_lora_for_refiner", "_activate_refiner_extra_networks",
        }, self.scope)
        p = self.processing(prompt="cat")
        p.setup_prompts()
        self.parse(p)
        base = p.extra_network_data
        for setting, names in (("A=B", ["B"]), ("-A", []), ("-A\nB+0.5", ["B"])):
            with self.subTest(setting=setting):
                self.opts.refiner_lora_replacement = setting
                p.extra_network_data = base
                self.scope["_activate_refiner_extra_networks"](p)
                self.assertEqual(self.networks.load_networks.call_args.args[0], names)
        extra_networks.activate(p, {})
        self.networks.load_networks.assert_called_with([], [], [], on_restore=ANY)
        self.assertEqual(p.all_prompts, ["cat<lora:A:1.0>"])

    def test_no_implicit_tags_when_disabled_unregistered_or_outside_generation(self):
        self.assertEqual(extra_networks.parse_prompts(["cat"]), (["cat"], {}))
        for name, disabled in (("None", False), ("missing", False), ("A", True)):
            with self.subTest(name=name, disabled=disabled):
                self.opts.sd_lora = name
                p = self.processing(prompt="cat", enable_hr=True, disable_extra_networks=disabled)
                p.setup_prompts()
                self.parse(p)
                self.assertEqual(p.extra_network_data, {})
                self.assertEqual(p.hr_extra_network_data, {})
                self.assertEqual(p.all_prompts, ["cat"])
                self.assertEqual(p.all_hr_prompts, ["cat"])
