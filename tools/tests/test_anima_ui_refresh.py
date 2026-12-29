"""Anima UI callbacks and generation-time LoRA selection without model imports."""

from __future__ import annotations

import gc
import importlib.util
import sys
import unittest
import weakref
from contextlib import contextmanager
from contextvars import Context
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import gradio as gr

from modules_forge import local_assets

ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def accordion_for_ui_tests(value, **kwargs):
    """Keep the wrapper open: only the panel's real controls/callbacks are tested."""
    checkbox = gr.Checkbox(value=value, visible=False)
    with gr.Accordion(label=kwargs["label"], elem_id=kwargs["elem_id"], open=True):
        yield checkbox


def load_ui_module(runtime=Mock):
    catalog = {"loras": ["Style A", "Style B"], "adapters": ["adapter-a.safetensors"]}
    files = SimpleNamespace(
        adapters=lambda: dict.fromkeys(catalog["adapters"], "fixture"),
        standard_anima_loras=lambda: dict.fromkeys(catalog["loras"], "fixture"),
    )
    modules = ModuleType("modules")
    modules.__path__ = []
    modules.scripts = SimpleNamespace(Script=object, AlwaysVisible=True)
    anima3b = ModuleType("anima3b")
    anima3b.__path__ = [str(ROOT / "extensions-builtin/anima-3-8b/anima3b")]
    stubs = {
        "modules": modules,
        "modules.scripts": modules.scripts,
        "modules.processing": SimpleNamespace(StableDiffusionProcessing=object),
        "modules.ui_components": SimpleNamespace(InputAccordion=accordion_for_ui_tests),
        "anima3b": anima3b,
        "anima3b.files": files,
        "anima3b.runtime": SimpleNamespace(Anima3BRuntime=runtime),
    }
    path = ROOT / "extensions-builtin/anima-3-8b/scripts/anima_3_8b.py"
    spec = importlib.util.spec_from_file_location("_anima_ui_refresh", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module, catalog


def load_scripts_module():
    """Load the real build scope without initializing Forge's model stack."""
    spec = importlib.util.spec_from_file_location("modules.scripts", ROOT / "modules/scripts.py")
    scripts = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"modules": Mock(), spec.name: scripts}):
        spec.loader.exec_module(scripts)
    return scripts


class AnimaUIBuildTests(unittest.TestCase):
    """Share only candidate names across one pair of generation tabs."""

    def setUp(self):
        self.module, self.catalog = load_ui_module()

    def build(self, is_img2img):
        with gr.Blocks(analytics_enabled=False) as demo:
            self.addCleanup(demo.close)
            controls = self.module.Anima3BScript().ui(is_img2img)
        return demo, controls

    def test_build_scope_is_isolated_and_restored_on_error(self):
        scripts = load_scripts_module()
        self.assertIsNone(scripts.get_ui_build_cache())
        with scripts.ui_build_cache():
            outer = scripts.get_ui_build_cache()
            outer["example"] = ("first",)
            self.assertIsNone(Context().run(scripts.get_ui_build_cache))
            with self.assertRaisesRegex(RuntimeError, "failed build"), scripts.ui_build_cache():
                self.assertEqual(scripts.get_ui_build_cache(), {})
                raise RuntimeError("failed build")
            self.assertIs(scripts.get_ui_build_cache(), outer)
        self.assertIsNone(scripts.get_ui_build_cache())

    def test_tabs_scan_once_and_give_each_dropdown_its_own_list(self):
        cache = {}
        self.module.scripts.get_ui_build_cache = lambda: cache
        self.catalog["loras"] = ["style", "other/style", "local_style"]
        with (
            patch.object(self.module, "adapters", wraps=self.module.adapters) as adapters,
            patch.object(self.module, "standard_anima_loras", wraps=self.module.standard_anima_loras) as loras,
            patch.object(self.module, "gr", wraps=gr) as ui,
        ):
            self.build(False)
            self.build(True)
        adapters.assert_called_once_with()
        loras.assert_called_once_with()
        self.assertCountEqual(cache.values(), [tuple(self.catalog["adapters"]), tuple(self.catalog["loras"])])
        choices = [call.kwargs["choices"] for call in ui.Dropdown.call_args_list]
        lora_choices = ["None", *self.catalog["loras"]]
        expected = [self.catalog["adapters"]] + [lora_choices] * 4
        self.assertEqual(choices, expected * 2)
        self.assertEqual(len({id(items) for items in choices}), len(choices))

    def test_empty_results_are_shared_but_refresh_and_next_build_rescan(self):
        scripts = load_scripts_module()
        self.module.scripts = scripts
        self.catalog.update(adapters=[], loras=[])
        with scripts.ui_build_cache():
            demo, _ = self.build(False)
            self.catalog.update(adapters=["new.safetensors"], loras=["New Style"])
            callbacks = {fn.fn.__name__: fn.fn for fn in demo.fns.values()}
            self.assertEqual(callbacks["refresh_adapter_choices"]("")["choices"], self.catalog["adapters"])
            updates = callbacks["refresh_standard_lora_slots"](*(["None"] * 4))
            self.assertEqual(updates[0]["choices"], ["None", "New Style"])
            _, img = self.build(True)
            self.assertEqual(img[1].value, "Anima-3.8B-expanded_adapter.safetensors")
            self.assertEqual(img[6].choices, [("None", "None")])
        with scripts.ui_build_cache():
            _, rebuilt = self.build(False)
            self.assertEqual(rebuilt[1].value, "new.safetensors")
            self.assertIn(("New Style", "New Style"), rebuilt[6].choices)

    def test_generation_rechecks_a_lora_removed_after_ui_discovery(self):
        self.module.scripts = load_scripts_module()
        with self.module.scripts.ui_build_cache():
            self.build(False)
            script = self.module.Anima3BScript()
            processing = SimpleNamespace(prompt="", all_prompts=[""], extra_generation_params={})
            with patch.object(self.module, "standard_anima_loras", return_value={}) as scan:
                with self.assertRaisesRegex(FileNotFoundError, "unavailable"):
                    script.process(processing, True, "", 1.0, standard_lora="Style A", standard_lora_strength=1.0)
                scan.assert_called_once_with({"Style A"})

    def test_standalone_ui_rescans_with_or_without_cache_api(self):
        for scripts in (self.module.scripts, load_scripts_module()):
            self.module.scripts = scripts
            for name in ("first", "second"):
                self.catalog.update(adapters=[name], loras=[name])
                _, controls = self.build(False)
                self.assertEqual(controls[1].value, name)
                self.assertIn((name, name), controls[6].choices)


class AnimaRuntimeLifetimeTests(unittest.TestCase):
    def setUp(self):
        self.created = []
        self.installed = []
        self.restored = []
        case = self

        class Runtime:
            def __init__(self):
                case.created.append(weakref.ref(self))

            def is_v2_bundle(self, model):
                return getattr(model, "bundled", False)

            def install(self, processing, *args):
                case.installed.append(weakref.ref(self))
                processing._anima3b_patched_model = processing.sd_model

            def restore(self, processing):
                if hasattr(processing, "_anima3b_patched_model"):
                    case.restored.append(weakref.ref(self))
                    del processing._anima3b_patched_model

        module, _ = load_ui_module(Runtime)
        self.enterContext(patch.dict(sys.modules, {"anima3b.runtime": SimpleNamespace(Anima3BRuntime=Runtime)}))
        self.txt, self.img = module.Anima3BScript(), module.Anima3BScript()

    def test_share_weights_between_tabs_only_while_checkpoint_is_loaded(self):
        p = SimpleNamespace(sd_model=SimpleNamespace(text_processing_engine_anima=object(), bundled=True))
        self.txt.process_batch(p, False, "", 1.0)
        self.txt.postprocess(p, None)
        self.img.process_batch(p, True, "", 1.0)
        self.assertEqual(len(self.installed), 2)
        self.assertIs(self.installed[0](), self.installed[1]())
        self.assertIsNotNone(self.installed[0]())
        p.sd_model = SimpleNamespace()
        self.img.on_process_cleanup(p)
        self.assertEqual(self.restored, self.installed)
        gc.collect()
        self.assertIsNone(self.installed[0]())

    def test_unrelated_checkpoint_does_not_create_anima_runtime(self):
        p = SimpleNamespace(sd_model=SimpleNamespace())
        self.txt.before_process(p)
        self.txt.process_batch(p, False, "", 1.0)
        self.txt.postprocess(p, None)
        self.txt.on_process_cleanup(p)
        self.assertEqual(self.created, [])


class AnimaStandardLoraProcessTests(unittest.TestCase):
    """Only active slots require a fresh LoRA catalog during generation."""

    def setUp(self):
        module, _ = load_ui_module()
        self.script = module.Anima3BScript()
        path = Path(self.enterContext(TemporaryDirectory())) / "style.safetensors"
        path.touch()
        self.scan = self.enterContext(patch.object(module, "standard_anima_loras", return_value={"Style A": str(path)}))

    def process(self, *values, prompt="portrait"):
        self.scan.reset_mock()
        processing = SimpleNamespace(prompt=prompt, all_prompts=[prompt], extra_generation_params={})
        self.script.process(processing, True, "adapter", 1.0, False, 1.0, False, *values)
        return processing

    def test_empty_and_zero_weight_slots_skip_discovery(self):
        for values in (
            (),
            ("None", 1.0, "", 1.0, None, 1.0, "None", 1.0),
            ("Style A", 0.0, "Style B", 0.0),
            ("None", float("nan"), "", "invalid", None, 1.0, "Style A", 0.0),
        ):
            with self.subTest(values=values):
                processing = self.process(*values)
                self.scan.assert_not_called()
                self.assertEqual(processing.prompt, "portrait")
                self.assertEqual(processing.all_prompts, ["portrait"])
                self.assertEqual(processing.extra_generation_params, {})

    def test_invalid_strength_raises_before_discovery(self):
        for values in (
            ("Style A", float("nan")),
            ("Style A", float("inf")),
            ("Style A", float("-inf")),
            ("Style A", 0.0, "Style A", float("nan")),
            ("Style A", 0.8, "Style B", float("nan")),
        ):
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, "Standard Anima LoRA strength must be finite"):
                    self.process(*values)
                self.scan.assert_not_called()
        with self.assertRaises(ValueError):
            self.process("Style A", "invalid")
        self.scan.assert_not_called()

    def test_first_nonzero_weight_for_a_name_is_applied_once(self):
        for values, expected in (
            (("Style A", 0.8), "Style A:0.8"),
            (("Style A", 0.0, "Style A", 0.8), "Style A:0.8"),
            (("Style A", 1.0, "Style A", float("nan")), "Style A:1"),
            (("None", 1.0, "", 1.0, None, 1.0, "Style A", -0.5), "Style A:-0.5"),
        ):
            with self.subTest(values=values):
                processing = self.process(*values)
                self.scan.assert_called_once_with({"Style A"})
                self.assertEqual(processing.prompt, f"portrait <lora:{expected}>")
                self.assertEqual(processing.all_prompts, [processing.prompt])
                self.assertEqual(processing.extra_generation_params, {"Anima 3.8B standard LoRA": expected})

    def test_active_selection_still_rejects_prompt_overlap(self):
        with self.assertRaisesRegex(ValueError, "プロンプト"):
            self.process("Style A", 0.8, prompt="portrait <lora:Style A:0.7>")
        self.scan.assert_called_once_with({"Style A"})

    def test_discovery_requests_active_slots_and_only_unregistered_prompt_tags(self):
        second = Path(self.scan.return_value["Style A"]).with_name("second.safetensors")
        second.touch()
        self.scan.return_value["Style B"] = str(second)
        known = SimpleNamespace(filename=str(second.with_name("known.safetensors")))
        networks = SimpleNamespace(available_networks={"Known": known}, available_network_aliases={"Alias": known})
        processing = SimpleNamespace(
            prompt=["<lora:Known:1>", "<lora:  folder/unknown  :0.5>"],
            all_prompts=["<lora:Alias:0.3> <lora:expanded:1>", "<lora:expanded:0.8>"],
            extra_generation_params={},
        )
        with patch.dict(sys.modules, {"networks": networks}):
            self.script.process(
                processing, True, "adapter", 1.0, False, 1.0, False, "Style A", "0.8", "Skip", 0, "Style B", -0.5
            )
        self.scan.assert_called_once_with({"Style A", "Style B", "folder/unknown", "expanded"})
        self.assertEqual(processing.extra_generation_params["Anima 3.8B standard LoRA"], "Style A:0.8, Style B:-0.5")

    def test_unregistered_prompt_tag_is_requested_without_networks(self):
        with patch.dict(sys.modules, {"networks": None}):
            self.process("Style A", 0.8, prompt="portrait <lora:other:0.7>")
        self.scan.assert_called_once_with({"Style A", "other"})


class AnimaUIRefreshTests(unittest.TestCase):
    def setUp(self):
        self.module, self.catalog = load_ui_module()
        self.script = self.module.Anima3BScript()
        with gr.Blocks(analytics_enabled=False) as self.demo:
            self.controls = self.script.ui(False)
        self.addCleanup(self.demo.close)

    def callback(self, name):
        return next(fn for fn in self.demo.fns.values() if getattr(fn.fn, "__name__", "") == name)

    def refresh(self, names):
        callback = self.callback("refresh_standard_lora_slots")
        return callback.fn(*names) if callback.inputs else callback.fn()

    def test_refresh_preserves_selected_slots_without_writing_weights(self):
        updates = self.refresh(["Style A", "Style B", "None", "Style A"])
        self.assertEqual([update["value"] for update in updates[::2]], ["Style A", "Style B", "None", "Style A"])
        self.assertEqual([update["visible"] for update in updates[1::2]], [True, True, False, True])
        for update in updates[1::2]:
            self.assertNotIn("value", update)

    def test_manual_refresh_discovers_new_loras_with_all_slots_empty(self):
        self.catalog["loras"].append("New Style")
        updates = self.refresh(["None"] * 4)
        for update in updates[::2]:
            self.assertIn("New Style", update["choices"])
            self.assertEqual(update["value"], "None")

    def test_refresh_only_clears_missing_selections_and_reports_them(self):
        self.catalog["loras"] = ["Style B", "New Style"]
        with patch.object(gr, "Warning") as warning:
            updates = self.refresh(["Style A", "Style B", None, ""])
        self.assertEqual([update["value"] for update in updates[::2]], ["None", "Style B", "None", "None"])
        self.assertIn("New Style", updates[0]["choices"])
        warning.assert_called_once()
        self.assertIn("Style A", warning.call_args.args[0])

    def test_programmatic_name_changes_only_update_visibility(self):
        for name_control, weight in zip(self.controls[6::2], self.controls[7::2], strict=True):
            callback = next(
                fn for fn in self.demo.fns.values() if fn.inputs == [name_control] and fn.outputs == [weight]
            )
            self.assertNotIn("value", callback.fn("Style B"))
            self.assertTrue(callback.fn("Style B")["visible"])
            self.assertFalse(callback.fn("None")["visible"])

    def test_refresh_reads_all_four_current_names_and_preserves_argument_order(self):
        callback = self.callback("refresh_standard_lora_slots")
        self.assertEqual(callback.inputs, self.controls[6::2])
        self.assertEqual(callback.outputs, self.controls[6:])
        self.assertEqual(len(self.controls), 14)

    def test_explicit_clear_resets_all_slots_and_weights(self):
        callback = self.callback("clear_standard_lora_slots")
        updates = callback.fn()
        self.assertEqual([update["value"] for update in updates[::2]], ["None"] * 4)
        self.assertEqual([update["value"] for update in updates[1::2]], [1.0] * 4)
        self.assertTrue(all(not update["visible"] for update in updates[1::2]))
        self.assertEqual(callback.outputs, self.controls[6:])

    def test_png_infotext_resets_all_names_and_strengths_without_saving(self):
        fields = getattr(self.script, "infotext_fields", [])
        self.assertEqual([component for component, _ in fields], self.controls[6:])
        params = {"Prompt": "portrait <lora:Style A:0.7>", "Anima 3.8B standard LoRA": "Style A:0.7"}
        with patch.object(local_assets, "save_selection", side_effect=AssertionError("PNG restore must not save")):
            updates = [callback(params) for _, callback in fields]
        self.assertEqual([update["value"] for update in updates[::2]], ["None"] * 4)
        self.assertEqual([update["value"] for update in updates[1::2]], [1.0] * 4)
        self.assertTrue(all(update["visible"] is False for update in updates[1::2]))
        self.assertEqual(params["Prompt"], "portrait <lora:Style A:0.7>")

    def test_png_prompt_tags_reproduce_without_previous_form_loras(self):
        prompt = "portrait <lora:Style A:0.7>"
        params = {"Prompt": prompt, "Anima 3.8B standard LoRA": "Style A:0.7"}
        values = ["Style A", 0.7, "None", 1.0, "None", 1.0, "None", 1.0]
        replacements = {
            component: callback(params) for component, callback in getattr(self.script, "infotext_fields", [])
        }
        values = [
            replacements[component]["value"] if component in replacements else value
            for component, value in zip(self.controls[6:], values, strict=True)
        ]
        processing = SimpleNamespace(prompt=prompt, all_prompts=[prompt], extra_generation_params={})
        with patch.object(self.module, "standard_anima_loras") as scan:
            self.script.process(processing, True, "adapter", 1.0, False, 1.0, False, *values)
        scan.assert_not_called()
        self.assertEqual(processing.prompt, prompt)
        self.assertEqual(processing.all_prompts, [prompt])
        self.assertEqual(processing.extra_generation_params, {})

    def test_gallery_send_to_filters_all_target_slots_and_keeps_ui_transfer(self):
        target = self.module.Anima3BScript()
        with gr.Blocks(analytics_enabled=False) as demo:
            target_controls = target.ui(True)
        self.addCleanup(demo.close)
        names = getattr(self.script, "paste_field_names", [])
        target_fields = [(component, key) for component, key in target.infotext_fields if key in names]
        self.assertEqual([component for component, _ in target_fields], target_controls[6:])
        source_fields = [(component, key) for component, key in self.script.infotext_fields if key in names]
        self.assertEqual([component for component, _ in source_fields], self.controls[6:])
        self.assertEqual(len(names), 2)
        self.assertEqual([key for _, key in source_fields], [key for _, key in target_fields])
        params = {"Prompt": "portrait <lora:Style A:0.7>"}
        updates = [key(params) for _, key in target_fields]
        self.assertEqual([update["value"] for update in updates[::2]], ["None"] * 4)
        self.assertEqual([update["value"] for update in updates[1::2]], [1.0] * 4)
        self.assertTrue(all(update["visible"] is False for update in updates[1::2]))

    def test_adapter_refresh_retains_selection_and_discovers_downloads(self):
        self.catalog["adapters"].append("adapter-b.safetensors")
        callback = self.callback("refresh_adapter_choices")
        update = callback.fn("adapter-a.safetensors")
        self.assertEqual(update["value"], "adapter-a.safetensors")
        self.assertIn("adapter-b.safetensors", update["choices"])
        self.assertEqual(callback.inputs, [self.controls[1]])
        self.assertEqual(callback.outputs, [self.controls[1]])

    def test_adapter_refresh_handles_removed_and_empty_catalogs(self):
        callback = self.callback("refresh_adapter_choices")
        self.assertEqual(callback.fn("removed.safetensors")["value"], "adapter-a.safetensors")
        self.catalog["adapters"] = []
        update = callback.fn("removed.safetensors")
        self.assertEqual(update["value"], "Anima-3.8B-expanded_adapter.safetensors")
        self.assertEqual(update["choices"], [update["value"]])

    def test_txt2img_and_img2img_refresh_buttons_have_distinct_ids(self):
        with gr.Blocks(analytics_enabled=False) as demo:
            script = self.module.Anima3BScript()
            script.ui(False)
            script.ui(True)
        self.addCleanup(demo.close)
        ids = [block.elem_id for block in demo.blocks.values() if isinstance(block, gr.Button) and block.elem_id]
        self.assertEqual(len(ids), 6)
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()
