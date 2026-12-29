import ast
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock

ROOT = Path(__file__).resolve().parents[2]
EXTRA_NETWORKS_JS = ROOT / "javascript" / "extraNetworks.js"
LORA_PAGE_PY = ROOT / "extensions-builtin" / "sd_forge_lora" / "ui_extra_networks_lora.py"
EXTRA_NETWORKS_PY = ROOT / "modules" / "ui_extra_networks.py"


class ExtraNetworksRefreshTests(unittest.TestCase):
    def setUp(self):
        names = ("checkpoints", "lora", "textual_inversion")
        self.pages = [Mock(extra_networks_tabname=name) for name in names]
        buttons = {}
        gr = MagicMock()
        gr.HTML.side_effect = lambda value, elem_id: elem_id
        gr.Button.side_effect = lambda label, elem_id, **kwargs: buttons.setdefault(elem_id, Mock())
        interface = Mock()

        # Exercise the registered callbacks without importing the model runtime.
        tree = ast.parse(EXTRA_NETWORKS_PY.read_text(encoding="utf-8"))
        definitions = [
            node
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in {"ExtraNetworksUi", "create_ui"}
        ]
        namespace = {"gr": gr, "extra_pages": self.pages, "pages_in_preferred_order": list}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(EXTRA_NETWORKS_PY), "exec"), namespace)  # noqa: S102
        self.ui = namespace["create_ui"](interface, [], "txt2img")
        self.pages_html = interface.load.call_args.kwargs["fn"]
        self.clicks = [buttons[f"txt2img_{name}_extra_refresh_internal"].click.call_args.kwargs for name in names]
        for page in self.pages:
            page.create_html.return_value = page.extra_networks_tabname
            page.reset_mock()

    def test_refresh_targets_only_its_own_html_component(self):
        for index, click in enumerate(self.clicks):
            with self.subTest(index=index):
                self.assertEqual(click["outputs"], [self.ui.pages[index]])

    def test_refresh_replaces_only_the_selected_cached_page(self):
        expected = self.pages_html().copy()
        for index, click in enumerate(self.clicks):
            with self.subTest(index=index):
                for page in self.pages:
                    page.reset_mock()
                    page.create_html.return_value = f"{page.extra_networks_tabname}-{index}"
                result = click["fn"]()
                selected = self.pages[index]
                selected.refresh.assert_called_once_with()
                selected.create_html.assert_called_once_with("txt2img")
                for page in self.pages:
                    if page is not selected:
                        page.refresh.assert_not_called()
                        page.create_html.assert_not_called()
                expected[index] = selected.create_html.return_value
                self.assertEqual(result, expected[index])
                self.assertEqual(self.ui.pages_contents, expected)
                self.assertEqual(self.pages_html(), expected)

    def test_refresh_before_first_load_keeps_all_pages_available(self):
        result = self.clicks[1]["fn"]()
        self.assertEqual([page.refresh.call_count for page in self.pages], [0, 1, 0])
        self.assertEqual([page.create_html.call_count for page in self.pages], [0, 1, 0])
        self.assertEqual(result, "lora")
        self.assertEqual(self.ui.pages_contents, [])
        self.assertEqual(self.pages_html(), ["checkpoints", "lora", "textual_inversion"])


class ExtraNetworksLoraFilterTests(unittest.TestCase):
    def test_server_keeps_every_preset_available_for_client_side_switches(self):
        tree = ast.parse(LORA_PAGE_PY.read_text(encoding="utf-8"))
        page_class = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ExtraNetworksPageLora"
        )
        list_items = next(
            node for node in page_class.body if isinstance(node, ast.FunctionDef) and node.name == "list_items"
        )
        create_item = next(
            node
            for node in ast.walk(list_items)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "create_item"
        )
        enable_filter = next(keyword.value for keyword in create_item.keywords if keyword.arg == "enable_filter")

        self.assertIsInstance(enable_filter, ast.Constant)
        self.assertIs(enable_filter.value, False)

    def test_card_renderer_exposes_the_canonical_preset_name(self):
        tree = ast.parse(EXTRA_NETWORKS_PY.read_text(encoding="utf-8"))
        assignment = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Subscript)
            and isinstance(node.targets[0].slice, ast.Constant)
            and node.targets[0].slice.value == "SDversion"
        )
        canonical_get = assignment.value
        fallback_get = canonical_get.args[1]

        self.assertEqual(canonical_get.args[0].value, "sd_version")
        self.assertEqual(fallback_get.args[0].value, "sd_version_str")
        self.assertEqual(fallback_get.args[1].value, "SdVersion.Unknown")
        self.assertIn('data-sort-sdversion="{sd_version}"', EXTRA_NETWORKS_PY.read_text(encoding="utf-8"))

    def test_current_dropdown_value_controls_lora_compatibility_filter(self):
        source = EXTRA_NETWORKS_JS.read_text(encoding="utf-8")
        apply_filter = source.split("let applyFilter = function", 1)[1].split("let applySort = function", 1)[0]

        self.assertIn('querySelector("#forge_ui_preset input")?.value', apply_filter)
        self.assertIn("opts.lora_preset_filter === true", apply_filter)
        self.assertIn("extraNetworksLoraCardMatchesPreset", apply_filter)
        self.assertIn("extraNetworksApplyLoraTreePresetFilter", apply_filter)
        self.assertNotIn("radioButtons", apply_filter)
        self.assertNotIn("== True", apply_filter)

    def test_sd_to_krea_switch_matches_only_the_current_preset(self):
        source = EXTRA_NETWORKS_JS.read_text(encoding="utf-8")
        helper = (
            "function extraNetworksLoraCardMatchesPreset"
            + source.split("function extraNetworksLoraCardMatchesPreset", 1)[1].split(
                "function setupExtraNetworksForTab", 1
            )[0]
        )
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node.js is required for the JavaScript regression test")

        harness = (
            helper
            + r"""
const assert = require("node:assert/strict");
const cards = ["sd", "krea", "Unknown", null];
function visible(preset, enabled = true) {
    return cards.filter((version) => extraNetworksLoraCardMatchesPreset(version, preset, enabled));
}
assert.deepEqual(visible("sd"), ["sd", "Unknown", null]);
assert.deepEqual(visible("krea"), ["krea", "Unknown", null]);
assert.deepEqual(visible("krea", false), cards);
"""
        )
        result = subprocess.run(  # noqa: S603
            [node, "-e", harness],
            capture_output=True,
            check=False,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
