"""API defaults reuse matching UI metadata and preserve each script's argument slots."""

import ast
import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

from modules.api.script_args import overlay_script_args

ROOT = Path(__file__).resolve().parents[2]
API_PATH = ROOT / "modules" / "api" / "api.py"


def api_method(name):
    tree = ast.parse(API_PATH.read_text("utf-8"), filename=str(API_PATH))
    api = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Api")
    return next(node for node in api.body if isinstance(node, ast.FunctionDef) and node.name == name)


def controls(*values):
    return [SimpleNamespace(value=value) for value in values]


def make_script(start, stop, *, api_values=None, ui_controls=None, is_img2img=False):
    return SimpleNamespace(
        args_from=start,
        args_to=stop,
        api_info=SimpleNamespace(args=controls(*api_values)) if api_values is not None else None,
        is_img2img=is_img2img,
        ui=Mock(return_value=ui_controls),
    )


class ScriptArgumentDefaultTests(unittest.TestCase):
    def setUp(self):
        self.blocks = MagicMock()
        namespace = {"copy": copy, "gr": SimpleNamespace(Blocks=self.blocks)}
        method = api_method("init_default_script_args")
        module = ast.Module(body=[method], type_ignores=[])
        exec(compile(module, str(API_PATH), "exec"), namespace)  # noqa: S102 - isolated repository method
        self.init_defaults = namespace[method.name]

    def defaults(self, *scripts):
        return self.init_defaults(None, SimpleNamespace(scripts=scripts))

    def test_matching_metadata_preserves_values_and_copies_nested_defaults_without_ui(self):
        values = [False, 0, "", None, [{"n": 1}], {"names": []}]
        script = make_script(1, 7, api_values=values)
        empty = make_script(7, 7, api_values=[])

        args = self.defaults(script, empty)

        script.ui.assert_not_called()
        empty.ui.assert_not_called()
        self.blocks.assert_not_called()
        self.assertEqual(args, [0, *values])
        self.assertIs(args[1], False)
        self.assertIs(type(args[2]), int)
        args[5][0]["n"] = 2
        args[6]["names"].append("new")
        self.assertEqual(script.api_info.args[4].value, [{"n": 1}])
        self.assertEqual(script.api_info.args[5].value, {"names": []})

    def test_missing_and_mismatched_metadata_build_ui_once_in_one_block_and_keep_offsets(self):
        missing = make_script(5, 7, ui_controls=controls("last", 0), is_img2img=True)
        cached = make_script(3, 4, api_values=["cached"])
        mismatch = make_script(1, 2, api_values=["stale", "extra"], ui_controls=controls("first"))

        args = self.defaults(missing, cached, mismatch)

        missing.ui.assert_called_once_with(True)
        mismatch.ui.assert_called_once_with(False)
        cached.ui.assert_not_called()
        self.blocks.assert_called_once_with()
        self.blocks.return_value.__enter__.assert_called_once_with()
        self.assertEqual(args, [0, "first", None, "cached", None, "last", 0])

    def test_empty_ui_leaves_reserved_slots_unchanged(self):
        for result in (None, []):
            with self.subTest(result=result):
                script = make_script(1, 3, ui_controls=result)
                del script.api_info
                self.assertEqual(self.defaults(script), [0, None, None])
                script.ui.assert_called_once_with(False)

    def test_empty_runner_only_reserves_the_script_selector(self):
        self.assertEqual(self.defaults(), [0])
        self.blocks.assert_not_called()


class ScriptArgumentOverlayTests(unittest.TestCase):
    def test_api_selectable_script_path_uses_layout_preserving_overlay(self):
        init_method = api_method("init_script_args")

        self.assertTrue(
            any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "overlay_script_args"
                for node in ast.walk(init_method)
            )
        )

    def test_short_legacy_args_keep_new_defaults_and_following_slots(self):
        original = [f"default-{index}" for index in range(30)]
        script_args = original.copy()
        legacy = [f"legacy-{index}" for index in range(13)]

        overlay_script_args(script_args, 1, 19, legacy)

        self.assertEqual(len(script_args), len(original))
        self.assertEqual(script_args[1:14], legacy)
        self.assertEqual(script_args[14:19], original[14:19])
        self.assertEqual(script_args[19:], original[19:])

    def test_extra_values_are_bounded_to_selectable_script_range(self):
        original = [f"default-{index}" for index in range(12)]
        script_args = original.copy()

        overlay_script_args(script_args, 2, 5, list(range(20)))

        self.assertEqual(script_args[2:5], [0, 1, 2])
        self.assertEqual(script_args[5:], original[5:])
        self.assertEqual(len(script_args), len(original))

    def test_none_keeps_initialized_defaults(self):
        script_args = [None, "a", "b"]

        overlay_script_args(script_args, 1, 3, None)

        self.assertEqual(script_args, [None, "a", "b"])

    def test_invalid_layout_range_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            overlay_script_args([None], 1, 2, ["value"])


if __name__ == "__main__":
    unittest.main()
