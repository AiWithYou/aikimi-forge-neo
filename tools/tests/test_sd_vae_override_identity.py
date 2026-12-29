"""Regression tests for VAE discovery and legacy override identity."""

from __future__ import annotations

import ast
import glob
import os
import re
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.tests.test_runtime_efficiency import load_definitions

ROOT = Path(__file__).resolve().parents[2]


class VaeDiscoveryTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.models, self.vaes, self.extra = root / "models", root / "vae", root / "extra"
        self.vae_dirs = [self.extra]
        self.vae_dict = {"stale.pt": "stale.pt"}
        sort_key = load_definitions("modules/util.py", {"natural_sort_key"}, {"os": os, "re": re})["natural_sort_key"]
        namespace = {
            "os": os,
            "glob": glob,
            "sd_models": SimpleNamespace(model_path=self.models),
            "vae_path": self.vaes,
            "vae_dict": self.vae_dict,
            "shared": SimpleNamespace(cmd_opts=SimpleNamespace(vae_dirs=self.vae_dirs), natural_sort_key=sort_key),
        }
        self.refresh = load_definitions("modules/sd_vae.py", {"get_filename", "refresh_vae_list"}, namespace)[
            "refresh_vae_list"
        ]

    def test_refresh_preserves_glob_results_and_scans_each_directory_once(self):
        nested = self.vaes / "group" / "nested"
        expected = [
            self.models / "base.vae.ckpt",
            self.extra / "decoder.bin",
            nested / "model2.pt",
            self.vaes / "model10.pt",
            self.models / "sub" / "precise.vae.safetensors",
            self.vaes / "same.sft",
            self.extra / "tiny.gguf",
            nested / "weights.pth",
        ]
        uppercase = [self.models / "x.VAE.PT", self.extra / "y.GGUF"]
        for path in [
            *expected,
            *uppercase,
            self.models / "ordinary.ckpt",
            self.models / "sub" / "notvae.pt",
            self.extra / "same.sft",
            self.extra / ".hidden.bin",
            nested / ".hidden" / "ignored.pt",
            nested / "backup.pt.old",
        ]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        if os.path.normcase("PT") == "pt":
            expected.extend(uppercase)

        with patch("os.scandir", wraps=os.scandir) as scandir:
            self.refresh()

        self.assertEqual(list(self.vae_dict.items()), [(path.name, str(path)) for path in expected])
        self.assertLessEqual(scandir.call_count, 6)  # Three roots, sub, group and nested.

    def test_repeated_roots_use_the_broader_filter_and_missing_roots_are_skipped(self):
        self.models.mkdir()
        model = self.models / "ordinary.pt"
        model.touch()
        self.vae_dirs.extend([self.models, f"{self.models}//"])
        with patch("os.scandir", wraps=os.scandir) as scandir:
            self.refresh()
        self.assertEqual(self.vae_dict, {model.name: str(model)})
        self.assertLessEqual(scandir.call_count, 1)

    def test_refresh_expands_patterns_in_configured_roots(self):
        self.extra.mkdir()
        model = self.extra / "weights.bin"
        model.touch()
        self.vae_dirs[:] = [self.extra.parent / "extr[ab]"]
        self.refresh()
        self.assertEqual(self.vae_dict, {model.name: str(model)})

    def test_refresh_matches_linked_directories_and_broken_links_like_glob(self):
        self.vaes.mkdir()
        target = self.vaes.parent / "outside"
        target.mkdir()
        (target / "linked.pt").touch()
        try:
            (self.vaes / "alias.sft").symlink_to(target, target_is_directory=True)
            (self.vaes / "broken.pt").symlink_to(target / "missing")
        except OSError as error:
            self.skipTest(f"symlinks unavailable: {error}")
        self.refresh()
        expected = [self.vaes / "alias.sft", self.vaes / "broken.pt", self.vaes / "alias.sft" / "linked.pt"]
        self.assertEqual(list(self.vae_dict.items()), [(path.name, str(path)) for path in expected])


class VaeOverrideIdentityTests(unittest.TestCase):
    def setUp(self):
        source = ROOT / "modules/sd_vae.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        names = {
            "_load_vae_dict",
            "get_loaded_vae_name",
            "get_loaded_vae_hash",
            "store_base_vae",
            "delete_base_vae",
            "restore_base_vae",
            "reload_vae_weights",
            "restore_vae_weights",
        }
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.filename = str(Path(temp.name) / "override.vae.pt")
        Path(self.filename).touch()
        self.original_state = {"weight": 1}
        self.current_state = deepcopy(self.original_state)

        def load_state_dict(value):
            self.current_state = deepcopy(value)

        self.model = SimpleNamespace(
            first_stage_model=SimpleNamespace(
                state_dict=lambda: self.current_state,
                load_state_dict=load_state_dict,
            ),
            sd_checkpoint_info=object(),
        )
        self.load_file = Mock(return_value={"weight": 2, "loss.metric": 99})
        self.hash_file = Mock(return_value="a" * 64)
        self.namespace = {
            "os": os,
            "torch": SimpleNamespace(Tensor=object, inference_mode=lambda: lambda fn: fn),
            "deepcopy": deepcopy,
            "memory_management": SimpleNamespace(logger=SimpleNamespace(debug=Mock()), soft_empty_cache=Mock()),
            "utils": SimpleNamespace(load_torch_file=self.load_file),
            "hashes": SimpleNamespace(sha256=self.hash_file),
            "shared": SimpleNamespace(sd_model=self.model),
            "vae_ignore_keys": {"model_ema.decay", "model_ema.num_updates"},
            "base_vae": None,
            "checkpoint_info": None,
            "loaded_vae_file": None,
        }
        exec(  # noqa: S102 - execute only repository VAE helpers with a CPU-only fake model
            compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), self.namespace
        )

    def test_success_reports_loaded_override_name_and_hash(self):
        self.assertTrue(self.namespace["reload_vae_weights"](self.filename))
        self.assertEqual(self.current_state, {"weight": 2})
        self.assertEqual(self.namespace["get_loaded_vae_name"](), "override.vae.pt")
        self.assertEqual(self.namespace["get_loaded_vae_hash"](), "a" * 10)
        self.hash_file.assert_called_once_with(self.filename, "vae/" + os.path.normcase(os.path.abspath(self.filename)))

    def test_restoring_base_clears_override_identity_and_recovers_weights(self):
        self.namespace["reload_vae_weights"](self.filename)
        self.namespace["restore_vae_weights"]()
        self.assertEqual(self.current_state, self.original_state)
        self.assertIsNone(self.namespace["get_loaded_vae_name"]())
        self.assertIsNone(self.namespace["get_loaded_vae_hash"]())
        self.assertIsNone(self.namespace["base_vae"])
        self.assertIsNone(self.namespace["checkpoint_info"])

    def test_failed_load_keeps_unloaded_identity_and_can_restore(self):
        self.load_file.side_effect = ValueError("invalid weights")
        with self.assertRaisesRegex(ValueError, "invalid weights"):
            self.namespace["reload_vae_weights"](self.filename)
        self.assertIsNone(self.namespace["get_loaded_vae_name"]())
        self.assertIsNone(self.namespace["get_loaded_vae_hash"]())
        self.namespace["restore_vae_weights"]()
        self.assertEqual(self.current_state, self.original_state)
        self.assertIsNone(self.namespace["base_vae"])


if __name__ == "__main__":
    unittest.main()
