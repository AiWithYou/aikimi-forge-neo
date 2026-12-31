"""Checkpoint discovery is inexpensive, unambiguous and keeps missing selections."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from modules_forge import local_assets, model_catalog


class ModelCatalogTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def touch(self, name):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def test_managed_subfolders_do_not_enable_the_unneeded_legacy_search(self):
        legacy = self.root / "model/MOSS-Image"
        legacy.mkdir(parents=True)
        managed = self.root / "models/MOSS-Image/checkpoints"
        nested = self.touch("models/MOSS-Image/checkpoints/FT/int8/model.safetensors")
        self.touch("model/MOSS-Image/not-selected.safetensors")
        with patch.object(model_catalog, "ROOT", self.root):
            roots = model_catalog.checkpoint_roots("MOSS-Image")
        self.assertEqual(roots, (managed,))
        self.assertEqual(model_catalog.discover_files(roots), [str(nested)])
        with patch.object(model_catalog, "ROOT", self.root), self.assertRaises(ValueError):
            model_catalog.checkpoint_roots("../outside")

    def test_explicit_official_storage_roots_are_canonical_and_unique(self):
        official = self.root / "runtime/checkpoints"
        with patch.object(model_catalog, "ROOT", self.root):
            roots = model_catalog.checkpoint_roots("MOSS-Image", (official, official))
        self.assertEqual(roots, (self.root / "models/MOSS-Image/checkpoints", official))

    def test_startup_prepares_managed_folders_without_touching_existing_weights(self):
        existing = self.touch("models/MOSS-Image/checkpoints/FT/model.safetensors")
        existing.write_bytes(b"existing model")
        adapter = self.touch("models/Qwen-Image-2.1/loras/styles/model.safetensors")
        adapter.write_bytes(b"existing adapter")
        with patch.object(model_catalog, "ROOT", self.root):
            model_catalog.prepare_directories()
            model_catalog.prepare_directories()
        for family in (
            "MOSS-Image",
            "Qwen-Image-2.1",
            "Clef",
            "MiniMax-H3",
            "YuE2",
        ):
            self.assertTrue((self.root / "models" / family / "checkpoints").is_dir(), family)
        for relative in ("Lora", "Qwen-Image-2.1/loras", "MOSS-Image/loras"):
            self.assertTrue((self.root / "models" / relative).is_dir(), relative)
        self.assertEqual(existing.read_bytes(), b"existing model")
        self.assertEqual(adapter.read_bytes(), b"existing adapter")
        self.assertFalse((self.root / "model").exists())

    def test_startup_prepares_irodori_v4_folder_without_touching_models(self):
        official = self.touch("models/Irodori-TTS/v4-Large/model.safetensors")
        official.write_bytes(b"official model")
        folder = self.root / "models/Irodori-TTS/v4-Large/checkpoints"
        with patch.object(model_catalog, "ROOT", self.root):
            model_catalog.prepare_directories()
            self.assertTrue(folder.is_dir())
            custom = folder / "voice.safetensors"
            custom.write_bytes(b"custom model")
            model_catalog.prepare_directories()
        self.assertEqual(official.read_bytes(), b"official model")
        self.assertEqual(custom.read_bytes(), b"custom model")
        self.assertFalse((self.root / "models/Irodori-TTS/checkpoints").exists())

    def test_file_discovery_checks_only_unique_roots_for_directories(self):
        single = self.touch("models/z.gguf")
        shard = self.touch("models/a/shard.SAFETENSORS")
        self.touch("models/a/model_index.json")
        root = single.parent
        missing = self.root / "missing"
        non_directory = self.touch("file.txt")
        roots = (root, root, shard.parent, missing, non_directory)
        is_dir = Path.is_dir
        checks = []

        def record_check(path):
            checks.append(path)
            return is_dir(path)

        for validator, expected in ((None, [shard, single]), (lambda path: path == single, [single])):
            with self.subTest(validator=validator), patch.object(Path, "is_dir", record_check):
                checks.clear()
                actual = model_catalog.discover_files(roots, folders=False, validator=validator)
                self.assertEqual(actual, [str(path) for path in expected])
                self.assertCountEqual(checks, [root, shard.parent, missing, non_directory])

    def test_file_discovery_resolves_file_links_without_following_directory_links(self):
        target = self.touch("store/body.gguf")
        self.touch("store/unlisted.gguf")
        missing = self.root / "store/missing.gguf"
        root = self.root / "models"
        root.mkdir()
        try:
            (root / "first.gguf").symlink_to(target)
            (root / "second.gguf").symlink_to(target)
            (root / "broken.gguf").symlink_to(missing)
            (root / "folder.gguf").symlink_to(target.parent, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"Symlinks unavailable: {exc}")

        self.assertEqual(model_catalog.discover_files((root,)), [str(target), str(missing)])

    @unittest.skipUnless(os.name == "nt", "Windows junctions")
    def test_file_discovery_deduplicates_junction_and_nested_roots(self):
        import _winapi

        target = self.touch("store/body.gguf")
        root = self.root / "models"
        root.mkdir()
        junction = root / "linked"
        _winapi.CreateJunction(str(target.parent), str(junction))
        self.addCleanup(junction.rmdir)

        self.assertEqual(model_catalog.discover_files((root, junction)), [str(target)])

    def test_folder_bundle_hides_internal_shards_and_shared_parts(self):
        bundle = self.touch("models/Full/model_index.json").parent
        self.touch("models/Full/transformer/diffusion_pytorch_model-00001.safetensors")
        self.touch("models/Full/vae/model.safetensors")
        single = self.touch("models/日本語 空白/body.gguf")
        self.touch("models/.cache/ignored.safetensors")
        self.touch("models/worker-env/ignored.safetensors")
        actual = model_catalog.discover_files((self.root / "models",), folders=True)
        self.assertEqual(set(actual), {str(bundle), str(single)})

    def test_adapter_validator_rejects_components_and_accepts_its_bundle(self):
        self.touch("models/component.safetensors")
        single = self.touch("models/body.safetensors")
        bundle = self.touch("models/custom/config.yaml").parent
        self.touch("models/custom/part.safetensors")
        actual = model_catalog.discover_files(
            (self.root / "models",),
            folders=True,
            validator=lambda path: path.name == "body.safetensors" or (path / "config.yaml").is_file(),
        )
        self.assertEqual(set(actual), {str(single), str(bundle)})

    def test_labels_keep_relative_subfolders_and_disambiguate_equal_roots(self):
        first = self.touch("one/checkpoints/FT/body.safetensors")
        second = self.touch("two/checkpoints/FT/body.safetensors")
        roots = (self.root / "one/checkpoints", self.root / "two/checkpoints")
        choices = model_catalog.choice_labels((str(first), str(second), str(first)), roots)
        self.assertEqual(len(choices), 2)
        self.assertEqual(len({label for label, _ in choices}), 2)
        self.assertTrue(all(label.startswith("FT/body.safetensors") for label, _ in choices))
        self.assertTrue(all(str(self.root) not in label for label, _ in choices))
        self.assertEqual({value for _, value in choices}, {str(first), str(second)})

    def test_duplicate_relative_labels_share_one_depth_and_keep_missing_current(self):
        roots = (self.root / "a/checkpoints", self.root / "b/checkpoints", self.root / "c/別")
        first = self.touch("a/checkpoints/FT/夜景.gguf")
        second = self.touch("b/checkpoints/ft/夜景.GGUF")
        other = self.touch("a/checkpoints/other/夜景.gguf")
        missing = roots[2] / "FT/夜景.gguf"
        checks = []
        exists = Path.exists

        def record_check(path):
            checks.append(path)
            return exists(path)

        with patch.object(Path, "exists", record_check):
            choices = model_catalog.choice_labels((second, other, first, second), roots, current=str(missing))
        self.assertEqual(checks, [second, other, first, missing])
        self.assertEqual(choices, [
            ("FT/夜景.gguf · a/checkpoints", str(first)),
            ("ft/夜景.GGUF · b/checkpoints", str(second)),
            ("FT/夜景.gguf · c/別 (見つかりません)", str(missing)),
            ("other/夜景.gguf", str(other)),
        ])

    def test_parent_suffixes_are_case_sensitive_even_when_labels_are_not(self):
        first = self.touch("one/Cp/model.gguf")
        second = self.touch("two/cp/MODEL.gguf")
        self.assertEqual(model_catalog.choice_labels((second, first)), [
            ("model.gguf · Cp", str(first)),
            ("MODEL.gguf · cp", str(second)),
        ])

    def test_identical_parents_keep_full_suffixes_even_with_a_shallower_peer(self):
        shallow = self.touch("same/strasse.dat")
        first = self.touch("deep/same/STRASSE.dat")
        second = self.touch("deep/same/Straße.dat")
        deep_parent = "/".join(first.parent.parts)
        shallow_parent = "/".join(shallow.parent.parts)
        self.assertEqual(model_catalog.choice_labels((shallow, second, first)), [
            (f"STRASSE.dat · {deep_parent}", str(first)),
            (f"Straße.dat · {deep_parent}", str(second)),
            (f"strasse.dat · {shallow_parent}", str(shallow)),
        ])

    def test_doubling_duplicate_pairs_at_most_doubles_label_folding(self):
        class CountedName(str):
            def casefold(self):
                nonlocal folds
                folds += 1
                return super().casefold()

        class CountedPath(Path):
            @property
            def name(self):
                return CountedName(super().name)

        paths = [self.touch(f"{root}/{index}.gguf") for index in range(8) for root in ("one", "two")]
        with patch.object(model_catalog, "Path", CountedPath):
            folds = 0
            model_catalog.choice_labels(paths[:8])
            half = folds
            folds = 0
            model_catalog.choice_labels(paths)
        self.assertGreater(half, 0)
        self.assertLessEqual(folds, 2 * half)

    def test_missing_current_is_kept_without_writing_or_substituting(self):
        missing = self.root / "deleted/body.safetensors"
        choices = model_catalog.choice_labels((), (self.root,), current=str(missing))
        self.assertEqual(choices, [("deleted/body.safetensors (見つかりません)", str(missing))])
        self.assertFalse(missing.exists())

    def test_component_uses_library_instead_of_forge_config(self):
        component = SimpleNamespace()
        self.assertIs(model_catalog.configure_component(component), component)
        self.assertTrue(component.do_not_save_to_config)

    def test_overlapping_roots_do_not_reintroduce_bundle_shards(self):
        bundle = self.touch("models/Full/model_index.json").parent
        self.touch("models/Full/transformer/shard.safetensors")
        actual = model_catalog.discover_files((bundle.parent, bundle / "transformer"), folders=True)
        self.assertEqual(actual, [str(bundle)])

    def test_existing_local_asset_choices_use_relative_labels(self):
        path = self.touch("checkpoints/illustration/style.safetensors")
        with patch.object(local_assets, "LIBRARY", self.root / "library.json"):
            choices = local_assets.choices("lora", (self.root / "checkpoints",))
        self.assertEqual(choices, [("illustration/style.safetensors", str(path))])


if __name__ == "__main__":
    unittest.main()
