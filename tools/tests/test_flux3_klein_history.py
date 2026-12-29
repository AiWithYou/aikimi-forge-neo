"""Persistent FLUX 3 results stay within their output root and are revalidated."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from modules_forge import local_assets
from modules_forge.flux3_klein import history
from modules_forge.flux3_klein.history import History
from modules_forge.flux3_klein.service import Service
from tools.tests.test_flux3_klein_paths import canonical_alias


class HistoryTests(unittest.TestCase):
    def setUp(self):
        history._LIST_CACHE.clear()
        self.addCleanup(history._LIST_CACHE.clear)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve() / "outputs"
        self.root.mkdir()
        self.history = History(self.root)

    def completed(self, number=1, *, references=0):
        identifier = f"{number:032x}"
        directory = self.root / identifier
        directory.mkdir()
        request = {
            "prompt": "a white vase",
            "model": "distilled",
            "precision": "int8",
            "width": 64,
            "height": 64,
            "steps": 16,
            "cfg": 1,
            "seed": number,
            "boxes": [],
            "images": [],
            "reference_sha256": [],
            "pup": False,
        }
        for index in range(references):
            reference = directory / f"reference-{index:02d}.png"
            Image.new("RGB", (64, 64), "red").save(reference)
            request["images"].append(str(reference))
            request["reference_sha256"].append(hashlib.sha256(reference.read_bytes()).hexdigest())
        record = {
            **{key: request[key] for key in ("model", "precision", "width", "height", "steps", "cfg", "seed", "boxes")},
            "prompt": request["prompt"],
            "input_prompt": request["prompt"],
            "reference_hashes": request["reference_sha256"],
            "upsampled": False,
        }
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("flux3_klein", json.dumps(record))
        Image.new("RGB", (64, 64), "white").save(directory / "output.png", pnginfo=metadata)
        record.update(image_path=str(directory / "output.png"), result_path=str(directory / "result.json"))
        for filename, value in (
            ("request.json", request),
            ("result.json", record),
            ("progress.json", {"stage": "complete"}),
        ):
            (directory / filename).write_text(json.dumps(value), encoding="utf-8")
        os.utime(directory, (number, number))
        return identifier, directory

    def test_existing_results_survive_a_new_history_instance_and_select_files(self):
        identifier, directory = self.completed()
        choices = History(self.root).list()
        self.assertEqual([value for _, value in choices], [identifier])
        self.assertIn("a white vase", choices[0][0])
        result = self.history.load(identifier)
        self.assertEqual(result["id"], identifier)
        self.assertEqual(result["files"], [str(directory / "output.png"), str(directory / "result.json")])
        self.assertEqual(result["prompt"], "a white vase")

    def test_repeated_listing_skips_image_validation_even_in_a_new_instance(self):
        identifier, _ = self.completed(references=1)
        choices = self.history.list()
        self.assertEqual([value for _, value in choices], [identifier])
        with (
            patch.object(Image, "open", wraps=Image.open) as opened,
            patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digested,
            patch.object(Service, "validate_result", wraps=Service.validate_result) as validated,
        ):
            self.assertEqual(History(self.root).list(), choices)
            self.assertEqual(self.history.list(), choices)
            self.assertEqual((opened.call_count, digested.call_count, validated.call_count), (0, 0, 0))

    def test_listing_rejects_same_size_and_mtime_replacements(self):
        files = ("output.png", "result.json", "request.json", "progress.json", "reference-00.png", "reference-01.png")
        for number, filename in enumerate(files, 1):
            with self.subTest(filename=filename):
                identifier, directory = self.completed(number, references=2)
                self.assertEqual([value for _, value in self.history.list()], [identifier])
                path = directory / filename
                before = path.stat()
                replacement = directory / "replacement"
                replacement.write_bytes(b"!" + path.read_bytes()[1:])
                os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
                replacement.replace(path)
                self.assertEqual((path.stat().st_size, path.stat().st_mtime_ns), (before.st_size, before.st_mtime_ns))
                self.assertEqual(self.history.list(), [])

    def test_cancel_after_listing_excludes_the_cached_result(self):
        _, directory = self.completed()
        self.assertTrue(self.history.list())
        (directory / "cancel").touch()
        self.assertEqual(self.history.list(), [])

    def test_changes_during_validation_prevent_caching(self):
        validate = Service.validate_result
        for number, filename in enumerate(("progress.json", "cancel", "reference-00.png"), 1):
            with self.subTest(filename=filename):
                self.completed(number, references=1)

                def change(directory, filename=filename):
                    result = validate(directory)
                    (directory / filename).write_bytes(b"{}")
                    return result

                with patch.object(Service, "validate_result", change):
                    self.history.list()
                self.assertFalse(history._LIST_CACHE)
                self.assertEqual(self.history.list(), [])

    def test_cached_lora_is_isolated_from_returned_summaries(self):
        identifier, _ = self.completed()
        result = self.history.load(identifier)
        result["lora"] = {"name": "vase.safetensors", "strength": 0.5}
        with patch.object(Service, "validate_result", return_value=result) as validated:
            for _ in range(2):
                summary = self.history._list_entry(self.root, identifier)
                summary["lora"]["strength"] = 2
            self.assertIn("vase ×0.5", self.history.list()[0][0])
            validated.assert_called_once()

    def test_unavailable_change_time_disables_reuse_and_storage(self):
        self.completed(references=1)
        file_version = local_assets.file_version
        for filename in ("request.json", "reference-00.png"):
            with self.subTest(filename=filename):
                choices = self.history.list()
                self.assertTrue(choices)

                def version(path, filename=filename):
                    size, modified, changed, inode = file_version(path)
                    return size, modified, None if path.name == filename else changed, inode

                with (
                    patch.object(local_assets, "file_version", version),
                    patch.object(Service, "validate_result", wraps=Service.validate_result) as validated,
                ):
                    self.assertEqual(self.history.list(), choices)
                    history._LIST_CACHE.clear()
                    self.assertEqual(self.history.list(), choices)
                    self.assertEqual(validated.call_count, 2)
                    self.assertFalse(history._LIST_CACHE)

    def test_listing_evicts_the_least_recently_used_of_256_entries(self):
        identifiers = [self.completed(number)[0] for number in range(257)]
        for identifier in identifiers[:256]:
            self.history._list_entry(self.root, identifier)
        self.history._list_entry(self.root, identifiers[0])
        self.history._list_entry(self.root, identifiers[256])
        self.assertEqual(len(history._LIST_CACHE), 256)
        with patch.object(Service, "validate_result", wraps=Service.validate_result) as validated:
            self.history._list_entry(self.root, identifiers[0])
            validated.assert_not_called()
            self.history._list_entry(self.root, identifiers[1])
            validated.assert_called_once_with(self.root / identifiers[1])

    def test_record_and_reference_short_names_share_the_canonical_output_root(self):
        identifier, directory = self.completed()
        reference = directory / "input.png"
        Image.new("RGB", (64, 64), "red").save(reference)
        alias = self.root.parent / "OUTPUT~1"
        request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256(reference.read_bytes()).hexdigest()
        request.update(images=[str(alias / identifier / reference.name)], reference_sha256=[digest])
        record = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        record.update(
            image_path=str(alias / identifier / "output.png"),
            result_path=str(alias / identifier / "result.json"),
            reference_hashes=[digest],
        )
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("flux3_klein", json.dumps(record))
        Image.new("RGB", (64, 64), "white").save(directory / "output.png", pnginfo=metadata)
        (directory / "request.json").write_text(json.dumps(request), encoding="utf-8")
        (directory / "result.json").write_text(json.dumps(record), encoding="utf-8")
        with canonical_alias(alias, self.root):
            self.assertEqual(self.history.load(identifier)["id"], identifier)

    def test_newest_fifty_candidates_are_bounded_and_ordered(self):
        for number in range(1, 54):
            self.completed(number)
        choices = self.history.list()
        self.assertEqual(len(choices), 50)
        self.assertEqual([value for _, value in choices], [f"{number:032x}" for number in range(53, 3, -1)])

    def test_unfinished_candidates_do_not_hide_older_completed_results(self):
        identifier, _ = self.completed()
        for number in range(2, 53):
            directory = self.root / f"{number:032x}"
            directory.mkdir()
            os.utime(directory, (number, number))
        self.assertEqual([value for _, value in self.history.list()], [identifier])

    def test_failed_cancelled_incomplete_and_corrupt_results_are_excluded(self):
        mutations = (
            lambda d: (d / "cancel").touch(),
            lambda d: (d / "progress.json").write_text('{"stage":"sampling"}'),
            lambda d: (d / "result.json").write_text('{"status":"error"}'),
            lambda d: (d / "output.png").write_bytes(b"broken"),
            lambda d: (d / "request.json").unlink(),
            lambda d: (d / "result.json").write_text("{"),
        )
        for number, mutate in enumerate(mutations, 1):
            _, directory = self.completed(number)
            mutate(directory)
        self.assertEqual(self.history.list(), [])

    def test_selection_revalidates_after_listing(self):
        identifier, directory = self.completed()
        self.assertTrue(self.history.list())
        with patch.object(Service, "validate_result", wraps=Service.validate_result) as validated:
            self.history.load(identifier)
            self.history.load(identifier)
            self.assertEqual(validated.call_count, 2)
        record = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        record["seed"] += 1
        (directory / "result.json").write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.history.load(identifier)

    def test_nonobject_png_conditions_are_excluded_without_breaking_history(self):
        for number, value in enumerate(([], None, "broken"), 1):
            identifier, directory = self.completed(number)
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("flux3_klein", json.dumps(value))
            Image.new("RGB", (64, 64), "white").save(directory / "output.png", pnginfo=metadata)
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.history.load(identifier)
        self.assertEqual(self.history.list(), [])

    def test_modified_reference_pixels_are_rejected_even_with_the_same_dimensions(self):
        identifier, directory = self.completed(references=1)
        reference = directory / "reference-00.png"
        self.assertTrue(self.history.load(identifier))
        self.assertTrue(self.history.list())
        Image.new("RGB", (64, 64), "blue").save(reference)
        with self.assertRaises(ValueError):
            self.history.load(identifier)
        self.assertEqual(self.history.list(), [])

    def test_external_image_and_reference_paths_are_never_opened(self):
        identifier, directory = self.completed()
        record = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        record["image_path"] = str(self.root.parent / "outside.png")
        (directory / "result.json").write_text(json.dumps(record), encoding="utf-8")
        self.assertEqual(self.history.list(), [])
        with self.assertRaises(ValueError):
            self.history.load(identifier)
        for value in ("../outside", str(directory), "a" * 31, "g" * 32, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.history.load(value)
        record["image_path"] = str(directory / "output.png")
        (directory / "result.json").write_text(json.dumps(record), encoding="utf-8")
        request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
        request["images"] = [str(self.root.parent / "outside.png")]
        (directory / "request.json").write_text(json.dumps(request), encoding="utf-8")
        self.assertEqual(self.history.list(), [])

    def test_symlinked_artifacts_and_directories_are_excluded(self):
        identifier, directory = self.completed(references=1)
        for path in (*directory.iterdir(), directory, self.root):
            self.assertTrue(self.history.list())
            original = path.rename(path.with_name("original"))
            try:
                path.symlink_to(original, target_is_directory=original.is_dir())
            except OSError as error:
                self.skipTest(f"Symlink creation unavailable: {error}")
            with self.subTest(path=path.name):
                self.assertEqual(self.history.list(), [])
                with self.assertRaises(ValueError):
                    self.history.load(identifier)
            path.unlink()
            original.rename(path)
        link = self.root / ("f" * 32)
        link.symlink_to(directory, target_is_directory=True)
        self.assertEqual([value for _, value in self.history.list()], [identifier])
        with self.assertRaises(ValueError):
            self.history.load(link.name)
        alias = self.root.parent / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        self.assertEqual(History(alias).list(), [])

    def test_missing_root_is_empty_and_history_does_not_create_it(self):
        root = self.root / "missing"
        self.assertEqual(History(root).list(), [])
        self.assertFalse(root.exists())


if __name__ == "__main__":
    unittest.main()
