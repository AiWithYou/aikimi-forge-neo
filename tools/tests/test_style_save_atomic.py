from __future__ import annotations

import os
import tempfile
import unittest
from importlib.util import find_spec, module_from_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from modules.styles import PromptStyle, StyleDatabase

HEADER = b"\xef\xbb\xbfname,prompt,negative_prompt\r\n"


class StyleSaveAtomicTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "styles.csv"
        self.original = HEADER + b"Original,keep,negative\r\n"
        self.path.write_bytes(self.original)
        self.database = StyleDatabase([str(self.path)])

    def test_unencodable_prompt_keeps_existing_csv(self):
        self.database.styles["Original"] = self.database.styles["Original"]._replace(prompt="bad\ud800")
        with self.assertRaises(UnicodeEncodeError):
            self.database.save_styles()
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_replace_failure_keeps_original_and_removes_temp(self):
        self.database.styles["Original"] = self.database.styles["Original"]._replace(prompt="new")
        with patch("modules.atomic_file.os.replace", side_effect=OSError("disk write failed")):
            with self.assertRaises(OSError):
                self.database.save_styles()
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertEqual(Path(str(self.path) + ".bak").read_bytes(), self.original)
        self.assertEqual({path.name for path in self.path.parent.iterdir()}, {"styles.csv", "styles.csv.bak"})

    def test_unicode_multiline_prompt_roundtrips_and_keeps_bom_and_backup(self):
        prompt = '日本語, "quoted"\nsecond line'
        self.database.styles["Original"] = self.database.styles["Original"]._replace(prompt=prompt)
        self.database.save_styles()
        self.assertTrue(self.path.read_bytes().startswith(b"\xef\xbb\xbf"))
        self.assertEqual(Path(str(self.path) + ".bak").read_bytes(), self.original)
        restored = StyleDatabase([str(self.path)])
        self.assertEqual(restored.styles["Original"].prompt, prompt)
        self.assertEqual(restored.styles["Original"].negative_prompt, "negative")


class StyleEditorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.default = Path(folder.name) / "styles.csv"
        self.extra = Path(folder.name) / "extra.csv"
        self.default.write_bytes(HEADER + b"Original,keep,negative\r\n")
        self.extra.write_bytes(HEADER + b"Extra,blue,red\r\n")
        self.db = StyleDatabase([self.default, self.extra])

        # Exercise the editor callbacks without starting Gradio or loading models.
        spec = find_spec("modules.ui_prompt_styles")
        self.ui = module_from_spec(spec)
        shared = SimpleNamespace(prompt_styles=self.db)
        with (
            patch.dict("sys.modules", gradio=SimpleNamespace(update=dict)),
            patch.multiple("modules", shared=shared, ui_common=None, ui_components=None, create=True),
        ):
            spec.loader.exec_module(self.ui)

    def test_edit_preserves_external_changes_and_unrelated_backup(self):
        external = HEADER + b"Original,external,edit\r\n"
        self.default.write_bytes(external)
        backup = self.default.with_suffix(".csv.bak")
        backup.write_bytes(b"older backup")
        self.db.styles["STYLES.CSV"] = PromptStyle("STYLES.CSV", "", "", str(self.extra))

        self.ui.save_style("Extra", "green", "yellow")

        self.assertEqual(self.default.read_bytes(), external)
        self.assertEqual(backup.read_bytes(), b"older backup")
        self.assertEqual(self.extra.read_bytes(), HEADER + b"Extra,green,yellow\r\n")
        self.assertEqual(self.extra.with_suffix(".csv.bak").read_bytes(), HEADER + b"Extra,blue,red\r\n")

    def test_delete_last_style_empties_only_its_csv(self):
        original = self.default.read_bytes()
        self.assertEqual(self.ui.delete_style("Extra"), ("", "", ""))
        self.assertEqual(self.extra.read_bytes(), HEADER)
        self.assertEqual(self.extra.with_suffix(".csv.bak").read_bytes(), HEADER + b"Extra,blue,red\r\n")
        self.assertEqual(self.default.read_bytes(), original)
        self.assertFalse(self.default.with_suffix(".csv.bak").exists())
        self.db.reload()
        self.assertNotIn("Extra", self.db.styles)

    def test_duplicate_name_edits_and_deletes_only_the_last_loaded_entry(self):
        self.extra.write_bytes(HEADER + b"Original,second,entry\r\n")
        self.db.reload()
        self.ui.save_style("Original", "edited", "")
        self.db.reload()
        self.assertEqual(self.db.styles["Original"], PromptStyle("Original", "edited", "", str(self.extra)))
        self.ui.delete_style("Original")
        self.db.reload()
        self.assertEqual(self.db.styles["Original"], PromptStyle("Original", "keep", "negative", str(self.default)))

    def test_missing_delete_and_transient_styles_do_not_write(self):
        self.db.styles["Transient"] = PromptStyle("Transient", "", "", "do_not_save")
        with patch("modules.styles.atomic_write_text") as write, patch("modules.styles.shutil.copy") as copy:
            self.assertEqual(self.ui.delete_style("missing"), ("", "", ""))
            self.ui.save_style("Transient", "new", "")
            self.assertEqual(self.db.styles["Transient"].prompt, "new")
            self.ui.delete_style("Transient")
            self.assertNotIn("Transient", self.db.styles)
            write.assert_not_called()
            copy.assert_not_called()

    def test_failed_edit_or_creation_rolls_back_and_can_be_retried(self):
        for name, path in (("Extra", self.extra), ("New", self.default)):
            with self.subTest(name=name):
                before = self.db.styles.copy()
                with patch("modules.atomic_file.os.replace", side_effect=OSError("disk full")):
                    with self.assertRaises(OSError):
                        self.ui.save_style(name, "changed", "")
                self.assertEqual(self.db.styles, before)
                self.ui.save_style(name, "changed", "")
                self.db.reload()
                self.assertEqual(self.db.styles[name], PromptStyle(name, "changed", "", str(path)))

    def test_failed_delete_rolls_back_and_can_be_retried(self):
        before = self.db.styles.copy()
        with patch("modules.atomic_file.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.ui.delete_style("Extra")
        self.assertEqual(self.db.styles, before)
        self.ui.delete_style("Extra")
        self.db.reload()
        self.assertNotIn("Extra", self.db.styles)

    def test_explicit_paths_filter_and_deduplicate_targets(self):
        with patch("modules.styles.atomic_write_text") as write, patch("modules.styles.shutil.copy") as copy:
            self.db.save_styles(paths=[])
            self.db.save_styles(paths=[self.extra, str(self.extra), None, "", "do_not_save"])
            write.assert_called_once_with(str(self.extra), self.extra.read_bytes().decode("utf-8"))
            copy.assert_called_once_with(str(self.extra), f"{self.extra}.bak")

    def test_save_without_targets_still_replaces_every_csv_and_skips_dividers(self):
        originals = {path: path.read_bytes() for path in (self.default, self.extra)}
        self.db.styles["Added"] = PromptStyle("Added", "new", "")
        self.db.styles["Extra"] = self.db.styles["Extra"]._replace(prompt="changed")
        self.db.styles["# EXTRA.CSV"] = PromptStyle("# EXTRA.CSV", "", "", str(self.default))
        with patch("modules.atomic_file.os.replace", wraps=os.replace) as replace:
            self.db.save_styles()
        self.assertCountEqual([call.args[1] for call in replace.call_args_list], [p.resolve() for p in originals])
        for path, original in originals.items():
            self.assertEqual(path.with_suffix(".csv.bak").read_bytes(), original)
        self.assertEqual(self.default.read_bytes(), originals[self.default] + b"Added,new,\r\n")
        self.assertEqual(self.extra.read_bytes(), HEADER + b"Extra,changed,red\r\n")


if __name__ == "__main__":
    unittest.main()
