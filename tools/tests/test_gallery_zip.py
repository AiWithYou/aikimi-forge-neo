"""Exercise gallery ZIP saving with real files and no model or UI startup."""

import csv
import html
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.tests.test_persistence_reliability import source_functions


class GalleryZipTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.target = self.root / "gallery.zip"
        self.image = self.root / "image.png"
        self.image.write_bytes(b"x" * (512 * 1024 + 1))
        self.opts = SimpleNamespace(
            outdir_save=str(self.root), use_save_to_dirs_for_ui=True, samples_format="png",
            save_write_log_csv=False, grid_zip_filename_pattern="gallery",
        )
        self.images = Mock()
        self.images.FilenameGenerator.return_value.apply.return_value = "gallery"
        self.namespace = source_functions(
            "modules/ui_common.py",
            {"save_files", "plaintext_to_html", "update_logfile", "_write_gallery_zip"},
            dict(
                csv=csv, html=html, json=json, os=os, nullcontext=nullcontext,
                shared=SimpleNamespace(opts=self.opts), modules=SimpleNamespace(images=self.images),
                gr=SimpleNamespace(update=dict),
            ),
        )

    def save(self, *pairs):
        self.images.save_image.side_effect = pairs
        data = json.dumps({"index_of_first_image": 0, "batch_size": 1, "infotexts": []})
        gallery = [(SimpleNamespace(width=32, height=24),)] * len(pairs)
        return self.namespace["save_files"](data, gallery, True, -1)

    def test_paths_duplicate_sidecars_metadata_csv_and_return_order(self):
        pairs = []
        for folder in ("春", "秋"):
            directory = self.root / folder
            directory.mkdir()
            image, text = directory / "1.png", directory / "1.txt"
            image.write_bytes(folder.encode())
            text.write_bytes(b"info " + folder.encode())
            pairs.append((str(image), str(text)))
        self.opts.save_write_log_csv = True
        stamp = (2025, 4, 3, 2, 1, 0)
        with patch("time.localtime", return_value=stamp), self.assertWarnsRegex(UserWarning, "Duplicate name"):
            update, message = self.save(*pairs)
        paths = [path for pair in pairs for path in pair]
        self.assertEqual(update, {"value": [str(self.target), *paths], "visible": True})
        relative = os.path.join("春", "1.png")
        self.assertEqual(message, f"<p>Saved: {relative}</p>")
        with (self.root / "log.csv").open(encoding="utf-8", newline="") as log:
            self.assertEqual([row["filename"] for row in csv.DictReader(log)], [relative])
        with zipfile.ZipFile(self.target) as archive:
            self.assertEqual(archive.namelist(), ["春/1.png", "1.txt", "秋/1.png", "1.txt"])
            for info, path in zip(archive.infolist(), paths, strict=True):
                self.assertEqual(archive.read(info), Path(path).read_bytes())
                self.assertEqual(info.date_time, stamp)
                self.assertEqual(info.external_attr >> 16, 0o600)
                self.assertEqual(info.compress_type, zipfile.ZIP_STORED)

    def test_bounded_reads_and_zip64(self):
        self.target.write_bytes(b"old ZIP")
        source = Mock(wraps=self.enterContext(self.image.open("rb")))
        self.namespace["open"] = Mock(return_value=nullcontext(source))
        with patch.object(zipfile, "ZIP64_LIMIT", 1024):
            self.save((str(self.image), None))
        self.assertGreaterEqual(source.read.call_count, 3)
        for call in source.read.call_args_list:
            self.assertEqual(call.args, (256 * 1024,))
        with zipfile.ZipFile(self.target) as archive:
            self.assertEqual(archive.getinfo("image.png").extract_version, 45)
            self.assertEqual(archive.read("image.png"), self.image.read_bytes())

    def test_short_read_or_read_error_preserves_previous_zip(self):
        self.target.write_bytes(b"original")
        for end in (b"", OSError("read failed")):
            with self.subTest(end=end), self.image.open("rb") as stream:
                source = Mock(wraps=stream)
                source.read.side_effect = [b"partial", end]
                self.namespace["open"] = Mock(return_value=nullcontext(source))
                with self.assertRaises(OSError):
                    self.save((str(self.image), None))
                self.assertEqual(self.target.read_bytes(), b"original")
                self.assertCountEqual(self.root.iterdir(), [self.target, self.image])

    def test_write_and_replace_failures_leave_no_partial_files(self):
        def fail_replace(src, dst):
            self.assertEqual(Path(src).parent, self.target.parent)
            self.assertEqual(Path(dst), self.target)
            with zipfile.ZipFile(src) as archive:
                self.assertEqual(archive.read("image.png"), self.image.read_bytes())
            raise OSError("replace failed")

        for name, failure in (("zipfile.ZipFile.open", OSError("write failed")), ("os.replace", fail_replace)):
            with self.subTest(name=name), patch(name, side_effect=failure):
                self.target.write_bytes(b"original")
                with self.assertRaisesRegex(OSError, "failed"):
                    self.save((str(self.image), None))
                self.assertEqual(self.target.read_bytes(), b"original")
                self.assertCountEqual(self.root.iterdir(), [self.target, self.image])

    def test_missing_later_input_leaves_no_new_zip(self):
        with self.assertRaises(FileNotFoundError):
            self.save((str(self.image), str(self.root / "missing.txt")))
        self.assertEqual(list(self.root.iterdir()), [self.image])

    def test_disk_full_even_during_close_removes_temporary_zip(self):
        # Retain the handle so garbage collection cannot hide a missed cleanup.
        handles = []
        create = tempfile.NamedTemporaryFile

        def disk_full(*args, **kwargs):
            temp = create(*args, **kwargs)
            handles.append(temp)
            temp.file.raw.write = Mock(side_effect=OSError("disk full"))
            return temp

        self.target.write_bytes(b"original")
        with patch.object(tempfile, "NamedTemporaryFile", disk_full), self.assertRaisesRegex(OSError, "disk full"):
            self.save((str(self.image), None))
        self.assertEqual(self.target.read_bytes(), b"original")
        self.assertCountEqual(self.root.iterdir(), [self.target, self.image])

    def test_rejects_output_as_input_including_hard_links(self):
        self.target.hardlink_to(self.image)
        for source in (self.target, self.image):
            with self.subTest(source=source):
                with self.assertRaises(shutil.SameFileError):
                    self.save((str(source), None))
                self.assertTrue(self.target.samefile(self.image))
                self.assertEqual(self.image.stat().st_size, 512 * 1024 + 1)
                self.assertCountEqual(self.root.iterdir(), [self.target, self.image])
