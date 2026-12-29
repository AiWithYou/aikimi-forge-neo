import errno
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from modules_forge.ming_image import core
from modules_forge.ming_image.core import validate_request


class CheckoutPathsTests(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.checkout = base / "ComfyUI"
        self.git = self.checkout / ".git"
        self.git.mkdir(parents=True)
        self.nested = self.checkout / "comfy" / "extras"
        self.nested.mkdir(parents=True)
        (self.nested / "nodes.py").touch()

    def test_clean_nested_checkout(self):
        core.check_checkout_paths(self.checkout)

    def test_missing_git_directory(self):
        self.git.rmdir()
        with self.assertRaisesRegex(core.MingImageError, "Git チェックアウトが見つかりません"):
            core.check_checkout_paths(self.checkout)

    def _assert_symlink_rejected(self, target):
        link = self.nested / "link"
        try:
            link.symlink_to(target, target_is_directory=target.is_dir())
        except OSError as error:
            if error.errno in (errno.EACCES, errno.EPERM, errno.ENOTSUP) or getattr(error, "winerror", None) == 1314:
                self.skipTest(str(error))
            raise
        self.addCleanup(link.unlink)
        with self.assertRaisesRegex(core.MingImageError, "リンクやジャンクション"):
            core.check_checkout_paths(self.checkout)

    def test_nested_file_symlink_is_rejected(self):
        self._assert_symlink_rejected(self.nested / "nodes.py")

    def test_nested_directory_symlink_is_rejected(self):
        self._assert_symlink_rejected(self.git)

    @unittest.skipUnless(os.name == "nt", "Windows junctions")
    def test_nested_live_and_dangling_junctions_are_rejected(self):
        import _winapi

        target = self.checkout.parent / "outside"
        target.mkdir()
        link = self.nested / "junction"
        _winapi.CreateJunction(str(target), str(link))
        self.addCleanup(link.rmdir)
        for dangling in (False, True):
            with self.subTest(dangling=dangling):
                if dangling:
                    target.rmdir()
                with self.assertRaisesRegex(core.MingImageError, "リンクやジャンクション"):
                    core.check_checkout_paths(self.checkout)

    def test_nested_scandir_permission_error_propagates(self):
        denied = self.git / "objects"
        denied.mkdir()
        scandir = os.scandir

        def guarded_scandir(folder):
            if Path(folder) == denied:
                raise PermissionError("denied")
            return scandir(folder)

        with patch.object(os, "scandir", guarded_scandir), self.assertRaisesRegex(PermissionError, "denied"):
            core.check_checkout_paths(self.checkout)

    def test_scan_does_not_recheck_entries_by_path(self):
        with (
            patch.object(core, "safe_model_root") as safe_root,
            patch.object(core, "_linked", return_value=False) as linked,
            patch.object(Path, "lstat") as lstat,
        ):
            core.check_checkout_paths(self.checkout)
        safe_root.assert_called_once_with(self.git)
        linked.assert_not_called()
        lstat.assert_not_called()


class CoreTests(unittest.TestCase):
    def test_installation_hint_does_not_replace_generation_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            weight = root / "weight"
            weight.write_bytes(b"abc")
            spec = {"path": "weight", "size": 3, "sha256": "0" * 64}
            record = dict(size=3, mtime_ns=weight.stat().st_mtime_ns, sha256=spec["sha256"])
            receipt = dict(schema_version=2, model_id=core.MODEL_ID, model_revision=core.MODEL_REVISION, files={"weight": record})
            with patch.object(core, "model_specs", return_value=[spec]), patch.object(core, "runtime_ready", return_value=True):
                self.assertFalse(core.weights_installed(root, {}))
                (root / core.RECEIPT).write_text(json.dumps(receipt))
                self.assertTrue(core.weights_installed(root, {}))
                self.assertFalse(core.model_ready(root, {}))
                weight.write_bytes(b"longer")
                self.assertFalse(core.weights_installed(root, {}))

    def test_defaults(self):
        r = validate_request({"prompt": "layout"})
        self.assertEqual((r["steps"], r["shift"], r["cfg"]), (12, 1.15, 1))

    def test_width(self):
        for w in (511, 513, 3088, True):
            with self.subTest(w=w), self.assertRaises(ValueError):
                validate_request({"prompt": "layout", "width": w})

    def test_edit_reference_limit(self):
        refs = [Image.new("RGB", (16, 16))] * 8
        value = dict(prompt="edit", mode="img2img", images=refs)
        self.assertEqual(validate_request(value)["images"], refs)
        with self.assertRaises(ValueError):
            validate_request({**value, "images": refs + refs})

    def test_cfg_bounds(self):
        for invalid in (0, 0.5, 20.1):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "CFG"):
                validate_request({"prompt": "layout", "cfg": invalid})
        for valid in (1.0, 20.0):
            self.assertEqual(validate_request({"prompt": "layout", "cfg": valid})["cfg"], valid)
