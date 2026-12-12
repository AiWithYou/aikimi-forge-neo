import unittest

from PIL import Image

from modules_forge.ming_image.core import validate_request


class CoreTests(unittest.TestCase):
    def test_installation_hint_does_not_replace_generation_checks(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from modules_forge.ming_image import core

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
