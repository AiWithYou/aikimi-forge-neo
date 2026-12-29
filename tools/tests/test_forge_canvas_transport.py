"""Image fidelity and cache boundaries for the lightweight canvas transport."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from modules_forge.forge_canvas.canvas import CachedCanvasFile, LogicalImage


class CanvasTransportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="canvas-transport-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.component = LogicalImage(numpy=False, file_transport=True)
        self.component.GRADIO_CACHE = str(self.root / "cache")
        self.image = Image.new("RGBA", (31, 23), (120, 40, 210, 75))

    def test_file_roundtrip_preserves_alpha_and_uses_a_short_reference(self):
        payload = self.component.postprocess(self.image)
        self.assertTrue(payload.startswith("forge-file:"))
        self.assertLess(len(payload), 1024)
        reference = json.loads(payload.removeprefix("forge-file:"))
        self.assertIn("gradio_api/file=", reference["url"])
        self.assertEqual(self.component.preprocess(payload).tobytes(), self.image.tobytes())

    def test_rejects_existing_image_outside_its_cache(self):
        outside = self.root / "private.png"
        self.image.save(outside)
        payload = "forge-file:" + json.dumps({"path": str(outside), "url": "/ignored"})
        with self.assertRaisesRegex(ValueError, "cache file"):
            self.component.preprocess(payload)

    def test_file_component_rejects_inline_payload(self):
        with self.assertRaisesRegex(ValueError, "Invalid canvas"):
            self.component.preprocess("data:image/png;base64,AAAA")
        self.assertIsNone(self.component.preprocess(""))

    def test_forge_redirected_temp_cache_is_accepted_only_after_emitting_the_file(self):
        redirected = self.root / "forge-temp.png"
        self.image.save(redirected)
        with patch("gradio.processing_utils.save_pil_to_cache", return_value=str(redirected)):
            payload = self.component.postprocess(self.image)
        self.assertEqual(self.component.preprocess(payload).tobytes(), self.image.tobytes())
        other = LogicalImage(numpy=False, file_transport=True)
        with self.assertRaisesRegex(ValueError, "cache file"):
            other.preprocess(payload)

    def test_cached_png_is_issued_only_by_the_component_that_received_it(self):
        path = self.root / "背景 #1.png"
        self.image.save(path)
        self.image.info["parameters"] = "previous image"
        self.component.postprocess(self.image)
        with patch("gradio.processing_utils.save_pil_to_cache") as save:
            payload = self.component.postprocess(CachedCanvasFile(path))
        save.assert_not_called()
        self.assertTrue(payload.startswith("forge-file:"))
        reference = json.loads(payload.removeprefix("forge-file:"))
        self.assertEqual(reference["path"], str(path.resolve()))
        self.assertIn("%20%231.png", reference["url"])
        with self.component.preprocess(payload) as actual:
            self.assertEqual(actual.tobytes(), self.image.tobytes())
            self.assertEqual(actual.info, {})
        other = LogicalImage(numpy=False, file_transport=True)
        with self.assertRaisesRegex(ValueError, "cache file"):
            other.preprocess(payload)

    def test_reemitting_cached_png_uses_a_distinct_url_for_the_same_file(self):
        path = self.root / "preview.png"
        self.image.save(path)
        first = self.component.postprocess(CachedCanvasFile(path))
        second = self.component.postprocess(CachedCanvasFile(path))
        first_ref = json.loads(first.removeprefix("forge-file:"))
        second_ref = json.loads(second.removeprefix("forge-file:"))
        self.assertEqual(first_ref["path"], second_ref["path"])
        self.assertNotEqual(first_ref["url"], second_ref["url"])
        for payload in (first, second):
            with self.component.preprocess(payload) as actual:
                self.assertEqual(actual.tobytes(), self.image.tobytes())

    def test_cached_png_requires_an_existing_file_and_explicit_wrapper(self):
        path = self.root / "preview.png"
        for invalid in (path, self.root):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.component.postprocess(CachedCanvasFile(invalid))
        self.image.save(path)
        for raw in (str(path), path):
            with self.subTest(raw=raw), self.assertRaises(TypeError):
                self.component.postprocess(raw)

    def test_cached_png_falls_back_to_inline_without_carrying_over_metadata(self):
        path = self.root / "preview.png"
        self.image.save(path)
        component = LogicalImage(numpy=False)
        component.infotext = {"parameters": "previous image"}
        payload = component.postprocess(CachedCanvasFile(str(path)))
        self.assertTrue(payload.startswith("data:image/png;base64,"))
        with component.preprocess(payload) as actual:
            self.assertEqual(actual.tobytes(), self.image.tobytes())
            self.assertEqual(actual.info, {})

    def test_initial_images_work_with_both_transports(self):
        for file_transport in (False, True):
            with self.subTest(file_transport=file_transport):
                component = LogicalImage(numpy=False, file_transport=file_transport, value=self.image)
                self.assertEqual(component.preprocess(component.value).tobytes(), self.image.tobytes())

    def test_legacy_numpy_transport_is_unchanged(self):
        pixels = np.asarray(self.image)
        component = LogicalImage(numpy=True)
        payload = component.postprocess(pixels)
        self.assertTrue(payload.startswith("data:image/png;base64,"))
        np.testing.assert_array_equal(component.preprocess(payload), pixels)


if __name__ == "__main__":
    unittest.main()
