"""FLUX 3 conditioning and header-only checks of the final output size."""

import io
import unittest
from unittest.mock import patch

from PIL import Image

from modules_forge.flux3_klein import conditioning as c


class ConditioningTests(unittest.TestCase):
    def test_expected_output_size_matches_preparation_and_final_crop(self):
        cases = [
            ([], None, None),
            ([], 64, 4096),
            ([(101, 75)], None, None),
            ([(101, 75)], 256, None),
            ([(101, 75)], None, 128),
            ([(101, 75)], 256, 128),
            ([(80, 64)], None, None),
            ([(7, 11)], None, None),
            ([(3840, 2160)], None, None),
            ([(2400, 1200), (64, 80)], None, None),
            ([(64, 80), (101, 75)], 256, 128),
        ]
        for count in range(2, 11):
            cases.append(([(101, 75)] + [(64, 80)] * (count - 1), None, None))
        for sizes, width, height in cases:
            with self.subTest(sizes=sizes, width=width, height=height):
                prepared = c.prepare_images([Image.new("RGB", size) for size in sizes], width, height)
                expected = (prepared.width, prepared.height)
                if prepared.crop is not None:
                    left, top, right, bottom = prepared.crop
                    expected = (right - left, bottom - top)
                self.assertEqual(c.expected_output_size(sizes, width, height), expected)

    def test_expected_output_size_matches_preparation_errors(self):
        cases = [
            ([(64, 64)] * 11, None, None),
            ([(15, 64), (64, 64)], None, None),
            ([(64, 64), (64, 15)], 128, 128),
            ([(32, 64), (64, 64)], None, None),
        ]
        for side in (False, True, 64.0, "64", 48, 65, 4112):
            cases.extend([([], side, None), ([(101, 75)], None, side)])
        for sizes, width, height in cases:
            with self.subTest(sizes=sizes, width=width, height=height):
                with self.assertRaises(ValueError) as original:
                    c.prepare_images([Image.new("RGB", size) for size in sizes], width, height)
                with self.assertRaises(ValueError) as predicted:
                    c.expected_output_size(sizes, width, height)
                self.assertEqual(predicted.exception.args, original.exception.args)

    def test_exif_size_reads_only_the_png_header(self):
        for orientation in (None, *range(1, 9)):
            with self.subTest(orientation=orientation):
                exif = Image.Exif()
                if orientation is not None:
                    exif[274] = orientation
                buffer = io.BytesIO()
                Image.new("RGB", (101, 75)).save(buffer, "PNG", exif=exif)
                with Image.open(buffer) as image:
                    with patch.object(image, "load", side_effect=AssertionError("decoded reference pixels")):
                        size = c.exif_transposed_size(image)
                    self.assertEqual(size, (75, 101) if orientation in {5, 6, 7, 8} else (101, 75))
                    prepared = c.prepare_images([image])
                    self.assertEqual(c.expected_output_size([size]), prepared.references[0].crop(prepared.crop).size)

    def test_single_reference_padding_and_optional_crop(self):
        source = Image.new("RGB", (101, 75), "red")
        prepared = c.prepare_images([source])
        self.assertEqual((prepared.width, prepared.height), (112, 80))
        self.assertEqual(prepared.crop, (5, 2, 106, 77))
        self.assertEqual(prepared.references[0].getpixel((0, 0)), (255, 0, 0))
        explicit = c.prepare_images([source], width=256, height=128)
        self.assertIsNone(explicit.crop)
        self.assertEqual(source.size, (101, 75))

    def test_reference_limits_order_and_resolution(self):
        first = Image.linear_gradient("L").resize((2400, 1200)).convert("RGB")
        second = Image.new("RGB", (64, 80), "blue")
        prepared = c.prepare_images([first, second])
        resized = first.resize((1448, 724), Image.Resampling.LANCZOS)
        self.assertEqual(prepared.references[0], resized.crop((4, 2, 1444, 722)))
        self.assertEqual(c.multi_reference_size(*first.size), prepared.references[0].size)
        self.assertEqual(prepared.references[1].getpixel((0, 0)), (0, 0, 255))
        with self.assertRaises(ValueError):
            c.prepare_images([second] * 11)
        with self.assertRaises(ValueError):
            c.prepare_images([], width=65, height=128)

    def test_exif_orientation_precedes_preparation(self):
        image = Image.new("RGB", (80, 64))
        image.getexif()[274] = 6
        with patch.object(image, "load", side_effect=AssertionError("decoded reference pixels")):
            self.assertEqual(c.exif_transposed_size(image), (64, 80))
        prepared = c.prepare_images([image])
        self.assertEqual((prepared.width, prepared.height), (64, 80))

    def test_edit_boxes_preserve_null_provenance_and_ids(self):
        boxes = [
            {"id": "dog", "desc": "dog", "from": "ref_image_0", "src_bbox": [0.1, 0.2, 0.7, 0.8], "tgt_bbox": None}
        ]
        key, text, locked = c.plan("remove dog", boxes, 1)
        self.assertEqual(key, "i2i_bbox")
        self.assertEqual(locked[0]["src_bbox"], [100, 200, 700, 800])
        self.assertIsNone(locked[0]["tgt_bbox"])
        answer = '<dog> removed [{"id":"dog","from":"target","src_bbox":null,"tgt_bbox":[1,2,3,4],"desc":"brown dog"}]'
        caption, rows = c.split(c.reconcile(answer, locked))
        self.assertEqual(rows[0]["from"], "ref_image_0")
        self.assertIsNone(rows[0]["tgt_bbox"])
        self.assertEqual(rows[0]["desc"], "brown dog")
        self.assertIn("LOCKED BOUNDING-BOX", text)

    def test_reconcile_alias_and_reject_invalid_added_boxes(self):
        locked = [{"id": "obj_1", "bbox": [100, 100, 500, 500], "desc": "red"}]
        answer = '<balloon> and <bad> [{"id":"balloon","bbox":[100,100,500,500],"desc":"red balloon"},{"id":"bad","bbox":[0,0,0,0],"desc":"bad"}]'
        caption, rows = c.split(c.reconcile(answer, locked))
        self.assertIn("<obj_1>", caption)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "obj_1")
        self.assertFalse(c.is_finished("poster [SALE]"))

    def test_normalized_boxes_do_not_accept_nan_or_reversed_coords(self):
        for bbox in ([0, 0, float("nan"), 1], [0.6, 0, 0.1, 1], [0, 0, 1.1, 1]):
            with self.assertRaises(ValueError):
                c.to_canvas([{"id": "obj", "bbox": bbox}])

    def test_pup_policy_and_request(self):
        image = Image.new("RGBA", (1300, 900), (0, 0, 0, 0))
        prepared = c.pup_reference(image, 2)
        self.assertLessEqual(prepared.width * prepared.height, 724**2)
        self.assertEqual(prepared.width % 32, 0)
        self.assertGreaterEqual(prepared.getpixel((0, 0))[0], 250)
        spec = c.pup_request(
            "move it", [image], [{"id": "obj", "from": "ref_image_0", "src_bbox": [0, 0, 1, 1], "tgt_bbox": None}]
        )
        self.assertEqual(spec.system_key, "i2i_bbox")
        self.assertIn("ref_image_0", spec.prompt)
        self.assertEqual(spec.presence_penalty, 0.0)
        self.assertEqual(c.pup_request("cat", []).presence_penalty, 1.5)

    def test_text_window_keeps_padding_and_caps_at_4096(self):
        tokens = {"qwen3vl_4b": [[(i, 1.0) for i in range(4081)] + [(151643, 1.0)] * 79]}
        capped = c.bound_text_tokens(tokens)
        self.assertEqual(len(capped["qwen3vl_4b"][0]), 4096)
        self.assertEqual(len(tokens["qwen3vl_4b"][0]), 4160)

    def test_pup_chat_matches_shipped_empty_thinking_template(self):
        spec = c.pup_request(" cat ", [])
        self.assertEqual(
            c.pup_chat_text(spec, " system "),
            "<|im_start|>system\nsystem<|im_end|>\n"
            "<|im_start|>user\ncat<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )


if __name__ == "__main__":
    unittest.main()
