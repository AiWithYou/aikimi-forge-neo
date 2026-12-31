"""Selection and metadata contracts for the txt2img gallery's Hires button."""

import json
import shutil
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import gradio as gr
from PIL import Image

from modules import ui_tempdir
from tools.tests.test_gpu_ownership import load_function


class Txt2imgUpscaleTests(unittest.TestCase):
    def setUp(self):
        self.gallery = [(Image.new("RGB", (8, 8), color), None) for color in ("white", "red", "blue", "black")]
        for image, _ in self.gallery:
            image.filename = "cache.png"
        self.info = {
            "index_of_first_image": 1,
            "infotexts": ["grid", "first", "second"],
            "saved_paths": ["grid.png", "first.png", "second.png", None],
        }
        self.opts = SimpleNamespace(
            txt2img_upscale_single_batch=False, txt2img_upscale_same_seed=True, hires_button_gallery_insert=True
        )
        self.clear = Mock()
        self.create = Mock(
            return_value=SimpleNamespace(script_args=(), override_settings={}, extra_generation_params={}, close=Mock())
        )
        self.generate = Mock(
            return_value=SimpleNamespace(images=[Image.new("RGB", (16, 16))], infotexts=["new"], comments="")
        )
        self.parse = Mock(return_value={"Seed": 123, "Variation seed": 456})
        namespace = {
            "gr": gr,
            "json": json,
            "closing": closing,
            "ui_tempdir": ui_tempdir,
            "txt2img_create_processing": self.create,
            "infotext_utils": SimpleNamespace(image_from_url_text=lambda row: row[0]),
            "parse_generation_parameters": self.parse,
            "opts": self.opts,
            "modules": SimpleNamespace(scripts=SimpleNamespace(scripts_txt2img=SimpleNamespace(run=self.generate))),
            "shared": SimpleNamespace(opts=self.opts, total_tqdm=SimpleNamespace(clear=self.clear)),
            "plaintext_to_html": lambda value, **_kwargs: value,
        }
        self.upscale = load_function("modules/txt2img.py", "txt2img_upscale_function", namespace)

    def run_upscale(self, index):
        return self.upscale("task", None, self.gallery, index, json.dumps(self.info), *range(9))

    def assert_unchanged(self, result):
        self.assertEqual(result[:3], (gr.skip(), gr.skip(), gr.skip()))
        self.assertTrue(result[3])

    @unittest.skipUnless(shutil.which("node"), "Node.js is required to exercise the submit handler")
    def test_submit_uses_only_the_txt2img_selection(self):
        from tools.tests.test_generation_queue import Img2imgSubmissionTests

        Img2imgSubmissionTests().run_ui_js("""
const other = {classList: {contains: () => true}, parentElement: {offsetParent: true}};
for (const index of [2, -1]) {
    const images = Array.from({length: 4}, (_, i) => ({classList: {contains: () => i === index}}));
    gradioApp = () => ({
        getElementById: () => ({style: {}}),
        querySelectorAll: selector => selector.startsWith("#txt2img_gallery ") ? images : [other],
    });
    const actual = submit_txt2img_upscale("", images, 0, "info", "prompt", [], "", "", "");
    assert.deepEqual(actual, ["task(test)", images, index, "info", "prompt"]);
}
""")

    def test_click_returns_selection_once_and_preserves_outputs_on_error(self):
        source = (Path(__file__).resolve().parents[2] / "modules/ui.py").read_text(encoding="utf-8")
        event = source[source.index("output_panel.button_upscale.click(") :].split("\n\n", 1)[0]
        panel, wrap, txt2img = Mock(), Mock(), Mock()
        namespace = dict(
            gr=gr, output_panel=panel, txt2img=txt2img, wrap_gradio_gpu_call=wrap, txt2img_upscale_inputs=[]
        )
        exec(event, namespace)  # noqa: S102 - exercise the repository's button binding without loading models
        wrap.assert_called_once_with(txt2img.txt2img_upscale, extra_outputs=[gr.skip()] * 3)
        panel.button_upscale.click.return_value.then.assert_not_called()

    def test_rejects_unselected_grid_and_missing_control_info_before_processing(self):
        for index in (None, -1, 0, 3, 4):
            with self.subTest(index=index):
                self.assert_unchanged(self.run_upscale(index))
        for text in (None, "", "  "):
            with self.subTest(text=text):
                self.info["infotexts"] = ["grid", "first", "second", text]
                self.assert_unchanged(self.run_upscale(3))
        self.gallery = self.gallery[:1]
        self.assert_unchanged(self.run_upscale(0))
        self.info = {}
        self.assert_unchanged(self.run_upscale(0))
        self.gallery = []
        self.assert_unchanged(self.run_upscale(-1))
        self.create.assert_not_called()
        self.generate.assert_not_called()

    def test_processing_error_reaches_the_wrapper_after_cleanup(self):
        self.generate.side_effect = RuntimeError("upscale failed")
        with self.assertRaisesRegex(RuntimeError, "upscale failed"):
            self.run_upscale(2)
        self.create.return_value.close.assert_called_once()
        self.clear.assert_called_once()

    def test_empty_result_keeps_source_even_in_replace_mode(self):
        self.opts.hires_button_gallery_insert = False
        self.generate.return_value = SimpleNamespace(images=[], infotexts=["no image"], comments="")
        self.assert_unchanged(self.run_upscale(2))
        self.create.return_value.close.assert_called_once()

    def test_single_result_keeps_source_position_only_in_replace_mode(self):
        self.opts.txt2img_upscale_same_seed = False
        self.opts.txt2img_upscale_single_batch = True
        for insert, target in ((False, 2), (True, 3)):
            with self.subTest(insert=insert):
                self.opts.hires_button_gallery_insert = insert
                update, info, text, _ = self.run_upscale(2)
                self.assertEqual(update["selected_index"], target)
                self.assertEqual(json.loads(info)["infotexts"][target], text)
                self.assertIs(update["value"][target], self.generate.return_value.images[0])
        self.parse.assert_not_called()
        p = self.create.return_value
        self.assertEqual((p.batch_size, p.n_iter), (1, 1))

    def test_batch_selects_first_new_image_and_preserves_grid_and_control_rows(self):
        images = [Image.new("RGB", (16, 16)) for _ in range(3)]
        for i, image in enumerate(images):
            image.already_saved_as = f"new{i}.png"
        self.generate.return_value = SimpleNamespace(
            images=images, infotexts=["new grid", "upscaled", "next"], index_of_first_image=1, comments=""
        )
        update, info, text, _ = self.run_upscale(2)
        self.parse.assert_called_once_with("second", [])
        p = self.create.return_value
        self.assertIs(p.firstpass_image, self.gallery[2][0])
        self.assertEqual((p.seed, p.subseed), (123, 456))
        self.assertEqual(update["selected_index"], 4)
        self.assertIs(update["value"][4], images[1])
        self.info = json.loads(info)
        self.assertEqual(text, "upscaled")
        self.assertEqual(self.info["infotexts"], ["grid", "first", "second", "new grid", text, "next", None])
        self.assertEqual(self.info["saved_paths"][2:], ["second.png", "new0.png", "new1.png", "new2.png", None])
        self.gallery = [row if isinstance(row, tuple) else (row, None) for row in update["value"]]
        self.assert_unchanged(self.run_upscale(3))
        self.assert_unchanged(self.run_upscale(6))
        self.generate.assert_called_once()
