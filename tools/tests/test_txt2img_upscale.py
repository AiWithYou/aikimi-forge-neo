"""Selection and metadata contracts for the txt2img gallery's Hires button."""

import json
import shutil
import unittest
from contextlib import closing
from copy import copy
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
const CSS = {escape(id) { assert.equal(id, "txt2img_gallery"); return id; }};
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

    def test_grids_only_show_main_and_keep_all_grid_rows_ineligible(self):
        for insert, start in ((False, 2), (True, 3)):
            for count in (1, 3):
                with self.subTest(insert=insert, count=count):
                    self.opts.hires_button_gallery_insert = insert
                    grids = [Image.new("RGB", (16, 16)) for _ in range(count)]
                    self.generate.return_value = SimpleNamespace(
                        images=grids,
                        infotexts=["main", "sub", "sub", "hidden"],
                        comments="",
                        index_of_first_image=1,
                        upscale_grid_indices=list(range(1, count)),
                    )
                    update, info, text, _ = self.run_upscale(2)
                    self.assertEqual(update.get("selected_index"), start)
                    self.assertIs(update["value"][start], grids[0])
                    self.assertEqual(text, "main")
                    snapshot = self.gallery, self.info
                    self.info = json.loads(info)
                    self.gallery = [row if isinstance(row, tuple) else (row, None) for row in update["value"]]
                    self.assertIsNone(self.info["infotexts"][-1])
                    self.assertEqual(self.info["upscale_grid_indices"], list(range(start, start + count)))
                    for i in range(start, start + count):
                        self.assert_unchanged(self.run_upscale(i))
                    self.gallery, self.info = snapshot

    def test_invalid_first_image_index_keeps_source(self):
        for index in (-1, 2, None):
            with self.subTest(index=index):
                self.generate.return_value.index_of_first_image = index
                self.assert_unchanged(self.run_upscale(2))

    def test_xyz_ignores_failed_cells_and_nested_grids_and_keeps_save_boundary(self):
        def cell(x, _y, _z, *_axes):
            return SimpleNamespace(
                width=8,
                height=8,
                seed=x,
                prompt="p",
                comments="",
                images=[Image.new("RGB", (8, 8))] if x else [],
                infotexts=[f"cell {x}"],
                index_of_first_image=int(x == 1),
            )

        namespace = dict(
            Image=Image,
            copy=copy,
            logger=Mock(),
            state=SimpleNamespace(),
            Processed=lambda _p, images: SimpleNamespace(images=images),
            images=SimpleNamespace(GridAnnotation=str, image_grid=lambda _images, rows: Image.new("RGB", (24, 8))),
        )
        draw = load_function("scripts/xyz_grid.py", "draw_xyz_grid", namespace)
        p = SimpleNamespace(n_iter=1, txt2img_upscale=True)

        def plot(xs):
            return draw(p, xs, [0], [0], [], [], [], cell, False, True, True, "x", "y", 0)

        self.assertEqual(plot([0, 0]).images, [])
        result = plot([0, 1, 2])
        self.assertEqual(result.index_of_first_image, 1)
        self.generate.return_value = result
        update, info, text, _ = self.run_upscale(2)
        self.assertEqual(json.loads(info)["upscale_grid_indices"], [3, 4, 6])
        self.assertEqual(update["selected_index"], 7)
        self.assertEqual(text, "cell 2")

    def test_xyz_ui_metadata_does_not_attach_hidden_cells_to_extra_images(self):
        class Metadata(SimpleNamespace):
            def __getattr__(self, _name):
                return None

        record = Metadata(
            all_prompts=["p"],
            all_negative_prompts=[""],
            images=[Image.new("RGB", (8, 8)) for _ in range(3)],
            extra_images=[Image.new("RGB", (8, 8))],
            infotexts=["main", "sub1", "sub2", "hidden"],
            index_of_first_image=1,
            upscale_grid_indices=[1, 2],
        )
        serialize = load_function("modules/processing.py", "js", {"json": json, "ui_tempdir": ui_tempdir})
        self.assertNotIn("upscale_grid_indices", json.loads(serialize(record)))
        data = json.loads(serialize(record, include_saved_paths=True))
        self.assertEqual(data["index_of_first_image"], 1)
        self.assertEqual(data["infotexts"], ["main", "sub1", "sub2"])
        self.assertEqual(data["upscale_grid_indices"], [1, 2])
        self.info = data
        self.assert_unchanged(self.run_upscale(1))
        self.assert_unchanged(self.run_upscale(3))
        self.generate.assert_not_called()

        record.images = []
        record.extra_images = []
        record.infotexts = ["grid", "Seed: 41", "Seed: 42"]
        hidden = json.loads(serialize(record, include_saved_paths=True))
        self.assertEqual(hidden["infotexts"], record.infotexts)
        record.extra_images = [Image.new("RGB", (8, 8))]
        for indices in ([1, 2], None):
            with self.subTest(indices=indices):
                record.upscale_grid_indices = indices
                control = json.loads(serialize(record, include_saved_paths=True))
                self.assertEqual(control["infotexts"], [])
                self.assertEqual(len(control["saved_paths"]), 1)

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
