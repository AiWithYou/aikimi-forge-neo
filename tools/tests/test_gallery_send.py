"""Send the selected gallery row to the image and infotext handlers independently."""

import json
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import gradio as gr

from tools.tests.chromium_helpers import cdp_page, find_chromium
from tools.tests.test_gpu_ownership import load_function

ROOT = Path(__file__).resolve().parents[2]


def send_events(elem_id, *, image=True):
    button = Mock()
    gallery = gr.Gallery(elem_id=elem_id, type="pil")
    binding = SimpleNamespace(
        paste_button=button,
        tabname="img2img",
        source_tabname="txt2img",
        source_image_component=gallery,
        source_text_component=None,
        override_settings_component=None,
        paste_field_names=["Extension"],
    )
    destination = {
        "init_img": "image" if image else None,
        "fields": [(name, name) for name in ("Prompt", "Seed", "CFG scale", "Extension")],
        "override_settings_component": None,
    }
    opts = SimpleNamespace(send_image_info_not_ui=True, send_seed=False, send_cfg=True)
    connect = load_function(
        "modules/infotext_utils.py",
        "_connect_paste_params_buttons",
        {
            "gr": gr,
            "json": json,
            "Any": Any,
            "partial": partial,
            "ParamBinding": SimpleNamespace,
            "image_from_url_text": Mock(),
            "paste_fields": {binding.tabname: destination},
            "shared": SimpleNamespace(opts=opts),
        },
    )
    connect(binding)
    return [call.kwargs for call in button.click.call_args_list]


class GallerySendTests(unittest.TestCase):
    def test_image_and_infotext_remain_independent(self):
        image, info = send_events("txt2img_gallery")
        self.assertEqual(image["outputs"], ["image"])
        self.assertEqual(info["outputs"], ["Prompt", "CFG scale", "Extension"])
        self.assertEqual(image["inputs"], info["inputs"])
        self.assertEqual(image["js"], info["js"])
        self.assertEqual(send_events("txt2img_gallery", image=False)[0]["js"], info["js"])
        for event in (image, info):
            self.assertTrue(event.get("preprocess", True))

    def test_send_uses_source_gallery_even_with_extra_gradio_arguments(self):
        chromium = find_chromium()
        if not chromium:
            self.skipTest("Chrome or Chromium is not installed")
        with cdp_page(chromium, "about:blank") as page:
            for script in ("script.js", "javascript/ui.js"):
                page.evaluate((ROOT / script).read_text(encoding="utf-8"))
            page.evaluate("""
                document.body.innerHTML = '<div class="tabitem" style="display: block;"></div>';
                function addGallery(id, selected) {
                    const gallery = document.createElement("div");
                    gallery.id = id;
                    gallery.className = "gradio-gallery";
                    const button = '<button class="thumbnail-item thumbnail-small"></button>';
                    gallery.innerHTML = '<div class="thumbnails">' + button.repeat(2) + '</div>';
                    gallery.querySelectorAll("button")[selected].classList.add("selected");
                    document.querySelector(".tabitem").append(gallery);
                    return gallery;
                }
                const other = addGallery("other_gallery", 0);
                const source = addGallery("txt2img_gallery", 1);
            """)
            for elem_id in ("txt2img_gallery", """ext:1.["'\\] 画像"""):
                page.evaluate(f"source.id = {json.dumps(elem_id)}")
                for event in send_events(elem_id):
                    with self.subTest(elem_id=elem_id, target=event["outputs"]):
                        js = event["js"]
                        self.assertEqual(page.evaluate(f'({js})([10, 20], "other_gallery", 42)'), [[20]])
                        self.assertEqual(page.evaluate(f"({js})([10])"), [[10]])
                        self.assertEqual(page.evaluate(f"({js})([])"), [None])
            page.evaluate('source.querySelector(".selected").classList.remove("selected")')
            page.evaluate('other.querySelector("button").classList.remove("selected")')
            page.evaluate('other.querySelector("button:last-child").classList.add("selected")')
            self.assertEqual(page.evaluate("extract_image_from_gallery([10, 20], source.id)"), [[10]])
            no_id = send_events(None)[0]["js"]
            self.assertEqual(page.evaluate(f'({no_id})([10, 20], "absent")'), [[20]])
            self.assertEqual(page.evaluate("extract_image_from_gallery([10, 20])"), [[20]])
            self.assertEqual(page.evaluate("extract_image_from_gallery([10, 20], {})"), [[20]])
