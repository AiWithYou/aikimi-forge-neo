import unittest
from pathlib import Path


class ContractTests(unittest.TestCase):
    def test_tab_registered(self):
        assert "ming_image_studio" in Path("extensions-builtin/aikimi-ui/javascript/aikimi_tabs.js").read_text(
            encoding="utf-8"
        )

    def load_module(self):
        import importlib.util
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        callbacks = SimpleNamespace(on_ui_tabs=lambda fn: None, on_app_started=lambda fn: None)
        path = Path("extensions-builtin/ming-image-studio/scripts/ming_image_studio.py")
        spec = importlib.util.spec_from_file_location("test_ming_controls", path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"modules.script_callbacks": callbacks}):
            spec.loader.exec_module(module)
        return module

    def build_screen(self):
        return self.load_module().on_ui_tabs()[0]

    def test_displaying_profiles_does_not_start_a_runtime_or_hash_weights(self):
        from unittest.mock import patch

        ui = self.load_module()
        with (
            patch.object(ui.core, "runtime_ready", side_effect=AssertionError("runtime probe during UI creation")),
            patch.object(ui.core.local_assets, "file_identity", side_effect=AssertionError("read model weights")),
        ):
            self.assertIn("26.7 GB", ui.readiness("vram24g_hq"))
            self.assertIn("18.2 GB", ui.readiness("vram16g_hq"))

    def test_refresh_keeps_existing_checkpoints_only(self):
        from unittest.mock import patch

        ui = self.load_module()
        official = ("標準モデル", "official")
        custom = "local.safetensors"
        grouped = {"dit": [official, (custom, custom)], "text": [official]}
        with patch.object(ui.checkpoints, "inventories", return_value=grouped) as inventories:
            dit, text = ui.refresh_checkpoints(custom, "deleted.safetensors")
        inventories.assert_called_once_with(ui.core.MODEL_ROOT)
        self.assertEqual(dit["choices"], grouped["dit"])
        self.assertEqual(text["choices"], grouped["text"])
        self.assertEqual(dit["value"], custom)
        self.assertEqual(text["value"], "official")

    def test_tab_loads_both_checkpoint_lists_once(self):
        from unittest.mock import patch

        ui = self.load_module()
        official = ("標準モデル", "official")
        grouped = {
            "dit": [official, ("model.safetensors", "model.safetensors")],
            "text": [official, ("encoder.safetensors", "encoder.safetensors")],
        }
        with patch.object(ui.checkpoints, "inventories", return_value=grouped) as inventories:
            blocks, _, _ = ui.on_ui_tabs()[0]
        self.addCleanup(blocks.close)
        inventories.assert_called_once_with(ui.core.MODEL_ROOT)
        choices = {item.label: item.choices for item in blocks.blocks.values() if isinstance(item, ui.gr.Dropdown)}
        self.assertEqual(choices["DiT"], grouped["dit"])
        self.assertEqual(choices["テキストエンコーダー"], grouped["text"])

    def test_shared_job_status(self):
        from unittest.mock import patch

        ui = self.load_module()
        for state in ("running", "complete", "cancelled", "stopping", "error"):
            record = dict(status=state, stage="sampling", current=1, total=4, image_path="output.png")
            with self.subTest(state=state), patch.object(ui.SERVICE, "poll", return_value=record):
                _, html, _ = ui.poll("job")
                self.assertIn('data-aikimi-source="ming_image"', html)
                self.assertIn(f'data-stage="{state if state != "stopping" else "running"}"', html)
                if state == "running":
                    self.assertIn('data-progress="0.25"', html)
        script = Path("extensions-builtin/aikimi-ui/javascript/aikimiStatus.js").read_text(encoding="utf-8")
        self.assertIn('ming_image: "Ming Image"', script)

    def test_build_controls(self):
        blocks, label, tab_id = self.build_screen()
        self.addCleanup(blocks.close)
        cfg, = (item for item in blocks.blocks.values() if getattr(item, "label", None) == "CFG")
        self.assertEqual((cfg.minimum, cfg.maximum), (1, 20))
        self.assertEqual((label, tab_id), ("Ming Image", "ming_image_studio"))
        self.assertTrue(any(getattr(item, "elem_id", None) == "ming-image-modes" for item in blocks.blocks.values()))

    def test_mobile_template_and_edit_mode(self):
        import gradio as gr

        from tools.tests.chromium_helpers import cdp_page, find_chromium, reserve_local_port

        chromium = find_chromium()
        if not chromium:
            self.skipTest("Chrome or Chromium is not installed")
        blocks, _, _ = self.build_screen()
        self.addCleanup(blocks.close)
        # Wait for a Gradio round trip before exercising the first button.
        with blocks:
            ready = gr.HTML(visible="hidden", elem_id="ming-test-ready")
            blocks.load(lambda: "ready", outputs=ready, api_visibility="private", queue=False)
        css = "\n".join(
            Path(p).read_text(encoding="utf-8")
            for p in (
                "style.css",
                "extensions-builtin/aikimi-ui/style.css",
                "extensions-builtin/ming-image-studio/style.css",
            )
        )
        _, url, _ = blocks.launch(
            server_name="127.0.0.1", server_port=reserve_local_port(), prevent_thread_lock=True, quiet=True, css=css
        )
        with cdp_page(chromium, url) as page:
            page.send(
                "Emulation.setDeviceMetricsOverride", dict(width=390, height=900, deviceScaleFactor=1, mobile=False)
            )
            self.assertTrue(page.wait_for("#ming-test-ready", "element.textContent.trim() === 'ready'"))
            self.assertTrue(page.wait_for("#ming-image-prompt textarea", "element.getBoundingClientRect().width > 0"))
            self.assertTrue(page.evaluate("document.querySelector('#ming-image-prompt').getBoundingClientRect().top < 350"))
            self.assertTrue(page.evaluate("!document.querySelector('#ming-image-negative-prompt').getClientRects().length"))
            page.evaluate("""window.choose = name => [...document.querySelectorAll('#ming-image-image-ui button')]
                .find(b=>b.textContent.trim()===name).click();choose('テンプレート')""")
            self.assertTrue(page.wait_for("#ming-image-templates", "element.getClientRects().length"))
            page.evaluate("choose('Figma 風 JSON')")
            self.assertTrue(page.wait_for("#ming-image-prompt textarea", "element.value.includes('FRAME')"))
            page.evaluate("choose('透過アセット')")
            self.assertTrue(page.wait_for("#ming-image-transparent input", "element.checked"))
            page.evaluate("choose('2560×1440')")
            self.assertTrue(page.wait_for("#ming-image-width input", "element.value==='2560'"))
            page.evaluate("choose('幅と高さを入れ替え')")
            self.assertTrue(page.wait_for("#ming-image-width input", "element.value==='1440'"))
            self.assertTrue(page.wait_for("#ming-image-height input", "element.value==='2560'"))
            page.evaluate("document.querySelector('#ming-image-img2img-button').click()")
            self.assertTrue(
                page.wait_for("#ming-image-references-gallery", "element.getBoundingClientRect().height > 0")
            )
            self.assertTrue(
                page.evaluate("document.querySelector('#ming-image-actions').getBoundingClientRect().right <= 390")
            )
