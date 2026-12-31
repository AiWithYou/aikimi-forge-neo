"""Run isolated contracts against a normally initialized CPU Forge application."""

import base64
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch


class ApplicationTests(unittest.TestCase):
    def test_model_and_postprocessing_libraries_load_on_demand(self):
        deferred = {
            "av", "backend.loader", "diffusers", "facexlib", "scipy.stats",
            "skimage.exposure", "spandrel", "spandrel_extra_arches", "torchsde", "transformers",
        }
        self.assertEqual(deferred & startup_modules, set())

    def test_forge_loader_dispatches_bundled_components_without_importing_the_pipeline(self):
        from backend import args, loader

        indexes = list(Path(loader.HF).rglob("model_index.json"))
        self.assertTrue(indexes)
        for index in indexes:
            guess = SimpleNamespace(huggingface_repo=str(index.parent.relative_to(loader.HF)))
            weights = {"text_encoder": object(), "vae": object()}
            specs = json.loads(index.read_text(encoding="utf-8"))
            expected = [
                call(guess, name, *spec, str(index.parent), weights.get(name))
                for name, spec in specs.items()
                if isinstance(spec, list) and len(spec) == 2
            ]
            engine = Mock(matched_guesses=[type(guess)])
            with (
                self.subTest(index=index),
                patch.object(args, "dynamic_args"),
                patch.object(loader, "split_state_dict", return_value=(weights, guess)),
                patch.object(loader, "load_huggingface_component", return_value=None) as component,
                patch.object(loader, "possible_models", [engine]),
                patch.dict(sys.modules, {"diffusers": None}),
            ):
                self.assertIs(loader.forge_loader(self.root / "sample.safetensors"), engine.return_value)
                self.assertEqual(component.call_args_list, expected)

    def test_forge_loader_reports_missing_and_invalid_local_indexes(self):
        from backend import args, loader

        guess = SimpleNamespace(huggingface_repo="missing")
        index = self.root / guess.huggingface_repo / "model_index.json"
        with (
            patch.object(args, "dynamic_args"),
            patch.object(loader, "HF", self.root),
            patch.object(loader, "split_state_dict", return_value=({}, guess)),
            patch.dict(sys.modules, {"diffusers": None}),
        ):
            with self.assertRaisesRegex(FileNotFoundError, r"model_index\.json"):
                loader.forge_loader(self.root / "sample.safetensors")
            index.parent.mkdir()
            for data in (b"{", b"\xff"):
                index.write_bytes(data)
                with self.subTest(data=data), self.assertRaisesRegex(OSError, r"model_index\.json"):
                    loader.forge_loader(self.root / "sample.safetensors")

    def test_generation_request_models_keep_parameter_names_and_defaults(self):
        from modules.api.models import StableDiffusionImg2ImgProcessingAPI, StableDiffusionTxt2ImgProcessingAPI

        self.assertNotIn("inflection", sys.modules)
        for model in (StableDiffusionTxt2ImgProcessingAPI, StableDiffusionImg2ImgProcessingAPI):
            with self.subTest(model=model.__name__):
                for key, field in model.model_fields.items():
                    self.assertEqual(key, field.alias)
                    self.assertEqual(key, key.lower())
                request = model(prompt="a teapot", override_settings={"key": "value"})
                self.assertEqual(request.sampler_index, "Euler")
                self.assertFalse(request.save_images)
                self.assertEqual(request.override_settings["key"], "value")
                self.assertNotIn("outpath_samples", model.model_fields)
        request = StableDiffusionImg2ImgProcessingAPI(init_images=["a"], include_init_images=True)
        self.assertEqual(request.denoising_strength, 0.75)
        self.assertNotIn("include_init_images", request.model_dump())

    def test_face_helper_uses_configured_model_directory(self):
        from modules import face_restoration_utils, shared

        with (
            patch.object(shared.cmd_opts, "gfpgan_models_path", str(self.root)),
            patch("facexlib.utils.face_restoration_helper.FaceRestoreHelper") as helper,
        ):
            face_restoration_utils.create_face_helper("cpu")
        self.assertEqual(helper.call_args.kwargs["model_rootpath"], str(self.root))

    def test_brownian_tree_uses_forge_rng_with_repeatable_seeds(self):
        import torch
        from k_diffusion.sampling import BrownianTreeNoiseSampler

        from modules import devices, rng

        x = torch.zeros(2, 1, 4, 4)
        with patch.object(devices, "randn_local", wraps=rng.randn_local) as randn:
            first = BrownianTreeNoiseSampler(x, 0.1, 1.0, seed=[42, 7], cpu=True)
            second = BrownianTreeNoiseSampler(x, 0.1, 1.0, seed=[42, 7], cpu=True)
            self.assertTrue(torch.equal(first(1.0, 0.5), second(1.0, 0.5)))
            self.assertTrue(randn.called)

    def test_forge_releases_the_previous_upscaler_and_face_models(self):
        import weakref
        from unittest.mock import Mock

        from modules import gfpgan_model, modelloader, sd_models, shared
        from modules.esrgan_model import UpscalerESRGAN

        class Model:
            def to(self, _device):
                return self

        upscaler = UpscalerESRGAN(str(self.root))
        restorer = gfpgan_model.FaceRestorerGFPGAN(str(self.root))
        restorer.net = Mock()
        restorer.face_helper = Mock()
        with (
            patch.object(shared, "sd_upscalers", upscaler.scalers),
            patch.object(shared, "face_restorers", [restorer]),
            patch.object(modelloader, "load_spandrel_model", side_effect=lambda *_args, **_kwargs: Model()) as load,
        ):
            first = weakref.ref(upscaler.load_model("a"))
            self.assertIs(first(), upscaler.load_model("a"))
            self.assertEqual(load.call_count, 1)
            second = weakref.ref(upscaler.load_model("b"))
            self.assertIsNone(first())
            self.assertIsNotNone(second())
            sd_models.unload_model_weights()
            self.assertIsNone(second())
            self.assertIsNone(restorer.net)
            self.assertNotIn("face_helper", vars(restorer))
            upscaler.load_model("b")
            self.assertEqual(load.call_count, 3)

    def test_discarded_checkpoint_dies_before_remaining_models_move_to_cpu(self):
        import weakref

        from modules import sd_models

        class Checkpoint:
            def __init__(self):
                self.cycle = self

        with patch.object(sd_models.model_data, "sd_model", None):
            sd_models.model_data.sd_model = Checkpoint()
            previous = weakref.ref(sd_models.model_data.sd_model)
            with patch.object(sd_models.memory_management, "unload_all_models", side_effect=lambda: self.assertIsNone(previous())) as offload:
                sd_models.unload_model_weights()
            offload.assert_called_once_with()
            self.assertIsInstance(sd_models.model_data.sd_model, sd_models.FakeInitialModel)
            self.assertEqual(sd_models.model_data.forge_hash, "")

    def setUp(self):
        from modules import paths_internal

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.enterContext(patch.object(paths_internal, "data_path", str(self.root)))

    def test_workspace_and_styles_auth(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from modules import shared
        from modules.api.api import Api
        from tools.tests.test_stage2_integration import load

        builder = load("extensions-builtin/sd_forge_json_builder/scripts/builder.py")
        with (
            patch.object(shared.cmd_opts, "api_auth", "reader:test,読者:合言葉"),
            patch.object(shared.cmd_opts, "gradio_auth", "operator:test"),
        ):
            for api_only in (False, True):
                with patch.object(shared.cmd_opts, "nowebui", api_only):
                    app = FastAPI()
                    if not api_only:
                        app.auth = {"operator": "test"}
                        app.cookie_id = "fixture"
                        app.tokens = {"session": "operator"}
                    api = Api(app, None, workspace_only=True)
                    api.add_api_route("/basic-only", lambda: {}, methods=["GET"])
                    builder.json_builder_api(None, app)
                    with TestClient(app) as client:
                        with self.subTest(api_only=api_only, unauthenticated_post=True):
                            self.assertEqual(client.post("/aikimi/api/v1/prompt-library").status_code, 401)
                        for path in ("/aikimi/api/v1/gallery", "/internal/json_builder_prompt_styles"):
                            with self.subTest(path=path, api_only=api_only):
                                self.assertEqual(client.get(path).status_code, 401)
                                for pair in ("reader:test", "読者:合言葉"):
                                    basic = base64.b64encode(pair.encode()).decode()
                                    self.assertEqual(
                                        client.get(path, headers={"Authorization": "Basic " + basic}).status_code, 200
                                    )
                                client.cookies.set("access-token-fixture", "session")
                                self.assertEqual(client.get(path).status_code, 401 if api_only else 200)
                                client.cookies.clear()
                        basic = base64.b64encode("読者:合言葉".encode()).decode()
                        self.assertEqual(
                            client.get("/basic-only", headers={"Authorization": "Basic " + basic}).status_code, 200
                        )
                        self.assertEqual(client.get("/basic-only").status_code, 401)

    def test_password_replacement(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from modules import shared
        from modules.api.api import Api

        for inline, file_content in (("user:old,user:new", ""), ("", "user:old\nuser:new"), ("user:old", "user:new")):
            path = self.root / "auth.txt"
            path.write_text(file_content)
            with (
                patch.object(shared.cmd_opts, "api_auth", inline),
                patch.object(shared.cmd_opts, "api_auth_path", str(path) if file_content else None),
            ):
                app = FastAPI()
                api = Api(app, None, workspace_only=True)
                api.add_api_route("/basic-only", lambda: {}, methods=["GET"])
                with TestClient(app) as client:
                    for route in ("/basic-only", "/aikimi/api/v1/gallery"):
                        for password, status in (("new", 200), ("old", 401)):
                            with self.subTest(route=route, inline=bool(inline), file=bool(file_content), status=status):
                                self.assertEqual(client.get(route, auth=("user", password)).status_code, status)

    def test_workspace_body_limit(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from modules.api.api import Api

        app = FastAPI()
        Api(app, None, workspace_only=True)
        data = b'{"title":"' + b"x" * 1048576 + b'"}'
        with TestClient(app) as client:
            for streamed in (False, True):
                with (
                    self.subTest(streamed=streamed),
                    patch("json.loads", side_effect=AssertionError("JSON parsed")) as parse,
                    patch("modules_forge.prompt_library.PromptLibrary.save") as save,
                ):
                    body = iter([data[:50], data[50:]]) if streamed else data
                    response = client.post(
                        "/aikimi/api/v1/prompt-library", content=body, headers={"Content-Type": "application/json"}
                    )
                    self.assertEqual(response.status_code, 413)
                    parse.assert_not_called()
                    save.assert_not_called()

    def test_extensions_chromium(self):
        import gradio as gr

        from modules import ui_extensions as ext
        from modules.gradio_frontend_compat import install_gradio_tabs_compatibility_route
        from tools.tests.chromium_helpers import cdp_page, find_chromium, reserve_local_port

        chromium = find_chromium()
        if not chromium:
            self.skipTest("Chromium unavailable")
        states = {"Snapshot": {"filepath": "fixture"}}
        self.enterContext(patch.object(ext.config_states, "list_config_states"))
        self.enterContext(patch.object(ext.config_states, "all_config_states", states))
        self.enterContext(patch.object(ext, "update_config_states_table", lambda name: name))
        restore = self.enterContext(patch.object(ext.config_states, "restore_webui_config"))
        save = self.enterContext(patch.object(ext.shared.opts, "save"))
        restart = self.enterContext(patch.object(ext.shared.state, "request_restart"))
        url = "https://example.invalid/fixture.git"
        self.enterContext(
            patch.object(
                ext, "available_extensions", {"extensions": [{"url": url, "commit_time": "2026-01-01T00:00:00Z"}]}
            )
        )

        def refresh(index, *filters):
            html, _ = ext.refresh_available_extensions_from_data(*filters)
            return index, html, [], "", ""

        self.enterContext(patch.object(ext, "refresh_available_extensions", refresh))
        called = threading.Event()

        def record_install(directory, selected_url):
            called.set()
            return "", "installed"

        install = self.enterContext(patch.object(ext, "install_extension_from_url", side_effect=record_install))
        blocks = ext.create_ui()
        self.addCleanup(blocks.close)

        with blocks:
            ready = gr.Textbox(value="", elem_id="extensions-ready")
            blocks.load(lambda: "ready", outputs=ready)
        for component in blocks.blocks.values():
            if component.elem_id == "extension_backup_saved_configs":
                component.value = "Snapshot"
            if component.elem_id == "extension_backup_restore_type":
                component.value = "both"
        app, address, _ = blocks.launch(server_port=reserve_local_port(), prevent_thread_lock=True, quiet=True)
        install_gradio_tabs_compatibility_route(app)
        with cdp_page(chromium, address) as page:
            self.assertTrue(page.wait_for("#extensions-ready textarea", "element.value==='ready'"))
            page.evaluate(
                Path("javascript/extensions.js").read_text("utf8")
                + """
                window.config_state_confirm_restore = config_state_confirm_restore;
                window.install_extension_from_index = install_extension_from_index;
                window.gradioApp = () => document;
                window.updateInput = el => el.dispatchEvent(new Event('input', {bubbles:true}));
                window.restart_reload = () => {};
                window.tabClick = name => [...document.querySelectorAll('button')].find(e=>e.getClientRects().length && e.textContent.trim()===name).click();
            """
            )
            with self.subTest(action="restore"):
                page.evaluate(
                    "document.querySelectorAll('#tabs_extensions .tab-container[role=tablist] > button')[3].click()"
                )
                self.assertTrue(
                    page.wait_for("#extension_backup_restore", "true"),
                    (page.exceptions, page.evaluate("document.body.innerText.slice(-2500)")),
                )
                page.evaluate("window.confirm=()=>false;document.querySelector('#extension_backup_restore').click()")
                self.assertTrue(page.wait_for("body", "element.textContent.includes('Cancelled')", 8000))
                self.assertEqual([f.call_count for f in (restore, save, restart)], [0, 0, 0])
                page.evaluate("window.confirm=()=>true;document.querySelector('#extension_backup_restore').click()")
                self.assertTrue(page.wait_for("body", "!element.textContent.includes('Cancelled')"))
                self.assertEqual([f.call_count for f in (restore, save, restart)], [1, 1, 1])
            with self.subTest(action="install"):
                page.evaluate(
                    "document.querySelectorAll('#tabs_extensions .tab-container[role=tablist] > button')[1].click()"
                )
                self.assertTrue(
                    page.wait_for(
                        "body",
                        "[...element.querySelectorAll('button')].some(e=>e.textContent.trim()==='Load from Index')",
                    )
                )
                page.evaluate("tabClick('Load from Index')")
                self.assertTrue(page.wait_for("#available_extensions button", "true"))
                page.evaluate("document.querySelector('#available_extensions button').click()")
                self.assertTrue(called.wait(15), (page.exceptions, page.evaluate("document.body.innerText.slice(-1400)")))
                install.assert_called_once_with(None, url)

    def test_gallery_library_and_moss_chromium(self):
        import gradio as gr
        from PIL import Image

        from modules.api.api import Api
        from tools.tests.chromium_helpers import cdp_page, find_chromium, reserve_local_port
        from tools.tests.test_moss_image_ui import UITests
        from tools.tests.test_stage2_integration import load

        chromium = find_chromium()
        if not chromium:
            self.skipTest("Chromium unavailable")
        folder = self.root / "outputs/moss-image/job"
        folder.mkdir(parents=True)
        Image.new("RGB", (640, 480)).save(folder / "output.png")
        (folder / "output.json").write_text(json.dumps({"prompt": "sunrise", "negative_prompt": "rain"}))
        for name in ("p_h3_images", "official_h3_images"):
            images = self.root / "outputs/minimax_h3" / name
            images.mkdir(parents=True)
            Image.new("RGB", (480, 640)).save(images / "image.png")
            (images / "parameters.json").write_text(json.dumps({"prompt": name}))
        h3 = load("extensions-builtin/minimax-h3-studio/scripts/minimax_h3_image_studio.py").on_ui_tabs()[0][0]
        self.addCleanup(h3.close)
        blocks = UITests().load_screen().on_ui_tabs()[0][0]
        self.addCleanup(blocks.close)
        with blocks:
            gr.HTML(
                '<nav id="aikimi-feature-nav"><button id="aikimi-tab-moss-image">MOSS</button><button id="aikimi-tab-h3-image">H3 Image</button></nav><div id="aikimi-gallery-workspace"></div>'
            )
            h3.render()
        app, address, _ = blocks.launch(server_port=reserve_local_port(), prevent_thread_lock=True, quiet=True)
        Api(app, None, workspace_only=True)
        with cdp_page(chromium, address) as page:
            self.assertTrue(page.wait_for("#aikimi-feature-nav", "true"))
            page.evaluate(Path("script.js").read_text("utf8") + "\nwindow.get_uiTabButton = get_uiTabButton;")
            page.evaluate(
                """
                window.feature='gallery'; window.AikimiTabs={getActiveFeature:()=>feature, getActiveContainer:()=>document};
                document.querySelector('#aikimi-tab-moss-image').onclick=()=>{window.feature='moss_image'};
                document.querySelector('#aikimi-tab-h3-image').onclick=()=>{window.feature='minimax_h3_image'};
                window.onUiLoaded=fn=>fn(); window.onUiUpdate=()=>{};
            """
                + Path("extensions-builtin/aikimi-ui/javascript/aikimi_workspace.js").read_text("utf8")
            )
            self.assertTrue(page.wait_for(".aikimi-gallery-results", "element.children.length===3"))
            self.assertTrue(page.evaluate("""[...document.querySelectorAll('.aikimi-gallery-results img')]
                .every(img => img.src.includes('/gallery/thumbnail?'))"""))
            page.evaluate(
                """window.openTile = name => [...document.querySelectorAll('.aikimi-gallery-results button')]
                    .find(b=>b.title===name).click();openTile('output.png')"""
            )
            self.assertTrue(page.wait_for(".aikimi-gallery-detail[open] img", "element.naturalWidth===640"))
            page.evaluate("""window.step = key => document.querySelector('.aikimi-gallery-detail')
                .dispatchEvent(new KeyboardEvent('keydown', {key}));
                const first = document.querySelector('.aikimi-gallery-results button').title === 'output.png';
                step(first ? 'ArrowRight' : 'ArrowLeft')""")
            self.assertTrue(page.wait_for(".aikimi-gallery-detail img", "element.naturalWidth===480"))
            page.evaluate("step(first ? 'ArrowLeft' : 'ArrowRight')")
            self.assertTrue(page.wait_for(".aikimi-gallery-detail img", "element.naturalWidth===640"))
            page.evaluate("""window.clickText = name => [...document.querySelectorAll('button')].find(e=>e.textContent===name).click();
                clickText('☆ お気に入り')""")
            self.assertTrue(page.wait_for(".aikimi-gallery-detail[open]", "element.textContent.includes('★ 解除')"))
            self.assertTrue(page.evaluate("""document.querySelector('.aikimi-gallery-results [aria-current=true]')
                .title==='output.png'"""))
            page.evaluate("clickText('プロンプト集へ保存')")
            self.assertTrue(
                page.wait_for(".aikimi-gallery-detail output", "element.textContent.includes('保存しました')")
            )
            page.evaluate("clickText('MOSS Image へ送る')")
            self.assertTrue(page.wait_for("#moss-image-prompt textarea", "element.value==='sunrise'"))
            self.assertTrue(page.wait_for(".aikimi-gallery-detail", "!element.open"))
            self.assertTrue(page.wait_for("#moss-image-negative-prompt textarea", "element.value==='rain'"))
            page.evaluate("document.querySelector('#aikimi-library-open').click()")
            self.assertTrue(
                page.wait_for("#aikimi-prompt-library select", "[...element.options].some(o=>o.text==='output.png')")
            )
            page.evaluate("""const d=document.querySelector('#aikimi-prompt-library');const s=d.querySelector('select');
                s.value='landscape';s.onchange();clickText('展開')""")
            self.assertTrue(page.wait_for("#aikimi-expanded-prompt", "!element.hidden && element.textContent.includes('の海')"))
            self.assertEqual(page.evaluate("d.querySelector('textarea').value"), "{朝|夕暮れ}の海")
            page.evaluate("clickText('保存')")
            self.assertTrue(page.wait_for("#aikimi-prompt-library output", "element.textContent.includes('保存しました')"))
            page.evaluate("s.value='landscape';s.onchange()")
            self.assertEqual(page.evaluate("d.querySelector('textarea').value"), "{朝|夕暮れ}の海")
            page.evaluate("clickText('引き直す')")
            self.assertTrue(page.wait_for("#aikimi-expanded-prompt", "!element.hidden && element.textContent.includes('の海')"))
            page.evaluate("""const seed=d.querySelector('input[type=number]');seed.value='0';
                seed.dispatchEvent(new Event('input'))""")
            self.assertTrue(page.evaluate("document.querySelector('#aikimi-expanded-prompt').hidden"))
            page.evaluate("""
                s.value=[...s.options].find(o=>o.text==='output.png').value;s.onchange();
                d.querySelectorAll('textarea')[1].value='';clickText('スタジオへ挿入')""")
            self.assertTrue(page.wait_for("#moss-image-negative-prompt textarea", "element.value===''"))
            page.evaluate("""const filter = document.querySelector('#aikimi-gallery-workspace select');
                filter.value='minimax_h3_image'; filter.onchange()""")
            self.assertTrue(page.wait_for(".aikimi-gallery-results", "element.children.length===2"))
            self.assertTrue(page.wait_for("#ph3-prompt textarea", "element.getClientRects().length"))
            page.evaluate("""window.h3Writes = []; document.addEventListener('input', e => {
                if (e.target.closest('#ph3-prompt, #official-h3-prompt')) h3Writes.push(e.target.closest('[id$=prompt]').id);
            });""")
            for name, field in (("official_h3_images", "official-h3-prompt"), ("p_h3_images", "ph3-prompt")):
                page.evaluate(f"""{{const query=document.querySelector('#aikimi-gallery-workspace input');
                    query.value='{name}'; query.onchange()}}""")
                self.assertTrue(page.wait_for(".aikimi-gallery-results", "element.children.length===1"))
                self.assertTrue(page.wait_for(".aikimi-gallery-detail", "!element.children.length"))
                page.evaluate("h3Writes.length=0; openTile('image.png'); clickText('H3 Image へ送る')")
                self.assertTrue(page.wait_for("#" + field + " textarea", f"element.getClientRects().length && element.value==='{name}'"))
                self.assertEqual(page.evaluate("h3Writes"), [field])
            page.evaluate("get_uiTabButton(document.querySelector('#h3-image-tabs'), 'official_h3_image').click()")
            self.assertTrue(page.wait_for("#official-h3-prompt textarea", "element.value==='official_h3_images'"))



if __name__ == "__main__":
    from modules_forge.initialization import initialize_forge

    with tempfile.TemporaryDirectory() as root:
        selected_tests = sys.argv[1:]
        sys.argv = [sys.argv[0], "--cpu", "--data-dir", root]
        initialize_forge()
        from modules import initialize

        initialize.imports()
        # Register the built-in upscalers and ControlNet without loading weights.
        from modules import modelloader
        from modules_forge import supported_controlnet  # noqa: F401

        modelloader.load_upscalers()
        startup_modules = frozenset(sys.modules)
        unittest.main(argv=[sys.argv[0], *selected_tests], verbosity=2)
