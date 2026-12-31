import ast
import json
import shutil
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from modules import aikimi_status

ROOT = Path(__file__).resolve().parents[2]
NODE = shutil.which("node")
ASSET_ROOT = ROOT / "assets" / "aikimi"
AIKIMI_UI_ROOT = ROOT / "extensions-builtin" / "aikimi-ui"
ASSISTANT_SOURCE = AIKIMI_UI_ROOT / "javascript" / "aikimiStatus.js"
ASSISTANT_CSS = AIKIMI_UI_ROOT / "style.css"
EXPECTED_STATES = {
    "idle",
    "loading_model",
    "generating",
    "completed",
    "queued",
    "warning",
    "error",
    "out_of_memory",
    "updating",
}


class AikimiAssetTests(unittest.TestCase):
    def test_manifest_covers_states_and_references_local_assets(self):
        manifest = json.loads((ASSET_ROOT / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["version"], 4)
        self.assertEqual(set(manifest["states"]), EXPECTED_STATES)
        self.assertIn(manifest["default_state"], manifest["states"])
        self.assertEqual(Path(manifest["portrait"]).name, manifest["portrait"])
        self.assertTrue(all(state["message"] for state in manifest["states"].values()))
        with Image.open(ASSET_ROOT / manifest["portrait"]) as pet:
            self.assertEqual(pet.size, (384, 384))
            self.assertEqual(pet.mode, "RGBA")
            self.assertEqual(pet.n_frames, 1)
            self.assertEqual(pet.getchannel("A").getextrema(), (0, 255))
            self.assertIsNone(pet.getchannel("A").crop((0, 0, pet.width, 1)).getbbox())

    def test_only_the_current_portrait_and_favicon_are_bundled(self):
        manifest = json.loads((ASSET_ROOT / "manifest.json").read_text(encoding="utf-8"))
        images = {path.name for path in ASSET_ROOT.iterdir() if path.suffix.lower() in {".png", ".webp"}}
        self.assertEqual(images, {manifest["portrait"], "favicon.png"})

        with Image.open(ASSET_ROOT / "favicon.png") as favicon:
            self.assertEqual(favicon.size, (128, 128))
            self.assertEqual(favicon.mode, "RGBA")
            self.assertEqual(favicon.getchannel("A").getextrema(), (0, 255))


class AikimiStatusTests(unittest.TestCase):
    def test_model_snapshot_uses_shallow_loader_state(self):
        model_data = SimpleNamespace(
            sd_model=SimpleNamespace(
                forge_objects=object(),
                filename=r"C:\models\loaded-aikimi.safetensors",
                sd_checkpoint_info=SimpleNamespace(name="folder-a/loaded-aikimi.safetensors"),
            ),
            forge_loading_parameters={
                "checkpoint_info": SimpleNamespace(
                    filename=r"C:\models\folder-b\aikimi.safetensors",
                    name="folder-b/aikimi.safetensors",
                )
            },
            forge_hash="old-hash",
            forge_loading=True,
            last_load_seconds=8.21,
            last_load_error=None,
        )

        status = aikimi_status._model_snapshot(model_data)

        self.assertTrue(status["loaded"])
        self.assertTrue(status["loading"])
        self.assertEqual(status["selected_name"], "folder-b/aikimi.safetensors")
        self.assertEqual(status["loaded_name"], "folder-a/loaded-aikimi.safetensors")
        self.assertTrue(status["reload_pending"])
        self.assertNotIn("path", status)
        self.assertEqual(status["last_load_seconds"], 8.21)

    def test_status_auth_matches_gradio_cookie_boundary(self):
        open_app = SimpleNamespace(auth=None, auth_dependency=None)
        request = SimpleNamespace(cookies={})
        self.assertTrue(aikimi_status.request_is_authorized(open_app, request))

        protected_app = SimpleNamespace(
            auth={"user": "hash"},
            auth_dependency=None,
            cookie_id="cookie",
            tokens={"valid-token": "user"},
        )
        self.assertFalse(aikimi_status.request_is_authorized(protected_app, request))
        request.cookies["access-token-unsecure-cookie"] = "valid-token"
        self.assertTrue(aikimi_status.request_is_authorized(protected_app, request))

    def test_generation_snapshot_reports_pending_queue_separately(self):
        state = SimpleNamespace(
            job_count=2,
            job_no=1,
            sampling_steps=10,
            sampling_step=5,
            time_start=None,
            job="task(test)",
            textinfo="Sampling",
        )

        status = aikimi_status._generation_snapshot(
            state,
            pending_tasks={"task(waiting-1)": 1.0, "task(waiting-2)": 2.0},
        )

        self.assertTrue(status["active"])
        self.assertEqual(status["progress"], 0.75)
        self.assertEqual(status["queue_size"], 2)
        self.assertNotIn("task", status)
        self.assertNotIn("job", status)
        self.assertNotIn("queue_tasks", status)

    def test_loader_status_defaults_do_not_change_model_contract(self):
        tree = ast.parse((ROOT / "modules" / "sd_models.py").read_text(encoding="utf-8"))
        model_data_class = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SdModelData"
        )
        constructor = next(
            node for node in model_data_class.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        assigned_attributes = {
            target.attr
            for node in ast.walk(constructor)
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self"
        }

        self.assertIn("forge_loading", assigned_attributes)
        self.assertIn("last_load_seconds", assigned_attributes)
        self.assertIn("last_load_error", assigned_attributes)

    def test_model_loading_flag_is_cleared_by_outer_finally(self):
        tree = ast.parse((ROOT / "modules" / "sd_models.py").read_text(encoding="utf-8"))
        reload_function = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "forge_model_reload"
        )
        tracking_try = next(node for node in reload_function.body if isinstance(node, ast.Try))
        final_assignments = [
            node
            for node in ast.walk(ast.Module(body=tracking_try.finalbody, type_ignores=[]))
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Attribute) and target.attr == "forge_loading" for target in node.targets)
        ]

        self.assertEqual(len(final_assignments), 1)
        self.assertIs(final_assignments[0].value.value, False)

    def test_frontend_subscribes_without_replacing_progress_api(self):
        progress_source = (ROOT / "javascript" / "progressbar.js").read_text(encoding="utf-8")
        assistant_source = ASSISTANT_SOURCE.read_text(encoding="utf-8")

        for event_name in (
            "webui:task-start",
            "webui:task-progress",
            "webui:task-error",
            "webui:task-end",
        ):
            self.assertIn(event_name, progress_source)
            self.assertIn(event_name, assistant_source)
        self.assertIn("window.AikimiStatus", assistant_source)
        self.assertIn('matchMedia("(prefers-reduced-motion: reduce)")', assistant_source)
        self.assertIn("failedAssetUrls", assistant_source)
        self.assertIn("preloadConfiguredAssets", assistant_source)
        self.assertIn("let enabled = false", assistant_source)
        self.assertIn("const ACTIVE_POLL_MS = 1500", assistant_source)
        self.assertIn("const MAX_BACKOFF_MS = 60000", assistant_source)
        self.assertIn("const FETCH_TIMEOUT_MS = 8000", assistant_source)
        self.assertIn("pollingController === controller", assistant_source)
        self.assertIn("pollingGeneration", assistant_source)
        self.assertIn("window.__aikimiStatusInitialized", assistant_source)
        self.assertIn("publicTechnicalDetail", assistant_source)
        self.assertIn("window.AikimiTabs", assistant_source)
        self.assertIn('"aikimi:feature-tab-change"', assistant_source)
        self.assertIn("navigationIssue", assistant_source)
        self.assertIn("message: navigationIssue", assistant_source)
        self.assertIn("errorDetails: navigationIssue", assistant_source)
        self.assertIn("statusIsActive()", assistant_source)
        self.assertIn("if (statusIsActive()) scanOutputErrors();", assistant_source)
        self.assertIn("activeContainer", assistant_source)
        self.assertNotIn("createBrandHeader", assistant_source)
        self.assertIn("aikimi_assistant_position", assistant_source)
        self.assertNotIn("aikimi-working", (ROOT / "style.css").read_text(encoding="utf-8"))

    def test_assistant_preferences_are_registered_and_manifest_driven(self):
        options_source = (ROOT / "modules" / "shared_options.py").read_text(encoding="utf-8")
        assistant_source = ASSISTANT_SOURCE.read_text(encoding="utf-8")
        css_source = ASSISTANT_CSS.read_text(encoding="utf-8")
        root_css_source = (ROOT / "style.css").read_text(encoding="utf-8")

        for option in (
            "aikimi_assistant_size",
            "aikimi_assistant_dialogue_enabled",
            "aikimi_assistant_animation_enabled",
        ):
            self.assertIn(option, options_source)
            self.assertIn(option, assistant_source)
        for value in ("small", "medium", "large"):
            self.assertIn(f'[data-size="{value}"]', css_source)
        self.assertIn('"aikimi_assistant_position"', options_source)
        self.assertIn('"最初の置き場所"', options_source)
        self.assertNotIn("data-position", css_source)
        self.assertIn("position: fixed", css_source)
        self.assertNotIn("#aikimi-status", root_css_source)
        self.assertNotIn(".aikimi-diagnostics", root_css_source)
        self.assertNotIn(".aikimi-about", root_css_source)
        self.assertIn("--aikimi-character-size: 80px", css_source)
        self.assertIn("--aikimi-character-size: 104px", css_source)
        self.assertIn("--aikimi-character-size: 128px", css_source)
        self.assertIn("object-fit: contain", css_source)
        self.assertIn("#aikimi-status .aikimi-status__summary", css_source)
        self.assertIn("aikimi-pet-float", css_source)
        self.assertNotIn('content: "  ▾"', css_source)
        self.assertNotIn('content: "  ▴"', css_source)
        self.assertIn("@media (forced-colors: active)", css_source)
        self.assertIn("border-color: CanvasText", css_source)
        self.assertIn("outline-color: Highlight", css_source)
        self.assertIn('warning: "確認してください"', assistant_source)
        self.assertIn('error: "エラー"', assistant_source)
        self.assertIn('out_of_memory: "メモリ不足"', assistant_source)
        self.assertIn("stillMode", assistant_source)
        self.assertIn("message.hidden = !dialogueEnabled", assistant_source)


PROGRESS_FIXTURE = r"""
const fs = require("node:fs"), vm = require("node:vm");
const assert = require("node:assert/strict");
const source = fs.readFileSync("javascript/progressbar.js", "utf8");
function setup() {
    let now = 0;
    const timers = [], requests = [], images = [], events = [];
    function element() {
        return {
            style: {}, classList: {contains: () => false}, children: [],
            get firstElementChild() { return this.children[0]; },
            get childElementCount() { return this.children.length; },
            insertBefore(child, before) {
                child.parentNode = this;
                if (before) this.children.splice(this.children.indexOf(before), 0, child);
                else this.children.push(child);
            },
            appendChild(child) { this.insertBefore(child, null); },
            removeChild(child) {
                assert.ok(this.children.includes(child));
                this.children.splice(this.children.indexOf(child), 1);
                child.parentNode = null;
            },
            remove() { this.parentNode?.removeChild(this); },
        };
    }
    const gallery = element(), container = {id: "txt2img_gallery_container", parentNode: element()};
    gallery.classList.contains = name => name === "gradio-gallery";
    container.parentNode.appendChild(container);
    const state = {
        gallery, container, timers, requests, events, images, ends: 0, locks: 0, releases: 0,
        reply: req => ({active: true, id_live_preview: req.id_live_preview}),
        start(id = "task", target = gallery, timeout) {
            context.requestProgress(id, container, target, () => state.ends++, null, timeout);
        },
        until(ms) {
            while (timers.length && timers[0].at < ms) {
                const {at, fn} = timers.shift();
                now = at;
                fn();
            }
            now = ms;
        },
    };
    const context = {
        opts: {live_previews_enable: true, live_preview_refresh_period: 500},
        document: {hidden: false, createElement: element}, onUiLoaded() {},
        navigator: {wakeLock: {request: async () => {
            state.locks++;
            return {release: () => state.releases++};
        }}},
        Date: class extends Date { constructor() { super(now); } },
        setTimeout(fn, delay) { timers.push({at: now + delay, fn}); },
        window: {dispatchEvent: event => events.push(event)},
        CustomEvent: class { constructor(type, {detail}) { this.type = type; this.detail = detail; } },
        Image: class { constructor() { images.push(this); } },
        XMLHttpRequest: class {
            open(method, url) { assert.equal(method, "POST"); assert.equal(url, "./internal/progress"); }
            setRequestHeader() {}
            send(body) {
                const req = JSON.parse(body);
                requests.push(req);
                const response = state.reply(req);
                this.status = response === null ? 500 : 200;
                this.responseText = JSON.stringify(response);
                this.readyState = 4;
                this.onreadystatechange();
            }
        },
    };
    vm.runInNewContext(source, context);
    return Object.assign(state, {context, opts: context.opts, document: context.document});
}
"""


@unittest.skipUnless(NODE, "Node.js is required for the progress polling tests")
class ProgressPollingTests(unittest.TestCase):
    def run_script(self, script):
        result = subprocess.run(  # noqa: S603 -- Fixed local Node fixture and repository script.
            [NODE, "-"],
            cwd=ROOT,
            input=PROGRESS_FIXTURE + script,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_one_poll_per_task_per_interval(self):
        counts = self.run_script(r"""
const counts = {};
for (const mode of ["active", "disabled", "hidden", "queued", "noGallery"]) {
    const s = setup();
    s.opts.live_previews_enable = mode !== "disabled";
    s.document.hidden = mode === "hidden";
    if (mode === "queued") {
        s.reply = req => ({active: false, queued: true, id_live_preview: -1, textinfo: "In queue: " + req.id_task + "/4"});
    }
    const tasks = mode === "queued" ? 4 : 1;
    for (let i = 1; i <= tasks; i++) s.start(String(i), mode === "noGallery" ? null : s.gallery);
    s.until(60000);
    // The API defaults live_preview to true if omitted.
    counts[mode] = [s.requests.length, s.requests.filter(req => req.live_preview !== false).length];
    if (mode === "queued") {
        const bars = s.container.parentNode.children.slice(0, -1);
        assert.deepEqual(bars.map(bar => bar.firstElementChild.textContent.trim()), [1, 2, 3, 4].map(i => "In queue: " + i + "/4"));
    }
}
console.log(JSON.stringify(counts));
""")
        self.assertEqual(
            json.loads(counts),
            {
                "active": [120, 120],
                "disabled": [120, 0],
                "hidden": [120, 0],
                "queued": [480, 480],
                "noGallery": [120, 0],
            },
        )

    def test_preview_id_gallery_and_progress_event(self):
        self.run_script(r"""
const s = setup(), url = "data:image/png;base64,AAAA";
s.reply = req => ({active: true, id_live_preview: 7, progress: 0.5, live_preview: req.id_live_preview === 0 ? url : null});
s.start();
s.images[0].onload();
assert.equal(s.gallery.firstElementChild.firstElementChild.src, url);
s.document.hidden = true;
s.until(1000);
s.document.hidden = false;
s.opts.live_previews_enable = false;
s.until(1500);
delete s.opts.live_previews_enable;
s.until(2000);
assert.deepEqual(s.requests.map(r => [r.live_preview, r.id_live_preview]), [[true, 0], [false, 7], [false, 7], [true, 7]]);
assert.equal(s.images.length, 1);
const updates = s.events.filter(event => event.type === "webui:task-progress");
assert.equal(updates.length, 4);
for (const {detail} of updates) {
    assert.equal(detail.response.progress, 0.5);
    assert.equal("live_preview" in detail.response, false);
}
""")

    def test_lightbox_binds_once_per_gallery_preview_without_scanning_on_updates(self):
        self.run_script(r"""
const s = setup(), scans = [], bindings = [], updates = [];
const modal = {offsetParent: null};
s.document.addEventListener = () => {};
s.document.getElementById = () => modal;
s.document.querySelectorAll = selector => { scans.push(selector); return []; };
s.context.gradioApp = () => s.document;
s.context.selected_gallery_button = () => null;
s.context.onAfterUiUpdate = callback => updates.push(callback);
vm.runInNewContext(fs.readFileSync("javascript/imageviewer.js", "utf8"), s.context);
s.context.setupImageForLightbox = element => bindings.push(element);

for (const update of updates) update();
assert.deepEqual(scans, []);
s.reply = () => ({active: true, live_preview: "frame" + s.requests.length});
s.start();
s.images.shift().onload();
const first = s.gallery.firstElementChild;
assert.deepEqual(bindings, [first]);
s.until(501);
s.images.shift().onload();
for (const update of updates) update();
assert.deepEqual(bindings, [first]);
assert.deepEqual(scans, []);

modal.offsetParent = {};
s.opts.js_live_preview_in_modal_lightbox = true;
s.document.querySelectorAll = selector => selector === ".livePreview > img" ? first.children : [];
for (const update of updates) update();
assert.equal(modal.src, "frame2");

s.start("another");
s.images.shift().onload();
assert.notEqual(s.gallery.firstElementChild, first);
assert.equal(bindings[1], s.gallery.firstElementChild);
s.start("video", s.document.createElement("div"));
s.images.shift().onload();
assert.equal(bindings.length, 2);
""")

    def test_all_exit_paths_stop_polling_and_release_wake_lock(self):
        self.run_script(r"""
(async () => {
    for (const reason of ["completed", "error", "inactive", "timeout"]) {
        const s = setup();
        s.opts.prevent_screen_sleep_during_generation = true;
        s.reply = () => reason === "timeout" ? {active: false} : {active: true, live_preview: "data:image/png;base64,AAAA"};
        s.start("task", s.gallery, 0);
        // Leave the lock request and image load pending across the HTTP error.
        if (reason !== "error") await new Promise(setImmediate);
        if (reason === "completed") {
            s.opts.prevent_screen_sleep_during_generation = false;
            s.images.shift().onload();
            s.gallery.removeChild(s.gallery.firstElementChild); // The gallery was redrawn before completion.
        }
        s.document.hidden = true;
        s.reply = () => reason === "error" ? null : {active: false, completed: reason === "completed"};
        s.until(1000);
        await new Promise(setImmediate);
        for (const img of s.images) img.onload();
        assert.deepEqual(s.events.filter(e => e.type === "webui:task-end").map(e => e.detail.response.reason), [reason]);
        assert.equal(s.events.filter(e => e.type === "webui:task-error").length, reason === "error" ? 1 : 0);
        assert.deepEqual([s.ends, s.locks, s.releases, s.timers.length], [1, 1, 1, 0], reason);
        assert.equal(s.gallery.childElementCount, 0);
        assert.deepEqual(s.container.parentNode.children, [s.container]);
    }
})();
""")


if __name__ == "__main__":
    unittest.main()
