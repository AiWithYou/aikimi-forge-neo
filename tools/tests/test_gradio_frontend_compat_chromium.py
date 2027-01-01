from __future__ import annotations

import threading
import time
import unittest

import gradio as gr

from modules import gradio_frontend_compat
from tools.tests.chromium_helpers import _wait_expression, cdp_page, find_chromium, reserve_local_port
from tools.tests.test_runtime_efficiency import load_definitions


class GradioModuleInputChromiumTests(unittest.TestCase):
    def open_demo(self, demo, selector="#setting_sd_modules input"):
        chromium = find_chromium()
        if not chromium:
            self.skipTest("Chrome or Chromium is not installed")
        module = gradio_frontend_compat
        app = module.create_gradio_compatibility_app(module.build_patched_tabs_asset())
        self.addCleanup(demo.close)
        _, url, _ = demo.launch(
            server_name="127.0.0.1", server_port=reserve_local_port(), prevent_thread_lock=True, quiet=True, _app=app
        )
        page = self.enterContext(cdp_page(chromium, url))
        self.assertTrue(page.wait_for(selector, "document.readyState === 'complete'"))
        return page

    def choose(self, page, field, index):
        if field == "forge_ui_preset":
            # Gradio mounts the input before it has populated the choices.
            self.assertTrue(page.wait_for("#forge_ui_preset input", "element.value !== ''"))
            page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve(true))))")
        page.evaluate(f"document.querySelector('#{field} input').focus()")
        option = f'#{field} li[data-index="{index}"]'
        self.assertTrue(page.wait_for(option, "true", 5000), page.exceptions)
        page.evaluate(
            f"document.querySelector('{option}').dispatchEvent("
            "new MouseEvent('mousedown', {bubbles: true, cancelable: true}))"
        )

    def test_module_input_actions_dispatch_once_and_leave_other_multiselects_alone(self):
        with gr.Blocks(analytics_enabled=False) as demo:
            options = dict(choices=[("Alpha", "A"), ("Beta", "B")], value=[], multiselect=True, allow_custom_value=True, interactive=True)
            modules = gr.Dropdown(elem_id="setting_sd_modules", **options)
            other = gr.Dropdown(elem_id="other", **options)
            for field in (modules, other):
                field.input(None, inputs=field, js="v => { window.inputs.push(v) }")
            gr.Button("Restore", elem_id="restore").click(None, outputs=modules, js='() => [["A","B"]]')

        page = self.open_demo(demo)
        self.assertTrue(page.wait_for("#restore", "true"))
        result = page.evaluate(
            """
            (async () => {
                window.inputs = [];
                const tick = () => new Promise(requestAnimationFrame);
                const root = document.querySelector('#setting_sd_modules');
                const input = root.querySelector('input');
                const fill = (value, field = input) => {
                    field.focus();
                    field.value = value;
                    field.dispatchEvent(new Event('input', {bubbles: true}));
                };
                const key = (key, extra = {}) => document.activeElement.dispatchEvent(
                    new KeyboardEvent('keydown', {key, bubbles: true, ...extra})
                );
                fill('other', document.querySelector('#other input')); key('Enter');
                fill('   '); key('Enter'); key('Backspace');
                fill('draft'); key('Enter', {isComposing: true}); key('Enter', {keyCode: 229});
                await tick();
                const draft = input.value;
                fill('first'); key('Enter'); input.blur(); await tick();
                fill('second'); input.blur(); await tick();
                input.focus(); key('Backspace'); await tick();
                fill('discard');
                const clear = root.querySelector('.remove-all');
                if (clear.dispatchEvent(new MouseEvent('mousedown', {bubbles: true, cancelable: true}))) input.blur();
                clear.click(); await tick();
                document.querySelector('#restore').click(); await tick();
                input.focus(); key('ArrowDown'); key('Enter'); await tick();
                root.querySelector('.token .token-remove').click(); await tick();
                input.focus(); key('ArrowDown'); key('Enter'); await tick();
                fill('B'); key('Enter'); await tick();
                fill('B'); key('Enter'); await tick();
                fill('Beta'); key('Enter'); await tick();
                fill('Alpha'); input.blur(); await tick();
                return {draft, inputs: window.inputs};
            })()
            """
        )
        self.assertEqual(result["draft"], "draft")
        self.assertEqual(
            result["inputs"], [["first"], ["first", "second"], ["first"], [], ["B"], [], ["A"], ["A", "B"]]
        )
        self.assertEqual(page.exceptions, [])

    def test_pending_module_input_survives_skip_but_not_explicit_restores(self):
        started, release = threading.Event(), threading.Event()
        saved = []

        def save(values, previous):
            saved.append(values)
            started.set()
            if not release.wait(15):
                raise TimeoutError("Module input test did not release the save")
            # The previous response must still update outputs other than the module field.
            return gr.update(value=values, choices=["A", "B"]), f"{previous}/{len(saved)}"

        with gr.Blocks(analytics_enabled=False) as demo:
            modules = gr.Dropdown(
                ["A", "B"],
                value=[],
                multiselect=True,
                allow_custom_value=True,
                interactive=True,
                elem_id="setting_sd_modules",
            )
            status = gr.Textbox("ready", elem_id="save-status")
            refresh = gr.Button("Refresh", elem_id="forge_refresh_checkpoint")
            preset = gr.Dropdown(["one", "two"], value="one", interactive=True, elem_id="forge_ui_preset")
            skip = gr.Button("Skip", elem_id="skip")
            serial = dict(
                queue=True, show_progress="hidden", concurrency_limit=1, concurrency_id="forge-module-selection"
            )
            modules.input(
                save,
                [modules, status],
                [modules, status],
                trigger_mode="always_last",
                js="(v, s) => { window.submissions.push(v); return [v, s] }",
                **serial,
            )
            refresh.click(lambda: (["B"], "refresh"), outputs=[modules, status], **serial)
            preset.input(lambda _: (["B"], "preset"), preset, [modules, status], trigger_mode="multiple", **serial)
            skip.click(lambda: (gr.skip(), "skip"), outputs=[modules, status], queue=False)

        page = self.open_demo(demo)
        self.addCleanup(release.set)

        for action in ("skip", "refresh", "preset"):
            with self.subTest(action=action):
                if action != "skip":
                    page.send("Page.reload")
                self.assertTrue(page.wait_for("#skip", "!window.submissions && document.readyState === 'complete'"))
                saved.clear()
                started.clear()
                release.clear()
                page.evaluate("window.submissions = []")
                self.choose(page, "setting_sd_modules", 0)
                self.assertTrue(started.wait(5))
                self.choose(page, "setting_sd_modules", 1)
                if action == "preset":
                    self.choose(page, "forge_ui_preset", 1)
                elif action == "refresh":
                    page.evaluate("document.querySelector('#forge_refresh_checkpoint').click()")
                else:
                    page.evaluate("document.querySelector('#skip').click()")
                    self.assertTrue(page.wait_for("#save-status textarea", "element.value === 'skip'"))
                if action != "skip":
                    self.assertTrue(page.wait_for("#setting_sd_modules", "element.inert"))
                release.set()
                expected = "ready/1/2" if action == "skip" else action
                self.assertTrue(page.wait_for("#save-status textarea", f"element.value === '{expected}'"))
                self.assertEqual(saved, [["A"], ["A", "B"]] if action == "skip" else [["A"]])
                self.assertEqual(page.evaluate("window.submissions"), saved)
                self.assertEqual(page.exceptions, [])

    def click(self, page, selector):
        # A programmatic click bypasses inert. Use the real hit target.
        x, y = page.evaluate(f"""(() => {{
            const button = document.querySelector('{selector}');
            button.scrollIntoView({{block: 'center'}});
            const r = button.getBoundingClientRect();
            return [r.x + r.width/2, r.y + r.height/2];
        }})()""")
        for kind in ("mousePressed", "mouseReleased"):
            page.send("Input.dispatchMouseEvent", dict(type=kind, x=x, y=y, button="left", clickCount=1))

    def test_preset_only_submits_changed_mouse_and_keyboard_selections(self):
        with gr.Blocks(analytics_enabled=False) as demo:
            preset = gr.Dropdown(["A", "B"], value="A", interactive=True, elem_id="forge_ui_preset")
            other = gr.Dropdown(["A", "B"], value="A", interactive=True, elem_id="other")
            preset.input(None, inputs=preset, js="v => { window.edits.push(v) }", trigger_mode="multiple")
            other.input(None, inputs=other, js="v => { window.edits.push('other:' + v) }")
            gr.Button("Restore", elem_id="restore").click(None, outputs=preset, js="() => 'A'")

        field = "#forge_ui_preset input"
        page = self.open_demo(demo, field)
        self.assertTrue(page.wait_for(field, "element.value === 'A'"))
        page.evaluate("window.edits = []")
        self.click(page, field)
        option = '#forge_ui_preset li[data-index="1"]'
        self.assertTrue(page.wait_for(option, "true"))
        self.click(page, option)
        self.assertTrue(page.wait_for(field, "element.value === 'B'"))
        self.choose(page, "forge_ui_preset", 1)
        page.evaluate("document.querySelector('#restore').click()")
        self.assertTrue(page.wait_for(field, "element.value === 'A'"))
        page.evaluate("document.querySelector('#forge_ui_preset input').focus()")
        for key, code in (("ArrowDown", 40), ("Enter", 13)):
            page.send("Input.dispatchKeyEvent", dict(type="rawKeyDown", key=key, code=key, windowsVirtualKeyCode=code))
            page.send("Input.dispatchKeyEvent", dict(type="keyUp", key=key, code=key, windowsVirtualKeyCode=code))
        self.assertTrue(page.wait_for(field, "element.value === 'B'"))
        page.evaluate("document.querySelector('#forge_ui_preset input').focus(); document.activeElement.blur()")
        page.evaluate("document.querySelector('#other input').focus(); document.activeElement.blur()")
        self.assertTrue(page.wait_for(field, "window.edits.includes('other:A')"))
        self.assertEqual(page.evaluate("window.edits"), ["B", "B", "other:A"])
        self.assertEqual(page.exceptions, [])

    def test_slow_preset_observer_cannot_delay_the_lock_or_replay_the_preset(self):
        for mode in ("always_last", "multiple"):
            with self.subTest(mode=mode):
                self.check_slow_observer(mode)

    def check_slow_observer(self, mode):
        observing, release, observed_last = threading.Event(), threading.Event(), threading.Event()
        observed, applied = [], []
        recovering, finish = threading.Event(), threading.Event()

        def observe(value):
            observed.append(value)
            if value == "B":
                observing.set()
                if not release.wait(15):
                    raise TimeoutError("Observer was not released")
                if mode == "multiple":
                    raise gr.Error("Observer unavailable")
            else:
                observed_last.set()
            return gr.skip()

        def recover():
            recovering.set()
            if not finish.wait(15):
                raise TimeoutError("Observer recovery was not released")
            return gr.skip(), gr.skip()

        def apply(value):
            applied.append(value)
            return [value]

        with gr.Blocks(analytics_enabled=False) as demo:
            preset = gr.Dropdown(["A", "B", "C"], value="A", interactive=True, elem_id="forge_ui_preset")
            modules = gr.Dropdown(
                ["A", "B", "C"], value=["A"], multiselect=True, interactive=True, elem_id="setting_sd_modules"
            )
            observer = preset.input(observe, preset, modules, queue=False, trigger_mode=mode, show_progress="hidden")
            observer.failure(recover, outputs=[preset, modules], queue=False, show_progress="hidden")
            change = preset.input(apply, preset, modules, trigger_mode="multiple", show_progress="hidden")
            recovery = change.failure(lambda: ("A", ["A"]), outputs=[preset, modules], show_progress="hidden")
            demo.forge_restore_ids = [change["id"], recovery["id"]]
            config = load_definitions("modules/gradio_extensions.py", {"Blocks_get_config_file"}, {
                "original_Blocks_get_config_file": gr.Blocks.get_config_file,
            })["Blocks_get_config_file"]
            demo.get_config_file = config.__get__(demo)

        page = self.open_demo(demo)
        self.addCleanup(release.set)
        self.addCleanup(finish.set)
        self.choose(page, "forge_ui_preset", 1)
        self.assertTrue(observing.wait(5))
        locked = page.evaluate("document.querySelector('#setting_sd_modules').inert")
        self.choose(page, "forge_ui_preset", 2)
        self.assertTrue(page.wait_for("#forge_ui_preset input", "element.value === 'C'"))
        self.assertEqual(applied, [])
        release.set()
        self.assertTrue(observed_last.wait(5))
        if mode == "multiple":
            self.assertTrue(recovering.wait(5))
        self.assertTrue(page.wait_for("#setting_sd_modules .token > span", "element.textContent === 'C'"))
        self.assertTrue(page.wait_for("#setting_sd_modules", "!element.inert"))
        finish.set()
        self.assertEqual((locked, observed, applied), (True, ["B", "C"], ["B", "C"]))
        self.assertEqual(page.exceptions, [])

    def test_new_preset_survives_both_a_pending_failure_and_a_running_recovery(self):
        recovering, release = threading.Event(), threading.Event()
        calls = []

        def apply(value):
            calls.append(value)
            if value == "B":
                raise gr.Error("Unavailable")
            return [value], value

        def recover():
            calls.append("restore")
            recovering.set()
            if not release.wait(15):
                raise TimeoutError("Recovery was not released")
            return "C", ["C"], "recovered"

        with gr.Blocks(analytics_enabled=False) as demo:
            preset = gr.Dropdown(["A", "B", "C"], value="A", interactive=True, elem_id="forge_ui_preset")
            modules = gr.Dropdown(["A", "C"], value=["A"], multiselect=True, interactive=True, elem_id="setting_sd_modules")
            status = gr.Textbox("ready", elem_id="status")
            serial = dict(queue=True, show_progress="hidden", concurrency_limit=1, concurrency_id="forge-module-selection")
            # Delay B before its POST. Server-side serialization alone would let C overtake it.
            change = preset.input(
                apply, preset, [modules, status], trigger_mode="multiple",
                js="""async v => {
                    (window.submitted ??= []).push(v);
                    if (!window.sendFirst) await new Promise(r => window.sendFirst = r);
                    return v;
                }""",
                **serial,
            )
            change.failure(recover, outputs=[preset, modules, status], **serial)

        page = self.open_demo(demo)
        self.addCleanup(release.set)
        self.choose(page, "forge_ui_preset", 1)
        self.assertTrue(page.wait_for("#setting_sd_modules", "element.inert && !!window.sendFirst"))
        self.choose(page, "forge_ui_preset", 2)
        self.assertTrue(page.wait_for("#forge_ui_preset input", "element.value === 'C'"))
        self.assertEqual(page.evaluate("window.submitted"), ["B"])
        page.evaluate("window.sendFirst()")
        self.assertTrue(page.wait_for("#status textarea", "element.value === 'C'"))
        self.assertTrue(page.wait_for("#setting_sd_modules", "!element.inert"))
        self.assertEqual(calls, ["B", "C"])

        self.choose(page, "forge_ui_preset", 1)
        self.assertTrue(recovering.wait(5))
        self.choose(page, "forge_ui_preset", 0)
        release.set()
        self.assertTrue(page.wait_for("#status textarea", "element.value === 'A'"))
        self.assertTrue(page.wait_for("#setting_sd_modules", "!element.inert"))
        self.assertEqual(page.evaluate("document.querySelector('#forge_ui_preset input').value"), "A")
        self.assertEqual(calls, ["B", "C", "B", "restore", "A"])
        self.assertEqual(page.exceptions, [])

    def test_restore_protects_modules_before_the_closed_accordion_has_mounted_them(self):
        started, release = threading.Event(), threading.Event()
        saved = []

        def restore():
            started.set()
            if not release.wait(15):
                raise TimeoutError("Preset was not released")
            return ["C"], "restored"

        with gr.Blocks(analytics_enabled=False) as demo:
            preset = gr.Dropdown(["one", "two"], value="one", interactive=True, elem_id="forge_ui_preset")
            with gr.Accordion("Details", open=False, elem_id="forge_model_details"):
                modules = gr.Dropdown(
                    ["A", "C"], value=["A"], multiselect=True, interactive=True, elem_id="setting_sd_modules"
                )
            status = gr.Textbox("ready", elem_id="restore-status")
            preset.input(restore, outputs=[modules, status], trigger_mode="multiple", show_progress="hidden")
            modules.input(saved.append, modules, trigger_mode="always_last")

        toggle = "#forge_model_details button"
        page = self.open_demo(demo, toggle)
        self.addCleanup(release.set)
        self.assertFalse(page.evaluate("!!document.querySelector('#setting_sd_modules input')"))
        self.choose(page, "forge_ui_preset", 1)
        self.assertTrue(started.wait(5))
        self.click(page, toggle)
        page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve(true))))")
        self.assertFalse(page.evaluate("!!document.querySelector('#setting_sd_modules input')"))
        release.set()
        self.assertTrue(page.wait_for("#restore-status textarea", "element.value === 'restored'"))
        self.click(page, toggle)
        self.assertTrue(page.wait_for("#setting_sd_modules .token > span", "element.textContent === 'C'"))
        self.assertEqual(saved, [])
        self.assertEqual(page.exceptions, [])

    def test_preset_input_and_recovery_protect_modules_but_other_success_callbacks_do_not(self):
        validating, release = threading.Event(), threading.Event()
        recovering, complete = threading.Event(), threading.Event()
        watching, resume = threading.Event(), threading.Event()
        saved = []

        def validate(preset):
            validating.set()
            if not release.wait(15):
                raise TimeoutError("Preset validation was not released")
            raise gr.Error(f"Invalid checkpoint for {preset}")

        def recover():
            recovering.set()
            if not complete.wait(15):
                raise TimeoutError("Preset recovery was not released")
            return "one", ["A"], "recovered"

        def observe(_values, preset):
            if preset == "one":
                watching.set()
                if not resume.wait(15):
                    raise TimeoutError("Observer was not released")

        def save(values, preset):
            saved.append((values, preset))
            return "saved"

        with gr.Blocks(analytics_enabled=False) as demo:
            preset = gr.Dropdown(["one", "two"], value="one", interactive=True, elem_id="forge_ui_preset")
            with gr.Accordion("Details", open=True, elem_id="forge_model_details"):
                modules = gr.Dropdown(
                    ["A", "C"], value=["A"], multiselect=True, interactive=True, elem_id="setting_sd_modules"
                )
            status = gr.Textbox("ready", elem_id="save-status")
            serial = dict(queue=True, show_progress="hidden", concurrency_limit=1, concurrency_id="forge-module-selection")
            changed = preset.input(validate, preset, modules, trigger_mode="multiple", **serial)
            recovery = changed.failure(recover, outputs=[preset, modules, status], **serial)
            recovery.success(observe, [modules, preset], show_progress="hidden")
            modules.input(save, [modules, preset], status, trigger_mode="always_last", **serial)

        page = self.open_demo(demo)
        self.addCleanup(release.set)
        self.addCleanup(complete.set)
        self.addCleanup(resume.set)

        def backspace():
            page.evaluate("document.querySelector('#setting_sd_modules input').focus()")
            for kind in ("keyDown", "keyUp"):
                page.send("Input.dispatchKeyEvent", dict(type=kind, key="Backspace", code="Backspace", windowsVirtualKeyCode=8))

        self.choose(page, "forge_ui_preset", 1)
        self.assertTrue(validating.wait(5))
        self.assertTrue(page.evaluate("document.querySelector('#forge_model_details').inert"))
        backspace()
        release.set()
        self.assertTrue(recovering.wait(5))
        self.assertTrue(page.evaluate("document.querySelector('#forge_model_details').inert"))
        backspace()
        complete.set()
        self.assertTrue(watching.wait(5))
        self.assertTrue(page.wait_for("#save-status textarea", "element.value === 'recovered'"))
        self.assertTrue(page.wait_for("#setting_sd_modules .token > span", "element.textContent === 'A'"))
        self.assertTrue(page.wait_for("#forge_model_details", "!element.inert"))
        self.assertEqual(saved, [])
        backspace()
        self.assertTrue(page.wait_for("#save-status textarea", "element.value === 'saved'"))
        self.assertEqual(saved, [([], "one")])
        self.assertEqual(page.exceptions, [])

    def test_delayed_load_cannot_overwrite_input_or_new_choices(self):
        loading, release = threading.Event(), threading.Event()
        saving, resume = threading.Event(), threading.Event()
        saved = []

        def initial():
            loading.set()
            if not release.wait(15):
                raise TimeoutError("Initial list was not released")
            return gr.update(value=["A"], choices=["A", "B", "C", ("Previous D", "d")]), "loaded"

        def save(values):
            saved.append(values)
            saving.set()
            if not resume.wait(15):
                raise TimeoutError("Save was not released")
            return values, str(len(saved))

        with gr.Blocks(analytics_enabled=False) as demo:
            modules = gr.Dropdown(
                ["A", "B", "C"], value=["A"], multiselect=True, interactive=True, elem_id="setting_sd_modules"
            )
            refresh = gr.Button("Refresh", elem_id="forge_refresh_checkpoint")
            status = gr.Textbox("ready", elem_id="load-status")
            demo.load(initial, outputs=[modules, status], queue=False, show_progress="hidden")
            modules.input(save, modules, [modules, status], trigger_mode="always_last", show_progress="hidden")
            refresh.click(
                lambda: (gr.update(value=["d"], choices=[("D", "d"), "B"]), "new"),
                outputs=[modules, status], show_progress="hidden",
            )

        page = self.open_demo(demo)
        self.addCleanup(release.set)
        self.addCleanup(resume.set)
        self.assertTrue(loading.wait(5))
        self.choose(page, "setting_sd_modules", 1)
        self.assertTrue(saving.wait(5))
        self.choose(page, "setting_sd_modules", 2)
        release.set()
        self.assertTrue(page.wait_for("#load-status textarea", "element.value === 'loaded'"))
        resume.set()
        self.assertTrue(page.wait_for("#load-status textarea", "element.value === '2'"))
        with self.subTest("update during initial load"):
            self.assertEqual(saved, [["A", "B"], ["A", "B", "C"]])

        release.clear()
        loading.clear()
        page.send("Page.reload")
        self.assertTrue(loading.wait(5))
        self.assertTrue(page.wait_for("#forge_refresh_checkpoint", "document.readyState === 'complete'"))
        page.evaluate("document.querySelector('#forge_refresh_checkpoint').click()")
        self.assertTrue(page.wait_for("#load-status textarea", "element.value === 'new'"))
        release.set()
        self.assertTrue(page.wait_for("#load-status textarea", "element.value === 'loaded'"))
        self.assertEqual(page.evaluate("document.querySelector('#setting_sd_modules .token > span')?.textContent"), "D")
        self.choose(page, "setting_sd_modules", 1)
        self.assertTrue(page.wait_for("#load-status textarea", "element.value === '3'"))
        self.assertEqual(saved[-1], ["d", "B"])
        self.assertEqual(page.exceptions, [])

    def test_module_edits_resume_after_the_last_restore_even_on_failure(self):
        loading, apply = threading.Event(), threading.Event()
        refreshing, fail = threading.Event(), threading.Event()
        recovering, resume = threading.Event(), threading.Event()
        saved = []

        def restore():
            loading.set()
            if not apply.wait(15):
                raise TimeoutError("Preset was not released")
            return ["C"]

        def refresh():
            refreshing.set()
            if not fail.wait(15):
                raise TimeoutError("Refresh was not released")
            raise gr.Error("Refresh failed")

        def recover():
            recovering.set()
            if not resume.wait(15):
                raise TimeoutError("Recovery was not released")
            return "two", ["C"], "failed"

        def save(values):
            saved.append(values)
            return values, "saved"

        with gr.Blocks(analytics_enabled=False) as demo:
            modules = gr.Dropdown(
                ["A", "C"], value=["A"], multiselect=True, interactive=True, elem_id="setting_sd_modules"
            )
            preset = gr.Dropdown(["one", "two"], value="one", interactive=True, elem_id="forge_ui_preset")
            reload = gr.Button("Refresh", elem_id="forge_refresh_checkpoint")
            status = gr.Textbox("ready", elem_id="save-status")
            serial = dict(queue=True, show_progress="hidden", concurrency_limit=1, concurrency_id="forge-module-selection")
            modules.input(save, modules, [modules, status], trigger_mode="always_last", **serial)
            preset.input(restore, outputs=modules, trigger_mode="multiple", **serial)
            reload.click(refresh, outputs=modules, **serial).failure(recover, outputs=[preset, modules, status], **serial)

        page = self.open_demo(demo)
        self.addCleanup(apply.set)
        self.addCleanup(fail.set)
        self.addCleanup(resume.set)

        def clear():
            self.click(page, "#setting_sd_modules .remove-all")

        self.choose(page, "forge_ui_preset", 1)
        self.assertTrue(loading.wait(5))
        clear()
        self.assertEqual(page.evaluate("document.querySelector('#setting_sd_modules .token > span')?.textContent"), "A")
        page.evaluate("document.querySelector('#forge_refresh_checkpoint').click()")
        apply.set()
        self.assertTrue(refreshing.wait(5))
        self.assertTrue(page.wait_for("#setting_sd_modules .token > span", "element.textContent === 'C'"))
        clear()
        fail.set()
        self.assertTrue(recovering.wait(5))
        self.assertFalse(page.evaluate("""(() => {
            const input = document.querySelector('#setting_sd_modules input');
            input.focus();
            return document.activeElement === input;
        })()"""))
        resume.set()
        self.assertTrue(page.wait_for("#save-status textarea", "element.value === 'failed'"))
        self.assertEqual(saved, [])
        # The failure notification can cover the clear button. Verify keyboard editing as well.
        page.evaluate("document.querySelector('#setting_sd_modules input').focus()")
        for kind in ("keyDown", "keyUp"):
            page.send("Input.dispatchKeyEvent", dict(type=kind, key="Backspace", code="Backspace", windowsVirtualKeyCode=8))
        self.assertTrue(page.wait_for("#save-status textarea", "element.value === 'saved'"))
        self.assertEqual(saved, [[]])
        self.assertEqual(page.exceptions, [])

    def test_failed_module_input_sends_the_deferred_edit_only_once(self):
        started, release = threading.Event(), threading.Event()
        received = []

        def save(values):
            received.append(values)
            if "Typo" in values:
                started.set()
                if not release.wait(15):
                    raise TimeoutError("Module input test did not release the save")
                raise gr.Error("Unknown module")
            return str(len(received))

        with gr.Blocks(analytics_enabled=False) as demo:
            modules = gr.Dropdown(
                ["C", "B", "Typo"], value=["C"], multiselect=True, allow_custom_value=True,
                interactive=True, elem_id="setting_sd_modules",
            )
            status = gr.Textbox("ready", elem_id="save-status")
            modules.input(save, modules, status, trigger_mode="always_last", show_progress="hidden")

        page = self.open_demo(demo)
        self.addCleanup(release.set)
        self.assertTrue(page.wait_for("#save-status textarea", "element.value === 'ready'"))
        self.choose(page, "setting_sd_modules", 2)
        self.assertTrue(started.wait(5), (received, page.exceptions))
        page.evaluate("document.querySelector('#setting_sd_modules .remove-all').click()")
        self.assertTrue(page.wait_for('#setting_sd_modules', "!element.querySelector('.token')"))
        release.set()
        self.assertTrue(page.wait_for("#save-status textarea", "element.value === '2'", 5000), received)
        self.choose(page, "setting_sd_modules", 1)
        self.assertTrue(page.wait_for("#save-status textarea", "element.value === '3'", 5000), received)
        self.assertEqual(received, [["C", "Typo"], [], ["B"]])

    def test_refresh_preserves_other_input_on_a_shared_listener(self):
        started, release = threading.Event(), threading.Event()
        saved = []

        def record(values):
            saved.append(values)
            started.set()
            if not release.wait(15):
                raise TimeoutError("Shared input test did not release the save")
            return gr.skip()

        with gr.Blocks(analytics_enabled=False) as demo:
            options = dict(choices=["A", "B"], value=[], multiselect=True, allow_custom_value=True, interactive=True)
            modules = gr.Dropdown(elem_id="setting_sd_modules", **options)
            other = gr.Dropdown(elem_id="other", **options)
            refresh = gr.Button("Refresh", elem_id="forge_refresh_checkpoint")
            gr.on(
                [modules.input, other.input], record, other, other, trigger_mode="always_last", show_progress="hidden"
            )
            refresh.click(lambda: ["A"], outputs=modules, queue=False)

        page = self.open_demo(demo)
        self.addCleanup(release.set)
        self.assertTrue(page.wait_for("#forge_refresh_checkpoint", "true"))
        self.choose(page, "other", 0)
        self.assertTrue(started.wait(5))
        self.choose(page, "other", 1)
        page.evaluate("document.querySelector('#forge_refresh_checkpoint').click()")
        self.assertTrue(page.wait_for("#setting_sd_modules .token", "true"))
        started.clear()
        release.set()
        self.assertTrue(started.wait(5), saved)
        self.assertEqual(saved, [["A"], ["A", "B"]])


class GradioFrontendCompatibilityChromiumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chromium = find_chromium()
        if not cls.chromium:
            raise unittest.SkipTest("Chrome or Chromium is not installed")

        with gr.Blocks() as cls.demo:
            with gr.Tabs(elem_id="compat-many-tabs"):
                for index in range(49):
                    with gr.Tab(
                        f"Tab {index:02d}",
                        id=f"many-{index}",
                        elem_id=f"compat-many-panel-{index:02d}",
                    ):
                        gr.Markdown(f"Panel {index:02d}")

            with gr.Tabs(elem_id="compat-visible-tabs"):
                with gr.Tab("Always", id="always", elem_id="compat-visible-always"):
                    gr.Markdown("Always visible")
                with gr.Tab("Toggle", id="toggle", elem_id="compat-visible-toggle") as toggle_tab:
                    gr.Markdown("Dynamically visible")

            with gr.Tabs(elem_id="compat-keyboard-tabs"):
                for index in range(3):
                    with gr.Tab(
                        f"Key {index}",
                        id=f"key-{index}",
                        elem_id=f"compat-keyboard-panel-{index}",
                    ):
                        gr.Markdown(f"Keyboard panel {index}")

            hide_toggle = gr.Button("Hide Toggle", elem_id="compat-hide-toggle")
            show_toggle = gr.Button("Show Toggle", elem_id="compat-show-toggle")
            disable_toggle = gr.Button("Disable Toggle", elem_id="compat-disable-toggle")
            enable_toggle = gr.Button("Enable Toggle", elem_id="compat-enable-toggle")
            hide_toggle.click(lambda: gr.update(visible=False), outputs=toggle_tab, queue=False)
            show_toggle.click(lambda: gr.update(visible=True), outputs=toggle_tab, queue=False)
            disable_toggle.click(
                lambda: gr.update(interactive=False, label="Renamed Toggle"), outputs=toggle_tab, queue=False
            )
            enable_toggle.click(lambda: gr.update(interactive=True, label="Toggle"), outputs=toggle_tab, queue=False)

            render_count = gr.State(2)
            add_render_tab = gr.Button("Add Render Tab", elem_id="compat-add-render-tab")
            remove_render_tab = gr.Button("Remove Render Tab", elem_id="compat-remove-render-tab")

            @gr.render(inputs=render_count)
            def render_tabs(count):
                with gr.Tabs(elem_id="compat-render-tabs"):
                    for index in range(count):
                        with gr.Tab(
                            f"Render {index}",
                            id=f"render-{index}",
                            elem_id=f"compat-render-panel-{index}",
                        ):
                            gr.Markdown(f"Rendered panel {index}")

            add_render_tab.click(lambda count: min(count + 1, 4), inputs=render_count, outputs=render_count)
            remove_render_tab.click(lambda count: max(count - 1, 1), inputs=render_count, outputs=render_count)

        cls.port = reserve_local_port()
        app, _, _ = cls.demo.launch(
            server_name="127.0.0.1",
            server_port=cls.port,
            prevent_thread_lock=True,
            quiet=True,
            css=(
                '.tab-wrapper > .tab-container[role="tablist"] {'
                "overflow-x: auto; overflow-y: hidden; scrollbar-width: thin; }"
                '.tab-wrapper > .tab-container[role="tablist"] > button { flex: 0 0 auto; }'
            ),
        )
        cls.addClassCleanup(cls.demo.close)
        gradio_frontend_compat.install_gradio_tabs_compatibility_route(app)
        cls.url = f"http://127.0.0.1:{cls.port}/"

        with gr.Blocks() as cls.unpatched_demo:
            with gr.Tabs(elem_id="unpatched-visible-tabs"):
                with gr.Tab("Always", id="always", elem_id="unpatched-visible-always"):
                    gr.Markdown("Always visible")
                with gr.Tab("Toggle", id="toggle", elem_id="unpatched-visible-toggle") as unpatched_toggle:
                    gr.Markdown("Dynamically visible")
            unpatched_hide = gr.Button("Hide Toggle", elem_id="unpatched-hide-toggle")
            unpatched_hide.click(
                lambda: gr.update(visible=False),
                outputs=unpatched_toggle,
                queue=False,
            )

        cls.unpatched_port = reserve_local_port()
        cls.unpatched_demo.launch(
            server_name="127.0.0.1",
            server_port=cls.unpatched_port,
            prevent_thread_lock=True,
            quiet=True,
        )
        cls.addClassCleanup(cls.unpatched_demo.close)
        cls.unpatched_url = f"http://127.0.0.1:{cls.unpatched_port}/"

    def test_49_tabs_mount_switch_keyboard_and_reload_stay_responsive(self):
        with cdp_page(self.chromium, self.url) as page:
            ready = page.evaluate(
                _wait_expression(
                    '#compat-many-tabs > .tab-wrapper > .tab-container[role="tablist"]',
                    "element.querySelectorAll(':scope > button').length === 49",
                ),
                timeout=20,
            )
            self.assertTrue(ready)

            initial = page.evaluate(
                """
                (() => {
                    const nav = document.querySelector(
                        '#compat-many-tabs > .tab-wrapper > .tab-container[role="tablist"]'
                    );
                    const buttons = Array.from(nav.children).filter((node) => node.tagName === 'BUTTON');
                    buttons[48].click();
                    return {
                        count: buttons.length,
                        first: buttons[0].textContent.trim(),
                        last: buttons[48].textContent.trim(),
                        horizontalFallback: getComputedStyle(nav).overflowX === 'auto',
                        scrollable: nav.scrollWidth >= nav.clientWidth,
                    };
                })()
                """
            )
            self.assertEqual(initial["count"], 49)
            self.assertEqual(initial["first"], "Tab 00")
            self.assertEqual(initial["last"], "Tab 48")
            self.assertTrue(initial["horizontalFallback"])
            self.assertTrue(initial["scrollable"])
            self.assertTrue(
                page.evaluate(_wait_expression("#compat-many-panel-48", "element.innerText.includes('Panel 48')"))
            )

            page.evaluate(
                """
                (() => {
                    const nav = document.querySelector(
                        '#compat-keyboard-tabs > .tab-wrapper > .tab-container[role="tablist"]'
                    );
                    nav.querySelectorAll(':scope > button')[0].focus();
                })()
                """
            )
            page.send(
                "Input.dispatchKeyEvent",
                {
                    "type": "keyDown",
                    "key": "Tab",
                    "code": "Tab",
                    "windowsVirtualKeyCode": 9,
                    "nativeVirtualKeyCode": 9,
                },
            )
            page.send(
                "Input.dispatchKeyEvent",
                {
                    "type": "keyUp",
                    "key": "Tab",
                    "code": "Tab",
                    "windowsVirtualKeyCode": 9,
                    "nativeVirtualKeyCode": 9,
                },
            )
            focused = page.evaluate(
                "({ role: document.activeElement?.getAttribute('role'), text: document.activeElement?.textContent.trim() })"
            )
            self.assertEqual(focused, {"role": "tab", "text": "Key 1"})
            page.evaluate("document.activeElement.click()")
            self.assertTrue(page.evaluate(_wait_expression("#compat-keyboard-panel-1", "true")))

            time.sleep(2)
            self.assertEqual(page.evaluate("document.readyState"), "complete")

            page.send("Page.reload", {"ignoreCache": True})
            reloaded = page.evaluate(
                _wait_expression(
                    '#compat-many-tabs > .tab-wrapper > .tab-container[role="tablist"]',
                    "element.querySelectorAll(':scope > button').length === 49",
                ),
                timeout=20,
            )
            self.assertTrue(reloaded)

    def test_backend_tab_visibility_update_is_observable(self):
        with cdp_page(self.chromium, self.url) as page:
            page.send("Emulation.setCPUThrottlingRate", {"rate": 4})
            self.assertTrue(
                page.evaluate(
                    _wait_expression(
                        '#compat-visible-tabs > .tab-wrapper > .tab-container[role="tablist"]',
                        "element.querySelectorAll(':scope > button').length === 2",
                    ),
                    timeout=20,
                )
            )
            self.assertTrue(page.evaluate(_wait_expression("#compat-enable-toggle", "true")))
            for mounted in (False, True) * 3:
                with self.subTest(mounted=mounted):
                    if mounted:
                        page.evaluate("document.querySelector('#compat-visible-toggle-button').click()")
                        self.assertTrue(
                            page.evaluate(
                                _wait_expression(
                                    "#compat-visible-toggle", "getComputedStyle(element).display === 'flex'"
                                )
                            )
                        )
                    page.evaluate("document.querySelector('#compat-hide-toggle').click()")
                    self.assertTrue(
                        page.evaluate(
                            _wait_expression(
                                '#compat-visible-tabs > .tab-wrapper > .tab-container[role="tablist"]',
                                "element.querySelectorAll(':scope > button').length === 1",
                                timeout_ms=5_000,
                            )
                        ),
                        "backend Tab.visible updates must remain observable",
                    )
                    self.assertTrue(
                        page.evaluate(
                            _wait_expression(
                                "#compat-visible-always",
                                "getComputedStyle(element).display === 'flex'",
                                timeout_ms=5_000,
                            )
                        ),
                        "hiding the selected tab must select the remaining visible tab",
                    )
                    page.evaluate("document.querySelector('#compat-show-toggle').click()")
                    self.assertTrue(page.evaluate(_wait_expression("#compat-visible-toggle-button", "true")))
            page.evaluate("document.querySelector('#compat-disable-toggle').click()")
            self.assertTrue(
                page.evaluate(
                    _wait_expression(
                        "#compat-visible-toggle-button",
                        "element.disabled && element.textContent.trim() === 'Renamed Toggle'",
                    )
                )
            )
            page.evaluate("document.querySelector('#compat-enable-toggle').click()")
            self.assertTrue(
                page.evaluate(
                    _wait_expression(
                        "#compat-visible-toggle-button", "!element.disabled && element.textContent.trim() === 'Toggle'"
                    )
                )
            )
            self.assertEqual(page.exceptions, [])
            self.assertEqual(page.console_errors, [])

    def test_unpatched_gradio617_has_the_same_backend_visibility_limit(self):
        with cdp_page(self.chromium, self.unpatched_url) as page:
            self.assertTrue(
                page.evaluate(
                    _wait_expression(
                        '#unpatched-visible-tabs > .tab-wrapper > .tab-container[role="tablist"]',
                        "element.querySelectorAll(':scope > button').length === 2",
                    ),
                    timeout=20,
                )
            )
            self.assertTrue(page.evaluate(_wait_expression("#unpatched-hide-toggle", "true")))
            page.evaluate("document.querySelector('#unpatched-hide-toggle').click()")
            time.sleep(2)
            button_count = page.evaluate(
                """
                document.querySelectorAll(
                    '#unpatched-visible-tabs > .tab-wrapper > .tab-container[role="tablist"] > button'
                ).length
                """
            )

        self.assertEqual(button_count, 2)

    def test_gr_render_tab_addition_remains_observable(self):
        with cdp_page(self.chromium, self.url) as page:
            self.assertTrue(
                page.evaluate(
                    _wait_expression(
                        '#compat-render-tabs > .tab-wrapper > .tab-container[role="tablist"]',
                        "element.querySelectorAll(':scope > button').length === 2",
                    ),
                    timeout=20,
                )
            )
            self.assertTrue(page.evaluate(_wait_expression("#compat-remove-render-tab", "true")))
            page.evaluate("document.querySelector('#compat-add-render-tab').click()")
            rendered = page.evaluate(
                _wait_expression(
                    '#compat-render-tabs > .tab-wrapper > .tab-container[role="tablist"]',
                    "element.querySelectorAll(':scope > button').length === 3",
                    timeout_ms=8_000,
                ),
                timeout=12,
            )

            self.assertTrue(rendered, "gr.render tab additions must remain observable")
            page.evaluate("document.querySelector('#compat-render-panel-2-button').click()")
            self.assertTrue(
                page.evaluate(
                    _wait_expression("#compat-render-panel-2", "getComputedStyle(element).display === 'flex'")
                )
            )
            page.evaluate("document.querySelector('#compat-remove-render-tab').click()")
            self.assertTrue(
                page.evaluate(
                    _wait_expression(
                        '#compat-render-tabs > .tab-wrapper > .tab-container[role="tablist"]',
                        "element.querySelectorAll(':scope > button').length === 2",
                        timeout_ms=8_000,
                    )
                ),
                "gr.render tab removals must remain observable",
            )
            self.assertIsNone(page.evaluate("document.querySelector('#compat-render-panel-2-button')"))
            self.assertEqual(page.exceptions, [])
            self.assertEqual(page.console_errors, [])


if __name__ == "__main__":
    unittest.main()
