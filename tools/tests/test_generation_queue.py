import ast
import json
import shutil
import subprocess
import sys
import unittest
from collections import OrderedDict
from pathlib import Path

import gradio as gr
from PIL import Image

from modules_forge.forge_canvas.canvas import LogicalImage

original_argv = sys.argv
original_image_cache = gr.processing_utils.save_pil_to_cache
try:
    sys.argv = [sys.argv[0], "--cpu"]
    from modules import progress
finally:
    sys.argv = original_argv
    # Importing progress installs the UI cache override before shared.opts is initialized.
    gr.processing_utils.save_pil_to_cache = original_image_cache


ROOT = Path(__file__).resolve().parents[2]
NODE = shutil.which("node")


@unittest.skipUnless(NODE, "Node.js is required to exercise the Gradio submit handlers")
class Img2imgSubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ui = ast.parse((ROOT / "modules" / "ui.py").read_text(encoding="utf-8"))

    def run_ui_js(self, script):
        fixture = """
const assert = require("node:assert/strict");
const window = {addEventListener() {}};
const opts = {};
function onUiLoaded() {}
function onUiUpdate() {}
function onUiTabChange() {}
function onOptionsChanged() {}
function gradioApp() { return {getElementById: () => ({style: {}})}; }
function randomId() { return "task(test)"; }
function requestProgress() {}
function localSet() {}
"""
        source = (ROOT / "javascript" / "ui.js").read_text(encoding="utf-8")
        result = subprocess.run(  # noqa: S603 - fixed local Node.js fixture
            [NODE], input=fixture + source + "\n" + script, capture_output=True, encoding="utf-8", timeout=15
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_submit_and_queue_keep_only_the_selected_images(self):
        inputs = next(
            node.value
            for node in ast.walk(self.ui)
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "submit_img2img_inputs"
        )
        self.assertEqual(ast.unparse(inputs.right), "custom_inputs")
        fields = [ast.unparse(field) for field in inputs.left.elts]
        self.run_ui_js(
            f"const fields = {json.dumps(fields)};\n"
            """
const images = new Map([
    [0, ["init_img.background"]],
    [1, ["sketch.background", "sketch.foreground"]],
    [2, ["init_img_with_mask.background", "init_img_with_mask.foreground"]],
    [3, ["inpaint_color_sketch.background", "inpaint_color_sketch.foreground"]],
    [4, ["init_img_inpaint", "init_mask_inpaint"]],
    [5, []],
]);
const allImages = [...images.values()].flat();
for (const submitFn of [submit_img2img, submit_img2img_queue, submit_txt2img_queue]) {
    for (const mode of [-1, 6, 1.5, "1", null, undefined, false, NaN, 0, 1, 2, 3, 4, 5]) {
        const args = [...fields, ["extension"], {value: "keep"}];
        args[fields.indexOf("img2img_selected_tab")] = mode;
        const keep = submitFn === submit_txt2img_queue ? allImages : images.get(mode) ?? allImages;
        const expected = args.map(v => allImages.includes(v) && !keep.includes(v) ? null : v);
        expected[0] = "task(test)";
        const actual = submitFn(...args, [], null, "", "", "");
        assert.deepEqual(actual, expected, submitFn.name + " mode " + mode);
    }
}
"""
        )

    def test_autosize_skips_image_decode_unless_enabled(self):
        event = next(
            node
            for node in ast.walk(self.ui)
            if isinstance(node, ast.Call)
            and any(kw.arg == "fn" and ast.unparse(kw.value) == "updateWH" for kw in node.keywords)
        )
        hook = next((kw.value.value for kw in event.keywords if kw.arg == "_js"), "img => [img]")
        component = LogicalImage(numpy=False)
        image = Image.new("RGBA", (31, 17), (12, 34, 56, 78))
        payload = component.postprocess(image)
        output = self.run_ui_js(f"""
const change = ({hook});
const results = [false, true, false, undefined, "true"].map(enabled => {{
    opts.img2img_autosize = enabled;
    return change({json.dumps(payload)}, 512, 512);
}});
console.log(JSON.stringify(results));
""")
        off, on, disabled_again, missing, non_boolean = json.loads(output)
        self.assertEqual(off, [None])
        self.assertEqual([disabled_again, missing, non_boolean], [off, off, off])
        self.assertIsNone(component.preprocess(*off))
        self.assertEqual(on, [payload])
        self.assertEqual(component.preprocess(*on).tobytes(), image.tobytes())


class GenerationQueueTests(unittest.TestCase):
    def setUp(self):
        self.original_pending = progress.pending_tasks
        self.original_current = progress.current_task
        self.original_finished = progress.finished_tasks
        progress.pending_tasks = OrderedDict()
        progress.current_task = None
        progress.finished_tasks = []

    def tearDown(self):
        progress.pending_tasks = self.original_pending
        progress.current_task = self.original_current
        progress.finished_tasks = self.original_finished

    def test_pending_tasks_keep_fifo_order_and_position_text(self):
        progress.add_task_to_queue("task(first)")
        progress.add_task_to_queue("task(second)")

        pending = progress.get_pending_tasks()
        second = progress.progressapi(progress.ProgressRequest(id_task="task(second)"))

        self.assertEqual(pending.size, 2)
        self.assertEqual(pending.tasks, ["task(first)", "task(second)"])
        self.assertTrue(second.queued)
        self.assertEqual(second.textinfo, "In queue: 2/2")

        progress.start_task("task(first)")
        self.assertEqual(progress.current_task, "task(first)")
        self.assertEqual(list(progress.pending_tasks), ["task(second)"])

    def test_queue_buttons_use_existing_multi_submit_wiring(self):
        toprow_source = (ROOT / "modules" / "ui_toprow.py").read_text(encoding="utf-8")
        ui_source = (ROOT / "modules" / "ui.py").read_text(encoding="utf-8")
        javascript_source = (ROOT / "javascript" / "ui.js").read_text(encoding="utf-8")
        webui_source = (ROOT / "webui.py").read_text(encoding="utf-8")

        self.assertIn('self.id_part in {"txt2img", "img2img"}', toprow_source)
        self.assertIn('"Add to Queue"', toprow_source)
        self.assertIn('elem_id=f"{self.id_part}_queue"', toprow_source)
        self.assertIn('"_js": "submit_txt2img_queue"', ui_source)
        self.assertIn('"_js": "submit_img2img_queue"', ui_source)
        self.assertGreaterEqual(ui_source.count('"trigger_mode": "multiple"'), 2)
        self.assertIn("function submitQueued(tabname, args)", javascript_source)
        self.assertIn('return submitQueued("txt2img", arguments)', javascript_source)
        self.assertIn('return submitQueued("img2img", arguments)', javascript_source)
        self.assertIn("const submitTasksByTab = new Map()", javascript_source)
        self.assertIn("startSubmitTask(tabname, id)", javascript_source)
        self.assertIn("finishSubmitTask(tabname, id)", javascript_source)
        self.assertIn("shared.demo.queue(default_concurrency_limit=32)", webui_source)

        queue_function = javascript_source.split("function submitQueued", 1)[1].split(
            "function submit_txt2img_queue", 1
        )[0]
        self.assertNotIn("localSet", queue_function)

    def test_finishing_a_cancelled_waiter_does_not_clear_another_running_task(self):
        progress.add_task_to_queue("task(active)")
        progress.add_task_to_queue("task(cancelled)")
        progress.start_task("task(active)")

        progress.finish_task("task(cancelled)")

        self.assertEqual(progress.current_task, "task(active)")
        self.assertEqual(list(progress.pending_tasks), [])
        response = progress.progressapi(progress.ProgressRequest(id_task="task(cancelled)"))
        self.assertFalse(response.active)
        self.assertFalse(response.queued)
        self.assertTrue(response.completed)

    def test_interrupt_wiring_remains_common_to_all_toprows(self):
        tree = ast.parse(
            (ROOT / "modules" / "ui_toprow.py").read_text(encoding="utf-8")
        )
        toprow = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "Toprow"
        )
        create_submit_box = next(
            node
            for node in toprow.body
            if isinstance(node, ast.FunctionDef) and node.name == "create_submit_box"
        )
        interrupt_function = next(
            node
            for node in create_submit_box.body
            if isinstance(node, ast.FunctionDef) and node.name == "interrupt_function"
        )

        self.assertIsNotNone(interrupt_function)
        queue_condition = next(
            node for node in create_submit_box.body if isinstance(node, ast.If)
        )
        self.assertFalse(
            any(isinstance(node, ast.FunctionDef) for node in queue_condition.body)
        )


if __name__ == "__main__":
    unittest.main()
