"""The folder button needs one gallery row, even when the path lives in gr.State."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gradio as gr
from gradio.state_holder import SessionState
from PIL import Image

from modules import ui_tempdir
from tools.tests import test_output_folder


def folder_event(app, panel):
    return next(
        fn
        for fn in app.fns.values()
        if len(fn.inputs) == 3 and fn.inputs[0] is panel.gallery and fn.inputs[2] is panel.saved_paths
    )


class OutputFolderInputsTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.fixture = test_output_folder.OutputFolderTests()

    def test_click_sends_only_the_target_gallery_row_and_matching_path(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("Node.js is required to run the folder click handlers")
        create, _, _ = self.fixture.panel_factory(self.directory, [])
        with gr.Blocks(analytics_enabled=False) as app:
            panels = [create(tab, self.directory) for tab in ("txt2img", "img2img", "extras")]
        handlers = {panel.gallery.elem_id: folder_event(app, panel).js for panel in panels}

        script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync(process.argv[1], "utf8");
const images = [{image: {path: "a"}}, {video: {path: "b", meta: {_type: "gradio.FileData"}}, caption: "B"}];
const info = JSON.stringify({saved_paths: ["a.png", "b.mp4"], infotexts: ["first", "second"]});
for (const [id, handler] of Object.entries(JSON.parse(fs.readFileSync(0, "utf8")))) {
    let index = 1;
    const click = vm.runInNewContext(source + "\n(" + handler + ")", {
        selected_gallery_index: () => 0,
        selected_gallery_index_id: target => target === id ? index : -1,
    });
    const result = click(images, "folder", info);
    assert.equal(result[0].length, 1);
    assert.equal(result[0][0], images[1]);
    if (id === "extras_gallery") {
        assert.equal(result[1], 1);
        assert.equal(result[2], null);
    } else {
        assert.equal(result[1], 0);
        assert.deepEqual(JSON.parse(result[2]), {saved_paths: ["b.mp4"]});
        for (const bad of [null, "{", "null", "{}", '{"saved_paths":"ab"}', '{"saved_paths":["a"]}', '{"saved_paths":[0,1]}']) {
            const [rows, offset, paths] = click(images, "folder", bad);
            assert.equal(rows[0], images[1]);
            assert.equal(offset, 0);
            assert.equal(JSON.parse(paths)?.saved_paths?.[0] ?? null, null);
        }
    }
    for (const [rows, selected] of [[null, 0], [[], 0], [[null], 0], [images, -1], [images, 2]]) {
        index = selected;
        assert.equal(JSON.stringify(click(rows, "folder", info)), "[[],-1,null]");
    }
}
"""
        source = Path(__file__).resolve().parents[2] / "javascript/generationParams.js"
        result = subprocess.run(  # noqa: S603 - repository script with synthetic gallery data
            [node, "-e", script, str(source)],
            input=json.dumps(handlers),
            capture_output=True,
            encoding="utf-8",
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_extras_selects_the_original_index_from_each_session_without_mutating_state(self):
        app, panel, namespace, util, output = self.fixture.output_panel(self.directory, "extras")
        event = folder_event(app, panel)
        state = SessionState(app)
        paths = []
        for i in range(2):
            path = Path(self.directory) / str(i) / "result.png"
            path.parent.mkdir()
            Image.new("RGB", (2, 2), (i, 0, 0)).save(path)
            ui_tempdir.register_tmp_file(app, path)
            paths.append(str(path))
        stage = self.fixture.gradio_stage
        rows, _ = stage(app, app.postprocess_data, app.fns[output], [paths, paths.copy()], state)
        with patch.object(ui_tempdir, "shared", namespace["shared"]):
            for session, index, expected in ((state, 1, "1"), (SessionState(app), 1, ""), (state, 0, "0")):
                inputs = stage(app, app.preprocess_data, event, [[rows[index]], index, None], session)
                event.fn(*inputs)
                util.open_folder.assert_called_with(str(Path(self.directory) / expected))
        self.assertEqual(state[panel.saved_paths._id], paths)
