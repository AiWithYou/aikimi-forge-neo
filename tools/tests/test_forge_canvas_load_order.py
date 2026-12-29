"""Exercise Forge Canvas with deterministic image decodes and animation frames."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "modules_forge/forge_canvas/canvas.js"

HARNESS = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const pending = [];
const frames = new Map();
let nextFrame = 0;
function runFrame() {
    assert.equal(frames.size, 1);
    const [id, callback] = frames.entries().next().value;
    frames.delete(id);
    callback();
}
const elements = new Map();
function element(id) {
    if (!elements.has(id)) {
        elements.set(id, {
            style: {},
            addEventListener(type, handler) { this[type] = handler; },
        });
    }
    return elements.get(id);
}
let puts = 0;
let marks = null;
let path;
const ctx = {
    clearRect() { marks = null; },
    drawImage(image) { marks = image.src; },
    getImageData() { return {marks}; },
    putImageData(snapshot) { marks = snapshot.marks; puts++; },
    beginPath() { path = []; },
    moveTo() {},
    lineTo(x, y) { path.push([x, y]); },
    stroke() { marks = path; },
    save() {},
    restore() {},
};
const canvas = Object.assign(element('drawingCanvas_fixture'), {
    getContext: () => ctx,
    getBoundingClientRect: () => ({left: 0, top: 0}),
    setPointerCapture() {},
    hasPointerCapture: () => true,
    releasePointerCapture() {},
    toDataURL: () => 'drawing',
});
const point = x => ({button: 0, clientX: x, clientY: x + 1, preventDefault() {}});
const context = {
    URL,
    window: {location: {href: 'http://fixture.test/', origin: 'http://fixture.test'}},
    ResizeObserver: class { observe() {} },
    setInterval() {},
    requestAnimationFrame(callback) { frames.set(nextFrame, callback); return nextFrame++; },
    cancelAnimationFrame(id) { frames.delete(id); },
    document: {
        addEventListener() {},
        querySelector: () => null,
        createElement: () => ({}),
        getElementById: element,
    },
    Image: class {
        constructor() { this.width = 256; this.height = 256; pending.push(this); }
    },
};
vm.runInNewContext(fs.readFileSync(process.argv[1], 'utf8') + ';globalThis.ForgeCanvas = ForgeCanvas;', context);
const editor = new context.ForgeCanvas('fixture');
editor.adjustInitialPositionAndScale = () => {};
const backgroundWrites = [];
editor.background_gradio_bind.set_value = value => backgroundWrites.push(value);
const source = name => 'forge-file:' + JSON.stringify({path: '/unused', url: '/' + name + '.png'});
const finish = image => image.onload();
function startStroke(historySize = 1) {
    editor.loadImage(source('first'));
    finish(pending[0]);
    for (let i = 1; i < historySize; i++) editor.saveState();
    canvas.pointerdown(point(0));
}
function assertStrokeReleased() {
    assert.equal(frames.size, 0);
    assert.equal(editor.drawing, false);
    assert.equal(editor.temp_draw_bg, null);
    assert.equal(editor.temp_draw_points.length, 0);
}

switch (process.argv[2]) {
case 'batched_moves': {
    startStroke();
    editor.scribbleAlpha = 40;
    const moves = Array.from({length: 240}, (_, i) => [i + 1, i + 2]);
    for (const [x] of moves) {
        canvas.pointermove(point(x));
        if (x % 4 === 0 && x < 240) runFrame();
    }
    assert.equal(puts, 59);
    canvas.pointerup(point(240));
    assert.equal(puts, 60);
    assert.equal(ctx.globalAlpha, 0.4);
    assert.deepEqual(marks, [[0, 1], ...moves]);
    assertStrokeReleased();
    editor.undo();
    assert.equal(marks, null);
    editor.redo();
    assert.deepEqual(marks, [[0, 1], ...moves]);
    break;
}
case 'cancel':
    startStroke();
    editor.scribbleAlpha = 0;
    canvas.pointermove(point(1));
    editor.scribbleAlpha = 100; // Shift released before the queued frame.
    canvas.pointercancel(point(1));
    assert.equal(ctx.globalCompositeOperation, 'destination-out');
    assert.deepEqual(marks.at(-1), [1, 2]);
    assertStrokeReleased();
    break;
case 'sync':
    delete context.requestAnimationFrame;
    startStroke();
    canvas.pointermove(point(1));
    assert.equal(puts, 2);
    canvas.pointerout(point(1));
    assert.equal(puts, 2);
    assertStrokeReleased();
    break;
case 'remove':
case 'clear': {
    startStroke(16);
    assert.equal(editor.history.length, 16);
    editor.saveState = () => assert.fail('Removing the image must not save a snapshot');
    const writes = [];
    editor.foreground_gradio_bind.set_value = value => {
        assert.equal(element('undoButton_fixture').disabled, true);
        assert.equal(element('redoButton_fixture').disabled, true);
        writes.push(value);
    };
    if (process.argv[2] === 'remove') {
        element('removeButton_fixture').click();
        assert.equal(element('uploadHint_fixture').style.display, 'inline-block');
    } else {
        editor.loadImage(null);
    }
    canvas.pointerup(point(0));
    assert.equal(editor.history.length, 0);
    assert.equal(editor.historyIndex, -1);
    assertStrokeReleased();
    assert.equal(element('image_fixture').style.display, 'none');
    assert.deepEqual(writes, ['']);
    break;
}
case 'replace_drawing':
    startStroke();
    editor.resetImage();
    assertStrokeReleased();
    canvas.pointerdown(point(1));
    editor.undo();
    assertStrokeReleased();
    canvas.pointerdown(point(2));
    editor.loadDrawing('replacement');
    finish(pending[1]);
    assertStrokeReleased();
    assert.equal(marks, 'replacement');
    break;
case 'resize_mid_stroke':
    startStroke();
    editor.updateBackgroundImageData = () => {};
    editor.loadImage('upload');
    pending[1].width = 512;
    finish(pending[1]);
    assert.equal(canvas.width, 512);
    assertStrokeReleased();
    break;
case 'switch_mid_stroke':
    startStroke();
    editor.loadImage(source('stale'));
    editor.loadImage(source('latest'));
    finish(pending[2]);
    finish(pending[1]);
    canvas.pointerup(point(0));
    assertStrokeReleased();
    assert.equal(editor.img, 'http://fixture.test/latest.png');
    assert.equal(editor.history.length, 1);
    editor.undo();
    assert.equal(marks, null);
    break;
case 'background_order':
    editor.loadImage(source('first'));
    editor.loadImage(source('latest'));
    finish(pending[1]);
    finish(pending[0]);
    assert.equal(editor.img, 'http://fixture.test/latest.png');
    assert.equal(backgroundWrites.length, 0); // The Qwen server value remains the latest file.
    break;
case 'background_clear':
    editor.loadImage(source('first'));
    editor.loadImage(null);
    finish(pending[0]);
    assert.equal(editor.img, null);
    break;
case 'drawing_order':
    editor.loadDrawing('old strokes');
    editor.loadDrawing('new strokes');
    finish(pending[1]);
    finish(pending[0]);
    assert.equal(marks, 'new strokes');
    break;
case 'drawing_clear':
    editor.loadDrawing('old strokes');
    editor.loadDrawing(null);
    finish(pending[0]);
    assert.equal(marks, null);
    break;
case 'drawing_source_changed':
    editor.loadImage(source('first'));
    finish(pending[0]);
    editor.loadDrawing('strokes for first');
    editor.loadImage(source('latest'));
    finish(pending[2]);
    finish(pending[1]);
    assert.equal(editor.img, 'http://fixture.test/latest.png');
    assert.equal(marks, null);
    break;
case 'latest_drawing_for_latest_source':
    editor.loadImage(source('first'));
    editor.loadImage(source('latest'));
    finish(pending[1]);
    editor.loadDrawing('strokes for latest');
    finish(pending[2]);
    finish(pending[0]);
    assert.equal(editor.img, 'http://fixture.test/latest.png');
    assert.equal(marks, 'strokes for latest');
    break;
case 'same_source_preserves_pending_drawing':
    editor.loadImage(source('first'));
    finish(pending[0]);
    editor.loadDrawing('strokes for first');
    editor.loadImage(source('first'));
    finish(pending[2]);
    finish(pending[1]);
    assert.equal(marks, 'strokes for first');
    break;
default:
    throw new Error('Unknown regression case');
}
"""


class CanvasLoadOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.node = shutil.which("node")
        if cls.node is None:
            raise unittest.SkipTest("Node.js is required for the JavaScript regression")

    def run_case(self, case):
        with tempfile.TemporaryDirectory(prefix="canvas-load-order-") as directory:
            result = subprocess.run(  # noqa: S603
                [self.node, "-e", HARNESS, str(SCRIPT), case],
                cwd=directory,
                capture_output=True,
                check=False,
                text=True,
                timeout=10,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_draw_once_per_frame_and_save_every_move_for_undo_redo(self):
        self.run_case("batched_moves")

    def test_cancel_flushes_pending_stroke_and_releases_buffers(self):
        self.run_case("cancel")

    def test_pointerout_releases_buffers_without_animation_frames(self):
        self.run_case("sync")

    def test_remove_button_discards_history_without_saving(self):
        self.run_case("remove")

    def test_clearing_background_discards_pending_stroke_and_history(self):
        self.run_case("clear")

    def test_pending_frame_cannot_overwrite_reset_undo_or_loaded_drawing(self):
        self.run_case("replace_drawing")

    def test_resizing_for_an_upload_discards_previous_pending_stroke(self):
        self.run_case("resize_mid_stroke")

    def test_latest_qwen_source_discards_previous_pending_stroke(self):
        self.run_case("switch_mid_stroke")

    def test_latest_background_wins_out_of_order_decode(self):
        self.run_case("background_order")

    def test_clearing_background_invalidates_pending_decode(self):
        self.run_case("background_clear")

    def test_latest_drawing_wins_out_of_order_decode(self):
        self.run_case("drawing_order")

    def test_clearing_drawing_invalidates_pending_decode(self):
        self.run_case("drawing_clear")

    def test_new_source_invalidates_pending_drawing_for_previous_source(self):
        self.run_case("drawing_source_changed")

    def test_new_drawing_for_latest_source_survives_obsolete_background_decode(self):
        self.run_case("latest_drawing_for_latest_source")

    def test_same_source_preserves_pending_drawing(self):
        self.run_case("same_source_preserves_pending_drawing")


if __name__ == "__main__":
    unittest.main()
