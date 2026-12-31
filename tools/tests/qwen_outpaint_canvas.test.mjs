import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const script = fs.readFileSync(new URL('../../extensions-builtin/qwen-image21-studio/javascript/qwen_image21_outpaint_canvas.js', import.meta.url), 'utf8');

// Exercise the shipped event handlers without launching a browser or a model.
function editor(pads = [128, 128, 128, 128]) {
    const events = {}, capture = {}, hooks = {}, input = {}, output = {textContent: ''};
    const classes = {toggle() {}, add() {}, remove() {}, contains() {return false;}};
    const ratio = {dataset: {ratio: '1'}, setAttribute() {}};
    const frame = {style: {}}, picture = {style: {}}, view = {clientWidth: 1208, clientHeight: 824};
    const root = {
        dataset: {layout: JSON.stringify({w: 736, h: 512})}, classList: classes, isConnected: true,
        contains: () => false,
        querySelector: selector => ({'.qoc-viewport': view, '.qoc-frame': frame, '.qoc-picture': picture, '.qoc-size': output})[selector],
        querySelectorAll: selector => selector === '[data-ratio]' ? [ratio] : [],
    };
    const control = {
        dataset: {}, classList: classes, closest: selector => selector === '.qoc' ? root : control,
        setPointerCapture() {}, hasPointerCapture() {return true;}, releasePointerCapture() {},
    };
    const target = {closest: selector => selector.includes('.qoc-h,') ? control : root};
    const app = {querySelectorAll: () => root.isConnected ? [root] : [], querySelector: () => input};
    const window = {addEventListener: (name, fn) => {hooks[name] = fn;}};
    vm.runInNewContext(script, {
        console, document: {activeElement: null, addEventListener: (name, fn, early) => {(early ? capture : events)[name] = fn;}},
        window,
        ResizeObserver: class {observe() {} disconnect() {}}, MutationObserver: class {observe() {}},
        gradioApp: () => app, updateInput() {}, onUiLoaded: fn => {hooks.load = fn;}, onAfterUiUpdate: fn => {hooks.update = fn;},
    });
    window.qwen21OutpaintMargins(pads, true);
    hooks.load();
    const pointer = (name, x = 0, y = 0, pointerId = 1) => events[name]({target, button: 0, pointerId, clientX: x, clientY: y, preventDefault() {}});
    return {pointer, output, input, root, hooks, control, frame,
        reset() {
            const button = {dataset: {action: 'reset'}, classList: classes, closest: () => root};
            events.click({target: {closest: () => button}});
        },
        canClick(id = '#qwen21-outpaint-stitch') {
            let allowed = true;
            capture.click?.({target: {closest: selector => selector === id}, preventDefault() {}, stopImmediatePropagation() {allowed = false;}});
            return allowed;
        },
        sync: (values, sourceChanged = false) => window.qwen21OutpaintMargins(values, sourceChanged),
        pads: () => JSON.parse(input.value).pads,
        key: (key, focused = true) => events.keydown({target: {closest: () => focused ? control : null}, key, shiftKey: false, preventDefault() {}}),
    };
}

test('a second pointer cannot take over the drag or change what cancel restores', () => {
    const e = editor();
    e.control.dataset.h = 'e';
    const before = e.output.textContent;
    e.pointer('pointerdown'); e.pointer('pointermove', 96);
    assert.notEqual(e.output.textContent, before);
    delete e.control.dataset.h; // A second finger starts moving the picture.
    e.pointer('pointerdown', 0, 0, 2); e.pointer('pointercancel', 0, 0, 2);
    assert.ok(!e.canClick());
    e.pointer('pointercancel');
    assert.equal(e.input.value, undefined);
    assert.equal(e.output.textContent, before);
    assert.ok(e.canClick());
});

test('a keyboard edit during a drag cannot submit a margin that Escape then rolls back', () => {
    const e = editor([128, 128, 96, 128]);
    const before = e.output.textContent;
    e.control.dataset.h = 'e';
    e.pointer('pointerdown');
    e.key('ArrowRight'); e.key('Escape'); e.pointer('pointerup');
    assert.equal(e.input.value, undefined);
    assert.equal(e.output.textContent, before);
    assert.ok(e.canClick());
    e.key('ArrowRight');
    assert.deepEqual(e.pads(), [128, 128, 128, 128]);
    assert.ok(!e.canClick());
});

test('a canvas preset cannot commit a pending drag before it is cancelled', () => {
    const e = editor();
    const before = e.output.textContent;
    e.pointer('pointerdown'); e.pointer('pointermove', 64);
    e.reset();
    assert.equal(e.input.value, undefined);
    e.pointer('pointercancel');
    assert.equal(e.output.textContent, before);
    e.reset();
    assert.deepEqual(e.pads(), [0, 0, 0, 0]);
});

test('manual finish waits for the drawn margins to reach Gradio, including during a drag', () => {
    const e = editor();
    assert.ok(e.canClick());
    e.pointer('pointerdown'); e.pointer('pointermove', 64, 0);
    assert.ok(!e.canClick());
    assert.ok(e.canClick('#qwen21-outpaint-generate'));
    e.pointer('pointercancel');
    assert.ok(e.canClick());
    e.pointer('pointerdown'); e.pointer('pointermove', 64, 0); e.pointer('pointerup');
    assert.ok(!e.canClick());
    e.sync(e.pads());
    assert.ok(e.canClick());
});

test('failed keyboard commits and numeric, preset or source changes release manual finish', () => {
    for (const [pads, sourceChanged] of [
        [[128, 128, 128, 128], false], [[13, 40, 96, 0], false],
        [[128, 0, 128, 0], false], [[128, 128, 128, 128], true],
    ]) {
        const e = editor();
        e.key('ArrowLeft');
        assert.ok(!e.canClick());
        e.sync(pads, sourceChanged);
        assert.ok(e.canClick());
        assert.notDeepEqual(e.pads(), pads); // The hidden commit still contains the old request.
    }
});

test('half-pixel source movement cannot enlarge the output by one grid cell', () => {
    const e = editor(); // fitted scale is exactly 1 px per source pixel
    const before = e.output.textContent;
    e.pointer('pointerdown'); e.pointer('pointermove', 0.5, 0.5); e.pointer('pointerup', 0.5, 0.5);
    assert.equal(e.output.textContent, before);
    const [l, t, r, b] = e.pads();
    assert.equal(l + r, 256); assert.equal(t + b, 256);
});

test('moving an unaligned canvas to its edge consumes all displayed padding', () => {
    const e = editor([128, 128, 268, 128]); // aligned width: 1152, horizontal padding: 416
    e.pointer('pointerdown'); e.pointer('pointermove', -500, 0); e.pointer('pointerup', -500, 0);
    assert.deepEqual(e.pads(), [0, 128, 416, 128]);
    assert.equal(e.output.textContent, '1152 × 768 px');
});

test('keyboard source movement uses the same aligned boundary as dragging', () => {
    const e = editor([128, 128, 268, 128]);
    e.key('ArrowLeft');
    assert.deepEqual(e.pads(), [106, 128, 310, 128]);
    assert.equal(e.output.textContent, '1152 × 768 px');
});

test('cancelling a source drag restores the original four margins without committing', () => {
    const e = editor([128, 128, 268, 128]);
    e.pointer('pointerdown'); e.pointer('pointermove', 50, 20); e.pointer('pointercancel', 50, 20);
    assert.equal(e.input.value, undefined);
    e.control.dataset.h = 'e';
    e.key('ArrowRight');
    assert.deepEqual(e.pads(), [128, 128, 300, 128]);
});

test('Escape cancels a drag even when focus stayed outside the canvas', () => {
    const e = editor();
    e.control.dataset.h = 'e';
    e.pointer('pointerdown'); e.pointer('pointermove', 64, 0);
    e.key('Escape', false); e.pointer('pointerup');
    assert.equal(e.input.value, undefined);
    assert.equal(e.output.textContent, '992 × 768 px');
});

test('recycled Gradio HTML is initialized again even with unchanged geometry', () => {
    const e = editor();
    e.frame.style = {}; e.output.textContent = ''; e.hooks.update();
    assert.equal(e.output.textContent, '992 × 768 px');
    assert.ok(e.frame.style.width);
});

test('Gradio margins update the frame in left/top/right/bottom order without committing', () => {
    const e = editor();
    e.sync([64, 32, 192, 96]);
    assert.equal(e.output.textContent, '992 × 640 px');
    assert.equal(e.input.value, undefined);
    e.control.dataset.h = 'w';
    e.key('ArrowLeft');
    assert.deepEqual(e.pads(), [96, 32, 192, 96]);
});

test('late image markup and recycled controls use the latest margins, even before first display', () => {
    const e = editor();
    e.root.isConnected = false;
    e.sync([32, 64, 96, 160], true);
    e.sync([64, 0, 32, 0]);
    e.root.isConnected = true;
    e.root.dataset.layout = JSON.stringify({w: 512, h: 512, pads: [32, 64, 96, 160]});
    e.hooks.update();
    assert.equal(e.output.textContent, '608 × 512 px');
    e.sync([0, 0, 0, 0]);
    e.frame.style = {}; e.output.textContent = ''; e.hooks.update();
    assert.equal(e.output.textContent, '512 × 512 px');
    assert.equal(e.input.value, undefined);
});

test('fractional, missing and invalid margins follow the thumbnail display limits', () => {
    const e = editor();
    e.control.dataset.h = 'w';
    e.sync([32.9, null, -5, 4097]);
    assert.equal(e.output.textContent, '768 × 4608 px · 約2 MP以内に調整');
    e.key('ArrowLeft');
    assert.deepEqual(e.pads(), [64, 0, 0, 4096]);
    e.sync([NaN, Infinity, undefined, '']);
    assert.equal(e.output.textContent, '736 × 512 px');
});

test('a changed margin or replacement source discards a drag without writing the old layout back', () => {
    for (const changedSource of [false, true]) {
        for (const event of ['pointerup', 'pointercancel']) {
            const e = editor();
            e.pointer('pointerdown'); e.pointer('pointermove', 60, 0);
            e.sync(changedSource ? [128, 128, 128, 128] : [32, 0, 64, 0], changedSource);
            e.pointer('pointermove', 80, 0); e.pointer(event);
            assert.equal(e.input.value, undefined);
            if (!changedSource) assert.equal(e.output.textContent, '832 × 512 px');
        }
    }
});
