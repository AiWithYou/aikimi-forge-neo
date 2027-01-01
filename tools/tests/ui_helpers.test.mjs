import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

class Element {
    children = [];
    classes = new Set();
    classList = {
        add: name => this.classes.add(name),
        remove: name => this.classes.delete(name),
        contains: name => this.classes.has(name),
    };
    appendChild(child) {
        child.parentNode = child.parentElement = this;
        this.children.push(child);
    }
    insertBefore(child, before) {
        child.parentNode = child.parentElement = this;
        const index = this.children.indexOf(before);
        this.children.splice(index < 0 ? this.children.length : index, 0, child);
    }
    addEventListener() {}
    removeEventListener() {}
}

function load(file, extra = {}) {
    const context = {document: {createElement: () => new Element(), createTextNode: () => new Element()}, ...extra};
    vm.runInNewContext(fs.readFileSync(new URL(`../../javascript/${file}`, import.meta.url), 'utf8'), context);
    return context;
}

test('profiler rows and grouped rows do not overwrite a global loop index', () => {
    const context = load('profilerVisualization.js', {i: 'extension-owned'});
    const table = context.createVisualizationTable({root: 1, 'root/child': 0.2, 'root/small': 0.01}, 0.05);
    assert.ok(table.children.length > 3);
    assert.equal(context.i, 'extension-owned');
});

test('comma-containing profiler paths remain separate branches', () => {
    const context = load('profilerVisualization.js');
    const table = context.createVisualizationTable({
        'a,b': 1, 'a,b/c': 1, 'a,b/c/left': 0.5,
        a: 1, 'a/b,c': 1, 'a/b,c/right': 0.5,
    });
    const cells = table.children.flatMap(row => row.children.map(cell => cell.textContent));
    assert.equal(cells.filter(value => value === 'left').length, 1);
    assert.equal(cells.filter(value => value === 'right').length, 1);
    assert.equal(table.children.length, 7);
});

test('settings comments preserve globals and insert both before and after hints', () => {
    const parent = new Element();
    const span = new Element();
    parent.appendChild(span);
    const setting = new Element();
    setting.id = 'setting_example';
    setting.classes.add('gradio-checkbox');
    setting.querySelector = () => span;
    let callback;
    const context = load('ui_settings_hints.js', {
        comment: 'extension-owned',
        opts: {_comments_before: {example: 'before'}, _comments_after: {example: 'after'}},
        onOptionsChanged: fn => { callback = fn; },
        gradioApp: () => ({querySelectorAll: () => [setting]}),
    });
    callback();
    assert.equal(context.comment, 'extension-owned');
    assert.deepEqual(parent.children.filter(child => child.className === 'settings-comment').map(child => child.innerHTML), ['before', 'after']);
});

test('checkpoint refresh discards a delayed reply after another edit or reopening the same card', () => {
    const {checkpointModuleChoices} = load('extraNetworks.js', {window: {addEventListener() {}}, onUiUpdate() {}});
    const pending = {generation: 'A1', choices: [['Built in', 'Built in'], ['Beta', 'beta']]};
    for (const opened of ['B', 'A2', '']) {
        const update = checkpointModuleChoices(pending, opened, ['missing', 'beta']);
        assert.equal(update.__type__, 'update');
        assert.equal('value' in update, false);
        assert.equal('choices' in update, false);
    }
});

test('checkpoint refresh retains additions made during a scan, including missing IDs', () => {
    const {checkpointModuleChoices} = load('extraNetworks.js', {window: {addEventListener() {}}, onUiUpdate() {}});
    const pending = {generation: 'A', choices: [['Built in', 'Built in'], ['Alpha', 'a'], ['Gamma', 'g']]};
    const selected = ['a', 'z', 'g', 'z'];
    const update = checkpointModuleChoices(pending, 'A', selected);
    assert.equal(update.__type__, 'update');
    assert.equal('value' in update, false);
    assert.deepEqual(Array.from(update.choices, entry => entry[1]), ['Built in', 'a', 'g', 'z']);
    assert.match(update.choices[3][0], /missing/);
    assert.equal(pending.choices.length, 3);
    assert.equal(checkpointModuleChoices(pending, 'A', null).choices.length, 3);
    assert.deepEqual(selected, ['a', 'z', 'g', 'z']);
});

test('checkpoint edits submit the clicked row path for cards and Tree, without reusing a previous path', () => {
    const forms = [];
    const name = {}, path = {};
    const fields = {
        '#txt2img_checkpoints_edit_user_metadata_name textarea': name,
        '#txt2img_checkpoints_edit_user_metadata_path textarea': path,
        '#txt2img_checkpoints_edit_user_metadata_button': {click: () => forms.push([name.value, path.value])},
        '#txt2img_lora_edit_user_metadata_name textarea': name,
        '#txt2img_lora_edit_user_metadata_button': {click: () => forms.push([name.value])},
    };
    const context = load('extraNetworks.js', {
        window: {addEventListener() {}}, onUiUpdate() {}, updateInput() {},
        gradioApp: () => ({getElementById() {}, querySelector: key => fields[key]}),
    });
    context.popup = () => {};
    function click(page, file, tree) {
        const entry = {getAttribute: key => key === 'data-name' ? 'same' : null};
        const row = {
            parentElement: tree ? {getAttribute: () => null, parentElement: entry} : entry,
            querySelector: selector => selector === '.copy-path-button' && file ? {dataset: {clipboardText: file}} : null,
        };
        context.extraNetworksEditUserMetadata({target: {parentElement: row}, stopPropagation() {}}, 'txt2img', page);
    }
    click('checkpoints', '/a & b/same.safetensors', false);
    click('checkpoints', '/別/same.safetensors', true);
    click('checkpoints', null, false);
    click('lora', null, true);
    assert.deepEqual(forms, [['same', '/a & b/same.safetensors'], ['same', '/別/same.safetensors'], ['same']]);
    assert.equal(path.value, '');
});

test('metadata hierarchy preserves false-like values and prototype-named keys', () => {
    const context = load('extraNetworks.js', {
        window: {addEventListener() {}}, onUiLoaded() {}, onUiUpdate() {},
    });
    const input = JSON.parse('{"zero":0,"zero/child":1,"flag":false,"flag/child":2,"__proto__":"text","constructor":{"child":3},"toString":{"child":4}}');
    const flattened = context.extraNetworksFlattenMetadata(input);
    assert.equal(flattened.zero, 0);
    assert.equal(flattened.flag, false);
    assert.equal(flattened.__proto__, 'text');
    assert.equal(Object.hasOwn(flattened, 'constructor'), true);
    assert.equal(Object.hasOwn(flattened, 'toString'), true);
    assert.equal(flattened['constructor/child'], 3);
    assert.equal(flattened['toString/child'], 4);
});

function gamepadViewer(t) {
    t.mock.timers.enable({apis: ['Date', 'setInterval', 'setTimeout']});
    const pads = [];
    const events = {};
    const intervals = new Map();
    const moves = [];
    const record = (e, step) => moves.push([Date.now(), e.gamepad?.index ?? 'wheel', step]);
    const context = load('imageviewerGamepad.js', {
        Date, setTimeout, opts: {},
        window: {addEventListener: (name, fn) => { events[name] = fn; }},
        navigator: {getGamepads: () => pads},
        onOptionsAvailable: fn => { events.available = fn; },
        onOptionsChanged: fn => { events.changed = fn; },
        setInterval(fn, ms) {
            const id = setInterval(fn, ms);
            intervals.set(id, fn);
            return id;
        },
        clearInterval(id) {
            intervals.delete(id);
            clearInterval(id);
        },
        modalPrevImage: e => record(e, -1),
        modalNextImage: e => record(e, 1),
    });
    return {
        pads, intervals, moves,
        options(enabled) {
            const first = !Object.keys(context.opts).length;
            context.opts = {js_modal_lightbox_gamepad: enabled, js_modal_lightbox_gamepad_repeat: 250};
            if (first) events.available?.();
            events.changed?.();
        },
        connect(index, x) {
            pads[index] = {index, axes: [x]};
            events.gamepadconnected({gamepad: pads[index]});
        },
        disconnect(index) {
            const gamepad = pads[index];
            pads[index] = null;
            events.gamepaddisconnected({gamepad});
        },
        wheel: deltaX => events.wheel({deltaX}),
        tick: ms => t.mock.timers.tick(ms),
    };
}

test('gamepad polling follows settings without duplicating or restarting a held input', t => {
    const viewer = gamepadViewer(t);
    viewer.connect(0, 1);
    assert.equal(viewer.intervals.size, 0);
    viewer.options(true);
    viewer.tick(10);
    viewer.options(true);
    viewer.tick(10);
    assert.deepEqual(viewer.moves, [[10, 0, 1]]);
    const stale = [...viewer.intervals.values()];
    viewer.options(false);
    assert.equal(viewer.intervals.size, 0);
    viewer.connect(1, -1);
    assert.equal(viewer.intervals.size, 0);
    viewer.disconnect(1);
    viewer.options(true);
    stale.forEach(fn => fn());
    viewer.tick(10);
    viewer.pads[0].axes[0] = 0;
    stale.forEach(fn => fn());
    viewer.pads[0].axes[0] = 1;
    viewer.tick(10);
    assert.deepEqual(viewer.moves, [[10, 0, 1], [30, 0, 1]]);
});

test('disconnect and index reuse cancel only the affected gamepad, including repeat waits', t => {
    const viewer = gamepadViewer(t);
    viewer.options(true);
    viewer.connect(0, 1);
    viewer.tick(10);
    const stale = [...viewer.intervals.values()];
    viewer.connect(0, -1);
    viewer.connect(2, 1);
    stale.forEach(fn => fn());
    viewer.tick(10);
    viewer.disconnect(0);
    viewer.pads[2].axes[0] = 0;
    viewer.tick(20);
    viewer.pads[2].axes[0] = -1;
    viewer.tick(10);
    assert.deepEqual(viewer.moves, [[10, 0, 1], [20, 0, -1], [20, 2, 1], [50, 2, -1]]);
    viewer.disconnect(2);
    assert.equal(viewer.intervals.size, 0);
    viewer.tick(300);
});

test('missing gamepads stop safely before the disconnect event', t => {
    const viewer = gamepadViewer(t);
    viewer.options(true);
    viewer.connect(0, 1);
    viewer.tick(10);
    viewer.connect(1, 0);
    viewer.pads.fill(null);
    viewer.tick(20);
    assert.equal(viewer.intervals.size, 0);
});

test('gamepad repeat, neutral release and horizontal wheel keep their timing', async t => {
    const viewer = gamepadViewer(t);
    viewer.options(true);
    viewer.connect(0, 0.3);
    viewer.wheel(-0.6);
    for (let elapsed = 10; elapsed <= 280; elapsed += 10) {
        viewer.tick(10);
        await Promise.resolve();
        if (elapsed === 240 || elapsed === 250) viewer.wheel(0.6);
    }
    viewer.pads[0].axes[0] = 0;
    viewer.tick(20);
    await Promise.resolve();
    viewer.pads[0].axes[0] = -0.3;
    viewer.tick(10);
    assert.deepEqual(viewer.moves, [[0, 'wheel', -1], [10, 0, 1], [250, 'wheel', 1], [280, 0, 1], [310, 0, -1]]);
});
