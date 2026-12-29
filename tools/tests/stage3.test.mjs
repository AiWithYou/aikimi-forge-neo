import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import test from "node:test";

test("studio insertion updates the bound Gradio input", () => {
    const input = {value: "", dispatchEvent(event) { this.event = event.type; }};
    const context = {window: {}, Event, onUiUpdate() {}, onUiLoaded() {}, document: {addEventListener() {}}};
    runInNewContext(readFileSync("extensions-builtin/aikimi-ui/javascript/aikimi_workspace.js", "utf8"), context);
    context.window.AikimiWorkspace.setInput(input, "夕焼け");
    assert.equal(input.value, "夕焼け");
    assert.equal(input.event, "input");
});

test("MOSS transfer overwrites and clears both bound fields", () => {
    const field = () => ({value: "old", getClientRects: () => [1], dispatchEvent() {}});
    const positive = field(), negative = field();
    const document = {addEventListener() {}, querySelectorAll(selector) {
        if (selector.includes("#moss-image-negative-prompt")) return [negative];
        if (selector.includes("#moss-image-prompt")) return [positive];
        return [];
    }};
    const context = {window: {AikimiTabs: {getActiveFeature: () => "moss_image", getActiveContainer: () => document}},
        document, Event, onUiUpdate() {}, onUiLoaded() {}};
    runInNewContext(readFileSync("extensions-builtin/aikimi-ui/javascript/aikimi_workspace.js", "utf8"), context);
    for (const value of ["rain", ""]) {
        context.window.AikimiWorkspace.insert("clouds", value);
        assert.equal(positive.value, "clouds");
        assert.equal(negative.value, value);
    }
});

test("Ming receives the negative prompt while CFG hides its control", () => {
    const positive = {getClientRects: () => [1], dispatchEvent() {}};
    const negative = {getClientRects: () => [], dispatchEvent() {}};
    const document = {addEventListener() {},
        querySelectorAll: selector => selector === "#ming-image-prompt textarea" ? [positive] : [],
        querySelector: selector => selector === "#ming-image-negative-prompt textarea" ? negative : null};
    const context = {window: {AikimiTabs: {getActiveFeature: () => "ming_image", getActiveContainer: () => document}},
        document, Event, onUiUpdate() {}, onUiLoaded() {}};
    runInNewContext(readFileSync("extensions-builtin/aikimi-ui/javascript/aikimi_workspace.js", "utf8"), context);
    context.window.AikimiWorkspace.insert("sky", "rain");
    assert.equal(positive.value, "sky");
    assert.equal(negative.value, "rain");
});

function gallery(suffix = "/") {
    const location = new URL("https://example.invalid" + suffix);
    const requests = [], nodes = [];
    function createElement(tag) {
        const node = {
            tag, children: [], checked: false, value: tag === "input" ? "" : undefined,
            append(...children) { this.children.push(...children); },
            replaceChildren(...children) { this.children = children; },
            querySelector(tag) { return this.children.find(child => child.tag === tag); },
            add(option) { this.value ??= option.value; },
            addEventListener(type, fn) { this["on" + type] = fn; },
            showModal() { this.open = true; }, close() { this.open = false; },
            setAttribute() {}, focus() {}
        };
        nodes.push(node);
        return node;
    }
    const root = {dataset: {}, classList: {add() {}}, append() {}};
    const document = {addEventListener() {}, createElement,
        getElementById: id => id === "aikimi-gallery-workspace" ? root : null};
    const context = {window: {location, confirm: () => true, AikimiTabs: {getActiveFeature: () => "gallery"}}, document,
        URL, URLSearchParams, Option: class { constructor(label, value) { this.value = value; } },
        onUiUpdate() {}, onUiLoaded(fn) { fn(); },
        fetch(url, options) {
            return new Promise(resolve => requests.push({url: new URL(url, location), ...options,
                reply(data, status = 200) { resolve({ok: status === 200, status, json: () => data}); }}));
        }};
    runInNewContext(readFileSync("extensions-builtin/aikimi-ui/javascript/aikimi_workspace.js", "utf8"), context);
    return {requests, query: nodes.find(n => n.type === "search"), favorite: nodes.find(n => n.type === "checkbox"),
        message: nodes.find(n => n.tag === "output"), list: nodes.find(n => n.className === "aikimi-gallery-results"),
        detail: nodes.find(n => n.tag === "dialog"), click: label => nodes.find(n => n.textContent === label).onclick()};
}

for (const suffix of ["/", "/subpath", "/subpath/", "/subpath?view=styles", "/subpath/?view=styles"]) {
    test("gallery request from " + suffix, () => {
        const [request] = gallery(suffix).requests;
        assert.equal(request.url.pathname, (suffix === "/" ? "" : "/subpath") + "/aikimi/api/v1/gallery");
        assert.equal(request.credentials, "same-origin");
    });
}

const page = (...ids) => ({total: ids.length,
    items: ids.map(id => ({id, studio: "forge", media: "image", metadata: {}, favorite: true}))});
const flush = () => new Promise(resolve => setImmediate(resolve));

async function loadedGallery(favoritesOnly = false) {
    const ui = gallery();
    ui.requests.shift().reply(page("first.png"));
    await flush();
    if (favoritesOnly) {
        ui.favorite.checked = true;
        const filter = ui.favorite.onchange();
        ui.requests.shift().reply(page("first.png"));
        await filter;
    }
    return ui;
}

test("gallery shares a pending GET between keyword change and search click", async () => {
    const {query, click, requests, list, message} = await loadedGallery();
    query.value = "sky";
    const change = query.onchange();
    const search = click("検索・更新");
    assert.equal(requests.length, 1);
    assert.equal(requests[0].method, "GET");
    assert.equal(requests[0].url.searchParams.get("query"), "sky");
    requests[0].reply(page("sky.png"));
    await Promise.all([change, search]);
    assert.equal(message.textContent, "1 件");
    assert.equal(list.children[0].title, "sky.png");
});

test("gallery keeps the latest search when a different query finishes late", async () => {
    const {query, requests, list} = await loadedGallery();
    query.value = "sky";
    const first = query.onchange();
    query.value = "rain";
    const second = query.onchange();
    assert.deepEqual(requests.map(r => r.url.searchParams.get("query")), ["sky", "rain"]);
    requests[1].reply(page("rain.png"));
    await second;
    requests[0].reply(page("sky.png"));
    await first;
    assert.equal(list.children[0].title, "rain.png");
});

test("gallery reuses a still pending query when switching back to it", async () => {
    const {query, requests, list} = await loadedGallery();
    const searches = ["sky", "rain", "sky"].map(value => {
        query.value = value;
        return query.onchange();
    });
    assert.equal(requests.length, 2);
    requests[0].reply(page("sky.png"));
    requests[1].reply(page("rain.png"));
    await Promise.all(searches);
    assert.equal(list.children[0].title, "sky.png");
});

test("gallery fetches again on explicit refresh after completion", async () => {
    const {requests, click, list} = await loadedGallery();
    const search = click("検索・更新");
    assert.equal(requests.length, 1);
    requests[0].reply(page("updated.png"));
    await search;
    assert.equal(list.children[0].title, "updated.png");
});

test("gallery reports a shared request failure and retries the same URL", async () => {
    const {query, requests, click, message} = await loadedGallery();
    query.value = "sky";
    const change = query.onchange();
    const search = click("検索・更新");
    assert.equal(requests.length, 1);
    requests[0].reply(null, 503);
    await Promise.all([change, search]);
    assert.equal(message.textContent, "操作に失敗しました (HTTP 503)");
    const retry = click("検索・更新");
    assert.equal(requests.length, 2);
    assert.equal(requests[1].url.href, requests[0].url.href);
    requests[1].reply(page());
    await retry;
    assert.equal(message.textContent, "0 件");
});

test("gallery keeps an unfiltered favorite change in the open detail", async () => {
    const {requests, click, list, detail} = await loadedGallery();
    list.children[0].onclick();
    const change = click("★ 解除");
    requests[0].reply({favorite: false});
    await change;
    assert.equal(requests.length, 1);
    assert.equal(detail.open, true);
    assert.equal(list.children[0].querySelector("small").textContent, "Forge");
});

test("gallery refetches when the list finishes loading before the favorite update", async () => {
    const {requests, click, list} = await loadedGallery(true);
    const old = click("検索・更新");
    list.children[0].onclick();
    const change = click("★ 解除");
    requests[0].reply(page("first.png"));
    await old;
    requests[1].reply({favorite: false});
    await flush();
    assert.equal(requests.length, 3);
    requests[2].reply(page());
    await change;
    assert.equal(list.children.length, 0);
});

for (const [label, path] of [["★ 解除", "favorite"], ["隔離", "quarantine"]]) {
    test("gallery refetches after " + path + " despite a pending GET", async () => {
        const {requests, click, list, message, query} = await loadedGallery(true);
        const old = click("検索・更新");
        list.children[0].onclick();
        const mutation = click(label);
        assert.equal(requests[1].method, "POST");
        assert.equal(requests[1].credentials, "same-origin");
        assert.equal(requests[1].headers["Content-Type"], "application/json");
        assert.equal(requests[1].url.pathname, "/aikimi/api/v1/gallery/" + path);
        requests[1].reply({favorite: false});
        await flush();
        assert.equal(requests.length, 3);
        assert.equal(requests[2].method, "GET");
        assert.equal(requests[2].url.href, requests[0].url.href);
        requests[0].reply(page("first.png"));
        await old;
        assert.equal(message.textContent, "検索中…");
        const repeat = query.onchange();
        assert.equal(requests.length, 3);
        requests[2].reply(page());
        await Promise.all([mutation, repeat]);
        assert.equal(list.children.length, 0);
        assert.equal(message.textContent, "0 件");
    });
}
