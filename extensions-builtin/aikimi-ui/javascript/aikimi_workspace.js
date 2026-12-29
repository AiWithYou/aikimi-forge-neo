(function () {
    "use strict";

    const studios = {forge: "Forge", qwen_image21: "Qwen Image 2.1", minimax_h3_image: "H3 Image",
        minimax_h3: "MiniMax H3", flux3: "FLUX 3", ming_image: "Ming Image", moss_image: "MOSS Image", irodori: "Irodori TTS", yue2: "YuE2 Music"};
    const endpoint = (name) => window.location.pathname.replace(/\/$/, "") + "/aikimi/api/v1/" + name;
    function element(tag, text) {
        const node = document.createElement(tag);
        if (text !== undefined) node.textContent = text;
        return node;
    }
    async function api(name, method = "GET", data) {
        const response = await fetch(endpoint(name), {method, credentials: "same-origin",
            headers: method === "GET" ? {} : {"Content-Type": "application/json"}, body: JSON.stringify(data)});
        if (!response.ok) throw new Error("操作に失敗しました (HTTP " + response.status + ")");
        return response.json();
    }
    function setInput(input, value) {
        if (!input) throw new Error("このスタジオの入力欄を開いてください。");
        input.value = value;
        input.dispatchEvent(new Event("input", {bubbles: true}));
    }
    function field(label, tag = "input") {
        const wrapper = element("label", label);
        const input = element(tag);
        wrapper.append(input);
        return [wrapper, input];
    }
    function select(label, choices) {
        const [wrapper, input] = field(label, "select");
        for (const [value, caption] of Object.entries(choices)) input.add(new Option(caption, value));
        return [wrapper, input];
    }
    function action(label, callback, feedback) {
        const button = element("button", label);
        button.type = "button";
        button.addEventListener("click", async () => {
            button.disabled = true;
            try { await callback(); }
            catch (error) { feedback.textContent = error.message; }
            finally { button.disabled = false; }
        });
        return button;
    }
    function row(...children) {
        const group = element("div");
        group.className = "aikimi-workspace-actions";
        group.append(...children);
        return group;
    }
    function visible(selector, parent = document) {
        return [...parent.querySelectorAll(selector)].find(node => node.getClientRects().length && !node.readOnly);
    }
    const promptFields = {
        forge: ["#txt2img_prompt textarea,#img2img_prompt textarea", "#txt2img_neg_prompt textarea,#img2img_neg_prompt textarea"],
        moss_image: ["#moss-image-prompt textarea", "#moss-image-negative-prompt textarea"],
        ming_image: ["#ming-image-prompt textarea", "#ming-image-negative-prompt textarea"],
        qwen_image21: ["#qwen21-prompt textarea,#qwen21-outpaint-prompt textarea"],
        minimax_h3_image: ["#ph3-prompt textarea,#official-h3-prompt textarea"],
        minimax_h3: ["#h3-prompt textarea"],
        flux3: ["#flux3-prompt textarea"],
        irodori: ["#irodori-text textarea"]
    };
    function insert(prompt, negative = "") {
        const parent = window.AikimiTabs?.getActiveContainer() || document;
        const feature = window.AikimiTabs?.getActiveFeature();
        const [positiveSelector, negativeSelector] = promptFields[feature] || promptFields.forge;
        const input = visible(positiveSelector, parent)
            || [...parent.querySelectorAll("label")].filter(label => /^(プロンプト|テキスト|歌詞)/.test(label.textContent.trim()))
                .map(label => label.querySelector("textarea")).find(node => node?.getClientRects().length && !node.readOnly);
        setInput(input, prompt);
        const neg = negativeSelector && (feature === "ming_image"
            ? parent.querySelector(negativeSelector) : visible(negativeSelector, parent));
        if (neg) setInput(neg, negative);
    }
    function createDrawer() {
        const drawer = element("dialog");
        drawer.id = "aikimi-prompt-library";
        drawer.className = "aikimi-workspace";
        drawer.setAttribute("aria-label", "プロンプト集");
        const message = element("output");
        const [pickerLabel, picker] = select("テンプレート", {});
        const [titleLabel, title] = field("タイトル");
        const [promptLabel, prompt] = field("プロンプト", "textarea");
        const [negLabel, negative] = field("ネガティブプロンプト", "textarea");
        const [tagsLabel, tags] = field("タグ（カンマ区切り）");
        const [studioLabel, studio] = select("スタジオ", {"": "共通", ...studios});
        const [jsonLabel, fragment] = field("JSON", "textarea");
        const [seedLabel, seed] = field("Seed");
        seed.type = "number";
        seed.placeholder = "ランダム";
        title.maxLength = 160;
        prompt.maxLength = negative.maxLength = 16384;
        prompt.rows = 4;
        const preview = element("div");
        preview.id = "aikimi-expanded-prompt";
        preview.setAttribute("aria-live", "polite");
        let entries = [];
        let revision = 0, session = 0;
        function resetPreview() {
            revision++;
            preview.hidden = true;
            preview.textContent = "";
            message.textContent = "";
        }
        prompt.oninput = seed.oninput = resetPreview;
        async function expand(random) {
            resetPreview();
            const version = revision;
            const value = random || seed.value === "" ? null : seed.valueAsNumber;
            if (!random && (seed.validity.badInput || (value !== null && !Number.isSafeInteger(value)))) {
                throw new Error("Seed は正確に表現できる整数を入力してください。");
            }
            const result = await api("prompt-library/expand", "POST", {text: prompt.value, seed: value});
            if (version !== revision) return;
            seed.value = result.seed;
            preview.textContent = result.prompt;
            preview.hidden = false;
        }
        function loadEntry() {
            resetPreview();
            seed.value = "";
            const entry = entries.find(item => item.id === picker.value) || {};
            title.value = entry.title || "";
            prompt.value = entry.prompt || "";
            negative.value = entry.negative_prompt || "";
            tags.value = (entry.tags || []).join(", ");
            studio.value = entry.studio || "";
            fragment.value = JSON.stringify(entry.json_fragment || {}, null, 2);
            remove.hidden = !entry.id;
        }
        function selectEntry(id = "") {
            picker.replaceChildren(new Option("新規", ""), ...entries.map(e => new Option(e.title, e.id)));
            picker.value = id;
            remove.hidden = !id;
        }
        picker.onchange = loadEntry;
        const remove = action("削除", async () => {
            const id = picker.value;
            if (!id || !window.confirm("このテンプレートを削除しますか？")) return;
            const current = session;
            await api("prompt-library/" + encodeURIComponent(id), "DELETE");
            if (session !== current) return;
            entries = entries.filter(item => item.id !== id);
            if (picker.value !== id) return selectEntry(picker.value);
            selectEntry();
            loadEntry();
        }, message);
        const save = action("保存", async () => {
            if (!title.value.trim()) { title.focus(); throw new Error("タイトルを入力してください。"); }
            const current = session, id = picker.value;
            const entry = await api("prompt-library", "POST", {id: picker.value || undefined, title: title.value,
                prompt: prompt.value, negative_prompt: negative.value, tags: tags.value.split(",").map(v => v.trim()).filter(Boolean),
                studio: studio.value, json_fragment: JSON.parse(fragment.value || "{}")});
            if (session !== current) return;
            entries = [...entries.filter(item => item.id !== entry.id), entry];
            selectEntry(picker.value === id ? entry.id : picker.value);
            message.textContent = "保存しました。";
        }, message);
        const apply = action("スタジオへ挿入", () => {
            insert(preview.hidden ? prompt.value : preview.textContent, negative.value);
            drawer.close();
        }, message);
        apply.className = "aikimi-primary";
        const options = element("details");
        options.append(element("summary", "タグ・スタジオ・JSON"), row(tagsLabel, studioLabel), jsonLabel);
        const heading = row(element("h2", "プロンプト集"), action("閉じる", () => drawer.close(), message));
        drawer.append(heading, row(pickerLabel, titleLabel), promptLabel,
            row(seedLabel, action("展開", () => expand(false), message), action("引き直す", () => expand(true), message)),
            preview, negLabel, options, message, row(remove, save, apply));
        document.body.append(drawer);
        return async () => {
            if (drawer.open) return;
            const current = ++session;
            options.open = false;
            entries = [];
            selectEntry();
            loadEntry();
            save.disabled = true;
            drawer.showModal();
            try {
                const loaded = await api("prompt-library");
                if (current !== session) return;
                entries = loaded;
                selectEntry();
            } catch (error) { if (current === session) message.textContent = error.message; }
            finally { if (current === session) save.disabled = false; }
        };
    }
    let openDrawer;
    async function waitFor(selector, visibleOnly = false) {
        for (let attempt = 0; attempt < 50; attempt++) {
            const input = visibleOnly ? visible(selector) : document.querySelector(selector);
            if (input) return input;
            await new Promise(resolve => setTimeout(resolve, 60));
        }
        throw new Error("送信先を開けませんでした。");
    }
    async function canvasPng(file) {
        const bitmap = await createImageBitmap(file);
        try {
            if (bitmap.width * bitmap.height > 40000000) throw new Error("Canvas の画像サイズ上限を超えています。");
            const canvas = document.createElement("canvas");
            canvas.width = bitmap.width;
            canvas.height = bitmap.height;
            canvas.getContext("2d").drawImage(bitmap, 0, 0);
            return canvas.toDataURL("image/png");
        } finally { bitmap.close(); }
    }
    async function sendTo(item, destination, url) {
        let file;
        if (destination !== "txt2img" && item.media === "image") {
            const response = await fetch(url);
            if (!response.ok) throw new Error("画像を読み込めません。");
            const blob = await response.blob();
            file = new File([blob], item.id.split("/").pop(), {type: blob.type});
        }
        const background = file && destination === "img2img" ? await canvasPng(file) : null;
        const tab = get_uiTopTabButton("tab_" + destination);
        if (!tab) throw new Error("送信先を開けませんでした。");
        tab.click();
        // Gradio mounts the destination asynchronously. Select the image mode
        // only after its tab list exists, and avoid reselecting an active tab.
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        if (destination !== "txt2img") {
            const buttons = Array.from(get_uiTabButtons(await waitFor("#mode_" + destination)));
            const selected = buttons.find(button => button.getAttribute("aria-selected") === "true");
            if (selected && selected !== buttons[0]) buttons[0].click();
        }
        if (destination !== "extras") {
            setInput(await waitFor("#" + destination + "_prompt textarea"), item.metadata.prompt || "");
            setInput(await waitFor("#" + destination + "_neg_prompt textarea"), item.metadata.negative_prompt || "");
        }
        if (background) {
            const container = await waitFor("#img2img_image .forge-container");
            const id = container.id.slice("container_".length);
            // LogicalImage stores the source even when ForgeCanvas mounts later.
            setInput(await waitFor("#" + CSS.escape(id) + ".logical_image_background textarea"), background);
        } else if (file) {
            const input = await waitFor("#extras_image input[type=file]");
            const transfer = new DataTransfer();
            transfer.items.add(file);
            input.files = transfer.files;
            input.dispatchEvent(new Event("change", {bubbles: true}));
        }
    }
    async function sendToStudio(item) {
        const target = {ming_image: "ming-image", moss_image: "moss-image", flux3: "flux3", minimax_h3: "minimax-h3",
            minimax_h3_image: "h3-image", qwen_image21: "qwen-image21", irodori: "irodori", yue2: "yue2"}[item.studio];
        (await waitFor("#aikimi-tab-" + target)).click();
        for (let attempt = 0; attempt < 80; attempt++) {
            if (window.AikimiTabs?.getActiveFeature() === item.studio) {
                if (item.studio !== "minimax_h3_image") {
                    insert(item.metadata.prompt, item.metadata.negative_prompt);
                    return;
                }
                const selector = {p_h3_image: "#ph3-prompt", official_h3_image: "#official-h3-prompt"}[item.studio_subtab];
                const tabs = await waitFor("#h3-image-tabs", true);
                const button = get_uiTabButton(tabs, item.studio_subtab);
                if (!selector || !button) throw new Error("生成元の H3 Image タブを特定できません。");
                if (button.getAttribute("aria-selected") !== "true") button.click();
                setInput(await waitFor(selector + " textarea", true), item.metadata.prompt);
                return;
            }
            await new Promise(resolve => setTimeout(resolve, 50));
        }
        throw new Error("送信先を開けませんでした。");
    }
    function conditions(metadata) {
        const labels = {seed: "Seed", model: "モデル", model_id: "モデル ID", checkpoint: "チェックポイント",
            steps: "Steps", width: "幅", height: "高さ", sampler: "サンプラー", model_family: "モデル系列",
            cfg: "CFG", cfg_scale: "CFG", scheduler: "スケジューラー", denoise: "Denoise", precision: "精度"};
        const info = element("dl");
        for (const [key, label] of Object.entries(labels)) {
            if (metadata[key]) info.append(element("dt", label), element("dd", metadata[key]));
        }
        for (const [key, label] of [["prompt", "プロンプト"], ["negative_prompt", "ネガティブプロンプト"],
            ["lyrics", "歌詞"], ["text", "テキスト"]]) {
            if (!metadata[key] || (["lyrics", "text"].includes(key) && metadata[key] === metadata.prompt)) continue;
            const text = element("dd", metadata[key]);
            text.className = "aikimi-gallery-prompt";
            info.append(element("dt", label), text);
        }
        return info;
    }

    const kinds = {image: "画像", video: "動画", audio: "音声"};
    const pageSize = 24;
    function mountGallery(root) {
        root.dataset.ready = "true";
        root.classList.add("aikimi-workspace");
        const [studioLabel, studio] = select("スタジオ", {"": "すべて", ...studios});
        const [mediaLabel, media] = select("種類", {"": "すべて", ...kinds});
        const [sortLabel, sort] = select("並び順", {newest: "新しい順", oldest: "古い順"});
        const [queryLabel, query] = field("キーワード");
        query.type = "search";
        query.placeholder = "ファイル名・プロンプト・Seed";
        query.maxLength = 512;
        const [favLabel, favorite] = field("お気に入りのみ");
        favorite.type = "checkbox";
        const message = element("output");
        const list = element("div");
        list.className = "aikimi-gallery-results";
        const detail = element("dialog");
        detail.className = "aikimi-gallery-detail";
        let offset = 0, generation = 0, selected = -1;
        let items = [];
        const inFlight = new Map();
        let pendingStart = null;
        const prev = element("button", "前へ"), next = element("button", "次へ");

        function updateTile(index) {
            const item = items[index], button = list.children[index];
            const source = studios[item.studio];
            const caption = button.querySelector("span").textContent;
            const label = (item.favorite ? "★ " : "") + source;
            button.querySelector("small").textContent = label;
            button.setAttribute("aria-label", [label, caption, ...(caption === button.title ? [] : [button.title])].join(" · "));
        }
        function show(index) {
            if (!items[index]) return;
            list.children[selected]?.removeAttribute("aria-current");
            selected = index;
            const tile = list.children[index], item = items[index], name = tile.title;
            tile.setAttribute("aria-current", "true");
            const url = endpoint("gallery/media?id=" + encodeURIComponent(item.id));
            const preview = element({image: "img", video: "video", audio: "audio"}[item.media]);
            preview.src = url;
            if (item.media === "image") preview.alt = name;
            else preview.controls = true;

            const frame = element("div");
            frame.className = "aikimi-gallery-viewer";
            frame.append(preview);
            const info = element("div");
            info.className = "aikimi-gallery-info";
            const feedback = element("output");
            const back = element("button", "←"), forward = element("button", "→"), close = element("button", "閉じる");
            back.ariaLabel = "前の作品";
            forward.ariaLabel = "次の作品";
            back.disabled = !index;
            forward.disabled = index === items.length - 1;
            back.onclick = () => show(index - 1);
            forward.onclick = () => show(index + 1);
            close.onclick = () => detail.close();
            const title = element("h2", studios[item.studio] + " · " + name);
            const bar = row(title, back, element("span", (index + 1) + " / " + items.length), forward, close);
            const send = row();
            function destination(label, callback) {
                send.append(action(label + " へ送る", async () => {
                    await callback();
                    detail.close();
                }, feedback));
            }
            const starLabel = () => item.favorite ? "★ 解除" : "☆ お気に入り";
            const star = action(starLabel(), async () => {
                const result = await api("gallery/favorite", "POST", {id: item.id, enabled: !item.favorite});
                if (items[index] !== item) return refreshAfterMutation();
                item.favorite = result.favorite;
                star.textContent = starLabel();
                updateTile(index);
                await refreshAfterMutation(favorite.checked && !item.favorite);
            }, feedback);
            const actions = row(star);
            if (item.metadata.prompt) {
                actions.append(action("プロンプトをコピー", async () => {
                    await navigator.clipboard.writeText(item.metadata.prompt);
                    feedback.textContent = "コピーしました。";
                }, feedback), action("プロンプト集へ保存", async () => {
                    await api("prompt-library", "POST", {title: name.slice(0, 160), prompt: item.metadata.prompt,
                        negative_prompt: item.metadata.negative_prompt || "", studio: item.studio});
                    feedback.textContent = "プロンプト集に保存しました。";
                }, feedback));
                if (item.studio !== "forge") destination(studios[item.studio], () => sendToStudio(item));
            }
            for (const target of ["txt2img", "img2img", "extras"]) {
                const enabled = (target !== "extras" && item.metadata.prompt) || (target !== "txt2img" && item.media === "image");
                if (enabled) destination(target, () => sendTo(item, target, url));
            }
            if (send.firstChild) send.firstChild.className = "aikimi-primary";
            const quarantine = action("隔離", async () => {
                if (!window.confirm(name + " を隔離しますか？")) return;
                await api("gallery/quarantine", "POST", {id: item.id});
                await refreshAfterMutation();
            }, feedback);
            info.append(send, actions, feedback, conditions(item.metadata), quarantine);
            detail.setAttribute("aria-label", title.textContent);
            detail.replaceChildren(bar, frame, info);
            if (!detail.open) detail.showModal();
            close.focus({preventScroll: true});
            detail.scrollTop = 0;
        }
        detail.onkeydown = event => {
            if (event.target.matches("audio,video") || event.altKey || event.ctrlKey || event.metaKey) return;
            if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
            event.preventDefault();
            show(selected + (event.key === "ArrowLeft" ? -1 : 1));
        };
        detail.onclose = () => {
            if (detail.open) return;
            detail.replaceChildren();
            if (window.AikimiTabs?.getActiveFeature() === "gallery") list.children[selected]?.focus({preventScroll: true});
        };
        function tile(item, index) {
            const name = item.id.split("/").pop();
            const button = element("button");
            button.title = name;
            button.type = "button";
            button.onclick = () => show(index);
            const cover = element("div", kinds[item.media]);
            if (item.media === "image") {
                const img = element("img");
                img.alt = "";
                img.loading = "lazy";
                img.decoding = "async";
                img.onerror = () => { cover.textContent = "画像を開く"; };
                img.src = endpoint("gallery/thumbnail?id=" + encodeURIComponent(item.id));
                cover.replaceChildren(img);
            }
            const caption = item.metadata.prompt?.trim().replace(/\s+/g, " ").slice(0, 90) || name;
            button.append(cover, element("small"), element("span", caption));
            list.append(button);
            updateTile(index);
        }
        function refreshAfterMutation(reload = true) {
            inFlight.clear();
            if (reload || pendingStart !== null) return refresh(pendingStart ?? offset);
        }
        async function refresh(start = 0) {
            const version = ++generation;
            const params = new URLSearchParams({studio: studio.value, media: media.value, query: query.value,
                favorites: favorite.checked, order: sort.value, offset: start, limit: pageSize});
            prev.disabled = next.disabled = true;
            message.textContent = "検索中…";
            const url = "gallery?" + params;
            const request = inFlight.get(url) ?? api(url);
            inFlight.set(url, request);
            pendingStart = start;
            try {
                const result = await request;
                if (version !== generation) return;
                if (start && !result.items.length) return refresh(Math.max(0, start - pageSize));
                if (detail.open) detail.close();
                selected = -1;
                offset = start;
                items = result.items;
                list.replaceChildren();
                items.forEach(tile);
                const range = result.total > pageSize ? (offset + 1) + "–" + (offset + items.length) + " / " : "";
                message.textContent = range + result.total + " 件" + (result.truncated ? "（走査上限に到達）" : "");
                prev.disabled = offset <= 0;
                next.disabled = offset + pageSize >= result.total;
                prev.hidden = next.hidden = result.total <= pageSize;
            } catch (error) {
                if (version !== generation) return;
                message.textContent = error.message;
                if (detail.open) detail.querySelector("output").textContent = error.message;
            } finally {
                if (version === generation) pendingStart = null;
                if (inFlight.get(url) === request) inFlight.delete(url);
            }
        }
        prev.onclick = () => refresh(offset - pageSize);
        next.onclick = () => refresh(offset + pageSize);
        for (const input of [studio, media, sort, favorite]) input.onchange = () => refresh();
        query.onchange = () => refresh();
        const filters = row(studioLabel, mediaLabel, sortLabel, queryLabel, favLabel, action("検索・更新", () => refresh(), message));
        filters.className += " aikimi-gallery-filters";
        root.append(filters, row(message, prev, next), list, detail);
        refresh();
    }
    function mount() {
        const nav = document.getElementById("aikimi-feature-nav");
        if (nav && !document.getElementById("aikimi-library-open")) {
            openDrawer ||= createDrawer();
            const button = element("button", "プロンプト集");
            button.id = "aikimi-library-open";
            button.onclick = openDrawer;
            button.type = "button";
            button.title = "プロンプト集 (Alt+P)";
            button.setAttribute("aria-keyshortcuts", "Alt+P");
            nav.append(button);
        }
        const gallery = document.getElementById("aikimi-gallery-workspace");
        if (gallery && !gallery.dataset.ready && window.AikimiTabs?.getActiveFeature() === "gallery") mountGallery(gallery);
    }
    document.addEventListener("keydown", event => {
        if (event.altKey && event.code === "KeyP" && openDrawer && !event.repeat) {
            event.preventDefault();
            openDrawer();
        }
    });
    onUiLoaded(mount);
    onUiUpdate(mount);
    document.addEventListener("aikimi:feature-tab-change", () => requestAnimationFrame(mount));
    window.AikimiWorkspace = {insert, setInput};
})();
