// code related to showing and updating progressbar shown as the image is being made

function rememberGallerySelection() { }

function getGallerySelectedIndex() { }

function request(url, data, handler, errorHandler) {
    let xhr = new XMLHttpRequest();
    xhr.open("POST", url, true);
    xhr.setRequestHeader("Content-Type", "application/json");
    xhr.onreadystatechange = function () {
        if (xhr.readyState === 4) {
            if (xhr.status === 200) {
                try {
                    let js = JSON.parse(xhr.responseText);
                    handler(js);
                } catch (error) {
                    console.error(error);
                    errorHandler();
                }
            } else {
                errorHandler();
            }
        }
    };
    let js = JSON.stringify(data);
    xhr.send(js);
}

function dispatchWebUiTaskEvent(type, idTask, sourceElementId, response = null) {
    window.dispatchEvent(
        new CustomEvent(type, {
            detail: {
                taskId: idTask,
                sourceElementId: sourceElementId || null,
                response: response ? { ...response } : null,
            },
        }),
    );
}

function pad2(x) {
    return x < 10 ? "0" + x : x;
}

function formatTime(secs) {
    if (secs > 3600) {
        return (
            pad2(Math.floor(secs / 60 / 60)) + ":" + pad2(Math.floor(secs / 60) % 60) + ":" + pad2(Math.floor(secs) % 60)
        );
    } else if (secs > 60) {
        return pad2(Math.floor(secs / 60)) + ":" + pad2(Math.floor(secs) % 60);
    } else {
        return Math.floor(secs) + "s";
    }
}

let originalAppTitle = undefined;

onUiLoaded(function () {
    originalAppTitle = document.title;
});

function setTitle(progress) {
    let title = originalAppTitle;

    if (opts.show_progress_in_title && progress) {
        title = "[" + progress.trim() + "] " + title;
    }

    if (document.title != title) {
        document.title = title;
    }
}

function randomId() {
    return (
        "task(" +
        Math.random().toString(36).slice(2, 7) +
        Math.random().toString(36).slice(2, 7) +
        Math.random().toString(36).slice(2, 7) +
        ")"
    );
}

// starts sending progress requests to "/internal/progress" uri, creating progressbar above progressbarContainer element and
// preview inside gallery element. Cleans up all created stuff when the task is over and calls atEnd.
// calls onProgress every time there is a progress update
function requestProgress(id_task, progressbarContainer, gallery, atEnd, onProgress, inactivityTimeout = 40) {
    let dateStart = new Date();
    let wasEverActive = false;
    let parentProgressbar = progressbarContainer.parentNode;
    let sourceElementId = progressbarContainer.id || null;
    let wakeLock = null;
    let wakeLockPending = false;

    dispatchWebUiTaskEvent("webui:task-start", id_task, sourceElementId);

    if (gallery && gallery.classList.contains("hidden")) gallery = gallery.parentElement.querySelector(".gradio-video");

    let requestWakeLock = async function () {
        if (!opts.prevent_screen_sleep_during_generation || wakeLock || wakeLockPending) return;
        wakeLockPending = true;
        try {
            wakeLock = await navigator.wakeLock.request("screen");
            if (!divProgress) releaseWakeLock();
        } catch (err) {
            console.error("Wake Lock is not supported.");
        } finally {
            wakeLockPending = false;
        }
    };

    let releaseWakeLock = async function () {
        if (!wakeLock) return;
        try {
            await wakeLock.release();
            wakeLock = null;
        } catch (err) {
            console.error("Wake Lock release failed", err);
        }
    };

    let divProgress = document.createElement("div");
    divProgress.className = "progressDiv";
    divProgress.style.display = opts.show_progressbar ? "block" : "none";
    let divInner = document.createElement("div");
    divInner.className = "progress";

    divProgress.appendChild(divInner);
    parentProgressbar.insertBefore(divProgress, progressbarContainer);

    let livePreview = null;
    let idLivePreview = 0;

    let removeProgressBar = function (reason = "ended") {
        if (!divProgress) return;
        const bar = divProgress;
        divProgress = null;
        releaseWakeLock();

        dispatchWebUiTaskEvent("webui:task-end", id_task, sourceElementId, { reason: reason });
        setTitle("");
        bar.remove();
        livePreview?.remove();
        atEnd();
    };

    let funProgress = function () {
        requestWakeLock();
        request(
            "./internal/progress",
            {
                id_task,
                id_live_preview: idLivePreview,
                live_preview: !!gallery && !document.hidden && opts.live_previews_enable !== false,
            },
            function ({ live_preview, ...res }) {
                dispatchWebUiTaskEvent("webui:task-progress", id_task, sourceElementId, res);

                if (res.completed) {
                    removeProgressBar("completed");
                    return;
                }

                let progressText = "";

                divInner.style.width = (res.progress || 0) * 100.0 + "%";
                divInner.style.background = res.progress ? "" : "transparent";

                if (res.progress > 0) {
                    progressText = ((res.progress || 0) * 100.0).toFixed(0) + "%";
                }

                if (res.eta) {
                    progressText += " ETA: " + formatTime(res.eta);
                }

                setTitle(progressText);

                if (res.textinfo && res.textinfo.indexOf("\n") == -1) {
                    progressText = res.textinfo + " " + progressText;
                }

                divInner.textContent = progressText;

                let elapsedFromStart = (new Date() - dateStart) / 1000;

                if (res.active) wasEverActive = true;

                if (!res.active && wasEverActive) {
                    removeProgressBar("inactive");
                    return;
                }

                if (elapsedFromStart > inactivityTimeout && !res.queued && !res.active) {
                    removeProgressBar("timeout");
                    return;
                }

                idLivePreview = res.id_live_preview ?? idLivePreview;
                if (live_preview && gallery) {
                    let img = new Image();
                    img.onload = function () {
                        if (!divProgress) return;
                        if (!livePreview) {
                            livePreview = document.createElement("div");
                            livePreview.className = "livePreview";
                            gallery.insertBefore(livePreview, gallery.firstElementChild);
                            if (typeof setupImageForLightbox === "function" && gallery.classList.contains("gradio-gallery")) {
                                setupImageForLightbox(livePreview);
                            }
                        }

                        livePreview.appendChild(img);
                        if (livePreview.childElementCount > 2) {
                            livePreview.removeChild(livePreview.firstElementChild);
                        }
                    };
                    img.src = live_preview;
                }

                if (onProgress) {
                    onProgress(res);
                }

                setTimeout(funProgress, opts.live_preview_refresh_period || 500);
            },
            function () {
                dispatchWebUiTaskEvent("webui:task-error", id_task, sourceElementId);
                removeProgressBar("error");
            },
        );
    };

    funProgress();
}
