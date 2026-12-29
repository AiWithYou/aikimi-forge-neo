// attaches listeners to the txt2img and img2img galleries to update displayed generation param text when the image changes

const registeredGalleries = new WeakSet();
const observedModals = new WeakSet();

function setupListeners() {
    const app = gradioApp();
    attachGalleryListeners(app, "txt2img");
    attachGalleryListeners(app, "img2img");

    const modal = app.getElementById("lightboxModal");
    if (modal && !observedModals.has(modal)) {
        modalObserver.observe(modal, {
            attributes: true,
            attributeFilter: ["style"],
        });
        observedModals.add(modal);
    }
}

const modalObserver = new MutationObserver(function (mutations) {
    mutations.forEach(function (mutationRecord) {
        let selectedTab = get_uiCurrentTab()?.innerText;
        if (mutationRecord.target.style.display === "none" && (selectedTab === "txt2img" || selectedTab === "img2img")) {
            gradioApp()
                .getElementById(selectedTab + "_generation_info_button")
                ?.click();
        }
    });
});

function attachGalleryListeners(app, tab_name) {
    const gallery = app.querySelector("#" + tab_name + "_gallery");
    if (!gallery || registeredGalleries.has(gallery)) return;

    const update = () => gradioApp().getElementById(tab_name + "_generation_info_button")?.click();
    gallery.addEventListener("click", update);
    gallery.addEventListener("keydown", (e) => {
        if (e.keyCode == 37 || e.keyCode == 39) {
            // left or right arrow
            update();
        }
    });
    registeredGalleries.add(gallery);
}

onUiLoaded(setupListeners);
onUiTabChange(setupListeners);
onUiUpdate((records) => {
    for (const record of records) {
        for (const node of record.addedNodes) {
            if (node.nodeType === Node.ELEMENT_NODE) return setupListeners();
        }
    }
});
