function selectedGalleryInfotext(galleryId, generationInfo, useLastIfUnselected = false) {
    const index = selected_gallery_index_id(galleryId);
    if (!Number.isInteger(index) || index < -1 || typeof generationInfo !== "string") return null;
    if (index === -1 && !useLastIfUnselected) return null;

    let infotexts;
    try {
        infotexts = JSON.parse(generationInfo)?.infotexts;
    } catch {
        return null;
    }
    const text = Array.isArray(infotexts) ? infotexts.at(index) : null;
    return typeof text === "string" ? text : null;
}

function seedInfotext(galleryId, generationInfo) {
    return [selectedGalleryInfotext(galleryId, generationInfo, true) ?? ""];
}

// Gradio applies only the returned outputs. Leave the current HTML alone without a matching image.
function galleryInfotext(galleryId, generationInfo) {
    const text = selectedGalleryInfotext(galleryId, generationInfo);
    if (text === null) return [];

    // Keep the same escaping and line breaks as ui_common.plaintext_to_html.
    const content = text
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#x27;")
        .replaceAll("\n", "<br>\n");
    return ["<p>" + content + "</p>"];
}
