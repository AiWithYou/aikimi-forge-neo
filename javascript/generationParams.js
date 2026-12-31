// Gradio applies only the returned outputs. Leave the current HTML alone without a matching image.
function galleryInfotext(galleryId, generationInfo) {
    const index = selected_gallery_index_id(galleryId);
    if (!Number.isInteger(index) || index < 0 || typeof generationInfo !== "string") return [];

    let infotexts;
    try {
        infotexts = JSON.parse(generationInfo)?.infotexts;
    } catch {
        return [];
    }
    if (!Array.isArray(infotexts) || typeof infotexts[index] !== "string") return [];

    // Keep the same escaping and line breaks as ui_common.plaintext_to_html.
    const content = infotexts[index]
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#x27;")
        .replaceAll("\n", "<br>\n");
    return ["<p>" + content + "</p>"];
}
