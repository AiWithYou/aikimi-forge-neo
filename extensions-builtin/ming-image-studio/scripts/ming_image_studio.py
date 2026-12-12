"""Ming Image Studio controls and authenticated job API."""

from functools import partial

import gradio as gr

from modules import script_callbacks
from modules.aikimi_status import studio_status_html
from modules_forge import gpu_fault
from modules_forge.image_workspace import PRIVATE, ImageWorkspace
from modules_forge.ming_image import checkpoints, core
from modules_forge.ming_image.service import SERVICE

PROFILES = list(
    zip(
        (
            "24GB 高画質 (Aikimi HQ)",
            "16GB 省メモリ高画質 (Aikimi HQ)",
            "Comfy-Org 標準 (W4A8)",
            "Comfy-Org 標準 (INT8)",
        ),
        core.PROFILES,
        strict=True,
    )
)
PRESETS = ((2048, 2048), (2560, 1440), (2432, 1824), (1664, 2496), (1024, 1024))
TEMPLATES = {
    "UI/UX モック": "Design a booking app. Show the date picker, room details and a clearly labeled Reserve button.",
    "ポスター": "Design an exhibition poster titled PAPER CITY. Use folded paper buildings, deep blue ink and a clear date line.",
    "EC 商品ヒーロー": "Photograph a glass coffee brewer on a pale stone counter. Leave the left third free for a headline.",
    "透過アセット": "A single hand-painted fern leaf, isolated on a transparent background with a clean alpha edge.",
    "Figma 風 JSON": '{"type":"FRAME","name":"Checkout","layoutMode":"VERTICAL","children":[{"type":"TEXT","characters":"Order summary"}]}',
}


def readiness(profile):
    spec = core.manifest()["profiles"][profile]
    if spec["status"] != "published":
        return "HQモデルの公開待ちです。Comfy-Org 標準を選択できます。"
    size = sum(item["size"] for item in spec["files"]) / 1e9
    status = "導入済み" if core.weights_installed(core.MODEL_ROOT, {"profile": profile}) else "要準備"
    return f"{size:.1f} GB · {status}"


def refresh_checkpoints(dit, text):
    def refresh(role, current):
        choices = checkpoints.inventory(core.MODEL_ROOT, role)
        return gr.update(choices=choices, value=current if any(v == current for _, v in choices) else "official")

    return refresh("dit", dit), refresh("text", text)


def swap_dimensions(width, height):
    return height, width


def prepare(profile):
    from tools.setup_ming_image import run

    try:
        run(profile=profile)
    except ValueError as exc:
        return str(exc)
    return readiness(profile)


def start(mode, images, prompt, negative, profile, dit, text, transparent, width, height, steps, cfg, shift, seed):
    refs = [item[0] for item in (images or [])] if mode == "img2img" else []
    try:
        job = SERVICE.start(
            dict(
                mode=mode,
                images=refs,
                prompt=prompt,
                negative_prompt=negative,
                profile=profile,
                checkpoint=dit,
                text_checkpoint=text,
                transparent=transparent,
                width=width,
                height=height,
                steps=steps,
                cfg=cfg,
                shift=shift,
                seed=seed,
            )
        )
    except (ValueError, gpu_fault.GPUFaultError) as exc:
        return gr.skip(), gr.skip(), status_html("", "error", str(exc))
    return job, gr.Timer(active=True), status_html(job, "running", "生成中…")


def status_html(job, stage, message, progress=None):
    return studio_status_html(
        "ming_image",
        stage,
        message,
        job_id=job or "",
        progress=progress,
        visible=True,
        result_id="ming-image-preview" if stage == "complete" else "",
    )


def poll(job):
    record = SERVICE.poll(job)
    state = record["status"]
    if state == "complete":
        return record["image_path"], status_html(job, state, "完了"), gr.Timer(active=False)
    if state in ("error", "cancelled", "idle"):
        message = record.get("error") or {"cancelled": "中断しました。", "idle": ""}.get(state, "生成に失敗しました。")
        return gr.skip(), status_html(job, state, message), gr.Timer(active=False)
    if state == "stopping":
        return gr.skip(), status_html(job, "running", "中断処理中…"), gr.skip()
    current, total = record.get("current", 0), record.get("total", 1)
    message = f"{record.get('stage', '準備中')} {current}/{total}"
    return gr.skip(), status_html(job, "running", message, current / total if total else None), gr.skip()


def cancel_job(job):
    SERVICE.cancel(job)
    return poll(job)[1]


def on_ui_tabs():
    with gr.Blocks(analytics_enabled=False) as blocks:
        with gr.Row(elem_id="ming-image-profile") as models:
            profile = gr.Dropdown(PROFILES, value=core.PROFILES[0], label="モデルプロファイル", scale=2, min_width=240)
            ready = gr.Markdown(readiness(core.PROFILES[0]), min_width=150)
            setup = gr.Button("モデルを準備", scale=0, min_width=120)
        with gr.Row(elem_id="ming-image-checkpoints") as checkpoints_row:
            dit = gr.Dropdown(checkpoints.inventory(core.MODEL_ROOT, "dit"), value="official", label="DiT", min_width=190)
            text = gr.Dropdown(
                checkpoints.inventory(core.MODEL_ROOT, "text"), value="official", label="テキストエンコーダー", min_width=190
            )
            refresh = gr.Button("モデル一覧を更新", scale=0, min_width=144)
        prompt = gr.Textbox(label="プロンプト", lines=4, elem_id="ming-image-prompt")
        negative = gr.Textbox(
            label="負のプロンプト（CFG > 1）", visible="hidden", interactive=True, elem_id="ming-image-negative-prompt"
        )
        with gr.Column() as settings:
            transparent = gr.Checkbox(label="透過背景 (RGBA)", elem_id="ming-image-transparent")
            with gr.Row(elem_id="ming-image-size"):
                width = gr.Number(value=2048, precision=0, label="幅", min_width=80, elem_id="ming-image-width")
                height = gr.Number(value=2048, precision=0, label="高さ", min_width=80, elem_id="ming-image-height")
                swap = gr.Button("幅と高さを入れ替え", size="sm", scale=0, min_width=136)
                swap.click(swap_dimensions, [width, height], [width, height], **PRIVATE)
            with gr.Row(elem_id="ming-image-presets"):
                for w, h in PRESETS:
                    gr.Button(f"{w}×{h}", size="sm", min_width=88).click(partial(tuple, (w, h)), outputs=[width, height], **PRIVATE)
            with gr.Row():
                steps = gr.Slider(1, 100, value=12, step=1, precision=0, label="Steps", min_width=180)
                cfg = gr.Slider(1, 20, value=1, step=0.1, label="CFG", min_width=180)
            with gr.Row():
                seed = gr.Number(value=-1, precision=0, label="Seed", min_width=140)
                shift = gr.Number(value=1.15, label="Max shift", min_width=120)
        with gr.Row(elem_id="ming-image-templates") as templates:
            for label, template in TEMPLATES.items():
                button = gr.Button(label, size="sm", min_width=112)
                if label == "透過アセット":
                    button.click(partial(tuple, (template, True)), outputs=[prompt, transparent], **PRIVATE)
                else:
                    button.click(partial(str, template), outputs=prompt, **PRIVATE)
        images = gr.Gallery(
            type="pil",
            elem_id="ming-image-references-gallery",
            label="参照画像（表示順に最大8枚）",
            interactive=True,
            format="png",
        )
        generate = gr.Button("生成", variant="primary")
        cancel = gr.Button("中断")
        with gr.Column() as output:
            image = gr.Image(
                label="生成結果",
                type="pil",
                image_mode=None,
                interactive=False,
                format="png",
                elem_id="ming-image-preview",
            )
            status = gr.HTML()
            send = gr.Button("img2img へ送る")
        workspace = ImageWorkspace(
            blocks,
            "ming-image",
            editable=True,
            models=[models],
            prompts=[prompt, negative],
            actions=[generate, cancel],
            settings=[settings],
            references=[images],
            outputs=[output],
            panels={"テンプレート": [templates], "モデル詳細": [checkpoints_row]},
        )
        job = gr.State(None)
        timer = gr.Timer(0.5, active=False)
        generate.click(
            start,
            [
                workspace.mode,
                images,
                prompt,
                negative,
                profile,
                dit,
                text,
                transparent,
                width,
                height,
                steps,
                cfg,
                shift,
                seed,
            ],
            [job, timer, status],
            api_visibility="private",
        )
        timer.tick(poll, job, [image, status, timer], **PRIVATE)
        cancel.click(cancel_job, job, status, **PRIVATE)

        def send_result(value):
            if value is None:
                raise gr.Error("生成結果がありません。")
            return [value], *workspace.select_mode("img2img")

        send.click(send_result, image, [images, workspace.mode, workspace.tabs, workspace.references], **PRIVATE)
        profile.change(readiness, profile, ready, **PRIVATE)
        setup.click(prepare, profile, ready, api_visibility="private")
        refresh.click(refresh_checkpoints, [dit, text], [dit, text], **PRIVATE)
        cfg.change(lambda value: gr.update(visible=True if value > 1 else "hidden"), cfg, negative, **PRIVATE)
    return [(blocks, "Ming Image", "ming_image_studio")]


def app_started(_blocks, app):
    from modules_forge.ming_image.api import register_api

    register_api(app)


script_callbacks.on_ui_tabs(on_ui_tabs)
script_callbacks.on_app_started(app_started)
