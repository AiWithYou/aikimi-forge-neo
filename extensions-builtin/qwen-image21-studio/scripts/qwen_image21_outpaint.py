"""Outpaint with the same native Qwen worker; optional manual PNG tools."""

import json
import math
import os
import tempfile
import threading
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path

import gradio as gr
from PIL import Image

from modules_forge.qwen_image21.capabilities import recommended_steps, sampling_recommendations
from modules_forge.qwen_image21.outpaint import (
    MAX_SIDE,
    WEIGHTS,
    Plan,
    normalize_image,
    prepare,
    prepare_source,
    recipe,
    stitch,
)
from modules_forge.qwen_image21.outpaint_gui import canvas_markup, parse_canvas_commit
from modules_forge.qwen_image21.ui_shared import register_outpaint

PRIVATE = {"api_visibility": "private", "show_progress": "hidden", "queue": False}
EMPTY = "元画像を選び、広げたい方向の余白を指定してください。"
READY = "作成すると、保存用の参照PNGとComfyUIへの指示が下に表示されます。"
_EXPORT_DIRECTORY = None
_EXPORT_LOCK = threading.Lock()
# Order matches the left/top/right/bottom margin inputs.
DIRECTIONS = {
    "四方": (1, 1, 1, 1),
    "左右": (1, 0, 1, 0),
    "上下": (0, 1, 0, 1),
    "左": (1, 0, 0, 0),
    "右": (0, 0, 1, 0),
    "上": (0, 1, 0, 0),
    "下": (0, 0, 0, 1),
}


@dataclass(frozen=True)
class PreparedCanvas:
    original: Image.Image
    plan: Plan
    token: str
    inputs: tuple
    summary: str


def _draft_settings(margins, version, scene):
    # int and integral float inputs from Gradio describe the same request.
    return tuple(map(float, margins)), version, scene.strip()


def _settings_error(margins, version, scene):
    if not all(type(v) in (int, float) and 0 <= v <= MAX_SIDE and int(v) == v for v in margins):
        return f"余白は0〜{MAX_SIDE} pxの整数で指定してください。"
    if type(version) is not str or (version != "none" and version not in WEIGHTS):
        return "Outpaint LoRAはなし・v1・v2を選んでください。"
    if type(scene) is not str or len(scene) > 10000:
        return "描き足す内容は10000文字以内で入力してください。"
    return None


def input_signature(source, left, top, right, bottom, version, scene):
    original = normalize_image(source)
    pixels = (original.mode, original.size, sha256(original.tobytes()).hexdigest())
    return pixels, *_draft_settings((left, top, right, bottom), version, scene)


def save_png(image, name):
    # A readable, size-bearing file name helps pick the right file in ComfyUI.
    # Reuse identical exports and clean this source cache on process shutdown.
    global _EXPORT_DIRECTORY
    try:
        digest = sha256(image.mode.encode() + str(image.size).encode() + image.tobytes()).hexdigest()
        with _EXPORT_LOCK:
            if _EXPORT_DIRECTORY is None:
                _EXPORT_DIRECTORY = tempfile.TemporaryDirectory(prefix="aikimi-outpaint-")
            directory = os.path.join(_EXPORT_DIRECTORY.name, digest)
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, f"{name}.png")
            if not os.path.exists(path):
                image.save(path, format="PNG")
    except OSError as exc:
        raise gr.Error(f"PNGを一時保存できません: {exc}") from exc
    return path


def margin(value):
    """Lenient reading for shortcuts/preview only; prepare() still validates."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return 0
    return int(min(value, 4096))


def direction_of(left, top, right, bottom):
    enabled = tuple(int(margin(value) > 0) for value in (left, top, right, bottom))
    return next((name for name, pattern in DIRECTIONS.items() if pattern == enabled), None)


def apply_direction(direction, left, top, right, bottom):
    if direction not in DIRECTIONS:
        return tuple(gr.update() for _ in range(4))
    current = [margin(value) for value in (left, top, right, bottom)]
    amount = max(current) or 128
    # Keep manually typed amounts on sides that stay enabled.
    return tuple(
        gr.update(value=(value or amount) if enabled else 0)
        for value, enabled in zip(current, DIRECTIONS[direction], strict=True)
    )


def preview_canvas(source, left, top, right, bottom):
    if source is None:
        return gr.update(visible=False), "", False
    try:
        plan = prepare_source(source, left, top, right, bottom)[1]
    except (OSError, ValueError) as exc:
        return gr.update(visible=True), f"**余白を調整してください。** {exc}", False
    width, height = plan.size
    caption = (
        f"元画像 {plan.source_width} × {plan.source_height} → **完成 {width} × {height} px**  \n"
        "斜線に描き足す / 橙枠が元画像"
    )
    adjustments = [
        f"{side} +{actual - margin(entered)} px"
        for side, actual, entered in zip(
            ("左", "上", "右", "下"),
            (plan.left, plan.top, plan.right, plan.bottom),
            (left, top, right, bottom),
            strict=True,
        )
        if actual != margin(entered)
    ]
    if adjustments:
        caption += "  \n32 px単位に合わせて調整: " + " / ".join(adjustments)
    return gr.update(visible=True), caption, True


def source_panel(source, previous):
    if source is None:
        return gr.update(label="元画像を選ぶ", open=True), gr.update(visible=bool(previous)), "元画像"
    try:
        original = normalize_image(source)
        return (
            gr.update(label=f"元画像 {original.width} × {original.height} px · 変更", open=False),
            gr.update(visible=True),
            f'<span aria-hidden="true">{original.width} × {original.height}</span>',
        )
    except (OSError, ValueError):
        return gr.update(open=True), gr.update(visible=True), "元画像"


def remember_original(source):
    """User uploads/pastes reset the baseline; programmatic continuation does not."""
    original = save_png(normalize_image(source), "outpaint-original") if source is not None else None
    return original, gr.update(interactive=False), "アップロードした元画像" if original else ""


def source_from_result(completed, current, request: gr.Request):
    studio, owner = native_studio(), native_owner(request)
    if current and not studio.status(current, owner)["done"]:
        raise gr.Error("生成が終わってから、結果を元画像にしてください。")
    if not completed:
        raise gr.Error("先に画像を生成してください。")
    with Image.open(studio.artifact(completed, owner)) as image:
        source = normalize_image(image)
    return source, gr.update(selected="range"), gr.update(interactive=True), "生成結果を元画像にしています。"


def original_source(original):
    if not original:
        raise gr.Error("元画像を選び直してください。")
    with Image.open(original) as image:
        source = normalize_image(image)
    return source, gr.update(selected="range"), gr.update(interactive=False), "アップロードした元画像"


def preview_for_native(source, left, top, right, bottom):
    column, caption, valid = preview_canvas(source, left, top, right, bottom)
    return column, caption, valid, gr.update(selected="range")


def commit_canvas(value, source):
    try:
        return parse_canvas_commit(value, source)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def handoff_steps(settings):
    comfy = settings["comfyui"]
    width, height = settings["canvas_size"]
    adapter = f"`{settings['weights']}` を使う" if settings["weights"] else "LoRAを無効にする"
    return (
        f"1. [ausboss配布ページ]({settings['source']})のワークフローで {adapter}\n"
        f"2. 参照PNGを `{comfy['reference_input']}` に読み込み、resolutionを `{comfy['reference_resolution']}` にする\n"
        "3. 下の指示をプロンプトへ貼り付ける\n"
        f"4. latentは `{comfy['latent_source']}` をそのまま使い、"
        f"{comfy['steps']} steps · CFG {comfy['cfg']:g} · {comfy['sampler']} / {comfy['scheduler']} · "
        f"denoise {comfy['denoise']:g}。Set Latent Noise Maskは使わない\n"
        f"5. **{width} × {height} px** で出力された画像を保存し、[3 · 完成画像](#qwen21-outpaint-restore)へ"
    )


def prepare_canvas(source, left, top, right, bottom, version, scene):
    try:
        original, canvas, plan = prepare(source, left, top, right, bottom)
        settings = recipe(plan, version, scene)
        signature = input_signature(original, left, top, right, bottom, version, scene)
    except (OSError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc
    summary = f"**参照PNGを作成しました · {plan.size[0]} × {plan.size[1]} px · LoRA {version}**"
    if settings["warnings"][1:]:
        summary += "\n\n" + "\n\n".join(settings["warnings"][1:])
    summary += "  \n[2 · ComfyUIで生成 ↓](#qwen21-outpaint-handoff) · [3 · 完成画像 ↓](#qwen21-outpaint-restore)"
    token = sha256(json.dumps(signature, ensure_ascii=False).encode("utf-8")).hexdigest()
    return PreparedCanvas(original, plan, token, signature, summary), canvas, settings["prompt"], settings, summary


def draft_changed(source, left, top, right, bottom, version, scene, state, binding, generated):
    changed = False
    if state:
        try:
            margins = (left, top, right, bottom)
            # Keep image-first validation for malformed inputs. A settings match still needs fresh pixels.
            if isinstance(source, Image.Image) and not _settings_error(margins, version, scene):
                changed = _draft_settings(margins, version, scene) != state.inputs[1:]
            if not changed:
                changed = input_signature(source, left, top, right, bottom, version, scene) != state.inputs
        except (OSError, TypeError, ValueError):
            changed = True
    message = (
        "**未反映の変更があります。** 下の参照PNG・指示・画像は前回の作成時のままです。"
        "「参照PNGを作成」で更新すると、生成画像の選び直しが必要です。"
        if changed
        else state.summary
        if state
        else READY
        if source is not None
        else EMPTY
    )
    valid_binding = False
    validation = "今回の参照から生成した画像を選んでください。"
    if changed:
        validation = (
            "未反映の変更があります。[参照PNGの作成へ戻る ↑](#qwen21-outpaint-source)。"
            "入力を作成時の値に戻すと、前回の生成画像のまま完成画像を作れます。"
        )
    elif state and binding == state.token:
        token, status, _ = generated_status(state, generated, False)
        valid_binding = token == state.token
        if valid_binding:
            validation = status
    return (
        changed,
        message,
        gr.update(interactive=source is not None),
        gr.update(interactive=valid_binding),
        gr.update(label="前回の完成画像（変更は未反映）" if changed else "完成画像"),
        validation,
        gr.update(label="前回の参照PNG（変更は未反映）" if changed else "参照PNG"),
        gr.update(label="前回の指示（変更は未反映）" if changed else "プロンプトへ貼り付ける指示"),
        gr.update(label="前回の参照PNGを保存" if changed else "参照PNGを保存"),
        gr.update(label="前回の完成画像を保存" if changed else "完成画像を保存"),
    )


def generated_status(state, generated, dirty):
    if not state:
        return None, "先に参照PNGを作成してください。", gr.update(interactive=False)
    width, height = state.plan.size
    if dirty:
        return None, "未反映の変更があります。参照PNGを作成し直してください。", gr.update(interactive=False)
    if generated is None:
        return (
            None,
            f"今回の参照からComfyUIで生成した **{width} × {height} px** の画像を選んでください。",
            gr.update(interactive=False),
        )
    try:
        image = normalize_image(generated)
    except (OSError, ValueError) as exc:
        return None, str(exc), gr.update(interactive=False)
    if image.size != state.plan.size:
        return (
            None,
            (
                f"**サイズが違います: {image.width} × {image.height} px**。"
                f"必要なサイズは **{width} × {height} px** です。ComfyUIの出力サイズを合わせて生成し直してください。"
            ),
            gr.update(interactive=False),
        )
    return (
        state.token,
        (f"**サイズ一致 · {width} × {height} px**。今回の参照から生成した画像なら「完成画像を作成」を押してください。"),
        gr.update(interactive=True),
    )


def _click_image(value, component):
    # With preprocess=False Gradio still checks and caches uploads. Decode only after checking settings.
    if component is None or value is None:
        return value
    return component.preprocess(component.data_model.model_validate(value))


def restore_original(
    state, generated, feather, binding, dirty, source, left, top, right, bottom, version, scene, *, uploads=(None, None)
):
    if not state:
        raise gr.Error("先に参照PNGを作成してください。")
    if dirty:
        raise gr.Error("未反映の変更があります。参照PNGを作成し直してください。")
    if binding != state.token:
        raise gr.Error("参照が新しくなりました。今回の参照から生成した画像を選び直してください。")
    margins = (left, top, right, bottom)
    if error := _settings_error(margins, version, scene):
        raise gr.Error(error)
    if type(feather) not in (int, float) or not 0 <= feather <= 128 or int(feather) != feather:
        raise gr.Error("境界をなじませる幅は0〜128 pxの整数で指定してください。")
    source_input, generated_input = uploads
    try:
        # An earlier draft response can have reset dirty after the user changed the source.
        if (
            _draft_settings(margins, version, scene) != state.inputs[1:]
            or input_signature(_click_image(source, source_input), *margins, version, scene) != state.inputs
        ):
            raise gr.Error("未反映の変更があります。入力を元に戻すか、参照PNGを作成し直してください。")
        generated = _click_image(generated, generated_input)
        return stitch(state.original, generated, state.plan, feather)
    except gr.Error:
        raise
    except (OSError, Image.DecompressionBombError) as exc:
        raise gr.Error("画像を読み込めません。アップロードし直してください。") from exc
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def finish_for_ui(state, generated, feather, binding, dirty, *inputs, uploads=(None, None)):
    try:
        result = restore_original(state, generated, feather, binding, dirty, *inputs, uploads=uploads)
    except gr.Error as exc:
        return gr.skip(), gr.skip(), exc.message
    path = save_png(result, f"qwen-outpaint-{result.width}x{result.height}")
    return result, gr.update(value=path, interactive=True, label="完成画像を保存"), "完成画像を作成しました。"


def cleared_result():
    return gr.update(value=None, label="完成画像"), gr.update(value=None, interactive=False, label="完成画像を保存")


def prepare_for_ui(source, left, top, right, bottom, version, scene, generated, previous=None, binding=None):
    state, canvas, prompt, settings, summary = prepare_canvas(source, left, top, right, bottom, version, scene)
    maximum = min(128, (min(state.plan.source_width, state.plan.source_height) - 1) // 2)
    token, message, _ = generated_status(state, generated if binding == state.token else None, False)
    valid_binding = token == state.token
    if generated is not None and not valid_binding:
        message = (
            "**参照を更新しました。** 以前の生成画像は残しています。今回の参照から生成した画像を選び直してください。"
        )
    feather = gr.update(maximum=maximum)
    if not previous or previous.token != state.token:
        feather["value"] = min(32, maximum)
    width, height = state.plan.size
    reference_file = save_png(canvas, f"qwen-outpaint-reference-{width}x{height}")
    restored, final_download = cleared_result()
    return (
        state,
        gr.update(value=canvas, label="参照PNG"),
        gr.update(value=prompt, label="プロンプトへ貼り付ける指示"),
        settings,
        summary,
        False,
        binding,
        gr.update(visible=True),
        gr.update(visible=True),
        feather,
        message,
        gr.update(interactive=valid_binding),
        restored,
        gr.update(value=reference_file, interactive=True, label="参照PNGを保存"),
        handoff_steps(settings),
        final_download,
    )


def uploaded(state, generated, dirty):
    binding, message, button = generated_status(state, generated, dirty)
    return binding, message, button, *cleared_result()


def feather_changed():
    # Recomputing this CPU-only result is cheap; never offer a stale download.
    return cleared_result()


def native_studio():
    from modules.paths import data_path, script_path
    from modules_forge.qwen_image21.service import get_studio

    return get_studio(Path(script_path) / "models" / "Qwen-Image-2.1", Path(data_path) / "outputs" / "qwen-image-2.1")


def native_owner(request):
    if not request.session_hash:
        raise ValueError("ブラウザーのOutpaint画面から操作してください。")
    return f"{request.username or ''}:{request.session_hash}"


def adapter_status(version):
    if version == "none":
        return ""
    from modules_forge.qwen_image21.outpaint_lora import installed

    # Keep UI construction lightweight, including when the model is absent.
    runtime = Path(__file__).resolve().parents[3] / "models" / "Qwen-Image-2.1"
    try:
        installed(runtime, version)
    except (OSError, ValueError):
        return f"Outpaint {version} · 初回のみ追加LoRA（約160 MB）の準備が必要です。Qwen本体は共用します。"
    return ""


def setup_visibility(version):
    return gr.update(visible=bool(adapter_status(version)))


# Gradio discovers and injects its progress tracker through this default.
def prepare_native(version, progress=gr.Progress()):  # noqa: B008
    if version == "none":
        return ""
    from modules_forge.qwen_image21.outpaint_lora import install

    try:
        install(
            native_studio().runtime, version, lambda fraction: progress(fraction, desc=f"Outpaint {version}を準備中")
        )
        return adapter_status(version)
    except Exception as exc:
        return f"準備できませんでした: {exc}"


def start_native(
    source,
    left,
    top,
    right,
    bottom,
    version,
    scene,
    feather,
    steps,
    seed,
    precision,
    previous,
    request: gr.Request,
    *shared,
):
    from modules_forge.qwen_image21.core import Request

    try:
        original, plan = prepare_source(source, left, top, right, bottom)
        settings = recipe(plan, version, scene)
        from modules_forge.qwen_image21.outpaint_profile import resolve

        profile = resolve(shared, steps) if shared else {"precision": precision, "steps": steps}
        generation = Request(
            prompt=settings["prompt"],
            width=plan.size[0],
            height=plan.size[1],
            seed=seed,
            **profile,
            input_images=(save_png(original, "outpaint-source"),),
            outpaint_version=version,
            outpaint_margins=(left, top, right, bottom),
            outpaint_feather=feather,
        )
        # The service reopens the saved PNG during validation and job creation.
        del original
        identifier = native_studio().start(generation, native_owner(request))
        for message in sampling_recommendations(generation.to_dict()):
            gr.Warning(message)
        return (
            identifier,
            "生成を開始しました。初回のモデル読み込みには時間がかかります。",
            gr.update(interactive=False),
            gr.update(interactive=True),
            gr.update(active=True),
            gr.update(label="前回の結果 · 新しい画像を生成中" if previous else "生成結果"),
            gr.update(label="結果のPNGを保存"),
            gr.update(interactive=False),
        )
    except Exception as exc:
        return gr.update(), str(exc), *[gr.update() for _ in range(6)]


def poll_native(identifier, completed, valid, request: gr.Request, *shared):
    if not identifier:
        return [gr.update()] * 11
    if shared:
        from modules_forge.qwen_image21.outpaint_profile import resolve

        try:
            resolve(shared[1:], shared[0])
        except ValueError:
            valid = False
    try:
        studio = native_studio()
        state = studio.status(identifier, native_owner(request))
        done = state["done"]
        result, download = gr.update(), gr.update()
        completed_update, stage, details = gr.update(), gr.update(), gr.update()
        message = f"{state['message']} · 経過 {state['elapsed']:.0f} 秒"
        can_continue = bool(completed) and done
        if can_continue:
            result = gr.update(label="前回の生成結果 · 開始時の設定")
        if done and state["state"] == "complete":
            path = studio.artifact(identifier, native_owner(request))
            with Image.open(path) as image:
                size = f"{image.width} × {image.height} px"
                export = save_png(image, f"qwen-outpaint-{image.width}x{image.height}-{identifier[:8]}")
            result = gr.update(value=str(path), visible=True, label=f"生成結果 · {size} · 開始時の設定")
            download = gr.update(value=export, visible=True, interactive=True, label="結果のPNGを保存")
            details = state["message"] + f" · 経過 {state['elapsed']:.0f} 秒"
            if state.get("applied_profile"):
                details += "\n\n" + state["applied_profile"]
            message = f"完了 · {size} · [結果を見る](#qwen21-outpaint-view)"
            completed_update, stage, can_continue = identifier, gr.update(selected="result"), True
        return (
            message,
            gr.update(interactive=done and valid),
            gr.update(interactive=not done),
            gr.update(active=not done),
            result,
            download,
            completed_update,
            stage,
            gr.update(interactive=can_continue),
            details,
            gr.update(visible=True) if can_continue else gr.update(),
        )
    except Exception as exc:
        from modules_forge.qwen_image21.service import JobNotFound

        terminal = isinstance(exc, JobNotFound) or locals().get("done", False)
        return (
            str(exc),
            gr.update(interactive=valid) if terminal else gr.update(),
            gr.update(interactive=False) if terminal else gr.update(),
            gr.update(active=False) if terminal else gr.update(),
            gr.update(label="前回の生成結果 · 開始時の設定") if terminal and completed else gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(interactive=bool(completed)) if terminal else gr.update(),
            gr.update(),
            gr.update(),
        )


def cancel_native(identifier, request: gr.Request):
    if native_studio().cancel(identifier, native_owner(request)):
        return "停止を要求しました。処理の終了を確認しています。", gr.update(interactive=False)
    return "この画面で停止できる生成はありません。", gr.update(interactive=False)


def mark_native_draft(previous):
    if not previous:
        return gr.update(), gr.update()
    return gr.update(label="前回の結果 · 設定の変更は次の生成に反映"), gr.update(label="結果のPNGを保存")


def native_readiness(source, left, top, right, bottom, identifier, request: gr.Request, *shared):
    if identifier:
        from modules_forge.qwen_image21.service import JobNotFound

        try:
            if not native_studio().status(identifier, native_owner(request))["done"]:
                return gr.update(interactive=False), gr.update()
        except JobNotFound:
            pass
    try:
        plan = prepare_source(source, left, top, right, bottom)[1]
    except (OSError, ValueError):
        return gr.update(interactive=False), (
            "元画像を選ぶと生成できます。" if source is None else "広げる範囲を調整してください。"
        )
    if shared:
        from modules_forge.qwen_image21.outpaint_profile import resolve
        from modules_forge.qwen_image21.style_lora import validate_installed

        try:
            profile = resolve(shared[1:], shared[0])
            validate_installed(native_studio().runtime, profile)
            if profile["control_kind"] != "off":
                if not profile["control_image"] or not Path(profile["control_image"]).is_file():
                    raise ValueError("画像生成のControlNetで制御画像を選んでください。")
                with Image.open(profile["control_image"]) as control:
                    size = control.size[::-1] if control.getexif().get(274) in {5, 6, 7, 8} else control.size
                    if size not in {(plan.source_width, plan.source_height), plan.size}:
                        raise ValueError("制御画像は元画像または広げたキャンバスと同じサイズにしてください。")
        except (OSError, ValueError) as exc:
            return gr.update(interactive=False), str(exc)
    return gr.update(interactive=True), gr.update() if identifier else ""


def shared_profile_summary(steps, version, *shared):
    from modules_forge.qwen_image21.outpaint_profile import resolve, summary

    try:
        return summary(resolve(shared, steps), version)
    except ValueError as exc:
        return str(exc)


def outpaint_step_settings(precision, fun_acc, steps, normal_steps):
    if fun_acc:
        return gr.update(value=4, interactive=False), normal_steps if steps == 4 else steps
    restored = normal_steps if steps == 4 else steps
    return gr.update(value=restored, interactive=True), restored


def native_feather_settings(source, feather):
    try:
        original = normalize_image(source)
    except (OSError, ValueError):
        return gr.update()
    maximum = min(128, (min(original.size) - 1) // 2)
    return gr.update(maximum=maximum, value=min(feather, maximum))


def on_ui_tabs(profile_controls=None):
    from modules_forge.qwen_image21.core import precision_label
    from modules_forge.qwen_image21.outpaint_profile import FIELDS

    shared_inputs = [profile_controls[name] for name in FIELDS] if profile_controls else []
    initial_steps = (
        recommended_steps(profile_controls["precision"].value, profile_controls["fun_acc"].value)
        if profile_controls
        else None
    )
    initial_accelerated = profile_controls["fun_acc"].value if profile_controls else False
    with gr.Blocks() as tab:
        state = gr.State(None)
        dirty = gr.State(False)
        binding = gr.State(None)
        with gr.Column(elem_id="qwen21-outpaint"):
            gr.Markdown("## Qwen Outpaint\n元画像の外側を、いつものQwen 2.1で描き足します。")
            with gr.Row(elem_id="qwen21-outpaint-workspace"):
                with gr.Column(scale=2, min_width=320, elem_id="qwen21-outpaint-visual"):
                    with gr.Accordion(
                        "元画像を選ぶ", open=True, elem_id="qwen21-outpaint-source-panel"
                    ) as source_accordion:
                        source = gr.Image(
                            label="元画像",
                            type="pil",
                            image_mode=None,
                            format="png",
                            height=320,
                            sources=["upload", "clipboard"],
                            elem_id="qwen21-outpaint-source",
                        )
                    with gr.Row(elem_id="qwen21-outpaint-source-actions"):
                        source_note = gr.Markdown("")
                        reset_source = gr.Button(
                            "最初の元画像に戻す", size="sm", interactive=False, elem_id="qwen21-outpaint-reset-source"
                        )
                    with gr.Tabs(selected="range", visible=False, elem_id="qwen21-outpaint-view") as stage:
                        with gr.Tab("広げる範囲", id="range", elem_id="qwen21-outpaint-range-tab"):
                            canvas = gr.HTML("", elem_id="qwen21-outpaint-canvas")
                            canvas_commit = gr.Textbox("", elem_id="qwen21-outpaint-canvas-commit")
                            with gr.Column(visible=False, elem_id="qwen21-outpaint-preview-column") as preview_column:
                                preview_caption = gr.Markdown(elem_id="qwen21-outpaint-preview-caption")
                        with gr.Tab("生成結果", id="result", elem_id="qwen21-outpaint-result-tab"):
                            native_result = gr.Image(
                                label="生成結果",
                                type="filepath",
                                image_mode=None,
                                format="png",
                                interactive=False,
                                height=440,
                                buttons=["fullscreen"],
                                elem_id="qwen21-outpaint-result",
                            )
                            with gr.Accordion("この結果の生成情報", open=False):
                                native_details = gr.Markdown("")
                    with gr.Row(visible=False, elem_id="qwen21-outpaint-result-actions") as result_actions:
                        native_download = gr.DownloadButton(
                            "結果のPNGを保存", interactive=False, elem_id="qwen21-outpaint-download"
                        )
                        reuse_result = gr.Button(
                            "生成結果をさらに広げる", interactive=False, elem_id="qwen21-outpaint-reuse"
                        )
                with gr.Column(scale=1, min_width=280, elem_id="qwen21-outpaint-controls"):
                    with gr.Accordion("余白を数値で調整", open=False):
                        with gr.Row(elem_id="qwen21-outpaint-margins"):
                            top = gr.Number(
                                value=128,
                                minimum=0,
                                maximum=4096,
                                step=1,
                                label="上",
                                min_width=70,
                                elem_id="qwen21-outpaint-top",
                            )
                            left = gr.Number(
                                value=128,
                                minimum=0,
                                maximum=4096,
                                step=1,
                                label="左",
                                min_width=70,
                                elem_id="qwen21-outpaint-left",
                            )
                            source_dimensions = gr.HTML(
                                '<span aria-hidden="true">元画像</span>', elem_id="qwen21-outpaint-center"
                            )
                            right = gr.Number(
                                value=128,
                                minimum=0,
                                maximum=4096,
                                step=1,
                                label="右",
                                min_width=70,
                                elem_id="qwen21-outpaint-right",
                            )
                            bottom = gr.Number(
                                value=128,
                                minimum=0,
                                maximum=4096,
                                step=1,
                                label="下",
                                min_width=70,
                                elem_id="qwen21-outpaint-bottom",
                            )
                    with gr.Row(elem_id="qwen21-outpaint-shortcuts"):
                        horizontal = gr.Button("左右128", size="sm")
                        vertical = gr.Button("上下128", size="sm")
                        all_sides = gr.Button("四方128", size="sm")
                        clear_sides = gr.Button("余白を0に", size="sm")
                    scene = gr.Textbox(
                        label="描き足す内容（任意）",
                        lines=2,
                        max_lines=4,
                        max_length=10000,
                        placeholder="空欄でも生成できます。例: 海岸線と青空",
                        elem_id="qwen21-outpaint-scene",
                    )
                    with gr.Accordion("生成設定", open=False):
                        version = gr.Dropdown(
                            choices=[
                                ("v2 · 標準（1〜2 MPで学習）", "v2"),
                                ("v1 · 約1 MPで学習", "v1"),
                                ("なし · 同じ条件で比較", "none"),
                            ],
                            value="v2",
                            label="Outpaint LoRA",
                            elem_id="qwen21-outpaint-version",
                        )
                        if profile_controls:
                            native_precision = gr.State("base_q4_k_m")
                            gr.Markdown("モデル・画風LoRA・高速化・制御は上の**画像生成**で選択します。")
                        else:
                            native_precision = gr.Dropdown(
                                choices=[
                                    (precision_label(precision), precision)
                                    for precision in (
                                        "base_q4_k_m",
                                        "int8",
                                        "w4a8",
                                        "bf16",
                                        "turbo_official_w4a8",
                                        "turbo_official_int8",
                                        "turbo_official_bf16",
                                        "turbo_q4_k_m",
                                        "turbo_bf16",
                                    )
                                ],
                                value="base_q4_k_m",
                                label="Qwenモデル",
                                elem_id="qwen21-outpaint-precision",
                            )
                        native_feather = gr.Slider(
                            0,
                            128,
                            value=32,
                            step=1,
                            label="境界をなじませる幅 px",
                            info="元画像の内側も、広げた辺からこの幅だけ変化します。0なら元画像の全画素を保持します。",
                            elem_id="qwen21-outpaint-native-feather",
                        )
                        native_steps = gr.Number(
                            minimum=1,
                            precision=0,
                            value=initial_steps or 25,
                            step=1,
                            label="Steps",
                            interactive=not initial_accelerated,
                            elem_id="qwen21-outpaint-native-steps",
                        )
                        normal_steps = gr.State(initial_steps or 25)
                        native_seed = gr.Number(value=-1, precision=0, label="Seed（-1でランダム）")
                    setup_status = gr.Markdown(adapter_status("v2"), elem_id="qwen21-outpaint-setup-status")
                    setup_button = gr.Button(
                        "Outpaintを準備（初回のみ・約160 MB）",
                        visible=setup_visibility("v2")["visible"],
                        elem_id="qwen21-outpaint-setup",
                    )
                    with gr.Column(elem_id="qwen21-outpaint-run-dock"):
                        profile_summary = gr.Markdown(
                            (
                                shared_profile_summary(
                                    initial_steps or 25, "v2", *(component.value for component in shared_inputs)
                                )
                                if shared_inputs
                                else ""
                            ),
                            elem_id="qwen21-outpaint-profile-summary",
                        )
                        with gr.Row(elem_id="qwen21-outpaint-actions"):
                            native_generate = gr.Button(
                                "生成", variant="primary", interactive=False, elem_id="qwen21-outpaint-generate"
                            )
                            native_cancel = gr.Button("停止", interactive=False, elem_id="qwen21-outpaint-cancel")
                        native_status = gr.Markdown(
                            "元画像を選ぶと生成できます。", elem_id="qwen21-outpaint-native-status"
                        )
            native_job = gr.State("")
            completed_job = gr.State("")
            first_source = gr.State(None)
            valid_canvas = gr.State(False)
            native_timer = gr.Timer(1, active=False)
            with gr.Accordion("参照PNGの書き出し・外部画像の合成", open=False):
                prepare_button = gr.Button("参照PNGを作成", interactive=False, elem_id="qwen21-outpaint-prepare")
                summary = gr.Markdown(EMPTY, elem_id="qwen21-outpaint-summary")
                with gr.Column(visible=False, elem_id="qwen21-outpaint-handoff") as handoff:
                    gr.Markdown("### 2 · ComfyUIで生成（このタブの外）")
                    with gr.Row(elem_classes="qwen21-outpaint-stage"):
                        with gr.Column(min_width=280):
                            padded = gr.Image(
                                label="参照PNG",
                                type="pil",
                                format="png",
                                interactive=False,
                                height=260,
                                buttons=["fullscreen"],
                                elem_id="qwen21-outpaint-padded",
                            )
                            reference_download = gr.DownloadButton(
                                "参照PNGを保存",
                                interactive=False,
                                elem_id="qwen21-outpaint-reference-download",
                            )
                        with gr.Column(min_width=280):
                            steps = gr.Markdown(elem_id="qwen21-outpaint-steps")
                            prompt = gr.Textbox(
                                label="プロンプトへ貼り付ける指示",
                                lines=3,
                                interactive=False,
                                buttons=["copy"],
                                elem_id="qwen21-outpaint-prompt",
                            )
                            with gr.Accordion("設定メモ・互換性", open=False):
                                settings = gr.JSON(label="生成設定とキャンバス位置")
                                gr.Markdown(
                                    "このJSONは設定メモです。ComfyUIワークフローではありません。"
                                    "外部ツールとの受け渡しが必要な場合だけ使用してください。通常は上の「生成」で完結します。"
                                )
                with gr.Column(visible=False, elem_id="qwen21-outpaint-restore") as restore_section:
                    gr.Markdown("### 3 · 完成画像を作る")
                    with gr.Row(elem_classes="qwen21-outpaint-stage"):
                        with gr.Column(min_width=280):
                            generated = gr.Image(
                                label="ComfyUIで生成した画像",
                                type="pil",
                                image_mode=None,
                                format="png",
                                sources=["upload", "clipboard"],
                                height=260,
                                elem_id="qwen21-outpaint-generated",
                            )
                            validation = gr.Markdown(elem_id="qwen21-outpaint-validation")
                            feather = gr.Slider(
                                0,
                                128,
                                value=32,
                                step=1,
                                label="元画像との境界をなじませる幅 px",
                                info="0なら元画像を全画素そのまま保持。増やすと元画像の外周をこの幅だけ生成画像と混ぜます。",
                                elem_id="qwen21-outpaint-feather",
                            )
                            restore_button = gr.Button(
                                "完成画像を作成", variant="primary", interactive=False, elem_id="qwen21-outpaint-stitch"
                            )
                        with gr.Column(min_width=280):
                            restored = gr.Image(
                                label="完成画像",
                                type="pil",
                                format="png",
                                interactive=False,
                                height=260,
                                buttons=["fullscreen"],
                                elem_id="qwen21-outpaint-restored",
                            )
                            final_download = gr.DownloadButton(
                                "完成画像を保存",
                                interactive=False,
                                elem_id="qwen21-outpaint-final-download",
                            )
        prepare_inputs = [source, left, top, right, bottom, version, scene]
        native_inputs = [*prepare_inputs, native_feather, native_steps, native_seed, native_precision]
        native_generate.click(
            start_native,
            inputs=[*native_inputs, native_result, *shared_inputs],
            outputs=[
                native_job,
                native_status,
                native_generate,
                native_cancel,
                native_timer,
                native_result,
                native_download,
                reuse_result,
            ],
            **PRIVATE,
        )
        native_timer.tick(
            poll_native,
            inputs=[
                native_job,
                completed_job,
                valid_canvas,
                *([native_steps, *shared_inputs] if shared_inputs else []),
            ],
            outputs=[
                native_status,
                native_generate,
                native_cancel,
                native_timer,
                native_result,
                native_download,
                completed_job,
                stage,
                reuse_result,
                native_details,
                result_actions,
            ],
            **PRIVATE,
        )
        reuse_result.click(
            source_from_result,
            inputs=[completed_job, native_job],
            outputs=[source, stage, reset_source, source_note],
            **PRIVATE,
        )
        reset_source.click(
            original_source,
            inputs=[first_source],
            outputs=[source, stage, reset_source, source_note],
            **PRIVATE,
        )
        source.input(remember_original, inputs=[source], outputs=[first_source, reset_source, source_note], **PRIVATE)
        source.change(
            source_panel,
            inputs=[source, native_result],
            outputs=[source_accordion, stage, source_dimensions],
            **PRIVATE,
        )
        source.change(native_feather_settings, inputs=[source, native_feather], outputs=[native_feather], **PRIVATE)
        native_cancel.click(cancel_native, inputs=[native_job], outputs=[native_status, native_cancel], **PRIVATE)
        setup_button.click(
            prepare_native,
            inputs=[version],
            outputs=[setup_status],
            api_visibility="private",
            show_progress="full",
            concurrency_limit=1,
        ).then(setup_visibility, inputs=[version], outputs=[setup_button], **PRIVATE)
        version.change(adapter_status, inputs=[version], outputs=[setup_status], **PRIVATE)
        version.change(setup_visibility, inputs=[version], outputs=[setup_button], **PRIVATE)
        for component in native_inputs:
            component.change(
                mark_native_draft, inputs=[native_result], outputs=[native_result, native_download], **PRIVATE
            )
        prepare_button.click(
            prepare_for_ui,
            inputs=[*prepare_inputs, generated, state, binding],
            outputs=[
                state,
                padded,
                prompt,
                settings,
                summary,
                dirty,
                binding,
                handoff,
                restore_section,
                feather,
                validation,
                restore_button,
                restored,
                reference_download,
                steps,
                final_download,
            ],
            **PRIVATE,
        )
        restore_button.click(
            partial(finish_for_ui, uploads=(source, generated)),
            inputs=[state, generated, feather, binding, dirty, *prepare_inputs],
            outputs=[restored, final_download, validation],
            preprocess=False,  # Report invalid margins here before gr.Number rejects them.
            **PRIVATE,
        )
        for component in prepare_inputs:
            component.change(
                draft_changed,
                inputs=[*prepare_inputs, state, binding, generated],
                outputs=[
                    dirty,
                    summary,
                    prepare_button,
                    restore_button,
                    restored,
                    validation,
                    padded,
                    prompt,
                    reference_download,
                    final_download,
                ],
                **PRIVATE,
            )
        # Discard the old controls while the replacement thumbnail is in flight.
        margins = [left, top, right, bottom]
        source.change(
            fn=None,
            inputs=margins,
            outputs=[canvas],
            js="(...pads) => { window.qwen21OutpaintMargins(pads, true); return ['']; }",
            **PRIVATE,
        )
        source.change(canvas_markup, inputs=[source], outputs=[canvas], **PRIVATE)
        # Gradio knows the values even before the numeric accordion has been opened.
        gr.on(
            triggers=[side.change for side in margins],
            fn=None,
            inputs=margins,
            outputs=[],
            js="(...pads) => window.qwen21OutpaintMargins(pads)",
            **PRIVATE,
        )
        for component in (source, left, top, right, bottom):
            component.change(
                preview_for_native,
                inputs=[source, left, top, right, bottom],
                outputs=[preview_column, preview_caption, valid_canvas, stage],
                **PRIVATE,
            ).then(
                native_readiness,
                inputs=[
                    source,
                    left,
                    top,
                    right,
                    bottom,
                    native_job,
                    *([native_steps, *shared_inputs] if shared_inputs else []),
                ],
                outputs=[native_generate, native_status],
                **PRIVATE,
            )
        canvas_commit.change(
            commit_canvas, inputs=[canvas_commit, source], outputs=[left, top, right, bottom], **PRIVATE
        ).failure(fn=None, inputs=margins, outputs=[], js="(...pads) => window.qwen21OutpaintMargins(pads)", **PRIVATE)
        for button, pads in (
            (horizontal, (128, 0, 128, 0)),
            (vertical, (0, 128, 0, 128)),
            (all_sides, (128, 128, 128, 128)),
            (clear_sides, (0, 0, 0, 0)),
        ):
            button.click(lambda values=pads: values, inputs=[], outputs=[left, top, right, bottom], **PRIVATE)
        generated.change(
            uploaded,
            inputs=[state, generated, dirty],
            outputs=[binding, validation, restore_button, restored, final_download],
            **PRIVATE,
        )
        feather.change(feather_changed, inputs=[], outputs=[restored, final_download], **PRIVATE)
        if shared_inputs:
            for component in [*shared_inputs, native_steps, version]:
                component.change(
                    shared_profile_summary,
                    inputs=[native_steps, version, *shared_inputs],
                    outputs=profile_summary,
                    **PRIVATE,
                ).then(
                    native_readiness,
                    inputs=[source, left, top, right, bottom, native_job, native_steps, *shared_inputs],
                    outputs=[native_generate, native_status],
                    **PRIVATE,
                )
            for component in (profile_controls["precision"], profile_controls["fun_acc"]):
                component.change(
                    outpaint_step_settings,
                    inputs=[profile_controls["precision"], profile_controls["fun_acc"], native_steps, normal_steps],
                    outputs=[native_steps, normal_steps],
                    **PRIVATE,
                )
        else:
            native_precision.change(
                lambda precision, steps, normal: outpaint_step_settings(precision, False, steps, normal),
                inputs=[native_precision, native_steps, normal_steps],
                outputs=[native_steps, normal_steps],
                **PRIVATE,
            )
        native_steps.input(lambda value: value, inputs=native_steps, outputs=normal_steps, **PRIVATE)
    return [(tab, "Qwen Outpaint", "qwen_image21_outpaint")]


register_outpaint(on_ui_tabs)
