from __future__ import annotations

import gradio as gr
from anima3b.files import adapters, standard_anima_loras
from anima3b.standard_lora import (
    NO_STANDARD_LORA,
    active_standard_lora_selections,
    apply_standard_lora_selections,
    required_standard_lora_names,
)

from modules import scripts
from modules.processing import StableDiffusionProcessing
from modules.ui_components import InputAccordion

STANDARD_LORA_SLOT_COUNT = 4


def _ui_names(cache: dict | None, key: str, discover) -> tuple[str, ...]:
    if cache is None:
        return tuple(discover())
    if key not in cache:
        cache[key] = tuple(discover())
    return cache[key]


def _reset_standard_lora(_params):
    return gr.update(value=NO_STANDARD_LORA)


def _reset_standard_lora_strength(_params):
    return gr.update(value=1.0, visible=False)


def _standard_lora_selection_pairs(
    standard_lora: str | None,
    standard_lora_strength: float,
    additional_values: tuple,
) -> list[tuple[str | None, float]]:
    values = (standard_lora, standard_lora_strength, *additional_values)
    if len(values) % 2:
        raise ValueError("Anima 3.8B LoRA controls must be name/weight pairs.")
    return [
        (values[index], values[index + 1])
        for index in range(0, len(values), 2)
    ]


def _has_active_standard_lora(selections: list[tuple[str | None, float]]) -> bool:
    return any(active_standard_lora_selections(selections))


def _runtime_for(model):
    # Both tabs use the same checkpoint. Its lifetime also owns the encoder weights.
    runtime = getattr(model, "_anima3b_runtime", None)
    if runtime is None:
        from anima3b.runtime import Anima3BRuntime

        runtime = model._anima3b_runtime = Anima3BRuntime()
    return runtime


def _restore(processing):
    model = getattr(processing, "_anima3b_patched_model", processing.sd_model)
    runtime = getattr(model, "_anima3b_runtime", None)
    if runtime is not None:
        runtime.restore(processing)


class Anima3BScript(scripts.Script):
    sorting_priority = 260209301

    def title(self):
        return "Anima 3.8B"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img: bool, *args, **kwargs):
        get_cache = getattr(scripts, "get_ui_build_cache", None)
        cache = get_cache() if get_cache is not None else None
        choices = list(_ui_names(cache, "anima_3_8b.adapters", adapters))
        if not choices:
            choices = ["Anima-3.8B-expanded_adapter.safetensors"]
        lora_names = _ui_names(cache, "anima_3_8b.standard_loras", standard_anima_loras)
        tab_name = "img2img" if is_img2img else "txt2img"
        with InputAccordion(
            False,
            label="Anima 3.8B (Qwen3.5 / v2)",
            elem_id=f"aikimi-{tab_name}-anima38",
        ) as enabled:
            adapter = gr.Dropdown(
                label="Adapter",
                choices=choices,
                value=choices[0],
                info=(
                    "Legacy v1 only. Bundled anima.3-8B-v2 checkpoints "
                    "activate automatically and ignore this selector."
                ),
            )
            refresh_adapters = gr.Button(
                value="Refresh adapters",
                variant="secondary",
                elem_id=f"aikimi-{tab_name}-anima38-refresh-adapters",
            )

            def refresh_adapter_choices(current_adapter):
                refreshed = list(adapters()) or ["Anima-3.8B-expanded_adapter.safetensors"]
                selected = current_adapter if current_adapter in refreshed else refreshed[0]
                return gr.update(choices=refreshed, value=selected)

            refresh_adapters.click(
                fn=refresh_adapter_choices,
                inputs=[adapter],
                outputs=[adapter],
                show_progress=False,
                queue=False,
            )
            strength = gr.Slider(
                label="Adapter strength",
                minimum=0.0,
                maximum=2.0,
                value=1.0,
                step=0.05,
                info="Legacy v1 only; bundled v2 is fixed at trained strength 1.0.",
            )
            negative = gr.Checkbox(
                label="Use adapter on negative prompt",
                value=False,
                info="Off keeps negatives on the native Anima encoder.",
            )
            negative_strength = gr.Slider(
                label="Negative adapter strength",
                minimum=0.0,
                maximum=2.0,
                value=1.0,
                step=0.05,
                visible=False,
                info="Adapter strength applied to the negative prompt.",
            )
            negative.change(
                fn=lambda value: gr.update(visible=bool(value)),
                inputs=[negative],
                outputs=[negative_strength],
                show_progress=False,
                queue=False,
            )
            standard_lora = gr.Dropdown(
                label="Standard Anima LoRA",
                choices=[NO_STANDARD_LORA, *lora_names],
                value=NO_STANDARD_LORA,
                info=(
                    "Complete 28/40/52-block LoRAs from models/Lora. "
                    "28/40-block layouts are expanded to 52 blocks automatically. "
                    "Up to four LoRAs can be combined with separate weights. "
                    "Refreshing the list preserves available selections and weights."
                ),
            )
            with gr.Row():
                refresh_standard_loras = gr.Button(
                    value="Refresh standard Anima LoRAs",
                    variant="secondary",
                    elem_id=f"aikimi-{tab_name}-anima38-refresh-loras",
                )
                clear_standard_loras = gr.Button(
                    value="Clear all standard LoRAs",
                    variant="secondary",
                    elem_id=f"aikimi-{tab_name}-anima38-clear-loras",
                )
            standard_lora_strength = gr.Slider(
                label="Standard LoRA strength",
                minimum=-2.0,
                maximum=2.0,
                value=1.0,
                step=0.05,
                visible=False,
                info=(
                    "Weight for this LoRA. Prompt <lora:...> tags and the LoRA "
                    "tab remain available for additional combinations."
                ),
            )
            standard_lora_components = [(standard_lora, standard_lora_strength)]
            with gr.Accordion("Additional Standard Anima LoRAs", open=False):
                for slot in range(2, STANDARD_LORA_SLOT_COUNT + 1):
                    with gr.Row():
                        additional_lora = gr.Dropdown(
                            label=f"Standard Anima LoRA {slot}",
                            choices=[NO_STANDARD_LORA, *lora_names],
                            value=NO_STANDARD_LORA,
                        )
                        additional_lora_strength = gr.Slider(
                            label=f"LoRA {slot} strength",
                            minimum=-2.0,
                            maximum=2.0,
                            value=1.0,
                            step=0.05,
                            visible=False,
                        )
                    standard_lora_components.append(
                        (additional_lora, additional_lora_strength)
                    )

            for lora_component, strength_component in standard_lora_components:
                lora_component.change(
                    # Visibility updates also run after programmatic restores.
                    # Do not overwrite the user's independently selected weight.
                    fn=lambda value: gr.update(
                        visible=value not in {None, "", NO_STANDARD_LORA},
                    ),
                    inputs=[lora_component],
                    outputs=[strength_component],
                    show_progress=False,
                    queue=False,
                )

            refresh_outputs = [
                component
                for pair in standard_lora_components
                for component in pair
            ]

            def refresh_standard_lora_slots(*current_loras):
                refreshed_choices = [NO_STANDARD_LORA, *standard_anima_loras()]
                available = set(refreshed_choices)
                updates = []
                missing = []
                for current in current_loras:
                    selected = current if current in available else NO_STANDARD_LORA
                    if current not in {None, "", NO_STANDARD_LORA} and current not in available:
                        missing.append(str(current))
                    updates.extend((
                        gr.update(choices=refreshed_choices, value=selected),
                        gr.update(visible=selected != NO_STANDARD_LORA),
                    ))
                if missing:
                    gr.Warning("Unavailable LoRA selections were cleared: " + ", ".join(missing))
                return updates

            refresh_standard_loras.click(
                fn=refresh_standard_lora_slots,
                inputs=[component for component, _ in standard_lora_components],
                outputs=refresh_outputs,
                show_progress=False,
                queue=False,
            )
            def clear_standard_lora_slots():
                return [
                    update
                    for _ in standard_lora_components
                    for update in (
                        gr.update(value=NO_STANDARD_LORA),
                        gr.update(value=1.0, visible=False),
                    )
                ]

            clear_standard_loras.click(
                fn=clear_standard_lora_slots,
                inputs=[],
                outputs=refresh_outputs,
                show_progress=False,
                queue=False,
            )
            offload_encoders = gr.Checkbox(
                label="Low VRAM: offload text encoders before sampling",
                value=False,
                info=(
                    "Releases about 5 GiB after conditioning. A changed prompt "
                    "must load the encoders again; seed-only repeats use the cache."
                ),
            )
        additional_standard_lora_components = [
            component
            for pair in standard_lora_components[1:]
            for component in pair
        ]
        self.infotext_fields = [
            field
            for name_control, strength_control in standard_lora_components
            for field in (
                (name_control, _reset_standard_lora),
                (strength_control, _reset_standard_lora_strength),
            )
        ]
        self.paste_field_names = [_reset_standard_lora, _reset_standard_lora_strength]
        return [
            enabled,
            adapter,
            strength,
            negative,
            negative_strength,
            offload_encoders,
            standard_lora,
            standard_lora_strength,
            *additional_standard_lora_components,
        ]

    def process(
        self,
        p: StableDiffusionProcessing,
        enabled: bool,
        adapter: str,
        strength: float,
        negative: bool = False,
        negative_strength: float = 1.0,
        offload_encoders: bool = False,
        standard_lora: str = NO_STANDARD_LORA,
        standard_lora_strength: float = 1.0,
        *additional_standard_lora_values,
        **kwargs,
    ):
        del adapter, strength, negative, negative_strength, offload_encoders, kwargs
        if not enabled:
            return
        selections = _standard_lora_selection_pairs(
            standard_lora,
            standard_lora_strength,
            additional_standard_lora_values,
        )
        if not _has_active_standard_lora(selections):
            return
        names = required_standard_lora_names(p, selections)
        apply_standard_lora_selections(
            p,
            selections,
            standard_anima_loras(names),
        )

    def process_batch(
        self,
        p: StableDiffusionProcessing,
        enabled: bool,
        adapter: str,
        strength: float,
        negative: bool = False,
        negative_strength: float = 1.0,
        offload_encoders: bool = False,
        standard_lora: str = NO_STANDARD_LORA,
        standard_lora_strength: float = 1.0,
        *additional_standard_lora_values,
        **kwargs,
    ):
        del standard_lora, standard_lora_strength, additional_standard_lora_values
        model = p.sd_model
        if getattr(p, "_anima3b_patched_model", model) is not model:
            _restore(p)
        if not enabled and getattr(model, "text_processing_engine_anima", None) is None:
            return
        runtime = _runtime_for(model)
        if not enabled and not runtime.is_v2_bundle(model):
            return
        runtime.install(
            p,
            adapter,
            strength,
            float(negative_strength) if negative else None,
        )

    def before_process(self, p: StableDiffusionProcessing, *args):
        _restore(p)

    def process_before_every_sampling(
        self,
        p: StableDiffusionProcessing,
        enabled: bool,
        adapter: str,
        strength: float,
        negative: bool = False,
        negative_strength: float = 1.0,
        offload_encoders: bool = False,
        standard_lora: str = NO_STANDARD_LORA,
        standard_lora_strength: float = 1.0,
        *additional_standard_lora_values,
        **kwargs,
    ):
        del standard_lora, standard_lora_strength, additional_standard_lora_values
        if not enabled:
            return
        if offload_encoders:
            released = _runtime_for(p.sd_model).offload_text_encoders(p.sd_model)
            released = max(
                int(getattr(p, "_anima3b_encoder_vram_released", 0)),
                released,
            )
            p._anima3b_encoder_vram_released = released
            p.extra_generation_params["Anima 3.8B encoder offload"] = True
            p.extra_generation_params["Anima 3.8B encoder VRAM released"] = (
                f"{released / (1024**3):.2f} GiB"
            )

    def postprocess(self, p, processed, *args):
        _restore(p)

    def on_process_cleanup(self, p, *args):
        _restore(p)
