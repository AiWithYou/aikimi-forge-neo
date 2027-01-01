import gradio as gr
import torch

from modules import scripts, shared
from modules.infotext_utils import PasteField
from modules_forge.main_entry import (
    checkpoint_from_infotext,
    on_refresh_checkpoint,
    refresh_checkpoint_selection,
    saved_checkpoint_value,
)
from modules.ui_components import InputAccordion


class ScriptRefiner(scripts.ScriptBuiltinUI):
    section = "accordions"
    create_group = False
    ckpts = []

    def title(self):
        return "Refiner"

    def show(self, is_img2img):
        return scripts.AlwaysVisible if shared.opts.show_refiner else None

    @classmethod
    def refresh_checkpoints(cls, current="None"):
        from modules.shared_items import list_checkpoint_tiles

        ckpt_list = list_checkpoint_tiles(shared.opts.sd_checkpoint_dropdown_use_short)
        cls.ckpts = ["None"] + ckpt_list
        return refresh_checkpoint_selection(current, cls.ckpts)

    def ui(self, is_img2img):
        self.refresh_checkpoints()
        with InputAccordion(False, label="Refiner", elem_id=self.elem_id("enable")) as enable_refiner:
            with gr.Row():
                refiner_checkpoint = gr.Dropdown(
                    value="None",
                    label="Checkpoint",
                    info="(use model of same architecture and quantization)" if shared.opts.refiner_fast_sd else "(use model of same architecture)",
                    elem_id=self.elem_id("checkpoint"),
                    choices=self.ckpts,
                )
                refiner_checkpoint.resolve_saved_value = saved_checkpoint_value
                on_refresh_checkpoint(self.refresh_checkpoints, inputs=[refiner_checkpoint], outputs=[refiner_checkpoint])
            with gr.Row():
                refiner_switch_at = gr.Slider(
                    value=0.875,
                    label="Switch at",
                    minimum=0.0,
                    maximum=1.0,
                    step=0.025,
                    elem_id=self.elem_id("switch_at"),
                    **(
                        {"info": "(in steps)", "tooltip": "percentage of total steps"}
                        if shared.opts.refiner_use_steps
                        else {
                            "info": "(in sigmas)",
                            "tooltip": "Wan 2.2 I2V: 0.9" if is_img2img else "Wan 2.2 T2V: 0.875",
                        }
                    ),
                )
                refiner_cfg = gr.Slider(
                    value=0.0,
                    label="Refiner CFG Scale",
                    minimum=0.0,
                    maximum=24.0,
                    step=0.5,
                    elem_id=self.elem_id("cfg"),
                    info="use original if < 1.0",
                )

            with gr.Accordion(label="LoRA Replacements", open=True):
                gr.Markdown(
                    """
Use this setting to load different LoRAs between the normal pass and the refiner pass
- Each line can contain one rule to process the LoRA names
- **Available Rules:**
    - `AAA=BBB` : the `AAA` within a LoRA would be replaced with `BBB` during the refiner pass
    - `-CCC` : any LoRA that contains `CCC` would be removed during the refiner pass
    - `DDD+EEE` : the LoRA named `DDD` would be added with strength `EEE` during the refiner pass
- **Example:**
    - The default value would replace any occurrence of "`high_noise`" with "`low_noise`"
                    """,
                )
                replacements = gr.Textbox(
                    value=lambda: shared.opts.refiner_lora_replacement,
                    lines=4,
                    max_lines=12,
                    placeholder="\n".join(["high_noise=low_noise", "high-noise=low-noise", "-lora_to_remove", "lora_to_add+1.0"]),
                    show_label=False,
                )
                replacements.do_not_save_to_config = True

        self.infotext_fields = [
            PasteField(enable_refiner, lambda d: "Refiner" in d),
            PasteField(refiner_checkpoint, lambda d: checkpoint_from_infotext(d.get("Refiner"), "None"), api="refiner_checkpoint"),
            PasteField(refiner_switch_at, "Refiner switch at", api="refiner_switch_at"),
            PasteField(refiner_cfg, "Refiner CFG scale", api="refiner_cfg"),
        ]

        return [enable_refiner, refiner_checkpoint, refiner_switch_at, refiner_cfg, replacements]

    def setup(self, p, enable_refiner: bool, refiner_checkpoint: str, refiner_switch_at: float, refiner_cfg: float, replacements: str):
        if not enable_refiner or refiner_checkpoint in (None, "", "None"):
            p.refiner_checkpoint = None
            p.refiner_switch_at = None
            return

        # actual implementation is in sd_samplers_common.py / apply_refiner()
        p.refiner_checkpoint = refiner_checkpoint
        p.refiner_switch_at = refiner_switch_at
        p.refiner_cfg = None if (refiner_cfg < 1.0) else refiner_cfg

        opts = shared.opts
        key = "refiner_lora_replacement"
        had_value = key in opts.data
        old_value = opts.data.get(key)
        if not opts.set(key, replacements.strip()):
            return

        try:
            opts.save(shared.config_filename)
        except Exception:
            if had_value:
                opts.data[key] = old_value
            else:
                opts.data.pop(key, None)
            raise

    @torch.inference_mode()
    def postprocess(self, *args, **kwargs):
        from modules import sd_samplers_common

        if (pending := sd_samplers_common.ORIGINAL_CHECKPOINT) is not None:
            pending.restore()


shared.options_templates.update(
    shared.options_section(
        (None, "Refiner"),
        {
            "refiner_lora_replacement": shared.OptionInfo(default="high_noise=low_noise\nhigh-noise=low-noise"),
        },
    )
)
