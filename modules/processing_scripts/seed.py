import gradio as gr

from modules import infotext_utils, scripts, ui
from modules.infotext_utils import PasteField
from modules.shared import cmd_opts
from modules.ui_components import ToolButton


class ScriptSeed(scripts.ScriptBuiltinUI):
    section = "seed"
    create_group = False

    def __init__(self):
        self.seed = None
        self.reuse_seed = None
        self.reuse_subseed = None

    def title(self):
        return "Seed"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with gr.Row(elem_id=self.elem_id("seed_row")):
            if cmd_opts.use_textbox_seed:
                self.seed = gr.Textbox(label="Seed", value="-1", elem_id=self.elem_id("seed"), min_width=100)
            else:
                self.seed = gr.Number(label="Seed", value=-1, elem_id=self.elem_id("seed"), min_width=100, precision=0)

            random_seed = ToolButton(ui.random_symbol, elem_id=self.elem_id("random_seed"), tooltip="Set seed to -1, which will cause a new random number to be used every time")
            reuse_seed = ToolButton(ui.reuse_symbol, elem_id=self.elem_id("reuse_seed"), tooltip="Reuse seed from last generation, mostly useful if it was randomized")

            seed_checkbox = gr.Checkbox(label="Extra", elem_id=self.elem_id("subseed_show"), value=False, scale=0, min_width=60)

        with gr.Group(visible=False, elem_id=self.elem_id("seed_extras")) as seed_extras:
            with gr.Row(elem_id=self.elem_id("subseed_row")):
                subseed = gr.Number(label="Variation seed", value=-1, elem_id=self.elem_id("subseed"), precision=0)
                random_subseed = ToolButton(ui.random_symbol, elem_id=self.elem_id("random_subseed"))
                reuse_subseed = ToolButton(ui.reuse_symbol, elem_id=self.elem_id("reuse_subseed"))
                subseed_strength = gr.Slider(label="Variation strength", value=0.0, minimum=0, maximum=1, step=0.01, elem_id=self.elem_id("subseed_strength"))

            with gr.Row(elem_id=self.elem_id("seed_resize_from_row")):
                seed_resize_from_w = gr.Slider(minimum=0, maximum=2048, step=8, label="Resize seed from width", value=0, elem_id=self.elem_id("seed_resize_from_w"))
                seed_resize_from_h = gr.Slider(minimum=0, maximum=2048, step=8, label="Resize seed from height", value=0, elem_id=self.elem_id("seed_resize_from_h"))

        random_seed.click(fn=None, _js=f'() => {{ setRandomSeed("{self.elem_id("seed")}"); }}', show_progress=False, queue=False)
        random_subseed.click(fn=None, _js=f'() => {{ setRandomSeed("{self.elem_id("subseed")}"); }}', show_progress=False, queue=False)

        seed_checkbox.change(lambda x: gr.update(visible=x), show_progress=False, inputs=[seed_checkbox], outputs=[seed_extras])

        self.infotext_fields = [
            PasteField(self.seed, "Seed", api="seed"),
            PasteField(seed_checkbox, lambda d: "Variation seed" in d or "Seed resize from-1" in d),
            PasteField(subseed, "Variation seed", api="subseed"),
            PasteField(subseed_strength, "Variation seed strength", api="subseed_strength"),
            PasteField(seed_resize_from_w, "Seed resize from-1", api="seed_resize_from_w"),
            PasteField(seed_resize_from_h, "Seed resize from-2", api="seed_resize_from_h"),
        ]

        def connect_reuse_buttons(event):
            connect_reuse_seed(self.seed, reuse_seed, event.component, False, self.tabname)
            connect_reuse_seed(subseed, reuse_subseed, event.component, True, self.tabname)

        self.on_after_component(connect_reuse_buttons, elem_id=f"generation_info_{self.tabname}")

        return self.seed, seed_checkbox, subseed, subseed_strength, seed_resize_from_w, seed_resize_from_h

    def setup(self, p, seed, seed_checkbox, subseed, subseed_strength, seed_resize_from_w, seed_resize_from_h):
        p.seed = seed

        if seed_checkbox and subseed_strength > 0:
            p.subseed = subseed
            p.subseed_strength = subseed_strength

        if seed_checkbox and seed_resize_from_w > 0 and seed_resize_from_h > 0:
            p.seed_resize_from_w = seed_resize_from_w
            p.seed_resize_from_h = seed_resize_from_h


def connect_reuse_seed(
    seed: gr.Number | gr.Textbox, reuse_seed: gr.Button, generation_info: gr.Textbox, is_subseed: bool, tabname: str
):
    """Copy the selected image's seed, using its normal seed when variation was off."""

    def copy_seed(infotext: str):
        if not infotext:
            return gr.skip()

        try:
            params = infotext_utils.parse_generation_parameters(infotext, [])
            key = "Variation seed" if is_subseed and "Variation seed" in params else "Seed"
            value = int(params[key])
        except Exception:
            gr.Warning("Could not read the seed from this image.")
            return gr.skip()

        if isinstance(seed, gr.Textbox):
            return str(value)
        if abs(value) > 2**53 - 1:
            gr.Warning("This seed is too large to represent exactly in a number field.")
            return gr.skip()
        return value

    reuse_seed.click(
        fn=copy_seed,
        js=f"(info) => seedInfotext('{tabname}_gallery', info)",
        inputs=generation_info,
        outputs=seed,
        show_progress="hidden",
    )
