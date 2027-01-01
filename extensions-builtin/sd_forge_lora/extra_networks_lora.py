import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing

import networks

from modules import errors, extra_networks, shared


class ExtraNetworkLora(extra_networks.ExtraNetwork):
    remove_symbols = str.maketrans("", "", ":,")

    def __init__(self):
        super().__init__("lora")
        self.errors = {}

    @staticmethod
    def add_default_lora(p: "StableDiffusionProcessing", prompt: str, data: dict, index: int, is_hr: bool):
        index += p.iteration * p.batch_size
        rows = getattr(p, "_default_lora_rows", {})
        previous = rows.pop((is_hr, index), None)
        name = shared.opts.sd_lora
        default = None if p.disable_extra_networks or name == "None" else networks.available_networks.get(name)
        if default is None and previous is None:
            return

        def matches(explicit):
            if explicit == name:
                return True
            if explicit.lower() in networks.forbidden_network_aliases:
                entry = networks.available_networks.get(explicit)
            else:
                entry = networks.available_network_aliases.get(explicit)
            if entry is None:
                return False
            if entry is default or entry.filename == default.filename:
                return True
            return os.path.normcase(os.path.realpath(entry.filename)) == os.path.normcase(os.path.realpath(default.filename))

        source = prompt
        if default is not None:
            if not any(matches(params.positional[0]) for params in data.get("lora", ()) if params.positional):
                weight = str(shared.opts.extra_networks_default_multiplier)
                data["lora"].append(extra_networks.ExtraNetworkParams([name, weight]))
                prompt += f"<lora:{name}:{weight}>"
            rows[is_hr, index] = prompt, source
            p._default_lora_rows = rows

        # Refresh previously saved rows even when the default has just been disabled.
        stored = getattr(p, "all_hr_prompts" if is_hr else "all_prompts", None)
        if stored is not None and index < len(stored):
            stored[index] = prompt
        if is_hr:
            return

        if index == 0:
            p.main_prompt = prompt
        raw = getattr(p, "_all_prompts_c", None)
        if raw is not None and index < len(raw):
            from modules.processing_scripts.comments import update_prompt_with_comments

            raw[index] = update_prompt_with_comments(raw[index], prompt, before_default=source)

    def activate(self, p: "StableDiffusionProcessing", params_list: list["extra_networks.ExtraNetworkParams"]):
        names: list[str] = []
        te_multipliers: list[float] = []
        unet_multipliers: list[float] = []

        for params in params_list:
            assert params.items

            names.append(params.positional[0])

            te_multiplier = float(params.positional[1]) if len(params.positional) > 1 else 1.0
            te_multiplier = float(params.named.get("te", te_multiplier))

            unet_multiplier = float(params.positional[2]) if len(params.positional) > 2 else te_multiplier
            unet_multiplier = float(params.named.get("unet", unet_multiplier))

            te_multipliers.append(te_multiplier)
            unet_multipliers.append(unet_multiplier)

        def on_restore(exc):
            task = f"activating extra network {self.name}"
            if params_list:
                task += f" with arguments {params_list}"
            errors.display(exc, task)

        failed = networks.load_networks(names, te_multipliers, unet_multipliers, on_restore=on_restore)
        if failed is None:
            # Raising here would trigger an empty activation and undo the restoration.
            return
        self.errors.update(failed)

        if shared.opts.lora_add_hashes_to_infotext:
            if not getattr(p, "is_hr_pass", False) or not hasattr(p, "lora_hashes"):
                p.lora_hashes = {}

            for item in networks.loaded_networks:
                if item.network_on_disk.shorthash and item.mentioned_name:
                    p.lora_hashes[item.mentioned_name.translate(self.remove_symbols)] = item.network_on_disk.shorthash

            if p.lora_hashes:
                p.extra_generation_params["Lora hashes"] = ", ".join(f"{k}: {v}" for k, v in p.lora_hashes.items())

    def deactivate(self, p: "StableDiffusionProcessing"):
        if self.errors:
            summary = ", ".join(f"{k} ({v})" for k, v in self.errors.items())
            networks.logger.warning(f"Skipped LoRAs: {summary}")
            p.comment(f"LoRAs with Error: {summary}")
            self.errors.clear()
