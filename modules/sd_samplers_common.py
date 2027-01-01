import inspect
import re
import weakref
from collections import namedtuple
from contextlib import nullcontext
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from backend.diffusion_engine.base import ForgeDiffusionEngine
    from modules.sd_samplers_cfg_denoiser import CFGDenoiser

from functools import lru_cache

import k_diffusion.sampling
import numpy as np
import torch
from PIL import Image

from backend.args import dynamic_args
from backend.sampling.sampling_function import sampling_cleanup, sampling_prepare
from modules import (
    devices,
    extra_networks,
    images,
    sd_models,
    sd_samplers,
    sd_vae_approx,
    sd_vae_taesd,
    shared,
)
from modules.shared import opts, state
from modules_forge import main_entry

SamplerDataTuple = namedtuple("SamplerData", ["name", "constructor", "aliases", "options"])


class SamplerData(SamplerDataTuple):
    def total_steps(self, steps):
        if self.options.get("second_order", False):
            steps = steps * 2

        return steps


def setup_img2img_steps(p, steps=None):
    if opts.img2img_fix_steps or steps is not None:
        requested_steps = steps or p.steps
        steps = int(requested_steps / min(p.denoising_strength, 0.999)) if p.denoising_strength > 0 else 0
        t_enc = requested_steps - 1
    else:
        steps = p.steps
        t_enc = int(min(p.denoising_strength, 0.999) * steps)

    return steps, t_enc


approximation_indexes = {"Full": 0, "Approx NN": 1, "RGB": 2, "TAESD": 3}


def samples_to_images_tensor(sample, approximation=None, model=None):
    """Transforms 4-channel latent space images into 3-channel RGB image tensors, with values in range [-1, 1]."""
    x_sample = None

    if approximation is None or (shared.state.interrupted and opts.live_preview_fast_interrupt):
        approximation = approximation_indexes.get(opts.show_progress_type, 0)
        if approximation == 0:
            approximation = 2

    if approximation == 1:
        if (mdl := sd_vae_approx.model()) is not None:
            x_sample = mdl(sample.to(devices.device, devices.dtype)).detach()
        else:
            approximation = 2
    elif approximation == 3:
        if (mdl := sd_vae_taesd.decoder_model()) is not None:
            x_sample = mdl(sample.to(devices.device, devices.dtype)).detach()
            x_sample = x_sample * 2 - 1
        else:
            approximation = 2

    if approximation == 2:
        x_sample = sd_vae_approx.cheap_approximation(sample).detach()
    elif x_sample is None:
        x_sample = (model or shared.sd_model).decode_first_stage(sample)

    return x_sample


def single_sample_to_image(sample, approximation=None):
    x_sample = samples_to_images_tensor(sample.unsqueeze(0), approximation)[0] * 0.5 + 0.5
    if x_sample.ndim == 4:
        x_sample = x_sample.squeeze(0)

    x_sample = x_sample.cpu()
    x_sample.mul_(255.0)
    x_sample.round_()
    x_sample.clamp_(0.0, 255.0)
    x_sample = x_sample.to(torch.uint8)
    x_sample = np.moveaxis(x_sample.numpy(), 0, 2)

    return Image.fromarray(x_sample)


def decode_first_stage(model, x):
    approx_index = approximation_indexes.get(opts.sd_vae_decode_method, 0)
    return samples_to_images_tensor(x, approx_index, model)


def sample_to_image(samples, index=0, approximation=None):
    return single_sample_to_image(samples[index], approximation)


def samples_to_image_grid(samples, approximation=None):
    return images.image_grid([single_sample_to_image(sample, approximation) for sample in samples])


def frames_to_gif(frames: list[Image.Image], fps=16):
    import io

    buffer = io.BytesIO()

    frames[0].save(
        buffer,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
    )

    buffer.seek(0)

    gif_image = Image.open(buffer)
    gif_image.load()

    return gif_image


def sample_to_video(samples, approximation=None):
    x_sample = samples_to_images_tensor(samples, approximation)[0] * 0.5 + 0.5

    x_sample = x_sample.cpu()
    x_sample.mul_(255.0)
    x_sample.round_()
    x_sample.clamp_(0.0, 255.0)
    x_sample = x_sample.to(torch.uint8)

    frames = [Image.fromarray(np.moveaxis(_sample.numpy(), 0, 2)) for _sample in x_sample]
    return frames_to_gif(frames)


def images_tensor_to_samples(image, approximation=None, model=None):
    """image[0, 1] -> latent"""
    x_latent = None

    if approximation is None:
        approximation = approximation_indexes.get(opts.sd_vae_encode_method, 0)

    if approximation == 3:
        if (mdl := sd_vae_taesd.encoder_model()) is not None:
            x_latent = mdl(image.to(devices.device, devices.dtype)).detach()

    if x_latent is None:
        if model is None:
            model = shared.sd_model

        image = image.to(shared.device, dtype=devices.dtype_vae)
        image = image * 2 - 1
        if len(image) > 1 and not model.is_wan:
            x_latent = torch.stack([model.get_first_stage_encoding(model.encode_first_stage(torch.unsqueeze(img, 0)))[0] for img in image])
        else:
            x_latent = model.get_first_stage_encoding(model.encode_first_stage(image))

    return x_latent


def store_latent(decoded):
    state.current_latent = decoded


def is_sampler_using_eta_noise_seed_delta(p):
    """returns whether sampler from config will use eta noise seed delta for image creation"""

    sampler_config = sd_samplers.find_sampler_config(p.sampler_name)

    eta = p.eta

    if eta is None and p.sampler is not None:
        eta = p.sampler.eta

    if eta is None and sampler_config is not None:
        eta = 0 if sampler_config.options.get("default_eta_is_0", False) else 1.0

    if eta == 0:
        return False

    return sampler_config.options.get("uses_ensd", False)


class InterruptedException(BaseException):
    pass


@lru_cache(maxsize=1, typed=False)
def _parse_replacements(setting: str) -> tuple[list[str], list[tuple[str, str]], list[tuple[str, float]]]:
    remove, replace, append = [], [], []

    for entry in setting.split("\n"):
        if m := re.search(r"^\s*(.+?)\s*([=+])\s*(.+?)\s*$", entry):
            if m.group(2) == "=":
                replace.append((m.group(1), m.group(3)))
            if m.group(2) == "+":
                append.append((m.group(1), float(m.group(3))))
        elif entry.startswith("-"):
            remove.append(entry[1:].strip())

    return remove, replace, append


def apply_lora_for_refiner(loras: list[extra_networks.ExtraNetworkParams]) -> list[extra_networks.ExtraNetworkParams]:
    if not loras:
        return []

    _remove, _replace, _append = _parse_replacements(opts.refiner_lora_replacement.strip())

    result = []
    for lora in loras:
        items = list(lora.items)
        assert isinstance(items[0], str)

        if any(key in items[0] for key in _remove):
            continue

        for before, after in _replace:
            items[0] = items[0].replace(before, after)

        result.append(extra_networks.ExtraNetworkParams(items))

    for name, weight in _append:
        result.append(extra_networks.ExtraNetworkParams([name, weight]))

    return result


def _activate_refiner_extra_networks(p):
    # The base conditioning cache still references the original network data.
    data = p.extra_network_data.copy()
    loras = data.pop("lora", None)
    data["lora"] = apply_lora_for_refiner(loras)
    p.extra_network_data = data
    extra_networks.activate(p, data)


def _unload_refiner_unet(unet):
    from backend.memory_management import current_loaded_models
    from backend.patcher.unet import UnetPatcher

    for i, loaded in enumerate(current_loaded_models):
        patcher = loaded.model
        if isinstance(patcher, UnetPatcher) and patcher.is_clone(unet):
            current_loaded_models.pop(i).model_unload()
            break


def _read_refiner_weights(filename):
    import huggingface_guess

    from backend.loader import preprocess_state_dict
    from backend.state_dict import convert_quantization, try_filter_state_dict
    from backend.utils import load_torch_file

    sd, metadata = load_torch_file(filename, return_metadata=True)
    sd, _ = convert_quantization(sd, metadata)
    sd = preprocess_state_dict(sd)
    return try_filter_state_dict(sd, huggingface_guess.guess(sd).unet_key_prefix)


def _copy_refiner_weights(unet, filename, sd):
    from backend.state_dict import load_state_dict

    load_state_dict(unet.model.diffusion_model, sd, ignore_start="llm")
    if filename.lower().endswith(".gguf"):
        from backend.memory_management import bake_gguf_model

        unet.model.gguf_baked = False
        unet.model = bake_gguf_model(unet.model)


class _RefinerRestore:
    """Keep no model alive while waiting for the fast Refiner's postprocess."""

    def __init__(self, owner, cfg):
        self.owner = weakref.ref(owner)
        self.diffusion = weakref.ref(owner.forge_objects.unet.model.diffusion_model)
        self.cfg = weakref.ref(cfg)
        self.filename = owner.sd_checkpoint_info.filename
        self.version = owner.loaded_checkpoint[1]

    def is_current(self):
        owner, diffusion = self.owner(), self.diffusion()
        return (
            owner is not None and owner is sd_models.model_data.sd_model
            and diffusion is not None and diffusion is owner.forge_objects.unet.model.diffusion_model
            and self.version == owner.loaded_checkpoint[1]
        )

    def can_restore(self):
        from modules_forge.local_assets import file_version

        if ORIGINAL_CHECKPOINT is not self or not self.is_current() or self.version[2] is None:
            return False
        try:
            return file_version(self.filename) == self.version
        except FileNotFoundError:
            return False

    def finish(self, restored=False):
        global ORIGINAL_CHECKPOINT
        if ORIGINAL_CHECKPOINT is not self:
            return
        ORIGINAL_CHECKPOINT = None
        if restored:
            return

        # Only this engine may still contain the Refiner or a partial copy.
        owner = self.owner()
        if owner is not None and owner is sd_models.model_data.sd_model:
            sd_models.model_data.forge_hash = ""
        if (cfg := self.cfg()) is not None:
            cfg._refiner_checkpoint_changed = True

    def restore(self):
        restored = False
        try:
            if not self.can_restore():
                return
            _unload_refiner_unet(self.owner().forge_objects.unet)
            sd = _read_refiner_weights(self.filename)
            if not self.can_restore():
                return
            main_entry.logger.info("Restoring state_dict...")
            _copy_refiner_weights(self.owner().forge_objects.unet, self.filename, sd)
            restored = self.can_restore()
        finally:
            self.finish(restored)


ORIGINAL_CHECKPOINT: _RefinerRestore | None = None


def apply_refiner(cfg_denoiser: "CFGDenoiser", x: torch.Tensor, sigma: torch.Tensor) -> bool:
    if not (refiner_switch_at := cfg_denoiser.p.refiner_switch_at):
        return False

    if opts.refiner_use_steps:
        if refiner_switch_at > cfg_denoiser.step / cfg_denoiser.total_steps:
            return False
    else:
        if float(sigma) > refiner_switch_at:
            return False

    global ORIGINAL_CHECKPOINT
    if ORIGINAL_CHECKPOINT is not None:
        return False

    refiner_checkpoint_info: sd_models.CheckpointInfo = cfg_denoiser.p.refiner_checkpoint_info
    if refiner_checkpoint_info is None:
        return False

    if getattr(cfg_denoiser.p, "enable_hr", False):
        print("\n\n[Error]Refiner does not support Hires. fix\n\n")
        return False

    selection = cfg_denoiser.p.refiner_selection
    refiner_checkpoint_info = selection.current()
    if selection.is_loaded(shared.sd_model):
        return False

    cfg_denoiser.p.extra_generation_params["Refiner switch at"] = refiner_switch_at

    if opts.refiner_fast_sd:
        sd_model: "ForgeDiffusionEngine" = shared.sd_model

        cfg_denoiser.p.extra_generation_params["Refiner"] = selection.verify_switch(refiner_checkpoint_info)
        _unload_refiner_unet(sd_model.forge_objects.unet)
        pending = _RefinerRestore(sd_model, cfg_denoiser)
        selection.verify_file(refiner_checkpoint_info)
        sd = _read_refiner_weights(refiner_checkpoint_info.filename)
        selection.verify_file(refiner_checkpoint_info)

        if not pending.is_current():
            raise ValueError("The model changed during the Refiner switch.")
        main_entry.logger.info("Reloading state_dict...")
        ORIGINAL_CHECKPOINT = pending
        try:
            _copy_refiner_weights(sd_model.forge_objects.unet, refiner_checkpoint_info.filename, sd)
            del sd
            selection.verify_file(refiner_checkpoint_info)

            # Reparse LoRAs for the Refiner and again for the next base pass.
            sd_model.current_lora_hash = str([])
            if not cfg_denoiser.p.disable_extra_networks:
                _activate_refiner_extra_networks(cfg_denoiser.p)
            sampling_prepare(sd_model.forge_objects.unet, x=x)
            sd_model.current_lora_hash = str([])
        except BaseException:
            pending.finish()
            raise
        return True

    sampling_cleanup(shared.sd_model.forge_objects.unet)

    # A skip while rebuilding conditioning can leave model_wrap unset.
    cfg_denoiser._refiner_checkpoint_changed = True
    del cfg_denoiser.model_wrap
    try:
        dynamic_args.loading_refiner = True
        loaded, _ = sd_models.forge_model_reload(selection=selection)
        cfg_denoiser.p.refiner_checkpoint_info = loaded.sd_checkpoint_info
        cfg_denoiser.p.extra_generation_params["Refiner"] = loaded.sd_checkpoint_info.infotext_title()
    finally:
        dynamic_args.loading_refiner = False

    if not cfg_denoiser.p.disable_extra_networks:
        _activate_refiner_extra_networks(cfg_denoiser.p)

    cfg_denoiser.p.setup_conds()
    cfg_denoiser.update_inner_model()

    sampling_prepare(shared.sd_model.forge_objects.unet, x=x)
    return True


class TorchHijack:
    """This is here to replace torch.randn_like of k-diffusion.

    k-diffusion has random_sampler argument for most samplers, but not for all, so
    this is needed to properly replace every use of torch.randn_like.

    We need to replace to make images generated in batches to be same as images generated individually."""

    def __init__(self, p):
        self.rng = p.rng

    def __getattr__(self, item):
        if item == "randn_like":
            return self.randn_like

        if hasattr(torch, item):
            return getattr(torch, item)

        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{item}'")

    def randn_like(self, x):
        return self.rng.next()


class Sampler:
    def __init__(self, funcname):
        self.funcname = funcname
        self.func = funcname
        self.extra_params = []
        self.sampler_noises = None
        self.stop_at = None
        self.eta = None
        self.config: SamplerData = None  # set by the function calling the constructor
        self.s_min_uncond = None
        self.s_churn = 0.0
        self.s_tmin = 0.0
        self.s_tmax = float("inf")
        self.s_noise = 1.0

        self.eta_option_field = "eta_ancestral"
        self.eta_infotext_field = "Eta"
        self.eta_default = 1.0

        self.conditioning_key = "crossattn"

        self.p = None
        self.model_wrap_cfg = None
        self.sampler_extra_args = None
        self.options = {}

    def callback_state(self, d):
        step = d["i"]

        if self.stop_at is not None and step > self.stop_at:
            raise InterruptedException

        state.sampling_step = step
        state.preview_step = step + 1
        shared.total_tqdm.update()

    def launch_sampling(self, steps, func):
        self.model_wrap_cfg.steps = steps
        self.model_wrap_cfg.total_steps = self.config.total_steps(steps)
        state.sampling_steps = steps
        state.sampling_step = 0
        state.preview_step = 0

        unet = self.p.sd_model.forge_objects.unet
        cache_scope = getattr(unet.model.diffusion_model, "text_conditioning_cache", None)

        def weight_revision():
            if self.p.sd_model.forge_objects.unet is not unet:
                return None
            options = getattr(unet, "model_options", {})
            transformers = options.get("transformer_options", {})
            if getattr(unet, "has_online_lora", lambda: False)() or any(options.get(key) for key in (
                "model_function_wrapper", "conditioning_modifiers", "sampler_pre_cfg_function",
                "sampler_post_cfg_function", "sampler_cfg_function", "sampler_calc_cond_batch_function",
            )) or any(transformers.get(key) for key in (
                "patches", "patches_replace", "block_modifiers", "block_inner_modifiers", "krea2_attention_override",
            )) or getattr(unet, "controlnet_linked_list", None) is not None:
                return None
            if not hasattr(unet.model, "current_weight_patches_uuid") or getattr(unet, "patches_uuid", None) is None:
                return None
            return unet.model.current_weight_patches_uuid, unet.patches_uuid

        context = cache_scope(weight_revision=weight_revision) if cache_scope is not None else nullcontext()
        with context:
            try:
                return func()
            except RecursionError:
                print("Encountered RecursionError during sampling; try to use a smaller rho value instead")
                return state.current_latent
            except InterruptedException:
                return state.current_latent

    def number_of_needed_noises(self, p):
        return p.steps

    def initialize(self, p) -> dict:
        self.p = p
        self.model_wrap_cfg.p = p
        self.model_wrap_cfg.mask = p.mask if hasattr(p, "mask") else None
        self.model_wrap_cfg.nmask = p.nmask if hasattr(p, "nmask") else None
        self.model_wrap_cfg.step = 0
        self.model_wrap_cfg.image_cfg_scale = getattr(p, "image_cfg_scale", None)
        self.eta = p.eta if p.eta is not None else getattr(opts, self.eta_option_field, 0.0)
        self.s_min_uncond = getattr(p, "s_min_uncond", 0.0)

        k_diffusion.sampling.torch = TorchHijack(p)

        extra_params_kwargs = {}
        for param_name in self.extra_params:
            if hasattr(p, param_name) and param_name in inspect.signature(self.func).parameters:
                extra_params_kwargs[param_name] = getattr(p, param_name)

        if "eta" in inspect.signature(self.func).parameters:
            if self.eta != self.eta_default:
                p.extra_generation_params[self.eta_infotext_field] = self.eta

            extra_params_kwargs["eta"] = self.eta

        if len(self.extra_params) > 0:
            s_churn = getattr(opts, "s_churn", p.s_churn)
            s_tmin = getattr(opts, "s_tmin", p.s_tmin)
            s_tmax = getattr(opts, "s_tmax", p.s_tmax) or self.s_tmax  # 0 = inf
            s_noise = getattr(opts, "s_noise", p.s_noise)

            if "s_churn" in extra_params_kwargs and s_churn != self.s_churn:
                extra_params_kwargs["s_churn"] = s_churn
                p.s_churn = s_churn
                p.extra_generation_params["Sigma churn"] = s_churn
            if "s_tmin" in extra_params_kwargs and s_tmin != self.s_tmin:
                extra_params_kwargs["s_tmin"] = s_tmin
                p.s_tmin = s_tmin
                p.extra_generation_params["Sigma tmin"] = s_tmin
            if "s_tmax" in extra_params_kwargs and s_tmax != self.s_tmax:
                extra_params_kwargs["s_tmax"] = s_tmax
                p.s_tmax = s_tmax
                p.extra_generation_params["Sigma tmax"] = s_tmax
            if "s_noise" in extra_params_kwargs and s_noise != self.s_noise:
                extra_params_kwargs["s_noise"] = s_noise
                p.s_noise = s_noise
                p.extra_generation_params["Sigma noise"] = s_noise

        return extra_params_kwargs

    def create_noise_sampler(self, x, sigmas, p):
        # manually create noise sampler to enable deterministic results across different batch sizes
        from k_diffusion.sampling import BrownianTreeNoiseSampler

        sigma_min, sigma_max = sigmas[sigmas > 0].min(), sigmas.max()
        current_iter_seeds = p.all_seeds[p.iteration * p.batch_size : p.iteration * p.batch_size + x.shape[0]]
        return BrownianTreeNoiseSampler(x, sigma_min, sigma_max, seed=current_iter_seeds)

    def sample(self, p, x, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        raise NotImplementedError()

    def sample_img2img(self, p, x, noise, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        raise NotImplementedError()

    def add_infotext(self, p):
        if self.model_wrap_cfg.padded_cond_uncond:
            p.extra_generation_params["Pad conds"] = True

        if self.model_wrap_cfg.padded_cond_uncond_v0:
            p.extra_generation_params["Pad conds v0"] = True
