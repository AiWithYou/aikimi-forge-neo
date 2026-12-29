import glob
import os
from collections import OrderedDict
from copy import deepcopy

import torch

from backend import memory_management, utils
from modules import hashes, paths, sd_models, shared

vae_path = os.path.abspath(os.path.join(paths.models_path, "VAE"))
vae_ignore_keys: set[str] = {"model_ema.decay", "model_ema.num_updates"}
vae_dict: OrderedDict[str, os.PathLike] = OrderedDict()

base_vae: dict[str, torch.Tensor] = None
loaded_vae_file: os.PathLike = None
checkpoint_info: "sd_models.CheckpointInfo" = None


@torch.inference_mode()
def _load_vae_dict(model, vae_sd: dict):
    sd = {k: v for k, v in vae_sd.items() if k[0:4] != "loss" and k not in vae_ignore_keys}
    model.first_stage_model.load_state_dict(sd)


def get_loaded_vae_name() -> str:
    if loaded_vae_file is None:
        return None
    return os.path.basename(loaded_vae_file)


def get_loaded_vae_hash() -> str:
    if loaded_vae_file is None:
        return None

    cache_key = "vae/" + os.path.normcase(os.path.abspath(loaded_vae_file))
    sha256 = hashes.sha256(loaded_vae_file, cache_key)
    return sha256[0:10] if sha256 else None


def store_base_vae(model):
    global base_vae, checkpoint_info
    assert loaded_vae_file is None  # noqa: S101 - internal invariant against nested VAE overrides
    memory_management.logger.debug("Storing Original VAE...")
    base_vae = deepcopy(model.first_stage_model.state_dict())
    checkpoint_info = model.sd_checkpoint_info


def delete_base_vae():
    global base_vae, checkpoint_info
    base_vae = None
    checkpoint_info = None
    memory_management.soft_empty_cache()


def restore_base_vae(model):
    global loaded_vae_file
    if base_vae is None:
        return
    memory_management.logger.debug("Restoring Original VAE...")
    _load_vae_dict(model, base_vae)
    loaded_vae_file = None
    delete_base_vae()


def get_filename(filepath: os.PathLike) -> str:
    return os.path.basename(filepath)


def refresh_vae_list():
    vae_dict.clear()
    extensions = (".ckpt", ".pt", ".pth", ".bin", ".safetensors", ".sft", ".gguf")
    model_extensions = tuple(f".vae{ext}" for ext in extensions)

    def matching_roots(path):
        # Match directories only and strip trailing separators as glob did before "**".
        for directory in glob.iglob(os.path.join(path, ""), recursive=True):
            yield os.path.dirname(directory)

    roots = dict.fromkeys(matching_roots(sd_models.model_path), model_extensions)
    for path in (vae_path, *shared.cmd_opts.vae_dirs):
        for root in matching_roots(path):
            roots[root] = extensions

    candidates = set()
    for root, suffixes in roots.items():
        for directory, dirs, files in os.walk(root, followlinks=True):
            dirs[:] = [name for name in dirs if not name.startswith(".")]
            # The final glob wildcard also matched directory names and broken links.
            for name in dirs + files:
                if not name.startswith(".") and os.path.normcase(name).endswith(suffixes):
                    candidates.add(os.path.join(directory, name))

    for filepath in sorted(candidates, key=lambda value: (shared.natural_sort_key(get_filename(value)), value)):
        name = get_filename(filepath)
        vae_dict[name] = filepath



def reload_vae_weights(vae: str) -> bool:
    global loaded_vae_file
    if vae in (None, "None"):
        return False

    store_base_vae(shared.sd_model)
    vae_sd = utils.load_torch_file(vae)
    _load_vae_dict(shared.sd_model, vae_sd)
    loaded_vae_file = vae
    return True


def restore_vae_weights():
    restore_base_vae(shared.sd_model)
