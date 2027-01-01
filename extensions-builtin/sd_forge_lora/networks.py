import functools
import logging
import os.path
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

import network
import torch

if TYPE_CHECKING:
    from backend.patcher.clip import CLIP
    from backend.patcher.unet import UnetPatcher

from backend.args import dynamic_args
from backend.logging import setup_logger
from backend.patcher.lora import load_lora, model_lora_keys_clip, model_lora_keys_unet
from backend.state_dict import state_dict_prefix_replace
from backend.utils import load_torch_file
from modules import errors, scripts, sd_models, shared
from modules_forge.anima_lora import convert_anima_lora_layout

logger = logging.getLogger("lora")
setup_logger(logger)


load_lora_state_dict = functools.partial(load_torch_file, safe_load=True)


def process_anima(lora: dict[str, torch.Tensor], target_blocks: int, filename: str = "default") -> dict[str, torch.Tensor]:
    # LLMAdapter was moved from transformer to text_encoder

    keys = list(lora.keys())
    for k in keys:
        if k.startswith("diffusion_model.llm_adapter"):
            lora[k.replace("diffusion_model", "text_encoders.qwen3_06b")] = lora.pop(k)
        elif k.startswith("lora_unet_llm_adapter"):
            lora[k.replace("lora_unet_llm_adapter", "lora_te_llm_adapter")] = lora.pop(k)

    lora, report = convert_anima_lora_layout(lora, target_blocks)
    display_name = os.path.basename(filename)
    if report.direction in {"28_to_40", "28_to_52", "40_to_52"}:
        logger.info(
            "[Anima LoRA] Expanded %s from %d to %d blocks; reused %d tensor entries for inserted blocks",
            display_name,
            report.source_blocks,
            report.target_blocks,
            report.duplicated_entries,
        )
    elif report.direction in {"40_to_28", "52_to_40", "52_to_28"}:
        logger.warning(
            "[Anima LoRA] Collapsed %s from %d to %d blocks; discarded %d inserted-block tensor entries (lossy conversion)",
            display_name,
            report.source_blocks,
            report.target_blocks,
            report.dropped_entries,
        )
    elif report.direction == "ambiguous_source" and report.source_block_indices:
        logger.warning(
            "[Anima LoRA] Did not auto-convert %s because its block coverage is incomplete or ambiguous: %s",
            display_name,
            report.source_block_indices,
        )
    return lora


def load_lora_for_models(model: "UnetPatcher", clip: "CLIP", lora: dict[str, torch.Tensor], strength_model: float, strength_clip: float, filename: str = "default", online_mode: bool = False):
    model_flag: str = type(model.model).__name__ if model is not None else "default"

    unet_keys = model_lora_keys_unet(model.model) if model is not None else {}
    clip_keys = model_lora_keys_clip(clip.cond_stage_model) if clip is not None else {}

    diffusion_model = model.model.diffusion_model
    if diffusion_model.__class__.__name__ == "Anima":
        lora = process_anima(lora, len(diffusion_model.blocks), filename)

    lora_unmatch = lora
    lora_unet, lora_unmatch = load_lora(lora_unmatch, unet_keys)
    lora_clip, lora_unmatch = load_lora(lora_unmatch, clip_keys)

    _unmatches = len(lora_unmatch)

    if _unmatches / len(lora) > 0.5:
        logger.warning(f"[LORA] LoRA mismatch for {model_flag}: {filename}")
        return model, clip

    if _unmatches > 0:
        logger.info(f"[LORA] Loading {os.path.basename(filename)} for {model_flag} with {_unmatches} unmatched keys")

    if model is not None and len(lora_unet) > 0:
        new_model = model.clone()
        loaded_keys = new_model.add_patches(filename=filename, patches=lora_unet, strength_patch=strength_model, online_mode=online_mode)
        loaded_key_set = set(loaded_keys)
        skipped_keys = [item for item in lora_unet if item not in loaded_key_set]
        if len(skipped_keys) / len(lora_unet) > 0.25:
            logger.warning(f"[LORA] Mismatch {filename} for {model_flag}-UNet with {len(skipped_keys)} keys mismatched in {len(loaded_keys)} keys")
        else:
            logger.info(f"[LORA] Loaded {os.path.basename(filename)} for {model_flag}-UNet with {len(loaded_keys)} keys at weight {strength_model} (skipped {len(skipped_keys)} keys) with on_the_fly = {online_mode}")
            model = new_model

    if clip is not None and len(lora_clip) > 0:
        new_clip = clip.clone()
        loaded_keys = new_clip.add_patches(filename=filename, patches=lora_clip, strength_patch=strength_clip, online_mode=online_mode)
        loaded_key_set = set(loaded_keys)
        skipped_keys = [item for item in lora_clip if item not in loaded_key_set]
        if len(skipped_keys) / len(lora_clip) > 0.25:
            logger.warning(f"[LORA] Mismatch {filename} for {model_flag}-CLIP with {len(skipped_keys)} keys mismatched in {len(loaded_keys)} keys")
        else:
            logger.info(f"[LORA] Loaded {os.path.basename(filename)} for {model_flag}-CLIP with {len(loaded_keys)} keys at weight {strength_clip} (skipped {len(skipped_keys)} keys) with on_the_fly = {online_mode}")
            clip = new_clip

    return model, clip


def load_network(name: str, network_on_disk: network.NetworkOnDisk):
    net = network.Network(name, network_on_disk)
    net.mtime = os.path.getmtime(network_on_disk.filename)
    return net


def load_networks(
    names: list[str], te_multipliers: list[float] = None, unet_multipliers: list[float] = None,
    *, on_restore: Callable[[Exception], None] | None = None,
):
    """Return skipped networks. After restoring weights, notify the caller and return None or re-raise by default."""
    failed_networks = {}
    current_sd = sd_models.model_data.get_sd_model()
    if current_sd is None:
        return failed_networks

    te_multipliers = [1.0] * len(names) if te_multipliers is None else te_multipliers
    unet_multipliers = [1.0] * len(names) if unet_multipliers is None else unet_multipliers
    if len(te_multipliers) != len(names) or len(unet_multipliers) != len(names):
        raise ValueError("LoRAの名前と強度の数が一致していません。")
    enabled = [
        (name, te, unet)
        for name, te, unet in zip(names, te_multipliers, unet_multipliers, strict=True)
        if te != 0 or unet != 0
    ]
    names, te_multipliers, unet_multipliers = map(list, zip(*enabled, strict=True)) if enabled else ([], [], [])
    loaded_networks.clear()

    unavailable_networks = []
    for name in names:
        if name.lower() in forbidden_network_aliases and available_networks.get(name) is None:
            unavailable_networks.append(name)
        elif available_network_aliases.get(name) is None:
            unavailable_networks.append(name)

    if unavailable_networks:
        update_available_networks_by_names(unavailable_networks)

    networks_on_disk = [available_networks.get(name, None) if name.lower() in forbidden_network_aliases else available_network_aliases.get(name, None) for name in names]
    if any(x is None for x in networks_on_disk):
        list_available_networks()
        networks_on_disk = [available_networks.get(name, None) if name.lower() in forbidden_network_aliases else available_network_aliases.get(name, None) for name in names]

    missing = [name for name, entry in zip(names, networks_on_disk, strict=True) if entry is None]
    if missing:
        raise ValueError("LoRAが見つかりません。一覧を更新して選び直してください: " + ", ".join(missing))

    from modules_forge.local_assets import (
        file_identity,
        file_identity_with_version,
        file_version,
        hash_cache_batch,
        record_file_digest,
    )

    reset = current_sd.current_lora_hash == str([])
    active = current_sd.forge_objects
    original = current_sd.forge_objects_original
    compiled_lora_targets = []
    try:
        with hash_cache_batch():
            ready = []
            for network_on_disk, name, u, t in zip(networks_on_disk, names, unet_multipliers, te_multipliers, strict=True):
                try:
                    net = load_network(name, network_on_disk)
                    net.mentioned_name = name
                    if hasattr(network_on_disk, "read_hash_with_full"):
                        version, full_digest = network_on_disk.read_hash_with_full()
                        if version is not None and full_digest is not None:
                            record_file_digest(network_on_disk.filename, version, full_digest)
                    else:
                        network_on_disk.read_hash()
                    loaded_networks.append(net)
                    ready.append((network_on_disk.filename, u, t))
                except Exception:
                    failed_networks[name] = "could not load network"
                    logger.error(f'Failed to load LoRA: "{name}"')
                    continue

            online_mode = dynamic_args.online_lora or False
            compiled_lora_targets = [(filename, u, t, online_mode) for filename, u, t in ready]

            # An AddNet hash alone does not identify the full file.
            files = [file_identity_with_version(filename) for filename, *_ in compiled_lora_targets]
        compiled_lora_targets_hash = str((compiled_lora_targets, [identity["sha256"] for identity, _ in files]))
        if current_sd.current_lora_hash == compiled_lora_targets_hash:
            return failed_networks

        # Stage the whole set before publishing.
        current_sd.current_lora_hash = None
        applied = active.shallow_copy()
        applied.unet, applied.clip = original.unet, original.clip
        for filename, strength_model, strength_clip, online_mode in compiled_lora_targets:
            lora_sd = load_lora_state_dict(filename)
            if any(key.startswith("lora_unet__") for key in lora_sd):
                lora_sd = state_dict_prefix_replace(lora_sd, {"lora_unet__": "lora_unet_"})
            applied.unet, applied.clip = load_lora_for_models(applied.unet, applied.clip, lora_sd, strength_model, strength_clip, filename=filename, online_mode=online_mode)

        # Another file in the set can change while the first one is loading.
        for (filename, *_), (identity, version) in zip(compiled_lora_targets, files, strict=True):
            if version[2] is None:
                unchanged = file_identity(filename) == identity
            else:
                unchanged = file_version(filename) == version
            if not unchanged:
                raise ValueError(f"読み込み中に LoRA が変更されました。再実行してください: {os.path.basename(filename)}")
    except Exception as exc:
        current_sd.current_lora_hash = None
        # Conditioning uses active, while sampling restores the saved copy.
        # Never carry Hires-only LoRAs or patches from before a Refiner reset.
        if reset or getattr(current_sd, "_applied_lora_targets", None) != compiled_lora_targets:
            current_sd._applied_lora_targets = None
            current_sd.forge_objects_after_applying_lora = original
        fallback = current_sd.forge_objects_after_applying_lora
        active.unet, active.clip = fallback.unet, fallback.clip
        if on_restore is not None:
            on_restore(exc)
            return None
        raise

    active.unet, active.clip = applied.unet, applied.clip
    current_sd.forge_objects_after_applying_lora = applied
    current_sd._applied_lora_targets = compiled_lora_targets
    current_sd.current_lora_hash = compiled_lora_targets_hash
    return failed_networks


def process_network_files(names: list[str] | None = None):
    import hashlib

    from modules_forge.local_assets import local_path, selection

    requested_names = set(names) if names else None

    def local_name(canonical):
        return "local_" + hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def candidates():
        seen = set()
        for root in [shared.cmd_opts.lora_dir, *shared.cmd_opts.lora_dirs]:
            for filename in shared.walk_files(root, allowed_extensions=[".pt", ".ckpt", ".safetensors"]):
                canonical = os.path.normcase(os.path.realpath(filename))
                if os.path.isdir(filename) or canonical in seen:
                    continue
                seen.add(canonical)
                name = os.path.splitext(os.path.relpath(filename, root))[0].replace(os.sep, "/")
                yield name, filename, canonical, root

        for item in selection("forge_lora").get("loras", []):
            if item.get("strength", 1) == 0:
                continue
            try:
                filename = str(local_path(item["name"], suffixes=(".safetensors",)))
            except (KeyError, OSError, ValueError):
                continue
            canonical = os.path.normcase(os.path.realpath(filename))
            if canonical not in seen:
                yield local_name(canonical), filename, canonical, None

    def selected(files, *, reserve=False):
        pending_names = set()
        for name, filename, canonical, root in files:
            if root is not None:
                previous = available_networks.get(name)
                if name in pending_names or (
                    previous is not None and os.path.normcase(os.path.realpath(previous.filename)) != canonical
                ):
                    name = os.path.basename(os.path.normpath(root)) + "/" + name
                    if name in available_networks or name in pending_names:
                        name = local_name(canonical)
            if requested_names is not None and name not in requested_names:
                continue
            if reserve:
                pending_names.add(name)
            yield name, filename, canonical, root

    def has_current_embedded_hash(entry, filename):
        value = entry.get("value") if isinstance(entry, dict) else None
        if not isinstance(value, dict) or not value.get("sshs_model_hash"):
            return False
        from modules.file_identity import cache_file_identity

        try:
            identity = cache_file_identity(filename)
        except OSError:
            return False
        return identity[-1] is not None and entry.get("file_identity") == identity

    files = candidates()
    # Custom two-argument constructors can still consume the scan lazily.
    prefetch = getattr(network.NetworkOnDisk, "prefetch", None)
    if prefetch is not None:
        files = list(files)
        filenames = {"lora/" + name: filename for name, filename, *_ in selected(files, reserve=True)}
        safetensors = {key: path for key, path in filenames.items() if path.lower().endswith(".safetensors")}
        metadata = prefetch("safetensors-metadata", list(safetensors)) or {}
        addnet = [key for key, path in safetensors.items() if not has_current_embedded_hash(metadata.get(key), path)]
        regular = [key for key in filenames if key not in safetensors]
        if addnet and all(metadata.get(key, ...) is None for key in addnet):
            # Newly read headers may supply every hash. Share one batch if any do not.
            addnet_entries = None

            def deferred_addnet(key):
                nonlocal addnet_entries
                if addnet_entries is None:
                    addnet_entries = prefetch("hashes-addnet", addnet) or {}
                return addnet_entries.get(key, ...)

            sha256_entries = dict.fromkeys(addnet, deferred_addnet)
        else:
            sha256_entries = prefetch("hashes-addnet", addnet) or {}
        sha256_entries.update(prefetch("hashes", regular) or {})

    flush_metadata = getattr(network.NetworkOnDisk, "flush_metadata", None)
    pending_metadata_writes = {} if flush_metadata is not None else None
    try:
        # Resolve again against successful registrations: a failed file reserves no name.
        for name, filename, canonical, root in selected(files):
            key = "lora/" + name
            options = {}
            if prefetch is not None and filenames.get(key) == filename:
                options["prefetched_metadata"] = metadata.get(key, ...)
                options["prefetched_sha256_entry"] = sha256_entries.get(key, ...)
            if pending_metadata_writes is not None:
                options["pending_metadata_writes"] = pending_metadata_writes
            try:
                entry = network.NetworkOnDisk(name, filename, **options)
            except OSError:  # should catch FileNotFoundError and PermissionError etc.
                errors.report(f"Failed to load network {name} from {filename}", exc_info=True)
                continue

            available_networks[name] = entry
            if root is None:
                available_network_aliases[name] = entry
                continue

            previous = available_network_aliases.get(name)
            if previous is not None and previous is not entry and os.path.normcase(os.path.realpath(previous.filename)) != canonical:
                forbidden_network_aliases.add(name.lower())
            available_network_aliases[name] = entry
            previous = available_network_aliases.get(entry.alias)
            if previous is not None and previous is not entry and os.path.normcase(os.path.realpath(previous.filename)) != canonical:
                forbidden_network_aliases.add(entry.alias.lower())
            else:
                available_network_aliases[entry.alias] = entry
    finally:
        if pending_metadata_writes:
            flush_metadata(pending_metadata_writes)


def update_available_networks_by_names(names: list[str]):
    process_network_files(names)


def list_available_networks():
    available_networks.clear()
    available_network_aliases.clear()
    available_network_hash_lookup.clear()
    forbidden_network_aliases.clear()
    forbidden_network_aliases.update(["none", "Addams"])

    os.makedirs(shared.cmd_opts.lora_dir, exist_ok=True)

    process_network_files()


re_network_name = re.compile(r"(.*)\s*\([0-9a-fA-F]+\)")


def infotext_pasted(infotext, params: dict):
    if "AddNet Module 1" in [x[1] for x in scripts.scripts_txt2img.infotext_fields]:
        return  # if the other extension is active, it will handle those fields, no need to do anything

    added = []

    for k in params:
        if not k.startswith("AddNet Model "):
            continue

        num = k[13:]

        if params.get("AddNet Module " + num) != "LoRA":
            continue

        name = params.get("AddNet Model " + num)
        if name is None:
            continue

        if m := re_network_name.match(name):
            name = m.group(1)

        multiplier = params.get("AddNet Weight A " + num, "1.0")

        added.append(f"<lora:{name}:{multiplier}>")

    if added:
        params["Prompt"] += "\n" + "".join(added)


extra_network_lora = None

available_networks: dict[str, "network.NetworkOnDisk"] = {}
available_network_aliases: dict[str, "network.NetworkOnDisk"] = {}
available_network_hash_lookup: dict[bytes, "network.NetworkOnDisk"] = {}
forbidden_network_aliases: set[str] = set()
loaded_networks: list["network.Network"] = []

list_available_networks()
