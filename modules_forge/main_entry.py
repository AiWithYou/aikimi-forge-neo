import hashlib
import logging
import os.path
import threading
from collections import Counter, defaultdict
from functools import wraps
from pathlib import Path

import gradio as gr
import torch
from gradio.context import Context
from rich import print_json

from backend import memory_management
from backend.logging import setup_logger
from modules import (
    infotext_utils,
    paths,
    processing,
    sd_models,
    shared,
    shared_items,
)
from modules_forge import local_assets, model_catalog
from modules_forge.presets import DEFAULT_CHECKPOINTS, PresetArch, use_shift

logger = logging.getLogger("ui_models")
setup_logger(logger)

ui_forge_preset: gr.Radio
ui_checkpoint: gr.Dropdown
ui_vae: gr.Dropdown
ui_forge_unet_dtype: gr.Radio

forge_unet_storage_dtype_options: dict[str, tuple[torch.dtype, bool]] = {
    "Automatic": (None, False),
    "Automatic (fp16 LoRA)": (None, True),
    "float8-e4m3fn": (torch.float8_e4m3fn, False),
    "float8-e4m3fn (fp16 LoRA)": (torch.float8_e4m3fn, True),
    "float8-e5m2": (torch.float8_e5m2, False),
    "float8-e5m2 (fp16 LoRA)": (torch.float8_e5m2, True),
}

if memory_management.bnb_enabled():
    forge_unet_storage_dtype_options.update(
        {
            "bnb-nf4": ("nf4", False),
            "bnb-nf4 (fp16 LoRA)": ("nf4", True),
            "bnb-fp4": ("fp4", False),
            "bnb-fp4 (fp16 LoRA)": ("fp4", True),
        }
    )


MODULE_FILE_EXTENSIONS = frozenset({".ckpt", ".pt", ".pth", ".bin", ".safetensors", ".sft", ".gguf"})
_UNRESOLVED_MODULE_PREFIX = "__forge_module_unresolved__:"

module_list: dict[str, os.PathLike] = {}
_module_path_to_selector: dict[str, str] = {}
_module_selector_to_kind: dict[str, str] = {}
_module_selector_to_infotext: dict[str, str] = {}
_module_basename_to_selectors: dict[str, tuple[str, ...]] = {}
_module_infotext_to_selectors: dict[str, tuple[str, ...]] = {}
_unresolved_module_choices: dict[str, str] = {}
_header_labels: dict[str, str] = {}
_module_registry_lock = threading.Lock()
_module_scan_lock = threading.Lock()
_module_registry_initialized = False
_legacy_module_migration_complete = False


class ModuleResolutionError(ValueError):
    def __init__(self, value: object, reason: str, selectors: tuple[str, ...] = ()):
        name = portable_module_basename(value) or "module"
        if reason == "ambiguous":
            message = f"Additional module {name!r} matches multiple files; reselect one of: {', '.join(selectors)}"
        elif reason == "path":
            message = "Additional-module overrides must use a listed selector or unique filename, not a path"
        else:
            message = f"Additional module {name!r} is not available; refresh the model list and reselect it"
        super().__init__(message)
        self.reason = reason


def portable_module_basename(value: object) -> str:
    return str(value or "").replace("\\", "/").rsplit("/", 1)[-1]


def _canonical_module_path(value: os.PathLike | str) -> str:
    return os.path.realpath(os.path.abspath(os.fspath(value)))


def _normalize_module_path(value: os.PathLike | str) -> str:
    return os.path.normcase(_canonical_module_path(value))


def _module_path_and_key(original: str) -> tuple[str, str]:
    canonical = _canonical_module_path(original)
    # A changed path can resolve further on a second pass through links.
    key = os.path.normcase(canonical) if canonical == original else _normalize_module_path(canonical)
    return canonical, key


def _normalized_extensions(extensions) -> set[str]:
    return {
        str(extension).casefold() if str(extension).startswith(".") else f".{str(extension).casefold()}"
        for extension in extensions
    }


def find_files_with_extensions(base_path: os.PathLike, extensions) -> list[str]:
    found_files = []
    allowed_extensions = _normalized_extensions(extensions)
    for root, directories, files in os.walk(os.path.abspath(base_path)):
        directories.sort(key=str.casefold)
        for file in sorted(files, key=str.casefold):
            if os.path.splitext(file)[1].casefold() in allowed_extensions:
                found_files.append(os.path.abspath(os.path.join(root, file)))
    return found_files


def _ordered_module_roots() -> list[tuple[str, str]]:
    candidates = [
        ("VAE", os.path.abspath(os.path.join(paths.models_path, "VAE"))),
        ("text_encoder", os.path.abspath(os.path.join(paths.models_path, "text_encoder"))),
    ]
    candidates.extend(
        ("VAE", os.fspath(path))
        for path in getattr(shared.cmd_opts, "vae_dirs", ()) or ()
    )
    candidates.extend(
        ("text_encoder", os.fspath(path))
        for path in getattr(shared.cmd_opts, "text_encoder_dirs", ()) or ()
    )

    roots = []
    seen = set()
    for label, path in candidates:
        absolute = os.path.abspath(path)
        normalized = _normalize_module_path(absolute)
        if normalized in seen:
            continue
        seen.add(normalized)
        roots.append((label, absolute))
    return roots


def _duplicate_module_selector(basename: str, root_label: str, identity: str, used: set[str]) -> str:
    stem, extension = os.path.splitext(basename)
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    for length in (8, 12, 16, len(digest)):
        selector = f"{stem} [{root_label}:{digest[:length]}]{extension}"
        if selector.casefold() not in used:
            return selector
    raise RuntimeError(f"Could not create a unique selector for additional module {basename!r}")


def _rebuild_module_registry(module_roots: list[tuple[str, str]], extensions=MODULE_FILE_EXTENSIONS) -> None:
    with _module_scan_lock:
        _scan_module_registry(module_roots, extensions, (), ())


def _scan_module_registry(module_roots: list[tuple[str, str]], extensions, additions, selected) -> None:
    candidates: list[tuple[str, str, str, str]] = []
    seen_paths = set()
    for root_index, (root_label, root) in enumerate(module_roots):
        canonical_root = _canonical_module_path(root)
        for value in find_files_with_extensions(canonical_root, extensions):
            full_path, normalized = _module_path_and_key(value)
            if normalized in seen_paths:
                continue
            seen_paths.add(normalized)
            relative = os.path.relpath(full_path, canonical_root).replace("\\", "/").casefold()
            identity = f"{root_index}:{root_label.casefold()}:{relative}"
            candidates.append((root_label, full_path, normalized, identity))

    for value in local_assets.library().get("forge_module", []):
        full_path, normalized = _module_path_and_key(value)
        if normalized not in seen_paths and os.path.isfile(full_path):
            candidates.append(("Local", full_path, normalized, normalized))
            seen_paths.add(normalized)
    if additions:
        # A rescan can lose an old choice even if its symlink target still exists.
        pending = []
        for path in additions:
            key = os.path.normcase(path)
            if key not in seen_paths:
                candidates.append(("Local", path, key, key))
                seen_paths.add(key)
                pending.append(path)
        for path in selected:
            if os.path.normcase(path) not in seen_paths or not os.path.isfile(path):
                raise ModuleResolutionError(path, "missing")
        if pending:
            local_assets.remember("forge_module", pending)

    candidates.sort(key=lambda candidate: (portable_module_basename(candidate[1]).casefold(), candidate[0].casefold(), candidate[2]))
    with _module_registry_lock:
        _index_module_candidates(candidates)


def _index_module_candidates(candidates: list[tuple[str, str, str, str]]) -> None:
    global _module_registry_initialized
    basename_counts = Counter(portable_module_basename(path).casefold() for _, path, _, _ in candidates)

    module_list.clear()
    _module_path_to_selector.clear()
    _module_selector_to_kind.clear()
    _module_selector_to_infotext.clear()
    _unresolved_module_choices.clear()
    _header_labels.clear()
    basename_index: dict[str, list[str]] = defaultdict(list)
    used_selectors = set()

    for root_label, full_path, normalized, identity in candidates:
        basename = portable_module_basename(full_path)
        if basename_counts[basename.casefold()] == 1 and basename.casefold() not in used_selectors:
            selector = basename
        else:
            selector = _duplicate_module_selector(basename, root_label, identity, used_selectors)
        used_selectors.add(selector.casefold())
        module_list[selector] = full_path
        _module_path_to_selector[normalized] = selector
        _module_selector_to_kind[selector] = root_label
        basename_index[basename.casefold()].append(selector)

    _module_basename_to_selectors.clear()
    _module_basename_to_selectors.update(
        (name, tuple(dict.fromkeys(selectors))) for name, selectors in basename_index.items()
    )

    base_infotext_references = {
        selector: os.path.splitext(selector)[0] for selector in module_list
    }
    infotext_counts = Counter(
        reference.casefold() for reference in base_infotext_references.values()
    )
    infotext_index: dict[str, list[str]] = defaultdict(list)
    for selector, base_reference in base_infotext_references.items():
        reference = (
            base_reference
            if infotext_counts[base_reference.casefold()] == 1
            else selector
        )
        _module_selector_to_infotext[selector] = reference
        infotext_index[reference.casefold()].append(selector)
        basename = portable_module_basename(module_list[selector])
        infotext_index[os.path.splitext(basename)[0].casefold()].append(selector)

    _module_infotext_to_selectors.clear()
    _module_infotext_to_selectors.update(
        (name, tuple(dict.fromkeys(selectors))) for name, selectors in infotext_index.items()
    )
    _module_registry_initialized = True


def ensure_module_registry() -> None:
    """Build the module registry lazily without refreshing checkpoints or saving settings."""
    if not _module_registry_initialized:
        _rebuild_module_registry(_ordered_module_roots())


def resolve_module_value(value: object) -> str:
    text = str(value or "")
    if text in module_list:
        return os.fspath(module_list[text])
    if text.startswith(_UNRESOLVED_MODULE_PREFIX):
        raise ModuleResolutionError(text, "missing")

    looks_like_path = os.path.isabs(text) or "/" in text or "\\" in text
    if looks_like_path:
        selector = _module_path_to_selector.get(_normalize_module_path(text))
        if selector is not None:
            return os.fspath(module_list[selector])
        raise ModuleResolutionError(text, "missing")

    selectors = _module_basename_to_selectors.get(portable_module_basename(text).casefold(), ())
    if len(selectors) == 1:
        return os.fspath(module_list[selectors[0]])
    if len(selectors) > 1:
        raise ModuleResolutionError(text, "ambiguous", selectors)
    raise ModuleResolutionError(text, "missing")


def resolve_module_values(values) -> list[str]:
    if values is None:
        return []
    if isinstance(values, (str, os.PathLike)):
        values = [values]
    resolved = [resolve_module_value(value) for value in values]
    return sorted(dict.fromkeys(resolved), key=_normalize_module_path)


def resolve_generation_module_values(values) -> list[str]:
    """Resolve only API-safe selectors or unique basenames for one generation request."""
    ensure_module_registry()
    for value in values:
        text = str(value or "")
        if "/" in text or "\\" in text:
            raise ModuleResolutionError(value, "path")
    return resolve_module_values(values)


def _register_unresolved_module_choice(value: object, reason: str, choices: dict[str, str]) -> str:
    text = str(value or "")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    token = f"{_UNRESOLVED_MODULE_PREFIX}{digest}"
    basename = portable_module_basename(text) or "module"
    label = f"{basename} ({'ambiguous' if reason == 'ambiguous' else 'missing'}; reselect)"
    choices[token] = label
    return token


def module_values_to_ui_selectors(values) -> list[str]:
    if values is None:
        return []
    if isinstance(values, (str, os.PathLike)):
        values = [values]

    selectors = []
    for value in values:
        try:
            resolved = resolve_module_value(value)
        except ModuleResolutionError as error:
            selectors.append(_register_unresolved_module_choice(value, error.reason, _unresolved_module_choices))
        else:
            selectors.append(_module_path_to_selector[_normalize_module_path(resolved)])
    return selectors


def _checkpoint_module_id(normalized: str) -> str:
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


def checkpoint_module_snapshot(saved_values=()) -> tuple[dict[str, tuple[str, str]], list[str], dict[str, str]]:
    """Capture the editor's ID-to-(label, path) map, saved IDs and unavailable labels together."""
    ensure_module_registry()
    selected = []
    missing = {}
    with _module_registry_lock:
        # Only persisted metadata can contain paths or legacy labels. Live selections are already IDs.
        for value in saved_values:
            if value == "Built in":
                selected.append(value)
                continue
            try:
                path = resolve_module_value(value)
            except ModuleResolutionError as error:
                selected.append(_register_unresolved_module_choice(value, error.reason, missing))
            else:
                selected.append(_checkpoint_module_id(os.path.normcase(path)))
        entries = [(key, label, os.fspath(module_list[label])) for key, label in _module_path_to_selector.items()]

    # Names and root order may change on refresh. Hash the existing normalized paths outside the lock.
    modules = {_checkpoint_module_id(key): (label, path) for key, label, path in entries}
    if len(modules) != len(entries):
        raise RuntimeError("Duplicate checkpoint module ID")
    return modules, selected, missing


def _header_module_id(path: str) -> str:
    return "module:" + _checkpoint_module_id(os.path.normcase(path))


def _header_module_labels() -> dict[str, str]:
    # Build once per scan, only if the header is used. Live labels can change.
    if not _header_labels and module_list:
        labels = {_header_module_id(path): label for label, path in module_list.items()}
        if len(labels) != len(module_list):
            raise RuntimeError("Duplicate header module ID")
        _header_labels.update(labels)
    return _header_labels


def header_module_selection(values) -> dict:
    with _module_registry_lock:
        labels = module_values_to_ui_selectors(values)
        ids = {label: key for key, label in _header_module_labels().items()}
        choices = [(label, ids[label]) if isinstance(label, str) else label for label in module_dropdown_choices()]
        return {"value": [ids.get(label, label) for label in labels], "choices": choices}


def module_dropdown_choices() -> list[str | tuple[str, str]]:
    choices: list[str | tuple[str, str]] = sorted(module_list, key=str.casefold)
    choices.extend(
        (label, token)
        for token, label in sorted(_unresolved_module_choices.items(), key=lambda item: item[1].casefold())
    )
    return choices


class HeaderModuleDropdown(gr.Dropdown):
    is_template = True

    @wraps(gr.Dropdown.__init__)
    def __init__(self, choices=None, **kwargs):
        # Gradio rebuilds the session component even for a late initial response.
        if kwargs.get("render") is False and not kwargs.get("allow_custom_value"):
            choices = header_module_selection([])["choices"]
        super().__init__(choices=choices, **kwargs)

    def preprocess(self, payload):
        if self.allow_custom_value:
            return super().preprocess(payload)

        # Another session may have refreshed the registry since this one rendered.
        with _module_registry_lock:
            labels = _header_module_labels()
            if isinstance(payload, list) and all(
                isinstance(value, str) and (value in labels or value in _unresolved_module_choices)
                for value in payload
            ):
                return payload
        raise gr.Error("VAE / Text Encoder の一覧を更新し、選び直してください。")


def module_infotext_reference(value: object) -> str:
    try:
        path = resolve_module_value(value)
    except ModuleResolutionError:
        return os.path.splitext(portable_module_basename(value))[0]
    selector = _module_path_to_selector[_normalize_module_path(path)]
    return _module_selector_to_infotext[selector]


def module_kind(value: object) -> str | None:
    try:
        path = resolve_module_value(value)
    except ModuleResolutionError:
        return None
    selector = _module_path_to_selector[_normalize_module_path(path)]
    return _module_selector_to_kind.get(selector)


def module_selector_from_infotext(value: object) -> str | None:
    text = str(value or "")
    if text in module_list:
        return text
    selectors = _module_infotext_to_selectors.get(text.casefold(), ())
    return selectors[0] if len(selectors) == 1 else None


def _module_option_names() -> list[str]:
    return ["forge_additional_modules", *(f"forge_additional_modules_{preset}" for preset in PresetArch.choices())]


def _resolve_current_preset_legacy_modules(option_name: str, values: list) -> list[str] | None:
    current_preset_option = f"forge_additional_modules_{shared.opts.forge_preset}"
    if option_name != current_preset_option:
        return None

    try:
        active_modules = resolve_module_values(
            shared.opts.data.get("forge_additional_modules", [])
        )
    except ModuleResolutionError:
        return None
    if len(active_modules) != len(values):
        return None

    active_by_basename: dict[str, list[str]] = defaultdict(list)
    for path in active_modules:
        active_by_basename[portable_module_basename(path).casefold()].append(path)

    resolved = []
    for value in values:
        matches = active_by_basename.get(portable_module_basename(value).casefold(), [])
        if len(matches) != 1:
            return None
        resolved.append(matches.pop())

    if any(active_by_basename.values()):
        return None
    return sorted(resolved, key=_normalize_module_path)


def _migrate_legacy_module_options_once() -> None:
    global _legacy_module_migration_complete
    if _legacy_module_migration_complete:
        return
    _legacy_module_migration_complete = True
    if getattr(shared.cmd_opts, "freeze_settings", False):
        return

    changed: dict[str, list[str]] = {}
    originals: dict[str, list[str]] = {}
    for option_name in _module_option_names():
        values = shared.opts.data.get(option_name)
        if not isinstance(values, list) or not values:
            continue
        try:
            resolved = resolve_module_values(values)
        except ModuleResolutionError as error:
            resolved = _resolve_current_preset_legacy_modules(option_name, values)
            if resolved is None:
                logger.warning("Skipping additional-module migration for %s: %s", option_name, error)
                continue
            logger.info(
                "Migrating legacy additional modules for the active %s preset from its exact current selection",
                shared.opts.forge_preset,
            )
        if resolved != values:
            originals[option_name] = values
            changed[option_name] = resolved

    if not changed:
        return
    for option_name, values in changed.items():
        shared.opts.set(option_name, values, run_callbacks=False)
    try:
        shared.opts.save(shared.config_filename)
    except Exception:
        for option_name, values in originals.items():
            shared.opts.data[option_name] = values
        logger.exception("Could not save the additional-module identity migration; continuing with the original settings")


def initialize_module_options() -> None:
    """Apply saved UI settings only after the module registry is ready."""
    _migrate_legacy_module_options_once()
    for option_name in _module_option_names():
        module_values_to_ui_selectors(shared.opts.data.get(option_name, []))


def preset_checkpoint_selection(preset: str, *, warn: bool = False) -> dict:
    """Resolve saved aliases to dropdown values; only recover to a known preset default."""
    remembered = local_assets.selection("forge").get("checkpoints", {})
    saved = remembered.get(preset) or (
        shared.opts.sd_model_checkpoint
        if preset == shared.opts.forge_preset
        else getattr(shared.opts, f"forge_checkpoint_{preset}", None) or shared.opts.sd_model_checkpoint
    )
    info = sd_models.get_closet_checkpoint_match(saved)
    if info is None and preset not in remembered:
        default = next((value for arch, value in DEFAULT_CHECKPOINTS.items() if arch.name == preset), None)
        info = sd_models.get_closet_checkpoint_match(default)
        if info is not None and warn:
            gr.Warning(f"Saved checkpoint is unavailable: {saved}. Using {info.name} for {preset}.")
    if info is not None:
        value = info.filename
    else:
        # Keep the missing selection readable and let the validated loader report it.
        # An unrelated installed model must never be substituted for a saved preset.
        value = saved or None
    return {"choices": sd_models.checkpoint_choices(value or ""), "value": value}


_refresh_callbacks = []
# A restore must observe the last completed module selection.
MODULE_SELECTION_QUEUE = {"queue": True, "concurrency_id": "forge-module-selection", "concurrency_limit": 1}


def _keep_checkpoint_hash(info, title, tile):
    # A display label may fall back to a bare filename when two titles collide.
    if title in (info.hash, info.sha256) or title.endswith(f" [{info.hash}]"):
        return True
    suffix = f" [{info.shorthash}]"
    return info.shorthash and (title == info.shorthash or title.endswith(suffix)) and not tile.endswith(suffix)


def checkpoint_from_infotext(title, default):
    if not title or title == default:
        return title
    info = sd_models.get_closet_checkpoint_match(title, from_infotext=True)
    if info is None:
        # Returning Python None would leave the previous checkpoint selected.
        return default
    short = shared.opts.sd_checkpoint_dropdown_use_short
    value = info.tile(short)
    keep_hash = _keep_checkpoint_hash(info, title, value)
    if keep_hash:
        value = title
    if info.shorthash or keep_hash:
        # Keep the verified request available to the dropdown and the API.
        choices = [default, *sd_models.checkpoint_tiles(short)]
        if value not in choices:
            choices.append(value)
        return gr.update(value=value, choices=choices)
    return value


def _checkpoint_for_selection(current):
    info = sd_models.get_closet_checkpoint_match(current)
    if info is not None and info.name == current:
        return info
    return sd_models.get_closet_checkpoint_match(current, from_infotext=True)


def saved_checkpoint_value(current):
    """Restore a dropdown label, never a coincidental hash or flattened API alias."""
    return _saved_checkpoint_value(current, _checkpoint_for_selection(current))


def _saved_checkpoint_value(current, info):
    if info is not None and (
        current in (info.name, info.filename, info.name_for_extra, info.short_title)
        or (info.shorthash and os.path.basename(current) == os.path.basename(info.title))
    ):
        return info.tile(shared.opts.sd_checkpoint_dropdown_use_short)
    return current


def refresh_checkpoint_selection(current, choices):
    if current in choices:
        return gr.update(choices=choices, value=current)
    info = _checkpoint_for_selection(current)
    if info is not None and _keep_checkpoint_hash(info, current, info.tile(shared.opts.sd_checkpoint_dropdown_use_short)):
        return gr.update(choices=[*choices, current], value=current)
    value = _saved_checkpoint_value(current, info)
    return gr.update(choices=choices, value=value if value in choices else choices[0])


def on_refresh_checkpoint(callback, inputs=None, outputs=None):
    _refresh_callbacks.append((callback, inputs, outputs))


def capture_callbacks():
    _refresh_callbacks.clear()


def make_checkpoint_manager_ui():
    global ui_forge_preset, ui_checkpoint, ui_vae, ui_forge_unet_dtype, _event_refresh

    model_catalog.prepare_directories()

    if not sd_models.checkpoints_list:
        sd_models.list_models()
    if sd_models.checkpoints_list and shared.opts.sd_model_checkpoint in [None, "None", "none", ""]:
        shared.opts.set("sd_model_checkpoint", next(iter(sd_models.checkpoints_list.values())).name)

    ensure_module_registry()
    initialize_module_options()
    disabled = getattr(shared.cmd_opts, "disable_preset", [])
    sort = getattr(shared.cmd_opts, "sort_preset", False)
    choices = PresetArch.choices(disabled, sort) if disabled or sort else PresetArch.choices()
    if not choices:
        raise ValueError("--disable-preset must leave at least one preset enabled")
    if shared.opts.forge_preset not in choices:
        shared.opts.set("forge_preset", choices[0])
    current_preset = shared.opts.forge_preset
    checkpoint_selection = preset_checkpoint_selection(current_preset)
    module_selection = header_module_selection(
        getattr(
            shared.opts,
            f"forge_additional_modules_{current_preset}",
            shared.opts.forge_additional_modules,
        )
    )

    ui_forge_preset = gr.Dropdown(label="UI Preset", value=shared.opts.forge_preset, choices=choices, elem_id="forge_ui_preset")

    with gr.Row(elem_id="forge_checkpoint_selector"):
        ui_checkpoint = model_catalog.configure_component(gr.Dropdown(label="チェックポイント", **checkpoint_selection, allow_custom_value=True, elem_id="setting_sd_model_checkpoint", elem_classes=["model_selection"], scale=4))
        refresh_button = gr.Button("一覧を更新", elem_id="forge_refresh_checkpoint", scale=0, min_width=105)
    with gr.Accordion("モデル詳細", open=False, elem_id="forge_model_details"):
        local_input = not shared.cmd_opts.webui_is_non_local
        ui_vae = HeaderModuleDropdown(
            label="VAE / Text Encoder" + (" · フルパスも入力可" if local_input else ""),
            **module_selection, multiselect=True, allow_custom_value=local_input,
            elem_id="setting_sd_modules", elem_classes=["model_selection"],
        )

    def refresh_model_list(**loading_options):
        refresh_models()
        refresh_model_loading_parameters(**loading_options)
        current_preset = shared.opts.forge_preset
        module_selection = header_module_selection(
            getattr(
                shared.opts,
                f"forge_additional_modules_{current_preset}",
                shared.opts.forge_additional_modules,
            )
        )
        return [
            gr.update(**preset_checkpoint_selection(current_preset)),
            gr.update(**module_selection),
        ]

    _event_refresh = refresh_button.click(fn=refresh_model_list, outputs=[ui_checkpoint, ui_vae], **MODULE_SELECTION_QUEUE)
    Context.root_block.load(
        fn=lambda: refresh_model_list(page_load=True), outputs=[ui_checkpoint, ui_vae], queue=False, show_progress="hidden"
    )

    value = checkpoint_selection["value"]
    if value is not None:
        if sd_models.get_closet_checkpoint_match(value) is not None:
            checkpoint_change(value, current_preset, save=False, refresh=False)
        else:
            shared.opts.set("sd_model_checkpoint", value)

    ui_forge_unet_dtype = gr.Dropdown(label="Diffusion in Low Bits", value=None, choices=list(forge_unet_storage_dtype_options.keys()), elem_id="forge_ui_dtype")

    ui_checkpoint.input(checkpoint_from_input, inputs=[ui_checkpoint, ui_forge_preset], queue=False, show_progress=False)
    ui_vae.input(
        modules_from_input, inputs=[ui_vae, ui_forge_preset], outputs=ui_vae,
        trigger_mode="always_last", show_progress=False, api_visibility="private", **MODULE_SELECTION_QUEUE,
    )
    ui_forge_unet_dtype.input(dtype_change, inputs=[ui_forge_unet_dtype, ui_forge_preset], queue=False, show_progress=False)


def refresh_module_registry() -> None:
    _rebuild_module_registry(_ordered_module_roots())
    initialize_module_options()


def refresh_module_choices() -> list[str | tuple[str, str]]:
    refresh_module_registry()
    return module_dropdown_choices()


def refresh_models() -> None:
    shared_items.refresh_checkpoints()
    refresh_module_registry()


def model_loading_parameters(checkpoint_info, additional_modules=None):
    dtype, online_lora = forge_unet_storage_dtype_options.get(shared.opts.forge_unet_storage_dtype, (None, False))
    modules = shared.opts.forge_additional_modules if additional_modules is None else additional_modules
    return dict(
        checkpoint_info=checkpoint_info, additional_modules=list(modules), unet_storage_dtype=dtype,
        online_lora=online_lora or checkpoint_info.filename.lower().endswith(".gguf"),
    )


def _reusable_model_hash(model_data, parameters) -> str | None:
    loaded = model_data.forge_hash
    if processing.need_global_unload or not loaded or model_data.forge_loading or model_data.last_load_error:
        return None
    if processing.pending_prompt_hash not in (None, loaded):
        return None

    previous = model_data.forge_loading_parameters.copy()
    if "file_identity" in previous:
        if not previous["file_identity"] or loaded != str(previous):
            return None
        del previous["file_identity"]
    elif not processing.pending_prompt_hash:
        # Only a preceding page load can establish a match without file versions.
        return None

    if getattr(previous.get("checkpoint_info"), "filename", None) != parameters["checkpoint_info"].filename:
        return None
    previous["checkpoint_info"] = parameters["checkpoint_info"]
    return loaded if previous == parameters else None


def refresh_model_loading_parameters(*, refresh: bool = True, page_load: bool = False):
    if not refresh:
        return

    from modules.sd_models import model_data, select_checkpoint

    try:
        checkpoint_info = select_checkpoint()
    except FileNotFoundError as exc:
        model_data.forge_loading_parameters = {}
        model_data.forge_hash = ""
        model_data.last_load_error = f"{type(exc).__name__}: {exc}"
        logger.warning(str(exc))
        return
    if checkpoint_info is None:
        model_data.forge_loading_parameters = {}
        model_data.forge_hash = ""
        logger.critical('You do not have any model... Please download models to "models/Stable-diffusion"')
        return

    parameters = model_loading_parameters(checkpoint_info)
    with processing.model_cache_lock:
        reuse_hash = _reusable_model_hash(model_data, parameters) if page_load else None
        # Always publish the new selection. forge_model_reload will check the files again.
        model_data.forge_loading_parameters = parameters
        processing.pending_prompt_hash = reuse_hash
        if not reuse_hash:
            processing.need_global_unload = True

    ckpt: str = checkpoint_info.filename
    if not reuse_hash:
        modules: list[str] = [os.path.basename(x) for x in parameters["additional_modules"]]
        dtype = str(parameters["unet_storage_dtype"] or [torch.float16, torch.bfloat16])
        logger.info("Model Selected:")
        print_json(data=dict(checkpoint=os.path.basename(ckpt), modules=modules, dtype=dtype))

    lora_fp16 = parameters["online_lora"]
    if ckpt.lower().endswith(".gguf") and not forge_unet_storage_dtype_options.get(shared.opts.forge_unet_storage_dtype, (None, False))[1]:
        logger.warning("GGUF requires fp16 LoRA ; overriding option")

    if not reuse_hash:
        logger.info(f"Patch LoRAs on-the-fly: {lora_fp16}")
    if not ckpt.lower().endswith(".gguf") and lora_fp16:
        logger.warning("on-the-fly WILL be slower ; enable only if you know what you are doing")


def checkpoint_from_input(ckpt_name: str, preset: str):
    """An explicit selection in the model picker may add an external file."""
    candidate = ckpt_name.strip().strip('"') if isinstance(ckpt_name, str) else ckpt_name
    if isinstance(candidate, str) and os.path.isabs(candidate):
        ckpt_name = candidate
        if sd_models.get_closet_checkpoint_match(candidate) is None:
            ckpt_name = str(local_assets.local_path(candidate, suffixes=(".ckpt", ".safetensors", ".gguf")))
            if sd_models.get_closet_checkpoint_match(ckpt_name) is None:
                sd_models.CheckpointInfo(ckpt_name).register()
    checkpoint_change(ckpt_name, preset)


def checkpoint_change(ckpt_name: str, preset: str, save=True, refresh=True) -> bool:
    """Accept registered aliases and save the preset even if the active file is unchanged."""
    new_ckpt_info = sd_models.get_closet_checkpoint_match(ckpt_name)
    if new_ckpt_info is None:
        raise ValueError(f"The selected checkpoint is not available: {ckpt_name}")
    remember = os.path.isabs(ckpt_name)
    # A relative registration can also be another checkpoint's root-relative alias.
    ckpt_name = os.path.abspath(new_ckpt_info.filename)
    current_name = getattr(shared.opts, "sd_model_checkpoint", "")
    current_ckpt_info = sd_models.get_closet_checkpoint_match(current_name)
    active_changed = current_ckpt_info is None or os.path.abspath(current_ckpt_info.filename) != ckpt_name
    path_changed = current_name != ckpt_name
    preset_name = f"forge_checkpoint_{preset}" if preset is not None else None
    preset_changed = preset_name is not None and ckpt_name != getattr(shared.opts, preset_name, None)
    if save:
        selected_preset = preset or shared.opts.forge_preset

        def update_checkpoint(saved):
            saved.setdefault("checkpoints", {})[selected_preset] = ckpt_name
            return saved

        local_assets.update_selection(
            "forge", update_checkpoint, remember_category="forge_checkpoint", remember_paths=(ckpt_name,) if remember else ()
        )
    # A retired hash title may still identify this file, but cannot be loaded by exact lookup.
    if path_changed:
        shared.opts.set("sd_model_checkpoint", ckpt_name)
    if preset_changed:
        shared.opts.set(preset_name, ckpt_name)

    if save and (path_changed or preset_changed):
        shared.opts.save(shared.config_filename)
    if active_changed or not preset_changed:
        refresh_model_loading_parameters(refresh=refresh)
    return active_changed or preset_changed


def _loading_module_path(value: str, additions: dict[str, str] | None) -> str:
    if value.startswith("module:"):
        label = _header_module_labels().get(value)
        if label is None:
            raise ModuleResolutionError(value, "missing")
        return os.fspath(module_list[label])
    if "/" not in value and "\\" not in value:
        return resolve_module_value(value)

    selector = _module_path_to_selector.get(os.path.normcase(value))
    if selector is None:
        if shared.cmd_opts.webui_is_non_local or not Path(value).is_absolute() or "://" in value:
            raise ModuleResolutionError(value, "path")
        try:
            target = Path(value).resolve(strict=True)
        except (OSError, ValueError, RuntimeError) as error:
            raise ModuleResolutionError(value, "missing") from error
        key = os.path.normcase(target)
        selector = _module_path_to_selector.get(key)
        if selector is None:
            if additions is None or target.suffix.lower() not in (".safetensors", ".gguf") or not target.is_file():
                raise ModuleResolutionError(value, "missing")
            return additions.setdefault(key, str(target))
    return os.fspath(module_list[selector])


def resolve_loading_modules(module_values: list, *, additions: dict[str, str] | None = None) -> list[str]:
    """Resolve the current selectors before a new file can change their labels."""
    if not module_values:
        return []
    ensure_module_registry()
    values = dict.fromkeys(str(raw or "").strip().strip('"') for raw in module_values)
    with _module_registry_lock:
        paths = {_loading_module_path(value, additions) for value in values}
    return sorted(paths, key=os.path.normcase)


def modules_from_input(module_values: list, preset: str):
    """Only a local model selector may register new files."""
    ensure_module_registry()
    with _module_scan_lock:
        additions = {}
        modules = resolve_loading_modules(module_values, additions=additions)
        _apply_loading_modules(modules, preset, additions=additions.values())
        ids = [_header_module_id(path) for path in modules]
        if all(value.startswith("module:") for value in module_values or ()):
            return gr.update(value=ids)
        # A superseded response may have registered a path without updating the browser.
        return gr.update(**header_module_selection(modules))


def modules_change(module_values: list, preset: str, save=True, refresh=True) -> bool:
    """Apply registered modules without importing files."""
    return _apply_loading_modules(resolve_loading_modules(module_values), preset, save=save, refresh=refresh)


def _module_setting_changes(modules, preset, *, additions=()):
    names = ["forge_additional_modules"]
    if preset is not None:
        names.append(f"forge_additional_modules_{preset}")
    changed = [name for name in names if modules != getattr(shared.opts, name, [])]
    if not changed and not additions:
        return []
    frozen = {key.strip() for key in (shared.cmd_opts.freeze_specific_settings or "").split(",")}
    if shared.cmd_opts.freeze_settings or frozen.intersection(changed):
        raise ValueError("Additional module settings are frozen")
    return changed


def _apply_loading_modules(modules, preset, *, save=True, refresh=True, additions=()) -> bool:
    changed = _module_setting_changes(modules, preset, additions=additions)
    if not changed and not additions:
        return False
    if additions:
        _scan_module_registry(_ordered_module_roots(), MODULE_FILE_EXTENSIONS, additions, modules)
    for name in changed:
        shared.opts.set(name, modules)
    if save:
        shared.opts.save(shared.config_filename)
    if "forge_additional_modules" in changed:
        refresh_model_loading_parameters(refresh=refresh)
    return True


def dtype_change(dtype: str, preset: str, save=True, refresh=True) -> bool:
    shared.opts.set("forge_unet_storage_dtype", dtype)
    if preset is not None:
        shared.opts.set(f"forge_unet_storage_dtype_{preset}", dtype)

    if save:
        shared.opts.save(shared.config_filename)
    refresh_model_loading_parameters(refresh=refresh)
    return True


def get_a1111_ui_component(tab: str, label: str) -> gr.components.Component:
    fields = infotext_utils.paste_fields[tab]["fields"]
    for f in fields:
        if f.label == label or f.api == label:
            return f.component


def forge_main_entry():
    event = _event_refresh
    for callback, inputs, outputs in _refresh_callbacks:
        event = event.then(fn=callback, inputs=inputs, outputs=outputs, queue=False, show_progress='hidden')

    ui_txt2img_steps = get_a1111_ui_component("txt2img", "Steps")
    ui_txt2img_hr_steps = get_a1111_ui_component("txt2img", "Hires steps")
    ui_img2img_steps = get_a1111_ui_component("img2img", "Steps")

    ui_txt2img_sampler = get_a1111_ui_component("txt2img", "sampler_name")
    ui_img2img_sampler = get_a1111_ui_component("img2img", "sampler_name")
    ui_txt2img_scheduler = get_a1111_ui_component("txt2img", "scheduler")
    ui_img2img_scheduler = get_a1111_ui_component("img2img", "scheduler")

    ui_txt2img_width = get_a1111_ui_component("txt2img", "Size-1")
    ui_img2img_width = get_a1111_ui_component("img2img", "Size-1")
    ui_txt2img_height = get_a1111_ui_component("txt2img", "Size-2")
    ui_img2img_height = get_a1111_ui_component("img2img", "Size-2")

    ui_txt2img_cfg = get_a1111_ui_component("txt2img", "CFG scale")
    ui_txt2img_hr_cfg = get_a1111_ui_component("txt2img", "Hires CFG Scale")
    ui_img2img_cfg = get_a1111_ui_component("img2img", "CFG scale")

    ui_txt2img_distilled_cfg = get_a1111_ui_component("txt2img", "Distilled CFG Scale")
    ui_txt2img_hr_distilled_cfg = get_a1111_ui_component("txt2img", "Hires Distilled CFG Scale")
    ui_img2img_distilled_cfg = get_a1111_ui_component("img2img", "Distilled CFG Scale")

    ui_txt2img_hr_denoise = get_a1111_ui_component("txt2img", "Denoising strength")
    ui_img2img_denoise = get_a1111_ui_component("img2img", "Denoising strength")

    ui_txt2img_batch_size = get_a1111_ui_component("txt2img", "Batch size")
    ui_img2img_batch_size = get_a1111_ui_component("img2img", "Batch size")

    output_targets = [
        ui_checkpoint,
        ui_vae,
        ui_forge_unet_dtype,
        ui_txt2img_steps,
        ui_txt2img_hr_steps,
        ui_img2img_steps,
        ui_txt2img_sampler,
        ui_img2img_sampler,
        ui_txt2img_scheduler,
        ui_img2img_scheduler,
        ui_txt2img_width,
        ui_img2img_width,
        ui_txt2img_height,
        ui_img2img_height,
        ui_txt2img_cfg,
        ui_txt2img_hr_cfg,
        ui_img2img_cfg,
        ui_txt2img_distilled_cfg,
        ui_txt2img_hr_distilled_cfg,
        ui_img2img_distilled_cfg,
        ui_txt2img_hr_denoise,
        ui_img2img_denoise,
        ui_txt2img_batch_size,
        ui_img2img_batch_size,
    ]

    def apply_preset(preset: str):
        # The browser may already show the next preset when these updates arrive.
        updates = on_preset_change(preset)
        if len(updates) != len(output_targets):
            raise ValueError("Incomplete UI preset")
        checkpoint, modules, dtype = (update.get("value") for update in updates[:3])
        if not isinstance(checkpoint, str) or not isinstance(modules, list) or dtype not in forge_unet_storage_dtype_options:
            raise ValueError("Invalid checkpoint, additional modules or diffusion dtype in UI preset")
        _load_presets(checkpoint, ui_vae.preprocess(modules), dtype, preset)
        return updates

    preset_load = ui_forge_preset.input(
        apply_preset,
        inputs=[ui_forge_preset],
        outputs=output_targets,
        trigger_mode="multiple",
        show_progress=False,
        **MODULE_SELECTION_QUEUE,
    )
    recovery = preset_load.failure(
        fn=recover_preset_ui,
        outputs=[ui_forge_preset, *output_targets],
        show_progress=False,
        **MODULE_SELECTION_QUEUE,
    )
    # Extensions can register listeners with identical targets, inputs and outputs.
    Context.root_block.forge_restore_ids = [_event_refresh["id"], preset_load["id"], recovery["id"]]
    for event in (preset_load, recovery):
        event.success(js="clickLoraRefresh", fn=None, queue=False, show_progress=False)
    Context.root_block.load(on_preset_change, inputs=[ui_forge_preset], outputs=output_targets, queue=False, show_progress=False)

    refresh_model_loading_parameters()


def _load_presets(ui_checkpoint: str, ui_vae: list[str], ui_forge_unet_dtype: str, ui_forge_preset: str):
    if ui_vae:
        ensure_module_registry()
    with _module_scan_lock:
        resolved_modules = resolve_loading_modules(ui_vae)
        checkpoint = sd_models.get_closet_checkpoint_match(ui_checkpoint)
        if checkpoint is None:
            raise ValueError("The selected checkpoint is not available; refresh the model list and reselect it")

        _module_setting_changes(resolved_modules, ui_forge_preset)
        filename = os.path.abspath(checkpoint.filename)
        # Callbacks can modify a module list in place. Keep both snapshots independent.
        modules = resolved_modules.copy()
        expected = {
            "forge_preset": ui_forge_preset,
            "sd_model_checkpoint": filename,
            f"forge_checkpoint_{ui_forge_preset}": filename,
            "forge_unet_storage_dtype": ui_forge_unet_dtype,
            f"forge_unet_storage_dtype_{ui_forge_preset}": ui_forge_unet_dtype,
            "forge_additional_modules": modules,
            f"forge_additional_modules_{ui_forge_preset}": modules,
        }
        missing = object()
        previous = {}
        for key in expected:
            value = shared.opts.data.get(key, missing)
            previous[key] = value.copy() if isinstance(value, list) else value
        try:
            shared.opts.set("forge_preset", ui_forge_preset)
            dtype_change(ui_forge_unet_dtype, ui_forge_preset, save=False, refresh=False)
            _apply_loading_modules(resolved_modules, ui_forge_preset, save=False, refresh=False)
            checkpoint_change(ui_checkpoint, ui_forge_preset, save=False, refresh=False)
            # Options.set returns False both for unchanged values and for rejected changes.
            for key, value in expected.items():
                current = shared.opts.data[key] if key in shared.opts.data else shared.opts.get_default(key)
                if current != value:
                    raise ValueError(f"Could not apply preset setting: {key}")
            shared.opts.save(shared.config_filename)
        except Exception:
            for key, value in previous.items():
                if value is missing:
                    shared.opts.data.pop(key, None)
                else:
                    shared.opts.data[key] = value
            raise
    refresh_model_loading_parameters()


def recover_preset_ui():
    """Restore the last committed preset after a failed preset load."""
    preset = shared.opts.forge_preset
    return [gr.update(value=preset), *on_preset_change(preset)]


def on_preset_change(preset: str):
    if not preset:
        raise ValueError("Select a UI preset")

    if use_shift(preset):
        d_args = {"visible": getattr(shared.opts, f"{preset}_show_shift", True), "label": "Shift"}
    else:
        d_args = {"visible": False}

    batch_args_t2i = {"minimum": 1, "maximum": 8, "step": 1, "label": "Batch Size", "value": getattr(shared.opts, f"{preset}_t2i_batch_size", 1)}

    batch_args_i2i = batch_args_t2i.copy()
    batch_args_i2i["value"] = getattr(shared.opts, f"{preset}_i2i_batch_size", 1)

    return [
        # ui_checkpoint, ui_vae, ui_forge_unet_dtype
        gr.update(**preset_checkpoint_selection(preset, warn=True)),
        gr.update(**header_module_selection(getattr(shared.opts, f"forge_additional_modules_{preset}", []))),
        gr.update(value=getattr(shared.opts, f"forge_unet_storage_dtype_{preset}", "Automatic")),
        # ui_txt2img_steps, ui_txt2img_hr_steps, ui_img2img_steps
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_t2i_step", 20)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_t2i_hr_step", 20)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_i2i_step", 20)) > 0 else gr.skip(),
        # ui_txt2img_sampler, ui_img2img_sampler, ui_txt2img_scheduler, ui_img2img_scheduler
        gr.update(value=getattr(shared.opts, f"{preset}_t2i_sampler", "Euler")),
        gr.update(value=getattr(shared.opts, f"{preset}_i2i_sampler", "Euler")),
        gr.update(value=getattr(shared.opts, f"{preset}_t2i_scheduler", "Simple")),
        gr.update(value=getattr(shared.opts, f"{preset}_i2i_scheduler", "Simple")),
        # ui_txt2img_width, ui_img2img_width, ui_txt2img_height, ui_img2img_height
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_t2i_width", 1024)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_i2i_width", 1024)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_t2i_height", 1024)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_i2i_height", 1024)) > 0 else gr.skip(),
        # ui_txt2img_cfg, ui_txt2img_hr_cfg, ui_img2img_cfg
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_t2i_cfg", 1.0)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_t2i_hr_cfg", 1.0)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_i2i_cfg", 1.0)) > 0 else gr.skip(),
        # ui_txt2img_distilled_cfg, ui_img2img_distilled_cfg, ui_txt2img_hr_distilled_cfg
        gr.update(value=getattr(shared.opts, f"{preset}_t2i_dcfg", 3.0), **d_args),
        gr.update(value=getattr(shared.opts, f"{preset}_t2i_hr_dcfg", 3.0), **d_args),
        gr.update(value=getattr(shared.opts, f"{preset}_i2i_dcfg", 3.0), **d_args),
        # ui_txt2img_hr_denoise, ui_img2img_denoise
        gr.update(
            value=getattr(shared.opts, f"{preset}_t2i_hr_denoise", 0.60),
            step=0.01 if preset == PresetArch.krea.name else 0.05,
        ),
        gr.update(value=getattr(shared.opts, f"{preset}_i2i_denoise", 0.60)),
        # ui_txt2img_batch_size, ui_img2img_batch_size
        gr.update(**batch_args_t2i),
        gr.update(**batch_args_i2i),
    ]
