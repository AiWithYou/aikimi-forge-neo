"""CPU-only Clef bundle discovery and identities for explicit checkpoint selection."""

from __future__ import annotations

import json
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path

from modules_forge import local_assets
from modules_forge.model_catalog import checkpoint_roots, choice_labels, discover_files

from .bundle import SUPPORT_FILES, bundle_directory, read_bundle
from .core import PROFILES, RUNTIME, ClefError, canonical_hash, read_source

OFFICIAL = ("flash-int8", "clef-24gb", "flash-bf16", "clef-bf16")
OFFICIAL_LABELS = {
    "flash-int8": "公式 · Clef Flash · INT8",
    "clef-24gb": "公式 · Clef · NF4",
    "flash-bf16": "公式 · Clef Flash · BF16",
    "clef-bf16": "公式 · Clef · BF16",
}
DEFAULT_CHECKPOINT = "official:flash-int8"
_COMPATIBILITY: ContextVar[dict[tuple[str, str], list[str]] | None] = ContextVar("clef_compatibility", default=None)
_MANIFEST: ContextVar[dict | None] = ContextVar("clef_manifest", default=None)


@contextmanager
def manifest_scope():
    """Share successful manifest checks only during one job's start or resume."""
    cache = _MANIFEST.get()
    token = _MANIFEST.set(cache if cache is not None else {})
    try:
        yield
    finally:
        _MANIFEST.reset(token)


def checkpoint_manifest(root, profile, checkpoint="", *, verify_hashes=False, verify_code=True):
    normalized = str(checkpoint or "official:" + profile).strip()
    local = None
    if not normalized.startswith("official:"):
        try:
            local = local_assets.local_path(normalized, directory=True)
        except ValueError as exc:
            raise ClefError(str(exc)) from exc

    cache = _MANIFEST.get()
    if cache is not None:
        resolved = str(local) if local is not None else normalized
        key = (str(Path(root).resolve()), profile, resolved, bool(verify_hashes), bool(verify_code))
        if key in cache:
            directory, manifest = cache[key]
            return directory, deepcopy(manifest)

    if local is not None:
        from .custom_source import custom_manifest

        directory, manifest = custom_manifest(local, profile)
    else:
        directory, manifest = _official_manifest(
            root, profile, normalized.removeprefix("official:"), verify_hashes=verify_hashes, verify_code=verify_code
        )
    if cache is not None:
        cache[key] = directory, deepcopy(manifest)
    return directory, manifest


def _official_manifest(root, profile, selected, *, verify_hashes, verify_code):
    settings = PROFILES[profile]
    if selected not in PROFILES:
        raise ClefError("チェックポイントを選んでください。")
    selected_settings = PROFILES[selected]
    if any(settings[key] != selected_settings[key] for key in ("model", "precision")):
        raise ClefError("選択したチェックポイントと実行設定の版・精度が一致しません。")
    directory = bundle_directory(root, selected)
    if directory is None:
        directory = Path(root) / "source" / selected_settings["model"]
    reader = read_source if settings["precision"] == "bf16" else read_bundle
    argument = settings["model"] if settings["precision"] == "bf16" else profile
    try:
        directory, manifest = reader(
            directory.resolve(), argument, verify_hashes=verify_hashes, verify_code=verify_code
        )
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if config.get("model_type") != "qwen3_5" or config.get("architectures") not in (
            ["Qwen3_5Model"],
            ["Qwen3_5ForConditionalGeneration"],
        ):
            raise ClefError("対応する Clef モデル一式の architecture が一致しません。")
        if settings["precision"] == "bf16":
            names = {item["path"] for item in manifest["files"]}
            if not {*SUPPORT_FILES, "config.json", "model.safetensors.index.json"} <= names:
                raise ClefError("Clef BF16 モデル一式の構成が不足しています。")
            index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            if (
                not isinstance(index, dict)
                or "lm_head.weight" not in index
                or not any(name.endswith("language_model.embed_tokens.weight") for name in index)
                or not set(index.values()) <= names
            ):
                raise ClefError("Clef BF16 の語彙・本体の構成が一致しません。")
        return directory, {**manifest, "source": "official"}
    except ClefError:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ClefError("対応する Clef モデル一式の manifest・構成を確認してください。") from exc


@contextmanager
def compatibility_scope():
    """Share compatibility results across nested calls in one UI load or refresh."""
    cache = _COMPATIBILITY.get()
    token = _COMPATIBILITY.set(cache if cache is not None else {})
    try:
        yield
    finally:
        _COMPATIBILITY.reset(token)


def compatible_profiles(checkpoint, root=RUNTIME):
    checkpoint = str(checkpoint)
    cache = _COMPATIBILITY.get()
    if cache is None:
        return _compatible_profiles(checkpoint, root)
    resolved = checkpoint
    if not checkpoint.startswith("official:"):
        with suppress(OSError, ValueError):
            resolved = str(local_assets.local_path(checkpoint, directory=True))
    key = (str(Path(root).resolve()), resolved)
    if key not in cache:
        cache[key] = _compatible_profiles(checkpoint, root)
    return list(cache[key])


def _compatible_profiles(checkpoint, root):
    if checkpoint.startswith("official:"):
        selected = PROFILES.get(checkpoint.removeprefix("official:"), {})
        return [
            key
            for key, value in PROFILES.items()
            if all(value[field] == selected.get(field) for field in ("model", "precision"))
        ]
    valid = {}
    found = []
    for profile, settings in PROFILES.items():
        group = (settings["model"], settings["precision"])
        if group not in valid:
            try:
                checkpoint_manifest(root, profile, checkpoint, verify_code=False)
            except (ClefError, OSError, ValueError, KeyError, TypeError):
                valid[group] = False
            else:
                valid[group] = True
        if valid[group]:
            found.append(profile)
    return found


def checkpoint_choices(root=RUNTIME, current=""):
    roots = checkpoint_roots("Clef")
    paths = discover_files(
        roots, suffixes=(), folders=True, validator=lambda path: path.is_dir() and bool(compatible_profiles(path, root))
    )
    official_paths = set()
    for profile in OFFICIAL:
        directory = bundle_directory(root, profile) or Path(root) / "source" / PROFILES[profile]["model"]
        official_paths.add(str(directory.resolve()))
    paths = [path for path in paths if path not in official_paths]
    return [(OFFICIAL_LABELS[profile], "official:" + profile) for profile in OFFICIAL] + choice_labels(
        paths, roots=roots, current=current if current and not current.startswith("official:") else ""
    )


def checkpoint_identity(root, profile, checkpoint=""):
    directory, manifest = checkpoint_manifest(root, profile, checkpoint)
    with local_assets.hash_cache_batch():
        records = [
            {**local_assets.file_identity(directory / item["path"]), "path": item["path"]} for item in manifest["files"]
        ]
        if manifest.get("source") == "official":
            manifest_name = "release.json" if PROFILES[profile]["precision"] == "bf16" else "complete.json"
            records.append({**local_assets.file_identity(directory / manifest_name), "path": manifest_name})
    records.sort(key=lambda item: item["path"])
    return {
        "path": str(directory.resolve()),
        "sha256": canonical_hash(records),
        "source": manifest.get("source", "official"),
        "repo": manifest.get("repo"),
        "revision": manifest.get("revision"),
        "precision": PROFILES[profile]["precision"],
        "files": records,
    }


def load_selection():
    value = local_assets.selection("clef")
    checkpoint = str(value.get("checkpoint") or DEFAULT_CHECKPOINT)
    profiles = compatible_profiles(checkpoint)
    profile = value.get("profile", "flash-int8")
    if profiles and profile not in profiles:
        profile = profiles[0]
    return checkpoint, profile if profile in PROFILES else "flash-int8"


def save_selection(checkpoint, profile):
    local_assets.save_selection("clef", {"checkpoint": checkpoint, "profile": profile})
