"""Persistent, versioned quantized components; incomplete writes are never loaded."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import uuid
from contextlib import contextmanager
from pathlib import Path

from .capabilities import quantization_precision

FORMAT_VERSION = 1
INT8_SKIP_MODULES = ("img_in", "txt_in", "modulation", "norm_out", "proj_out", "time_text_embed")
W4A8_SETTINGS = {"group_size": 16, "convrot_groupsize": 256, "symmetric": True,
                 "codebook": True, "scale_dtype": "float8_e4m3fn"}


class InvalidQuantizedCheckpoint(ValueError, RuntimeError):
    """A structurally invalid checkpoint, distinct from resource/device failures."""


def file_hash(path, check_cancel=lambda: None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            check_cancel()
            digest.update(block)
    return digest.hexdigest()


def _required_packages(precision):
    names = ("torch", "diffusers", "transformers", "bitsandbytes", "accelerate", "safetensors")
    return names + ("comfy-kitchen",) if precision == "w4a8" else names


def component_identity(
    model_path, component, precision, *, skip_modules=(), versions=None, source_path=None, source_record=None,
    source_transform=None, check_cancel=lambda: None,
):
    """Bind artifacts to the source revision, actual files, recipe and runtime."""
    model_path = Path(model_path).resolve()
    folder = Path(source_path).resolve() if source_path else model_path / component
    inventory = model_path.parent / "model-files.json"
    record = json.loads(inventory.read_text(encoding="utf-8")) if inventory.is_file() else {}
    names = _required_packages(precision)
    versions = {name: versions[name] if versions is not None else importlib.metadata.version(name) for name in names}
    result = {
        "schema": FORMAT_VERSION,
        "revision": record.get("revision"),
        "component": component,
        "precision": precision,
        "recipe": {"version": 1, "dtype": "bfloat16", "skip_modules": list(skip_modules)},
        "versions": versions,
        "source_inventory": [item for item in record.get("files", []) if Path(item["path"]).parts[0] == component],
        "source_files": [
            [
                str(path.relative_to(folder)),
                path.stat().st_size,
                path.stat().st_mtime_ns,
                file_hash(path) if path.suffix == ".json" else None,
            ]
            for path in sorted(folder.rglob("*"))
            if path.is_file() and ".cache" not in path.relative_to(folder).parts
        ],
    }
    if source_record is not None:
        result["source_path"] = str(folder)
        result["source_model"] = source_record["model"]
        result["revision"] = source_record["revision"]
        result["source_record"] = source_record
        result["source_inventory"] = []
    elif source_path is not None:
        from modules_forge.local_assets import file_identity, identity

        result["local_source"] = file_identity(folder, check_cancel=check_cancel) if folder.is_file() else identity(folder)
        result["revision"] = None
        result["source_inventory"] = []
    if source_transform is not None:
        result["recipe"]["source_transform"] = source_transform
        result["recipe"]["quantization"] = (
            {"format": "asym_w4a8_int8", **W4A8_SETTINGS}
            if precision == "w4a8" else {"format": "bitsandbytes_llm_int8", "load_in_8bit": True}
        )
    return result


def cache_path(model_path, identity):
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]
    return Path(model_path).resolve().parent / "quantized" / identity["precision"] / key / identity["component"]


def saved_components(model_path, precision, *, versions=None, verify_hashes=False, check_cancel=lambda: None):
    """Validate both components using the same identity as the inference loader."""
    from .turbo import OFFICIAL_PRECISIONS, transformer_directory, turbo_manifest

    source = {}
    if precision in OFFICIAL_PRECISIONS:
        root = Path(model_path).resolve().parent
        source = {
            "source_path": transformer_directory(root, precision),
            "source_record": turbo_manifest(root, precision),
        }
    precision = quantization_precision(precision)
    result = {}
    for name in ("transformer", "text_encoder"):
        identity = component_identity(
            model_path,
            name,
            precision,
            versions=versions,
            skip_modules=INT8_SKIP_MODULES if precision == "int8" and name == "transformer" else (),
            **(source if name == "transformer" else {}),
        )
        path = cache_path(model_path, identity)
        manifest(path, identity, verify_hashes=verify_hashes, check_cancel=check_cancel)
        result[name] = {"status": "hit", "path": str(path)}
    return result


def _worker_distributions(paths, package):
    for site in paths:
        matches = list(importlib.metadata.distributions(name=package, path=[str(site)]))
        if not matches and "-" in package:
            # importlib indexes an unescaped comfy-kitchen-*.dist-info under "comfy".
            for folder in site.glob(f"{package}-*.dist-info", case_sensitive=False):
                if folder.stem.rpartition("-")[0].lower() == package:
                    yield importlib.metadata.Distribution.at(folder)
        yield from matches


def saved_status(runtime, precision):
    """Inspect the dedicated runtime without importing its GPU libraries."""
    from .core import precision_label

    if precision == "base_q4_k_m":
        from .regular_gguf import regular_status

        return regular_status(Path(runtime))
    if precision.startswith("turbo_") and precision not in {"turbo_official_int8", "turbo_official_w4a8"}:
        from .turbo import turbo_status

        return turbo_status(Path(runtime), precision)
    if precision == "bf16":
        return "BF16は元のモデルを使用します。"
    label = precision_label(precision)
    try:
        environment = Path(runtime) / "worker-env"
        paths = (
            [environment / "Lib" / "site-packages"]
            if os.name == "nt"
            else list((environment / "lib").glob("python*/site-packages"))
        )
        versions = {}
        for package in _required_packages(quantization_precision(precision)):
            for item in _worker_distributions(paths, package):
                metadata = item.metadata
                name = metadata["Name"]
                if name and name.lower().replace("_", "-") == package:
                    versions[package] = metadata["Version"]
        saved_components(Path(runtime) / "model", precision, versions=versions)
    except (OSError, ValueError, KeyError, TypeError):
        return f"{label} · 未保存。生成時にも自動保存します。"
    return f"{label} · 保存済み。次回からこのモデルを使います。"


def manifest(path, identity, *, verify_hashes=False, check_cancel=lambda: None):
    path = Path(path).resolve()
    record = json.loads((path / "complete.json").read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or record.get("identity") != identity
        or not isinstance(record.get("files"), list)
        or not record["files"]
    ):
        raise ValueError("Quantized checkpoint identity mismatch")
    seen = set()
    for entry in record["files"]:
        check_cancel()
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError("Invalid quantized checkpoint file record")
        relative = Path(entry["path"])
        target = (path / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(path) or relative in seen:
            raise ValueError("Invalid quantized checkpoint file path")
        seen.add(relative)
        if not target.is_file() or target.stat().st_size != entry["size"]:
            raise ValueError(f"Incomplete quantized checkpoint: {relative}")
        # Unchanged artifacts avoid a second full disk read at every startup.
        # A modified file is verified against the original digest before use.
        if verify_hashes or target.stat().st_mtime_ns != entry["mtime_ns"]:
            if file_hash(target, check_cancel) != entry["sha256"]:
                raise ValueError(f"Corrupt quantized checkpoint: {relative}")
    return record


def quarantine(path):
    """Preserve an invalid artifact for inspection instead of overwriting it."""
    path = Path(path)
    if path.exists():
        path.rename(path.with_name(f"{path.name}.invalid-{uuid.uuid4().hex[:8]}"))


@contextmanager
def staging(path, identity, *, check_cancel=lambda: None, verify_source=lambda: None):
    """Publish only after serialization and verification finish on this volume.

    The Qwen runtime lock serializes writers. Interrupted staging directories are
    retained and ignored; a future job always starts from an immutable source.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.building-{uuid.uuid4().hex[:8]}")
    temporary.mkdir()
    yield temporary
    check_cancel()
    files = []
    for target in sorted(temporary.rglob("*")):
        if target.is_file():
            check_cancel()
            files.append(
                {
                    "path": str(target.relative_to(temporary)),
                    "size": target.stat().st_size,
                    "mtime_ns": target.stat().st_mtime_ns,
                    "sha256": file_hash(target, check_cancel),
                }
            )
    if not files:
        raise ValueError("Cannot publish an empty quantized checkpoint")
    record = {"identity": identity, "files": files}
    with (temporary / "complete.json").open("w", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    check_cancel()
    manifest(temporary, identity, check_cancel=check_cancel)
    verify_source()
    # No deletion or replacement of a previously valid checkpoint.
    temporary.rename(path)


def load_or_create(model_path, identity, load, create, save, *, check_cancel=lambda: None, progress=lambda _: None,
                   verify_source=lambda: None):
    from safetensors import SafetensorError

    path = cache_path(model_path, identity)
    verify_source()
    if path.exists():
        try:
            manifest(path, identity, check_cancel=check_cancel)
            progress(f"保存済み {identity['component']} {identity['precision'].upper()} を読み込み中")
            result = load(path)
        except (FileNotFoundError, ValueError, KeyError, TypeError, SafetensorError) as exc:
            # A user's cancellation must never quarantine a healthy checkpoint.
            # Resource/device/permission errors must also propagate unchanged:
            # converting again cannot repair them and would discard a valid hit.
            check_cancel()
            quarantine(path)
            progress(f"保存済みモデルを再作成します（{type(exc).__name__}）")
        else:
            verify_source()
            return result, {"status": "hit", "path": str(path)}
    check_cancel()
    result = create()
    check_cancel()
    verify_source()
    progress(f"{identity['component']} {identity['precision'].upper()} を次回用に保存中")
    with staging(path, identity, check_cancel=check_cancel, verify_source=verify_source) as temporary:
        save(result, temporary)
    return result, {"status": "created", "path": str(path)}
