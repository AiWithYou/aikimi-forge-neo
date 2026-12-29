"""Read completed, validated FLUX 3 artifacts without starting a worker."""

from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
from contextlib import suppress
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from PIL import Image

from modules_forge import local_assets

from .core import Flux3Error, validate_request
from .paths import canonical_path
from .service import Service

MAX_RESULTS = 50
_LIST_CACHE = OrderedDict()
_LIST_LOCK = threading.Lock()
_MAX_LIST_CACHE = 256
_REQUIRED_FILES = ("output.png", "request.json", "result.json", "progress.json")


def _linked(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def _cancelled(directory):
    marker = directory / "cancel"
    return marker.exists() or _linked(marker)


def _checked_directory(root, identifier):
    if not isinstance(identifier, str) or re.fullmatch(r"[0-9a-f]{32}", identifier) is None:
        raise Flux3Error("履歴を選択してください。")
    directory = root / f"{int(identifier, 16):032x}"
    if not canonical_path(directory).is_dir() or directory.resolve().parent != root:
        raise Flux3Error("履歴の保存場所が一致しません。")
    for filename in _REQUIRED_FILES:
        if not canonical_path(directory / filename).is_file():
            raise Flux3Error("履歴のファイルがありません。")
    if _cancelled(directory):
        raise Flux3Error("中断された履歴です。")
    return directory


def _reference_version(directory, value):
    path = canonical_path(value)
    if path.parent != directory or not path.is_file():
        raise Flux3Error("参照画像の保存場所が一致しません。")
    return local_assets.file_version(path)


def _json(path):
    if path.stat().st_size > 2_000_000:
        raise Flux3Error("履歴の生成条件が大きすぎます。")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise Flux3Error("履歴の生成条件を読み取れません。")
    return value


class History:
    def __init__(self, root=None):
        from modules.paths_internal import studio_output_dir

        self.root = Path(root).absolute() if root is not None else studio_output_dir("flux3-klein")

    def _root(self):
        root = canonical_path(self.root)
        if not root.is_dir():
            raise Flux3Error("履歴の保存先がありません。")
        return root

    def load(self, identifier):
        return self._load_with_request(identifier)[0]

    def _load_with_request(self, identifier, *, before_refs=None):
        try:
            if not isinstance(identifier, str) or re.fullmatch(r"[0-9a-f]{32}", identifier) is None:
                raise Flux3Error("履歴を選択してください。")
            identifier = f"{int(identifier, 16):032x}"
            directory = _checked_directory(self._root(), identifier)
            if _json(directory / "progress.json").get("stage") != "complete":
                raise Flux3Error("生成が完了していません。")
            record = _json(directory / "result.json")
            if record.get("status", "complete") != "complete":
                raise Flux3Error("生成が完了していません。")
            if (
                canonical_path(record["image_path"]) != directory / "output.png"
                or canonical_path(record["result_path"]) != directory / "result.json"
            ):
                raise Flux3Error("履歴の出力パスが一致しません。")
            request = _json(directory / "request.json")
            validate_request(
                {
                    key: value
                    for key, value in request.items()
                    if key not in {"reference_sha256", "lora_identity", "checkpoint_identity"}
                }
            )
            # Only listing needs to detect a reference replaced while its hash is checked.
            if before_refs is not None:
                for value in request.get("images", []):
                    before_refs[value] = _reference_version(directory, value)
            result = Service.validate_result(directory)
            return {
                **result,
                "id": identifier,
                "files": [str(directory / "output.png"), str(directory / "result.json")],
            }, request
        except (OSError, ValueError, TypeError, KeyError, IndexError, Image.DecompressionBombError) as error:
            raise Flux3Error("この履歴は未完了か、保存した画像・生成条件が一致しません。") from error

    def _list_entry(self, root, identifier):
        directory = _checked_directory(root, identifier)
        versions = tuple(local_assets.file_version(directory / name) for name in _REQUIRED_FILES)
        cacheable = all(version[2] is not None for version in versions)
        cache_key = (str(directory), versions)
        if cacheable:
            with _LIST_LOCK:
                cached = _LIST_CACHE.get(cache_key)
                if cached is not None:
                    _LIST_CACHE.move_to_end(cache_key)
            if cached is not None:
                summary, ref_records = cached
                with suppress(OSError, ValueError):
                    if all(_reference_version(directory, value) == version for value, version in ref_records):
                        return deepcopy(summary)
                with _LIST_LOCK:
                    if _LIST_CACHE.get(cache_key) is cached:
                        _LIST_CACHE.pop(cache_key, None)

        before_refs = {} if cacheable else None
        result, request = self._load_with_request(identifier, before_refs=before_refs)
        summary = {
            "model": result["model"],
            "lora": result.get("lora"),
            "seed": result["seed"],
            "input_prompt": result["input_prompt"],
        }
        if cacheable:
            ref_records = tuple((value, _reference_version(directory, value)) for value in request.get("images", []))
            stable_refs = all(ver[2] is not None and ver == before_refs[value] for value, ver in ref_records)
            after = tuple(local_assets.file_version(directory / name) for name in _REQUIRED_FILES)
            if stable_refs and after == versions and not _cancelled(directory):
                with _LIST_LOCK:
                    _LIST_CACHE[cache_key] = (deepcopy(summary), ref_records)
                    if len(_LIST_CACHE) > _MAX_LIST_CACHE:
                        _LIST_CACHE.popitem(last=False)
        return summary

    def list(self):
        try:
            candidates = []
            root = self._root()
            for directory in root.iterdir():
                if re.fullmatch(r"[0-9a-f]{32}", directory.name) and not _linked(directory) and directory.is_dir():
                    candidates.append((directory.stat().st_mtime, directory.name))
        except (OSError, ValueError):
            return []
        choices = []
        for modified, identifier in sorted(candidates, reverse=True):
            try:
                result = self._list_entry(root, identifier)
            except (OSError, ValueError):
                continue
            stamp = datetime.fromtimestamp(modified).strftime("%Y-%m-%d %H:%M:%S")
            model = "Base" if result["model"] == "base" else "Klein"
            if result.get("lora"):
                model += f" · {Path(result['lora']['name']).stem} ×{result['lora']['strength']:g}"
            prompt = " ".join(result["input_prompt"].split())[:60]
            choices.append((f"{stamp} · {model} · seed {result['seed']} · {prompt}", identifier))
            if len(choices) == MAX_RESULTS:
                break
        return choices
