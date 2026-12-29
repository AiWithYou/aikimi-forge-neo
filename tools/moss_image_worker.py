"""Resident MOSS Image entry point; GPU/model imports remain in the worker."""

from __future__ import annotations

import hmac
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_HANDOFF_KEY = os.environ.pop("FORGE_MOSS_HANDOFF_KEY", "")
_runner = None
_root = None


def resident_run(payload):
    global _runner, _root

    from modules_forge.moss_image.core import hash_handoff_mac, safe_model_root
    from modules_forge.moss_image.inference import Runner

    try:
        root = safe_model_root(payload["root"])
        directory = Path(payload["job_dir"]).resolve()
        request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
        if _runner is not None and root != _root:
            _runner.close()
            _runner = None
        if _runner is None:
            _runner = Runner(root)
            _root = root
        tag = payload.get("hashes_mac")
        hashes = payload.get("verified_hashes")
        if not (
            _HANDOFF_KEY
            and isinstance(hashes, dict)
            and isinstance(tag, str)
            and tag.isascii()
            and hmac.compare_digest(tag, hash_handoff_mac(_HANDOFF_KEY, payload))
        ):
            hashes = {}
        return _runner.run(directory, request, hashes)
    except BaseException as exc:
        from modules_forge import gpu_fault

        if gpu_fault.classify(exc):
            # Keep model references alive until the resident host writes the
            # failure response and exits without running CUDA destructors.
            raise
        try:
            if _runner is not None:
                _runner.close()
        finally:
            _runner = None
            _root = None
        raise
