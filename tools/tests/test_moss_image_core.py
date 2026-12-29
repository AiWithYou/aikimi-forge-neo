"""MOSS precision selection and verified component/runtime boundaries."""

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules_forge import local_assets
from modules_forge.moss_image import core

WEIGHT = b"verified"
SHA256 = hashlib.sha256(WEIGHT).hexdigest()


def install_model(root, *names):
    """Tiny pinned model and matching setup receipt for CPU-only verification."""
    specs, files = [], {}
    for name in names:
        relative = "checkpoints/MOSS-Image-SFT/vae/" + name
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(WEIGHT)
        spec = {"size": len(WEIGHT), "sha256": SHA256}
        specs.append({"path": relative, **spec})
        files[relative] = {"mtime_ns": path.stat().st_mtime_ns, **spec}
    manifest = root / "manifest.json"
    core.atomic_json(manifest, {"files": specs, "runtime": {"comfy_revision": "fixture"}})
    receipt = {
        "schema_version": 2,
        "model_id": core.MODEL_ID,
        "model_revision": core.MODEL_REVISION,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "files": files,
    }
    core.atomic_json(root / core.RECEIPT, receipt)
    return [root / spec["path"] for spec in specs]


class ModelVerificationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(core, "MANIFEST", self.root / "manifest.json"))
        self.enterContext(patch.object(core, "runtime_ready", return_value=True))
        self.request = {"precision": "bf16", "text_precision": "bf16"}

    def ready(self, **options):
        return core.model_ready(self.root, self.request, **options)

    def test_handoff_requires_resolved_path_pinned_hash_and_exact_version(self):
        (path,) = install_model(self.root, "part.safetensors")
        hashes = {}
        self.assertTrue(self.ready(collect_hashes=hashes))
        version = list(local_assets.file_version(path))
        entry = {"sha256": SHA256, "file_version": version}
        self.assertEqual(hashes, {str(path): entry})
        invalid = [None, {}, "bad", {path.name: entry}, {str(path): []}]
        for value in (None, "f" * 63, "g" * 64, "0" * 64):
            invalid.append({str(path): {**entry, "sha256": value}})
        for stamp in (None, version[:3], [float(version[0]), *version[1:]]):
            invalid.append({str(path): {**entry, "file_version": stamp}})
        for index in range(4):
            changed = version.copy()
            changed[index] += 1
            invalid.append({str(path): {**entry, "file_version": changed}})
        with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digest:
            self.assertTrue(self.ready(verified_hashes=hashes))
            digest.assert_not_called()
            for candidate in invalid:
                with self.subTest(candidate=candidate):
                    digest.reset_mock()
                    self.assertTrue(self.ready(verified_hashes=candidate))
                    digest.assert_called_once()

    def test_changed_file_invalidates_parent_cache_and_handoff_even_with_forged_disk_hash(self):
        for change in ("overwrite", "replace", "resize", "touch"):
            with self.subTest(change=change):
                (path,) = install_model(self.root, "part.safetensors")
                hashes = {}
                self.assertTrue(self.ready(collect_hashes=hashes))
                stat = path.stat()
                if change == "touch":
                    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
                else:
                    target = path.with_suffix(".tmp") if change == "replace" else path
                    target.write_bytes(b"verifieD" if change != "resize" else b"short")
                    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                    if change == "replace":
                        target.replace(path)
                cache = self.root / "hashes.json"
                forged = {"version": list(local_assets.file_version(path)), "sha256": SHA256}
                core.atomic_json(cache, {str(path): forged})
                with (
                    patch.object(local_assets, "HASH_CACHE", cache),
                    patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digest,
                ):
                    self.assertFalse(self.ready())
                    digest.assert_called_once()
                    digest.reset_mock()
                    self.assertFalse(self.ready(verified_hashes=hashes))
                    digest.assert_called_once()

    def test_unreliable_change_stamp_disables_both_caches(self):
        (path,) = install_model(self.root, "part.safetensors")
        size, mtime, _, inode = local_assets.file_version(path)
        version = (size, mtime, None, inode)
        forged = {str(path): {"sha256": SHA256, "file_version": list(version)}}
        hashes = {}
        with (
            patch.object(local_assets, "file_version", return_value=version),
            patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digest,
        ):
            for _ in range(2):
                self.assertTrue(self.ready(collect_hashes=hashes))
                self.assertTrue(self.ready(verified_hashes=forged))
            self.assertEqual(hashes, {})
            self.assertEqual(digest.call_count, 4)

    def test_executable_and_unknown_files_always_read_even_with_matching_entries(self):
        paths = install_model(self.root, "model.py", "other.PY", "load.cmd", "load.ps1", "template.jinja", "other.bin")
        forged = {
            str(path): {"sha256": SHA256, "file_version": list(local_assets.file_version(path))}
            for path in paths
        }
        hashes = {}
        with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digest:
            for _ in range(2):
                self.assertTrue(self.ready(collect_hashes=hashes))
                self.assertTrue(self.ready(verified_hashes=forged))
            self.assertEqual(hashes, {})
            self.assertEqual(digest.call_count, len(paths) * 4)

    def test_changed_during_hash_does_not_publish_a_version(self):
        (path,) = install_model(self.root, "part.safetensors")
        version = local_assets.file_version(path)
        hashes = {}
        with patch.object(local_assets, "file_version", side_effect=[version, (*version[:3], version[3] + 1)]):
            self.assertFalse(self.ready(collect_hashes=hashes))
        self.assertEqual(hashes, {})


class CoreTests(unittest.TestCase):
    def test_image_free_requests_validate_before_site_packages_are_installed(self):
        source = (
            "from modules_forge.moss_image.core import validate_request; "
            "value=validate_request({'prompt':'setup','seed':0}); "
            "assert value['images']==[]; "
            "value=validate_request({'prompt':'cat','width':1536,'height':1536,"
            "'hires':{'base_width':1024,'base_height':1024}}); "
            "assert value['hires']['steps']==20"
        )
        result = subprocess.run(  # noqa: S603 -- Fixed source, current interpreter, no site packages.
            [sys.executable, "-S", "-c", source],
            cwd=core.ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_int8_defaults_preserve_generation_settings_and_loras(self):
        value = core.validate_request({"prompt": " anime ", "seed": 7})
        self.assertEqual((value["precision"], value["text_precision"]), ("int8", "int8"))
        self.assertEqual(value["loras"], [])
        self.assertEqual((value["prompt"], value["steps"], value["cfg"]), (" anime ", 50, 3))
        value = core.validate_request(
            {
                "prompt": "cat",
                "precision": "bf16",
                "text_precision": "w4a8",
                "steps": 23,
                "cfg": 4.5,
                "loras": [{"name": "style.safetensors", "strength": -0.5}],
            }
        )
        self.assertEqual(
            (value["precision"], value["text_precision"], value["steps"], value["cfg"]), ("bf16", "w4a8", 23, 4.5)
        )
        self.assertEqual(value["loras"][0]["strength"], -0.5)

    def test_invalid_numbers_precisions_and_lora_values_are_rejected(self):
        for change in (
            {"cfg": 10**1000},
            {"shift": float("nan")},
            {"width": True},
            {"width": 1000},
            {"precision": "fp8"},
            {"text_precision": "nvfp4"},
            {"skip_layer": 1},
            {"loras": [{"name": "a.safetensors", "strength": True}]},
            {"loras": [{"name": "../a.safetensors", "strength": 1}]},
            {"loras": [{"name": "a.safetensors", "strength": 3}]},
            {"loras": [{"name": "a.safetensors", "strength": 1}] * 2},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                core.validate_request({"prompt": "cat", **change})

    def test_internal_identity_cannot_be_supplied_via_public_request(self):
        value = {"prompt": "cat", "lora_identities": []}
        with self.assertRaises(ValueError):
            core.validate_request(value)
        self.assertEqual(core.validate_request(value, internal=True)["lora_identities"], [])

    def test_hash_handoff_is_never_a_public_or_saved_request_field(self):
        for internal in (False, True):
            for field in ("verified_hashes", "hashes_mac"):
                with self.subTest(internal=internal, field=field), self.assertRaises(core.MossImageError):
                    core.validate_request({"prompt": "cat", field: {}}, internal=internal)

    def test_resolution_limit_allows_4k_dimensions_and_rejects_over_4096(self):
        for width, height in ((3840, 2160), (4096, 4096)):
            with self.subTest(width=width, height=height):
                value = core.validate_request({"prompt": "cat", "width": width, "height": height})
                self.assertEqual((value["width"], value["height"]), (width, height))
        for width, height in ((4112, 512), (512, 4112)):
            with self.subTest(width=width, height=height), self.assertRaises(ValueError):
                core.validate_request({"prompt": "cat", "width": width, "height": height})

    def test_download_selection_keeps_fp32_vae_and_does_not_fetch_unused_weights(self):
        plan = core.model_specs(core.validate_request({"prompt": "cat"}))
        self.assertTrue(any("dit-int8" in x["path"] for x in plan))
        self.assertTrue(any("qwen35-int8" in x["path"] for x in plan))
        self.assertFalse(any("model-00001" in x["path"] for x in plan))
        self.assertTrue(any(x["path"].endswith("vae/diffusion_pytorch_model.safetensors") for x in plan))
        w4 = core.model_specs(core.validate_request({"prompt": "cat", "text_precision": "w4a8"}))
        self.assertTrue(any("w4a8" in x["path"] for x in w4))
        self.assertFalse(any("qwen35-int8" in x["path"] for x in w4))

    def test_component_paths_follow_the_selected_precision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "alias").mkdir()
            request = core.validate_request({"prompt": "cat", "precision": "bf16", "text_precision": "int8"})
            root = root / "alias" / ".."
            paths = core.asset_paths(root, request)
            self.assertEqual(paths["dit"], root.resolve() / "checkpoints/MOSS-Image-SFT")
            self.assertTrue(paths["text_encoder"].name.endswith("int8-convrot.safetensors"))
            self.assertTrue(paths["vae"].is_relative_to(root.resolve()))

    def test_verified_model_receipt_requires_the_selected_components_and_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = b"verified"
            spec = {"path": "part.safetensors", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            path = root / spec["path"]
            path.write_bytes(data)
            receipt = {
                "schema_version": 2,
                "model_id": core.MODEL_ID,
                "model_revision": core.MODEL_REVISION,
                "manifest_sha256": hashlib.sha256(core.MANIFEST.read_bytes()).hexdigest(),
                "files": {
                    spec["path"]: {
                        "size": path.stat().st_size,
                        "mtime_ns": path.stat().st_mtime_ns,
                        "sha256": spec["sha256"],
                    }
                },
            }
            core.atomic_json(root / core.RECEIPT, receipt)
            with (
                patch.object(core, "model_specs", return_value=[spec]),
                patch.object(core, "runtime_ready", return_value=True),
            ):
                self.assertTrue(core.model_ready(root))
                path.write_bytes(b"tampered")
                self.assertFalse(core.model_ready(root))
            with patch.object(core, "runtime_ready", return_value=False):
                self.assertFalse(core.model_ready(root))

    def test_runtime_paths_are_separate_from_other_studios(self):
        paths = core.runtime_paths()
        self.assertEqual(paths["comfy"], core.ROOT / "repositories/moss-image/ComfyUI")
        self.assertEqual(set(paths), {"base", "comfy", "python"})
        self.assertEqual(core.python_path(), paths["python"])
        self.assertEqual(len(core.runtime_fingerprint()), 64)

    def test_runtime_ready_rejects_missing_pinned_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(core.runtime_ready(Path(directory) / "models/MOSS-Image"))
