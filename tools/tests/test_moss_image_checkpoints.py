"""Custom MOSS models must retain their content identity and exact architecture."""

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules_forge import local_assets
from modules_forge.moss_image import checkpoints, core


class CheckpointTestCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(local_assets, "HASH_CACHE", self.root / "hashes.json"))
        self.enterContext(patch.dict(checkpoints._PRECISION_CACHE, clear=True))


class CheckpointTests(CheckpointTestCase):
    def header(self, precision="bf16"):
        shapes = checkpoints.expected_shapes()
        result = {key: {"shape": list(shape), "dtype": "BF16"} for key, shape in shapes.items()}
        if precision in ("int8", "w4a8"):
            for key in checkpoints.QUANTIZED_KEYS:
                result[key]["dtype"] = "I8"
                prefix = key.removesuffix(".weight")
                if precision == "w4a8":
                    rows, columns = shapes[key]
                    result[key]["shape"] = [rows, columns // 2]
                    result[prefix + ".weight_s_rel"] = {"shape": [rows, columns // 16], "dtype": "F8_E4M3"}
                    result[prefix + ".weight_s_channel"] = {"shape": [rows], "dtype": "F32"}
                    result[prefix + ".weight_codebook"] = {"shape": [16], "dtype": "F32"}
                else:
                    result[prefix + ".weight_scale"] = {"shape": [shapes[key][0], 1], "dtype": "F32"}
                result[prefix + ".comfy_quant"] = {"shape": [80], "dtype": "U8"}
        return result

    def test_complete_bf16_and_int8_layouts_are_distinguished(self):
        self.assertEqual(len(checkpoints.expected_shapes()), 463)
        self.assertEqual(len(checkpoints.QUANTIZED_KEYS), 252)
        for precision in ("bf16", "int8"):
            self.assertEqual(checkpoints.header_precision(self.header(precision)), precision)

    def test_w4a8_requires_complete_packed_projection_layout(self):
        header = self.header("w4a8")
        self.assertEqual(checkpoints.header_precision(header), "w4a8")
        for key in ("layers.41.proj.q.weight", "layers.41.proj.q.weight_s_rel",
                    "layers.41.proj.q.weight_s_channel", "layers.41.proj.q.comfy_quant"):
            invalid = copy.deepcopy(header)
            invalid.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                checkpoints.header_precision(invalid)
        for key, shape in (("layers.0.proj.q.weight", [3072, 3072]),
                           ("layers.0.proj.q.weight_s_rel", [3072, 1])):
            invalid = copy.deepcopy(header)
            invalid[key]["shape"] = shape
            with self.subTest(key=key), self.assertRaises(ValueError):
                checkpoints.header_precision(invalid)
        invalid = copy.deepcopy(header)
        invalid["layers.0.proj.q.weight_correction"] = {"shape": [192, 3072], "dtype": "F32"}
        with self.assertRaises(ValueError):
            checkpoints.header_precision(invalid)

    def test_custom_w4a8_is_selected_and_official_w4a8_is_rejected(self):
        value = core.validate_request({"prompt": "cat", "checkpoint": "Custom.safetensors", "precision": "w4a8"})
        self.assertEqual(value["precision"], "w4a8")
        self.assertFalse(any("/transformer/" in spec["path"] or "dit-int8" in spec["path"]
                             for spec in core.model_specs(value)))
        with self.assertRaises(ValueError):
            core.validate_request({"prompt": "cat", "precision": "w4a8"})
        with self.assertRaises(ValueError):
            core.model_specs({"checkpoint": "official", "precision": "w4a8"})
        with self.assertRaises(ValueError):
            core.asset_paths(self.root, {"checkpoint": "official", "precision": "w4a8", "text_precision": "int8"})

    def test_w4a8_layer_descriptors_must_match_the_packed_format(self):
        import torch
        from safetensors.torch import save_file

        prefix = "layers.0.proj.q"
        shapes = {prefix + ".weight": (2, 16), "rope.bands": (1,)}
        descriptor = {"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256}
        with (
            patch.object(checkpoints, "expected_shapes", return_value=shapes),
            patch.object(checkpoints, "QUANTIZED_KEYS", frozenset({prefix + ".weight"})),
        ):
            path = self.root / "checkpoints" / "anything.safetensors"
            path.parent.mkdir()
            for config, metadata, valid in (
                (descriptor, None, True),
                ({**descriptor, "format": "nvfp4"}, None, False),
                ({**descriptor, "group_size": 32}, None, False),
                ({}, None, False),
                (descriptor, {"_quantization_metadata": '{"layers": {}}'}, False),
            ):
                payload = json.dumps(config).encode("utf-8")
                save_file({
                    prefix + ".weight": torch.zeros(2, 8, dtype=torch.int8),
                    prefix + ".weight_s_rel": torch.ones(2, 1).to(torch.float8_e4m3fn),
                    prefix + ".weight_s_channel": torch.ones(2),
                    prefix + ".weight_codebook": torch.arange(15, -1, -1).float(),
                    prefix + ".comfy_quant": torch.tensor(list(payload), dtype=torch.uint8),
                    "rope.bands": torch.zeros(1),
                }, str(path), metadata=metadata)
                if valid:
                    self.assertEqual(checkpoints.precision(path), "w4a8")
                    self.assertIn(("anything · W4A8", path.name), checkpoints.inventory(self.root))
                    request = {"checkpoint": path.name, "precision": "w4a8"}
                    self.assertEqual(checkpoints.bind(self.root, request)["precision"], "w4a8")
                else:
                    with self.assertRaises(ValueError):
                        checkpoints.precision(path)

    def test_incomplete_wrong_shape_and_mixed_quantization_are_rejected(self):
        for header in (self.header(), self.header("int8")):
            for key in ("video_embedder.weight", "layers.41.proj.q.weight"):
                invalid = copy.deepcopy(header)
                invalid.pop(key)
                with self.assertRaises(ValueError):
                    checkpoints.header_precision(invalid)
            invalid = copy.deepcopy(header)
            invalid["layers.41.proj.q.weight"]["shape"] = [1, 1]
            with self.assertRaises(ValueError):
                checkpoints.header_precision(invalid)

    def test_fp16_and_partial_int8_are_not_reported_as_bf16(self):
        for dtype in ("F16", "F32", "I8"):
            invalid = self.header()
            invalid["layers.41.proj.q.weight"]["dtype"] = dtype
            with self.assertRaises(ValueError):
                checkpoints.header_precision(invalid)

    def test_request_accepts_managed_checkpoint_but_rejects_escapes(self):
        value = core.validate_request({"prompt": "cat", "checkpoint": "nested/Pastel.safetensors"})
        self.assertEqual(value["checkpoint"], "nested/Pastel.safetensors")
        for name in ("../x.safetensors", "C:/x.safetensors", "/x.safetensors", "x.txt", "MOSS-Image-SFT/x.safetensors"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                core.validate_request({"prompt": "cat", "checkpoint": name})

    def test_change_after_binding_and_precision_mismatch_are_errors(self):
        path = self.root / "checkpoints/Pastel.safetensors"
        path.parent.mkdir()
        path.write_bytes(b"first model")
        with patch.object(local_assets, "read_header", return_value=self.header()):
            request = {"checkpoint": path.name, "precision": "bf16"}
            checkpoints.bind(self.root, request)
            self.assertEqual(len(request["checkpoint_identity"]["sha256"]), 64)
            self.assertTrue(checkpoints.resolve(self.root, path.name).samefile(path))
            path.write_bytes(b"changed model")
            with self.assertRaises(ValueError):
                checkpoints.bind(self.root, request)
            with self.assertRaises(ValueError):
                checkpoints.bind(self.root, {"checkpoint": path.name, "precision": "int8"})

    def test_inspection_rehashes_when_file_change_counter_is_unavailable(self):
        path = self.root / "checkpoints" / "custom.safetensors"
        path.parent.mkdir()
        path.write_bytes(b"first")
        with (
            patch.object(checkpoints, "precision", return_value="bf16"),
            patch.object(local_assets, "file_version", return_value=(5, 0, None, 0)),
        ):
            first = checkpoints.inspect(self.root, path.name)
            path.write_bytes(b"other")
            second = checkpoints.inspect(self.root, path.name)
        self.assertNotEqual(first["sha256"], second["sha256"])

    def test_custom_model_uses_only_shared_frozen_official_assets(self):
        value = core.validate_request({"prompt": "cat", "checkpoint": "Pastel.safetensors", "precision": "bf16"})
        specs = core.model_specs(value)
        self.assertFalse(any("/transformer/" in spec["path"] or "dit-int8" in spec["path"] for spec in specs))
        self.assertTrue(any("/vae/" in spec["path"] for spec in specs))


class PrecisionCacheTests(CheckpointTestCase):
    def setUp(self):
        super().setUp()
        self.path = self.root / "checkpoints" / "custom.safetensors"
        self.path.parent.mkdir()
        # Keep all 252 descriptors but use small projection tensors.
        shapes = dict.fromkeys(checkpoints.QUANTIZED_KEYS, (2, 16))
        self.enterContext(patch.object(checkpoints, "expected_shapes", return_value=shapes))

    def save(self, precision="bf16"):
        import torch
        from safetensors.torch import save_file

        tensors = {}
        for key in checkpoints.QUANTIZED_KEYS:
            prefix = key.removesuffix(".weight")
            if precision == "bf16":
                tensors[key] = torch.zeros(2, 16, dtype=torch.bfloat16)
                continue
            if precision == "w4a8":
                tensors[key] = torch.zeros(2, 8, dtype=torch.int8)
                tensors[prefix + ".weight_s_rel"] = torch.ones(2, 1)
                tensors[prefix + ".weight_s_channel"] = torch.ones(2)
                config = b'{"format":"asym_w4a8_int8"}'
            else:
                tensors[key] = torch.zeros(2, 16, dtype=torch.int8)
                tensors[prefix + ".weight_scale"] = torch.ones(2, 1)
                config = b'{"format":"int8_tensorwise"}'
            tensors[prefix + ".comfy_quant"] = torch.tensor(list(config), dtype=torch.uint8)
        save_file(tensors, str(self.path))

    def test_precision_inventory_and_inspect_share_validation(self):
        for precision in ("w4a8", "int8", "bf16"):
            with (
                self.subTest(precision=precision),
                patch.object(local_assets, "read_header", wraps=local_assets.read_header) as read,
            ):
                self.save(precision)
                self.assertEqual(checkpoints.precision(self.path), precision)
                choices = checkpoints.inventory(self.root)
                identity = checkpoints.inspect(self.root, self.path.name)
                self.assertIn((f"custom · {precision.upper()}", self.path.name), choices)
                self.assertEqual(identity["precision"], precision)
                # file_version itself opens the file for metadata. Isolate content reads.
                version = local_assets.file_version(self.path)
                with (
                    patch.object(local_assets, "file_version", return_value=version),
                    patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened,
                ):
                    self.assertEqual(checkpoints.precision(self.path), precision)
                    self.assertEqual(checkpoints.inventory(self.root), choices)
                    self.assertEqual(checkpoints.inspect(self.root, self.path.name), identity)
                read.assert_called_once_with(self.path)
                opened.assert_not_called()

    def test_same_size_rewrite_with_restored_mtime_revalidates_header_and_descriptors(self):
        for precision, original, invalid in (
            ("bf16", b'"BF16"', b'"BF32"'),
            ("w4a8", b"asym_w4a8_int8", b"asym_w4a8_int4"),
        ):
            with self.subTest(precision=precision):
                self.save(precision)
                self.assertEqual(checkpoints.precision(self.path), precision)
                before = local_assets.file_version(self.path)
                data = self.path.read_bytes()
                self.assertIn(original, data)
                self.path.write_bytes(data.replace(original, invalid, 1))
                os.utime(self.path, ns=(before[1], before[1]))
                self.assertEqual(local_assets.file_version(self.path)[:2], before[:2])
                with self.assertRaises(core.MossImageError):
                    checkpoints.precision(self.path)
                self.assertEqual(checkpoints.inventory(self.root), [("MOSS-Image-SFT", "official")])

    def test_missing_change_time_bypasses_lookup_and_storage(self):
        self.save()
        checkpoints.precision(self.path)
        cached = checkpoints._PRECISION_CACHE.copy()
        size, modified, _, inode = local_assets.file_version(self.path)
        with (
            patch.object(local_assets, "file_version", return_value=(size, modified, None, inode)),
            patch.object(local_assets, "read_header", wraps=local_assets.read_header) as read,
        ):
            for _ in range(2):
                self.assertEqual(checkpoints.precision(self.path), "bf16")
            self.assertEqual(read.call_count, 2)
            self.assertEqual(checkpoints._PRECISION_CACHE, cached)

    def test_failed_version_probe_falls_back_to_uncached_validation(self):
        self.save()
        with patch.object(local_assets, "file_version", side_effect=OSError):
            self.assertEqual(checkpoints.precision(self.path), "bf16")
            self.assertFalse(checkpoints._PRECISION_CACHE)
            self.path.unlink()
            with self.assertRaises(FileNotFoundError):
                checkpoints.precision(self.path)

    def test_change_during_validation_does_not_populate_cache(self):
        self.save()
        read = local_assets.read_header

        def change_after_read(path):
            header = read(path)
            path.write_bytes(b"changed")
            return header

        with patch.object(local_assets, "read_header", change_after_read):
            self.assertEqual(checkpoints.precision(self.path), "bf16")
        self.assertFalse(checkpoints._PRECISION_CACHE)
        with self.assertRaises(ValueError):
            checkpoints.precision(self.path)

    def test_least_recently_used_entry_is_evicted_at_32(self):
        self.save()
        data = self.path.read_bytes()
        paths = [self.path.with_name(f"{i}.safetensors") for i in range(33)]
        for path in paths:
            path.write_bytes(data)
        for path in paths[:32]:
            checkpoints.precision(path)
        checkpoints.precision(paths[0])
        checkpoints.precision(paths[32])
        self.assertEqual(len(checkpoints._PRECISION_CACHE), 32)
        with patch.object(local_assets, "read_header", wraps=local_assets.read_header) as read:
            checkpoints.precision(paths[0])
            checkpoints.precision(paths[1])
            read.assert_called_once_with(paths[1])

    def test_failed_validation_is_never_cached(self):
        self.path.write_bytes(b"invalid")
        with patch.object(local_assets, "read_header", wraps=local_assets.read_header) as read:
            for _ in range(2):
                with self.assertRaises(ValueError):
                    checkpoints.precision(self.path)
            self.assertEqual(read.call_count, 2)
        self.assertFalse(checkpoints._PRECISION_CACHE)
