import hashlib
import os
import unittest
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from modules_forge import local_assets
from modules_forge.moss_image import checkpoints
from tools import convert_krea2_int8_convrot as shared
from tools import convert_moss_int8_convrot as moss


class ConvertMossTests(unittest.TestCase):
    def test_only_main_moss_projections_are_quantized(self):
        keys = moss.quantized_keys()
        self.assertEqual(keys, checkpoints.QUANTIZED_KEYS)
        self.assertEqual(len(keys), 252)
        self.assertNotIn("text_embedder.proj.weight", keys)
        self.assertNotIn("shared_block_modulation.weight", keys)
        self.assertEqual(moss.MOSS_PROFILE, "moss_sft_main_252_v1")


class MossSourceValidationTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.source = root / "source.safetensors"
        self.output = root / "int8.safetensors"
        key = "layers.0.proj.q.weight"
        weight = torch.ones(1, 256, dtype=torch.bfloat16)
        save_file({key: weight}, self.source)
        self.enterContext(patch.object(checkpoints, "expected_shapes", return_value={key: weight.shape}))
        self.enterContext(patch.object(moss, "QUANTIZED_KEYS", frozenset({key})))
        self.enterContext(patch.object(local_assets, "HASH_CACHE", root / "hashes.json"))
        self.addCleanup(local_assets._cached_digest.cache_clear)
        self.changed = None
        self.enterContext(patch.object(local_assets, "file_stamp", lambda fd: (os.fstat(fd), self.changed)))

        # Exercise the real streaming writer, validation and rename on CPU.
        self.enterContext(patch.object(shared, "validate_conversion_resources", return_value=defaultdict(int)))
        self.enterContext(
            patch.multiple(
                torch.cuda,
                is_available=lambda: True,
                get_device_capability=lambda device: (8, 6),
                get_device_name=lambda device: "CPU mock",
                empty_cache=lambda: None,
            )
        )
        self.enterContext(patch.object(torch.Tensor, "to", lambda tensor, **kwargs: tensor.clone()))
        quantized = torch.zeros_like(weight, dtype=torch.int8), SimpleNamespace(scale=torch.ones(1, 1))
        self.enterContext(patch.object(shared.TensorWiseINT8Layout, "quantize", lambda weight, **kwargs: quantized))

    def convert(self):
        moss.main(["--source", str(self.source), "--output", str(self.output)])

    def assert_rejected(self):
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.convert()
        self.assertFalse(self.output.exists())
        self.assertTrue(Path(f"{self.output}.part").is_file())
        self.assertFalse(Path(f"{self.output}.sha256").exists())
        self.assertFalse(Path(f"{self.output}.sha256.part").exists())

    def test_replacement_after_validation_is_rejected_before_rename(self):
        validate = shared.validate_checkpoint

        def replace_source(*args, **kwargs):
            validate(*args, **kwargs)
            version = local_assets.file_version(self.source)
            stat = self.source.stat()
            with self.source.open("r+b") as stream:
                stream.seek(-1, os.SEEK_END)
                value = stream.read(1)[0]
                stream.seek(-1, os.SEEK_END)
                stream.write(bytes([value ^ 1]))
            os.utime(self.source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            self.assertEqual(local_assets.file_version(self.source), version)
            if self.changed is not None:
                self.changed += 1

        with patch.object(shared, "validate_checkpoint", replace_source):
            for changed in (None, 10):
                with self.subTest(changed=changed):
                    self.changed = changed
                    self.output = self.source.with_name(f"int8-{changed}.safetensors")
                    self.assert_rejected()

    def test_version_is_checked_after_the_final_read(self):
        digest = hashlib.file_digest

        def change_during_read(stream, algorithm):
            result = digest(stream, algorithm)
            if read.call_count == 2:
                self.changed = 10
            return result

        with patch.object(hashlib, "file_digest", side_effect=change_during_read) as read:
            self.assert_rejected()
            self.assertEqual(read.call_count, 2)

    def test_only_uncertain_versions_are_read_twice(self):
        source_sha = hashlib.sha256(self.source.read_bytes()).hexdigest()
        for name, changed, count in (("weak", None, 2), ("strong", 10, 1), ("cached", 10, 0)):
            with self.subTest(name=name), patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as read:
                self.changed = changed
                self.output = self.source.with_name(f"{name}.safetensors")
                self.convert()
                self.assertEqual(read.call_count, count)
                self.assertFalse(Path(f"{self.output}.part").exists())
                metadata = local_assets.read_header(self.output)["__metadata__"]
                self.assertEqual(metadata["forge.quantization.source_sha256"], source_sha)
                checksum = hashlib.sha256(self.output.read_bytes()).hexdigest()
                self.assertEqual(Path(f"{self.output}.sha256").read_text(), f"{checksum}  {self.output.name}\n")
