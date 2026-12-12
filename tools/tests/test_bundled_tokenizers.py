import json
import lzma
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from backend import huggingface

ROOT = Path(__file__).resolve().parents[2]
HF = ROOT / "backend/huggingface"
QWEN35 = ROOT / "extensions-builtin/anima-3-8b/qwen35_tokenizer"


class BundledTokenizerTests(unittest.TestCase):
    def test_all_model_indexes_load_offline_with_their_original_token_ids(self):
        import transformers

        expected = {
            "CLIPTokenizer": (49408, [49406, 320, 1579, 2368, 49407]),
            "T5TokenizerFast": (32100, [3, 9, 872, 1712, 1]),
            "AutoTokenizer": (248077, [64, 4022, 7993]),
        }
        cases = [(QWEN35, "AutoTokenizer")]
        for index in HF.glob("*/*/model_index.json"):
            for name, spec in json.loads(index.read_text("utf8")).items():
                if name.startswith("tokenizer"):
                    cases.append((index.parent / name, spec[1]))
        for path, name in cases:
            with self.subTest(path=path):
                tokenizer = huggingface.load_tokenizer(getattr(transformers, name), path)
                if name == "Qwen2Tokenizer":
                    size = 151665 if path.parent.name == "Krea-2-Raw" else 151669
                    self.assertEqual(tokenizer.encode("<|endoftext|><|image_pad|>"), [151643, 151655])
                    ids = [64, 4158, 8251]
                else:
                    size, ids = expected[name]
                self.assertEqual(len(tokenizer), size)
                self.assertEqual(tokenizer.encode("a white cat"), ids)

    def test_temporary_files_removed_even_if_the_loader_fails(self):
        captured = []

        class Loader:
            @staticmethod
            def from_pretrained(path, **kwargs):
                captured.append(Path(path))
                raise ValueError("loader failed")

        with self.assertRaisesRegex(ValueError, "loader failed"):
            huggingface.load_tokenizer(Loader, QWEN35)
        self.assertFalse(captured[0].exists())
        self.assertTrue((QWEN35 / "tokenizer.json.xz").is_file())

    def test_external_uncompressed_tokenizer_stays_local(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "tokenizer.json").write_text("{}", encoding="utf8")
            (path / "backup.xz").write_bytes(b"unrelated")
            loader = Mock(__name__="AutoTokenizer")
            huggingface.load_tokenizer(loader, path)
            loader.from_pretrained.assert_called_once_with(path, local_files_only=True, trust_remote_code=False)

    def test_incomplete_vocabulary_never_loads_as_an_empty_tokenizer(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "vocab.json.xz").write_bytes(lzma.compress(b"{}"))
            loader = Mock(__name__="Qwen2Tokenizer")
            with self.assertRaises(FileNotFoundError):
                huggingface.load_tokenizer(loader, path)
            loader.from_pretrained.assert_not_called()
