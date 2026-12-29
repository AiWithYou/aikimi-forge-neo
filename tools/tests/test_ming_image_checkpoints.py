import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from modules_forge.ming_image import checkpoints


class CheckpointTests(unittest.TestCase):
    def test_escape(self):
        with self.assertRaises(ValueError):
            checkpoints.resolve(Path.cwd(), "../other.safetensors")

    def test_inventories_scan_once_and_read_only_visible_unlinked_files(self):
        official = ("標準モデル", "official")
        dit = {
            "__metadata__": {"config": '{"transformer":{"image_model":"ming_image"}}'},
            "cap_embedder.0.weight": {"shape": [2560]},
            "layers.0.attention.qkv.weight": {"shape": [11520, 3840]},
        }
        text = {
            "thinker.norm.weight": {"shape": [2048]},
            "connector.layers.0.self_attn.q_proj.weight": {"shape": [1536, 768]},
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            directory = root / "checkpoints"
            headers = {
                directory / "z.safetensors": dit,
                directory / "nested/a.safetensors": dit,
                directory / "encoder.safetensors": text,
                directory / "other.safetensors": {"other.weight": {"shape": [1]}},
            }
            link = directory / "link.safetensors"
            junction = directory / "junction"
            for path in (
                *headers,
                directory / ".hidden.safetensors",
                directory / ".hidden/model.safetensors",
                link,
                junction / "nested/model.safetensors",
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            with (
                patch.object(Path, "is_symlink", lambda path: path == link),
                patch.object(Path, "is_junction", lambda path: path == junction),
                patch.object(Path, "rglob", autospec=True, side_effect=Path.rglob) as scan,
                patch.object(checkpoints, "safe_model_root", wraps=checkpoints.safe_model_root) as check,
                patch.object(checkpoints.local_assets, "read_header", side_effect=headers.__getitem__) as read,
            ):
                groups = checkpoints.inventories(root)
                check.assert_called_once_with(directory)
                scan.assert_called_once_with(directory, "*.safetensors")
                self.assertEqual(read.call_args_list, [call(path) for path in sorted(headers)])
                self.assertEqual(
                    groups,
                    {
                        "dit": [
                            official,
                            ("nested/a.safetensors", "nested/a.safetensors"),
                            ("z.safetensors", "z.safetensors"),
                        ],
                        "text": [official, ("encoder.safetensors", "encoder.safetensors")],
                    },
                )
                for role in ("dit", "text"):
                    self.assertEqual(checkpoints.inventory(root, role), groups[role])
                self.assertEqual(checkpoints.inventory(root, "other"), [official])
                for name in ("link.safetensors", "junction/nested/model.safetensors"):
                    with (
                        self.subTest(name=name),
                        self.assertRaisesRegex(checkpoints.MingImageError, "リンクやジャンクション"),
                    ):
                        checkpoints.resolve(root, name)

    def test_inventories_keep_defaults_when_directory_is_unavailable(self):
        official = [("標準モデル", "official")]
        expected = {"dit": official, "text": official}
        with tempfile.TemporaryDirectory() as folder, patch.object(Path, "rglob") as scan:
            root = Path(folder).resolve()
            self.assertEqual(checkpoints.inventories(root), expected)
            self.assertFalse((root / "checkpoints").exists())
            for error in (OSError, checkpoints.MingImageError):
                with self.subTest(error=error), patch.object(checkpoints, "safe_model_root", side_effect=error):
                    self.assertEqual(checkpoints.inventories(root), expected)
            scan.assert_not_called()

    def test_ming_shapes_in_native_and_split_layouts(self):
        for key, shape in (
            ("layers.0.attention.qkv.weight", [11520, 3840]),
            ("layers.0.attention.to_q.weight", [3840, 3840]),
        ):
            header = {
                "__metadata__": {"config": '{"transformer":{"image_model":"ming_image"}}'},
                "cap_embedder.0.weight": {"shape": [2560]},
                key: {"shape": shape},
            }
            with patch.object(checkpoints.local_assets, "read_header", return_value=header):
                self.assertEqual(checkpoints.role("sample"), "dit")
                header[key]["shape"] = [1, 1]
                with self.assertRaises(ValueError):
                    checkpoints.role("sample")

    def test_invalid_metadata_excluded_and_selection_explained(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            path = root / "checkpoints/bad.safetensors"
            path.parent.mkdir()
            path.touch()
            for config in (None, {}, [], "{", "null", '{"transformer":2}'):
                header = {"__metadata__": {"config": config}}
                with (
                    self.subTest(config=config),
                    patch.object(checkpoints.local_assets, "read_header", return_value=header),
                ):
                    self.assertEqual(checkpoints.inventory(root, "dit"), [("標準モデル", "official")])
                    with self.assertRaisesRegex(checkpoints.MingImageError, "config"):
                        checkpoints.bind(root, {"checkpoint": path.name})
