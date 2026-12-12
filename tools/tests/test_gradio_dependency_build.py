"""The Gradio compatibility wheel must preserve the original frontend and verify its inputs."""

import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class GradioDependencyBuildTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "vendor/gradio/build_backend.py"
        spec = importlib.util.spec_from_file_location("aikimi_gradio_build", path)
        self.backend = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.backend)
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source_files = {
            "gradio/__init__.py": b'__version__ = "6.17.3"\n',
            "gradio/routes.py": b"import orjson\nread = orjson.loads\n",
            "gradio/utils.py": (
                b"import orjson\nvalue = orjson.dumps(\n    [1],\n"
                b"    option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_PASSTHROUGH_DATETIME,\n)\n"
            ),
            "gradio/templates/frontend/assets/original.js": b"const source = 'unchanged';\n",
            "gradio-6.17.3.dist-info/METADATA": (path.parent / "UPSTREAM-METADATA").read_bytes(),
            "gradio-6.17.3.dist-info/WHEEL": (path.parent / "UPSTREAM-WHEEL").read_bytes(),
            "gradio-6.17.3.dist-info/licenses/LICENSE": (path.parent / "LICENSE").read_bytes(),
            "gradio-6.17.3.dist-info/RECORD": b"old record\n",
        }
        for suffix in ("py", "pyi"):
            self.source_files[f"gradio/components/json_component.{suffix}"] = (
                b"import orjson\nvalue = orjson.loads(orjson.dumps(\n    [1],\n"
                b"    option=orjson.OPT_SERIALIZE_NUMPY\n    | orjson.OPT_PASSTHROUGH_DATETIME,\n))\n"
            )
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as output:
            for name, content in self.source_files.items():
                output.writestr(name, content)
        self.source = stream.getvalue()
        manifest = dict(self.backend.UPSTREAM, sha256=hashlib.sha256(self.source).hexdigest(), size=len(self.source))
        self.enterContext(patch.object(self.backend, "UPSTREAM", manifest))

    def test_wheel_uses_the_local_json_codec_and_preserves_assets(self):
        filename = self.backend.build_from_upstream(self.source, self.directory)
        self.assertEqual(filename, "gradio-6.17.3+aikimi.2-py3-none-any.whl")
        with zipfile.ZipFile(self.directory / filename) as wheel:
            for name, content in self.source_files.items():
                if name.endswith(("/METADATA", "/RECORD")):
                    continue
                if b"import orjson" in content:
                    patched = wheel.read(name)
                    self.assertIn(b"Modified by Aikimi Forge Neo", patched)
                    self.assertIn(b"from gradio import _aikimi_json", patched)
                    self.assertNotIn(b"orjson", patched)
                    self.assertNotIn(b"option=", patched)
                    compile(patched, name, "exec")
                    continue
                target = name.replace("gradio-6.17.3.dist-info/", "gradio-6.17.3+aikimi.2.dist-info/")
                self.assertEqual(wheel.read(target), content)
            self.assertEqual(wheel.read("gradio/_aikimi_json.py"), (self.backend.ROOT / "_aikimi_json.py").read_bytes())
            metadata = wheel.read("gradio-6.17.3+aikimi.2.dist-info/METADATA").decode("utf-8")
            original = self.source_files["gradio-6.17.3.dist-info/METADATA"].decode("utf-8")
            self.assertEqual(
                metadata,
                original.replace("Version: 6.17.3\n", "Version: 6.17.3+aikimi.2\n")
                .replace("Requires-Dist: pillow<13.0,>=8.0\n", "Requires-Dist: pillow<14.0,>=8.0\n")
                .replace("Requires-Dist: orjson~=3.0\n", ""),
            )
            self.assertIsNone(wheel.testzip())

    def test_corrupt_or_truncated_upstream_wheel_is_rejected(self):
        for source in (self.source[:-1], b"x" + self.source[1:]):
            with self.subTest(size=len(source)), self.assertRaises(ValueError):
                self.backend.build_from_upstream(source, self.directory)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_metadata_preparation_does_not_download_runtime_code(self):
        with patch.object(self.backend, "download_upstream", side_effect=AssertionError("No network for metadata")):
            name = self.backend.prepare_metadata_for_build_wheel(str(self.directory))
        self.assertEqual(name, "gradio-6.17.3+aikimi.2.dist-info")
        metadata = (self.directory / name / "METADATA").read_text(encoding="utf-8")
        self.assertIn("pillow<14.0", metadata)
        self.assertNotIn("Requires-Dist: orjson", metadata)

    def test_json_codec_handles_component_state_and_server_events(self):
        from vendor.gradio import _aikimi_json as codec

        state = {"名前": "猫", "values": np.array([0.5, np.nan, np.inf]), "n": np.int64(12)}
        payload = codec.dumps(state)
        self.assertIsInstance(payload, bytes)
        self.assertEqual(codec.loads(payload), {"名前": "猫", "values": [0.5, None, None], "n": 12})
        self.assertEqual(codec.dumps(object(), default=lambda _: "event"), b'"event"')
        with self.assertRaises(TypeError):
            codec.dumps(object())
        with self.assertRaises(json.JSONDecodeError):
            codec.loads(b"bad input")


if __name__ == "__main__":
    unittest.main()
