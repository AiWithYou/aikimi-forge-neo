"""Exercise preview callbacks, conditional thumbnail and cover requests, and literal metadata names."""

import ast
import datetime
import hashlib
import html
import json
import os
import tempfile
import threading
import time
import unittest
from base64 import b64decode, b64encode
from collections import OrderedDict
from email.utils import formatdate
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin
from starlette.responses import FileResponse

from modules.file_identity import cache_file_identity

ROOT = Path(__file__).resolve().parents[2]


def load_boundaries():
    namespace = {
        "b64decode": Mock(wraps=b64decode),
        "BytesIO": BytesIO,
        "extra_pages": [],
        "_validated_cover_etags": OrderedDict(),
        "_cover_etags_lock": threading.Lock(),
        "datetime": datetime,
        "html": html,
        "json": json,
        "os": os,
        "Path": Path,
        "HTTPException": HTTPException,
        "Request": Request,
        "FileResponse": FileResponse,
        "Image": Image,
        "PngImagePlugin": PngImagePlugin,
        "opts": SimpleNamespace(enable_pnginfo=True, jpeg_quality=95),
        "image_from_url_text": lambda value: value,
        "read_info_from_image": lambda image: (image.info.get("parameters"), image.info.copy()),
        "allowed_dirs": set(),
        "allowed_preview_extensions": lambda: {"png"},
    }
    for filename, names in (
        ("modules/images.py", {"save_image_with_geninfo"}),
        (
            "modules/ui_extra_networks.py",
            {
                "_UnversionedFileResponse",
                "_matches_etag",
                "path_is_parent",
                "fetch_file",
                "fetch_cover_images",
                "setup_ui",
            },
        ),
        ("modules/sysinfo.py", {"pretty_bytes"}),
    ):
        path = ROOT / filename
        tree = ast.parse(path.read_text(encoding="utf-8"))
        definitions = [
            node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
        ]
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    namespace["sysinfo"] = SimpleNamespace(pretty_bytes=namespace["pretty_bytes"])
    namespace["errors"] = SimpleNamespace(display=lambda error, *_: (_ for _ in ()).throw(error))
    namespace["ui_extra_networks"] = SimpleNamespace(path_is_parent=namespace["path_is_parent"])
    namespace["images"] = SimpleNamespace(
        read_info_from_image=namespace["read_info_from_image"],
        save_image_with_geninfo=namespace["save_image_with_geninfo"],
    )
    namespace["infotext_utils"] = SimpleNamespace(image_from_url_text=namespace["image_from_url_text"])
    path = ROOT / "modules/ui_extra_networks_user_metadata.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "UserMetadataEditor")
    names = {
        "__init__",
        "get_user_metadata",
        "get_card_html",
        "relative_path",
        "get_metadata_table",
        "put_values_into_components",
        "save_preview",
        "write_user_metadata",
    }
    owner.body = [node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=[owner], type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    return namespace


class CoverImageTests(unittest.TestCase):
    route = "/sd_extra_networks/cover-images"

    def setUp(self):
        self.namespace = load_boundaries()
        self.fetch = self.namespace["fetch_cover_images"]
        self.cover = self.png("blue")
        self.metadata = {"ssmd_cover_images": json.dumps([self.cover])}
        self.namespace["extra_pages"].append(SimpleNamespace(name="lora", metadata={"model": self.metadata}))
        app = FastAPI()
        app.add_api_route(self.route, self.fetch, methods=["GET"])
        self.client = self.enterContext(TestClient(app))

    @staticmethod
    def png(color):
        buffer = BytesIO()
        Image.new("RGB", (2, 2), color).save(buffer, format="PNG")
        return b64encode(buffer.getvalue()).decode("ascii")

    def get_cover(self, headers=None, **params):
        return self.client.get(self.route, params={"page": "lora", "item": "model", **params}, headers=headers)

    def test_matching_cover_skips_decoding_and_direct_calls_still_return_the_image(self):
        first = self.get_cover()
        self.assertEqual((first.status_code, first.content), (200, b64decode(self.cover)))
        self.assertEqual(first.headers["content-type"], "image/png")
        etag = first.headers["etag"]
        self.assertRegex(etag, r'^"[0-9a-f]{64}"$')

        self.namespace["b64decode"].reset_mock()
        with patch.object(Image, "open", wraps=Image.open) as open_image:
            for headers in (
                {"If-None-Match": etag},
                {"If-None-Match": f"W/{etag}"},
                {"If-None-Match": f'"old", W/{etag}, "other"'},
                [("If-None-Match", '"old"'), ("If-None-Match", etag)],
                {"If-None-Match": "*"},
            ):
                with self.subTest(headers=headers):
                    cached = self.get_cover(headers)
                    self.assertEqual((cached.status_code, cached.content), (304, b""))
                    self.assertEqual(cached.headers["etag"], etag)
            self.namespace["b64decode"].assert_not_called()
            open_image.assert_not_called()

        direct = self.fetch("lora", "model", 0)
        self.assertEqual((direct.status_code, direct.body, direct.headers["etag"]), (200, first.content, etag))

    def test_changed_cover_returns_new_content_and_etag(self):
        etag = self.get_cover().headers["etag"]
        replacement = self.png("red")
        self.metadata["ssmd_cover_images"] = json.dumps([replacement])
        changed = self.get_cover({"If-None-Match": etag})
        self.assertEqual((changed.status_code, changed.content), (200, b64decode(replacement)))
        self.assertNotEqual(changed.headers["etag"], etag)

    def test_wildcard_checks_page_metadata_and_cover_before_revalidation(self):
        headers = {"If-None-Match": "*"}
        for params in ({"page": "missing"}, {"item": "missing"}, {"index": 1}, {"index": -2}):
            with self.subTest(params=params):
                self.assertEqual(self.get_cover(headers, **params).status_code, 404)
        self.metadata.clear()
        self.assertEqual(self.get_cover(headers).status_code, 404)
        self.namespace["b64decode"].assert_not_called()

    def test_wildcard_never_accepts_invalid_or_unencodable_covers(self):
        headers = {"If-None-Match": "*"}
        for malformed in (None, "null", '{"0":"broken"}'):
            self.metadata["ssmd_cover_images"] = malformed
            with self.subTest(metadata=malformed), self.assertRaises(ValueError):
                self.get_cover(headers)
        for invalid in ("x", b64encode(b"not an image").decode("ascii"), 123):
            self.metadata["ssmd_cover_images"] = json.dumps([invalid])
            with self.subTest(cover=invalid), self.assertRaises(ValueError):
                self.get_cover(headers)

        self.metadata["ssmd_cover_images"] = json.dumps([self.cover])
        with patch.object(Image.Image, "save", side_effect=OSError("encode failed")), self.assertRaises(ValueError):
            self.get_cover(headers)
        self.assertFalse(self.namespace["_validated_cover_etags"])
        validated = self.get_cover(headers)
        self.assertEqual((validated.status_code, validated.content), (304, b""))
        self.assertIn(validated.headers["etag"], self.namespace["_validated_cover_etags"])

    def test_cover_cache_evicts_the_least_recently_used_etag_and_revalidates_it(self):
        self.metadata["ssmd_cover_images"] = json.dumps([self.png((i // 256, i % 256, 0)) for i in range(513)])
        tags = [self.fetch("lora", "model", i).headers["etag"] for i in range(512)]
        self.assertEqual(self.get_cover({"If-None-Match": tags[0]}).status_code, 304)
        newest = self.fetch("lora", "model", 512).headers["etag"]
        cache = self.namespace["_validated_cover_etags"]
        self.assertEqual(list(cache), [*tags[2:], tags[0], newest])
        self.assertEqual(set(cache.values()), {None})

        self.namespace["b64decode"].reset_mock()
        evicted = self.get_cover({"If-None-Match": tags[1]}, index=1)
        self.assertEqual((evicted.status_code, evicted.content, evicted.headers["etag"]), (304, b"", tags[1]))
        self.namespace["b64decode"].assert_called_once()
        self.assertEqual(len(cache), 512)


class TextCells(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cells = []
        self.active = False

    def handle_starttag(self, tag, attrs):
        if tag == "td":
            self.active = True
            self.cells.append("")

    def handle_endtag(self, tag):
        if tag == "td":
            self.active = False

    def handle_data(self, data):
        if self.active:
            self.cells[-1] += data


class ExtraNetworkPreviewBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.namespace = load_boundaries()
        self.folder = tempfile.TemporaryDirectory(prefix="forge-preview-bounds-")
        self.addCleanup(self.folder.cleanup)
        self.base = Path(self.folder.name)
        self.models = self.base / "models"
        self.models.mkdir()
        self.outside = self.base / "models-extra"
        self.outside.mkdir()

    def external_link(self):
        target = self.outside / "protected.png"
        Image.new("RGB", (2, 2), "blue").save(target)
        link = self.models / "escaped.png"
        try:
            link.symlink_to(target)
        except OSError as error:
            self.skipTest(f"symlink creation is unavailable: {error}")
        return link, target

    def test_metadata_serialization_failure_preserves_existing_notes(self):
        self.assert_failed_metadata_save_preserves_notes({"notes": "new", "invalid": object()}, TypeError)

    def test_metadata_replace_failure_preserves_existing_notes_and_cleans_temp(self):
        with patch("modules.atomic_file.os.replace", side_effect=OSError("disk write failed")):
            self.assert_failed_metadata_save_preserves_notes({"notes": "new"}, OSError)

    def assert_failed_metadata_save_preserves_notes(self, metadata, expected_error):
        sidecar = self.models / "model.json"
        original = b'{"notes": "keep this"}'
        sidecar.write_bytes(original)
        updates = []
        page = SimpleNamespace(
            extra_networks_tabname="lora",
            items={"model": {"filename": str(self.models / "model.safetensors")}},
            lister=SimpleNamespace(update_file_entry=updates.append),
        )
        editor = self.namespace["UserMetadataEditor"](None, "txt2img", page)
        with self.assertRaises(expected_error):
            editor.write_user_metadata("model", metadata)
        self.assertEqual(sidecar.read_bytes(), original)
        self.assertEqual(updates, [])
        self.assertEqual(list(self.models.iterdir()), [sidecar])

    def test_model_file_name_is_literal_in_metadata_table(self):
        for name in ("日本語 &copy; &notin;.safetensors", "normal.safetensors"):
            with self.subTest(name=name):
                path = self.models / name
                path.write_bytes(b"model")
                page = SimpleNamespace(
                    extra_networks_tabname="lora",
                    items={name: {"filename": str(path), "description": "original description"}},
                    allowed_directories_for_previews=lambda: [str(self.models)],
                    find_preview=lambda _: None,
                )
                editor = self.namespace["UserMetadataEditor"](None, "txt2img", page)
                values = editor.put_values_into_components(name)
                parser = TextCells()
                parser.feed(values[2])
                self.assertEqual(parser.cells[0], name)
                self.assertEqual(values[0], html.escape(name))
                self.assertEqual(values[1], "original description")

    def test_path_containment_handles_siblings_symlinks_and_windows_case(self):
        contains = self.namespace["path_is_parent"]
        link, target = self.external_link()
        self.assertTrue(contains(str(self.models), str(self.models / "new.png")))
        for path in (target, link):
            with self.subTest(path=path):
                self.assertFalse(contains(str(self.models), str(path)))
        if os.name == "nt":
            self.assertTrue(contains(str(self.models).upper(), str(self.models / "new.png")))
            self.assertFalse(contains(str(self.models), "Z:\\unrelated\\new.png"))

    def thumbnail_client(self):
        self.namespace["allowed_dirs"].add(str(self.models))
        app = FastAPI()
        app.add_api_route("/thumb", self.namespace["fetch_file"], methods=["GET"])
        return self.enterContext(TestClient(app))

    def test_thumbnail_revalidates_before_reading_the_body_or_processing_ranges(self):
        client = self.thumbnail_client()
        path = self.models / "日本語.png"
        Image.new("RGB", (2, 2), "blue").save(path)
        params = {"filename": str(path)}
        first = client.get("/thumb", params=params)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.content, path.read_bytes())
        self.assertEqual(first.headers["content-type"], "image/png")
        etag = first.headers["etag"]
        self.assertEqual(first.headers["last-modified"], formatdate(path.stat().st_mtime, usegmt=True))
        self.assertEqual(first.headers["accept-ranges"], "bytes")

        for headers in (
            {"If-None-Match": etag},
            {"If-None-Match": f"W/{etag}"},
            {"If-None-Match": f'"old", W/{etag}, "other"'},
            [("If-None-Match", '"old"'), ("If-None-Match", etag)],
            {"If-None-Match": "*"},
            {"If-None-Match": "*", "Range": "bytes=999999-"},
        ):
            with self.subTest(headers=headers), patch("anyio.open_file", wraps=anyio.open_file) as open_file:
                cached = client.get("/thumb", params=params, headers=headers)
                self.assertEqual((cached.status_code, cached.content), (304, b""))
                for name in ("etag", "last-modified", "accept-ranges"):
                    self.assertEqual(cached.headers[name], first.headers[name])
                open_file.assert_not_called()

        direct = self.namespace["fetch_file"](str(path))
        self.assertIsInstance(direct, FileResponse)
        self.assertEqual(direct.headers["etag"], etag)
        identity = cache_file_identity(path.resolve())
        self.assertEqual(etag, f'"{hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()}"')

    def test_thumbnail_detects_same_size_rewrites_and_replacements_with_restored_mtime(self):
        client = self.thumbnail_client()
        path = self.models / "preview.png"
        params = {"filename": str(path)}
        Image.new("RGB", (2, 2), "blue").save(path, compress_level=0)
        original = path.stat()
        etag = client.get("/thumb", params=params).headers["etag"]
        for target, color in ((path, "red"), (self.models / "replacement.png", "green")):
            with self.subTest(target=target):
                time.sleep(0.02)  # Let the filesystem change clock advance before restoring mtime.
                Image.new("RGB", (2, 2), color).save(target, compress_level=0)
                os.utime(target, ns=(original.st_atime_ns, original.st_mtime_ns))
                if target != path:
                    target.replace(path)
                self.assertEqual(path.stat().st_size, original.st_size)
                self.assertEqual(path.stat().st_mtime_ns, original.st_mtime_ns)
                response = client.get("/thumb", params=params, headers={"If-None-Match": etag})
                self.assertEqual((response.status_code, response.content), (200, path.read_bytes()))
                self.assertNotEqual(response.headers["etag"], etag)
                etag = response.headers["etag"]

    def test_thumbnail_validates_paths_and_extensions_before_matching_wildcard(self):
        client = self.thumbnail_client()
        headers = {"If-None-Match": "*"}
        with patch("modules.file_identity.cache_file_identity") as identify:
            missing = client.get("/thumb", params={"filename": str(self.models / "missing.png")}, headers=headers)
            self.assertEqual(missing.status_code, 404)
            for path in (self.outside / "protected.png", self.models / "model.safetensors"):
                path.write_bytes(b"protected")
                with self.subTest(path=path), self.assertRaises(ValueError):
                    client.get("/thumb", params={"filename": str(path)}, headers=headers)
            identify.assert_not_called()

    def test_thumbnail_rejects_invalid_symlinks_and_serves_valid_internal_symlink(self):
        client = self.thumbnail_client()
        link, target = self.external_link()
        weights = self.models / "model.safetensors"
        weights.write_bytes(b"model weights must remain unchanged")
        disguised = self.models / "disguised.png"
        disguised.symlink_to(weights)
        internal = self.models / "internal.png"
        internal.write_bytes(target.read_bytes())
        alias = self.models / "alias.png"
        alias.symlink_to(internal)
        with patch("modules.file_identity.cache_file_identity") as identify:
            for path in (link, disguised):
                for headers in (None, {"If-None-Match": "*"}):
                    with self.subTest(path=path, headers=headers), self.assertRaises(ValueError):
                        client.get("/thumb", params={"filename": str(path)}, headers=headers)
            identify.assert_not_called()
        first = client.get("/thumb", params={"filename": str(alias)})
        self.assertEqual((first.status_code, first.content), (200, internal.read_bytes()))
        cached = client.get("/thumb", params={"filename": str(alias)}, headers={"If-None-Match": first.headers["etag"]})
        self.assertEqual((cached.status_code, cached.content), (304, b""))

    def test_thumbnail_without_change_time_never_emits_or_matches_an_etag(self):
        client = self.thumbnail_client()
        path = self.models / "preview.png"
        path.write_bytes(b"preview")
        params = {"filename": str(path)}
        etag = client.get("/thumb", params=params).headers["etag"]
        identity = (*cache_file_identity(path)[:-1], None)
        with patch("modules.file_identity.cache_file_identity", return_value=identity):
            for headers in (
                {"If-None-Match": "*"},
                {"If-None-Match": etag},
                {"Range": "bytes=0-2", "If-Range": etag},
            ):
                with self.subTest(headers=headers):
                    response = client.get("/thumb", params=params, headers=headers)
                    self.assertEqual((response.status_code, response.content), (200, b"preview"))
                    self.assertNotIn("etag", response.headers)
            modified = formatdate(path.stat().st_mtime, usegmt=True)
            for headers in ({"Range": "bytes=0-2"}, {"Range": "bytes=0-2", "If-Range": modified}):
                with self.subTest(headers=headers):
                    partial = client.get("/thumb", params=params, headers=headers)
                    self.assertEqual((partial.status_code, partial.content), (206, b"pre"))
                    self.assertNotIn("etag", partial.headers)

    def test_thumbnail_keeps_range_and_if_range_for_images_and_videos(self):
        client = self.thumbnail_client()
        self.namespace["allowed_preview_extensions"] = lambda: {"png", "mp4"}
        for ext in ("png", "mp4"):
            with self.subTest(ext=ext):
                path = self.models / f"preview.{ext}"
                path.write_bytes(b"0123456789")
                params = {"filename": str(path)}
                first = client.get("/thumb", params=params)
                etag = first.headers["etag"]
                for validator in (etag, first.headers["last-modified"]):
                    headers = {"Range": "bytes=1-3", "If-Range": validator, "If-None-Match": '"old"'}
                    partial = client.get("/thumb", params=params, headers=headers)
                    self.assertEqual((partial.status_code, partial.content), (206, b"123"))
                    self.assertEqual(partial.headers["content-range"], "bytes 1-3/10")
                    self.assertEqual(partial.headers["etag"], etag)
                stale = client.get("/thumb", params=params, headers={"Range": "bytes=1-3", "If-Range": '"old"'})
                self.assertEqual((stale.status_code, stale.content), (200, first.content))
                invalid = client.get("/thumb", params=params, headers={"Range": "bytes=10-"})
                self.assertEqual(invalid.status_code, 416)
                self.assertEqual(invalid.headers["content-range"], "bytes */10")

    def test_preview_save_callback_keeps_sibling_and_symlink_targets(self):
        link, target = self.external_link()
        original = target.read_bytes()
        callbacks = []
        page = SimpleNamespace(
            allowed_directories_for_previews=lambda: [str(self.models)], create_html=lambda _: "cards"
        )
        ui = SimpleNamespace(
            stored_extra_pages=[page],
            pages=[],
            user_metadata_editors=[],
            tabname="txt2img",
            preview_target_filename=object(),
            button_save_preview=SimpleNamespace(click=lambda **kwargs: callbacks.append(kwargs["fn"])),
        )
        self.namespace["setup_ui"](ui, object())
        image = Image.new("RGB", (3, 3), "red")
        image.info["parameters"] = "literal generation info"
        for path in (target, link):
            with self.subTest(path=path), self.assertRaises(AssertionError):
                callbacks[0](0, [image], str(path))
        self.assertEqual(target.read_bytes(), original)
        valid = self.models / "new.png"
        self.assertEqual(callbacks[0](0, [image], str(valid)), ["cards"])
        with Image.open(valid) as saved:
            self.assertEqual(saved.size, image.size)
            self.assertEqual(saved.info["parameters"], image.info["parameters"])

    def test_preview_symlink_cannot_disguise_model_weights_as_png(self):
        target = self.models / "model.safetensors"
        target.write_bytes(b"model weights must remain unchanged")
        link = self.models / "model.png"
        try:
            link.symlink_to(target)
        except OSError as error:
            self.skipTest(f"symlink creation is unavailable: {error}")
        self.namespace["allowed_dirs"].add(str(self.models))
        with self.subTest(action="read"), self.assertRaises(ValueError):
            self.namespace["fetch_file"](str(link))
        callbacks = []
        page = SimpleNamespace(
            allowed_directories_for_previews=lambda: [str(self.models)], create_html=lambda _: "cards"
        )
        ui = SimpleNamespace(
            stored_extra_pages=[page],
            pages=[],
            user_metadata_editors=[],
            tabname="txt2img",
            preview_target_filename=object(),
            button_save_preview=SimpleNamespace(click=lambda **kwargs: callbacks.append(kwargs["fn"])),
        )
        self.namespace["setup_ui"](ui, object())
        with self.subTest(action="write"), self.assertRaises(KeyError):
            callbacks[0](0, [Image.new("RGB", (2, 2), "red")], str(link))
        self.assertEqual(target.read_bytes(), b"model weights must remain unchanged")

    def test_modern_preview_editor_rejects_external_link_and_keeps_valid_save(self):
        link, target = self.external_link()
        original = target.read_bytes()
        updates = []
        item = {"filename": str(self.models / "model.safetensors"), "local_preview": str(link)}
        page = SimpleNamespace(
            extra_networks_tabname="lora",
            items={"model": item},
            allowed_directories_for_previews=lambda: [str(self.models)],
            find_preview=lambda _: None,
            lister=SimpleNamespace(update_file_entry=updates.append),
        )
        editor = self.namespace["UserMetadataEditor"](None, "txt2img", page)
        image = Image.new("RGB", (3, 3), "red")
        image.info["parameters"] = "日本語 generation info"
        with self.assertRaises(AssertionError):
            editor.save_preview(0, [image], "model")
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(updates, [])
        valid = self.models / "new.png"
        item["local_preview"] = str(valid)
        self.assertEqual(editor.save_preview(0, [image], "model")[1], "")
        with Image.open(valid) as saved:
            self.assertEqual(saved.size, image.size)
            self.assertEqual(saved.info["parameters"], image.info["parameters"])
        self.assertEqual(updates, [str(valid)])

    def test_metadata_sidecar_cannot_write_through_external_symlink(self):
        target = self.outside / "protected.json"
        original = b'{"original": true}'
        target.write_bytes(original)
        sidecar = self.models / "model.json"
        try:
            sidecar.symlink_to(target)
        except OSError as error:
            self.skipTest(f"symlink creation is unavailable: {error}")
        updates = []
        item = {"filename": str(self.models / "model.safetensors")}
        page = SimpleNamespace(
            extra_networks_tabname="lora",
            items={"model": item},
            lister=SimpleNamespace(update_file_entry=updates.append),
        )
        editor = self.namespace["UserMetadataEditor"](None, "txt2img", page)
        with self.assertRaises(AssertionError):
            editor.write_user_metadata("model", {"notes": "日本語"})
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(updates, [])
        sidecar.unlink()
        editor.write_user_metadata("model", {"notes": "日本語"})
        self.assertEqual(json.loads(sidecar.read_text(encoding="utf-8")), {"notes": "日本語"})
        self.assertEqual(updates, [str(sidecar)])
        item["filename"] = str(self.outside / "explicit-external-model.safetensors")
        editor.write_user_metadata("model", {"notes": "external model sidecar"})
        external_sidecar = self.outside / "explicit-external-model.json"
        self.assertEqual(json.loads(external_sidecar.read_text(encoding="utf-8")), {"notes": "external model sidecar"})

    def test_registered_editor_links_cannot_overwrite_model_weights(self):
        target = self.models / "model.safetensors"
        original = b"model weights must remain unchanged"
        target.write_bytes(original)
        preview = self.models / "model.png"
        sidecar = self.models / "model.json"
        try:
            preview.symlink_to(target)
            sidecar.symlink_to(target)
        except OSError as error:
            self.skipTest(f"symlink creation is unavailable: {error}")
        updates = []
        item = {"filename": str(target), "local_preview": str(preview)}
        page = SimpleNamespace(
            extra_networks_tabname="lora",
            items={"model": item},
            allowed_directories_for_previews=lambda: [str(self.models)],
            lister=SimpleNamespace(update_file_entry=updates.append),
        )
        editor = self.namespace["UserMetadataEditor"](None, "txt2img", page)
        with self.subTest(action="preview"), self.assertRaises(KeyError):
            editor.save_preview(0, [Image.new("RGB", (2, 2), "red")], "model")
        with self.subTest(action="metadata"), self.assertRaises(AssertionError):
            editor.write_user_metadata("model", {"notes": "日本語"})
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(updates, [])
