import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, PngImagePlugin


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_managed_path_resolves_root_and_target_once(self):
        from modules_forge.workspace_store import managed_path

        root = self.root.resolve()
        target = root / "outputs/clip.wav"
        with mock.patch.object(Path, "resolve", autospec=True, side_effect=Path.resolve) as resolve:
            self.assertEqual(managed_path(root, "outputs/clip.wav"), target)
        self.assertEqual(resolve.call_args_list, [mock.call(root), mock.call(target)])

    def test_gallery_resolves_root_once_through_page_revalidation(self):
        from modules_forge.aikimi_gallery import Gallery

        gallery = Gallery(self.root)
        key = "outputs/album/clip.wav"
        target = gallery.root / key
        target.parent.mkdir(parents=True)
        target.touch()
        target.with_name("project.json").write_text('{"prompt":"ocean"}')
        gallery.favorite(key, True)
        with mock.patch.object(Path, "resolve", autospec=True, side_effect=Path.resolve) as resolve:
            (item,) = gallery.list_items(query="ocean", favorites=True)["items"]
        self.assertEqual(item["id"], key)
        self.assertTrue(item["favorite"])
        self.assertEqual(item["metadata"]["prompt"], "ocean")
        self.assertEqual(sum(call.args[0] == gallery.root for call in resolve.call_args_list), 1)

    def test_resolved_root_is_local_to_each_thread(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        from modules_forge.workspace_store import managed_path, resolved_root

        roots = [self.root.resolve() / name for name in ("east", "west")]
        for root in roots:
            root.mkdir()
        barrier = Barrier(2, timeout=5)

        def check(root):
            with resolved_root(root):
                barrier.wait()
                path = managed_path(root, "clip.wav")
                barrier.wait()
                return path

        with (
            mock.patch.object(Path, "resolve", autospec=True, side_effect=Path.resolve) as resolve,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            paths = list(pool.map(check, roots))
        self.assertEqual(paths, [root / "clip.wav" for root in roots])
        self.assertCountEqual([call.args[0] for call in resolve.call_args_list], roots + paths)

    def test_gallery_rejects_replaced_root_for_listing_and_favorite_updates(self):
        from modules_forge import aikimi_gallery

        root = self.root.resolve() / "gallery"
        root.mkdir()
        gallery = aikimi_gallery.Gallery(root)
        moved = root.rename(root.with_name("moved"))
        self._link_directory(moved, root)
        with mock.patch.object(aikimi_gallery, "read_json") as read, self.assertRaises(ValueError):
            gallery.list_items()
        read.assert_not_called()
        with self.assertRaisesRegex(ValueError, "管理対象外"):
            gallery._favorites()

    def test_gallery_rechecks_root_when_it_becomes_a_link_during_listing(self):
        from modules_forge.aikimi_gallery import Gallery
        from modules_forge.workspace_store import managed_path

        root = self.root / "gallery"
        (root / "outputs").mkdir(parents=True)
        (root / "outputs/clip.wav").touch()
        gallery = Gallery(root)
        scan = gallery._scan

        def replace_after_scan():
            yield from scan()
            moved = root.rename(self.root / "moved")
            self._link_directory(moved, root)
            with self.assertRaises(ValueError):
                managed_path(gallery.root, "outputs/clip.wav")

        with mock.patch.object(gallery, "_scan", replace_after_scan):
            self.assertEqual(gallery.list_items()["items"], [])

    def test_managed_path_rejects_linked_segments_with_resolved_root(self):
        from modules_forge.workspace_store import managed_path, resolved_root

        with resolved_root(self.root) as root:
            folder = root / "album"
            folder.mkdir()
            target = folder / "clip.wav"
            target.touch()
            self._link_directory(folder, root / "redirect")
            with self.assertRaises(ValueError):
                managed_path(root, "redirect/clip.wav")
            try:
                (root / "link.wav").symlink_to(target)
            except OSError as error:
                if getattr(error, "winerror", None) == 1314:
                    self.skipTest("Windows symlink privilege is unavailable")
                raise
            with self.assertRaises(ValueError):
                managed_path(root, "link.wav")

    def test_gallery_actions_and_metadata(self):
        from modules_forge.aikimi_gallery import Gallery

        file = self.root / "outputs/moss-image/job/output.png"
        file.parent.mkdir(parents=True)
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("parameters", "sky\nNegative prompt: noise\nSteps: 20, Seed: 7, Model: blue")
        Image.new("RGB", (1, 1)).save(file, pnginfo=metadata)
        gallery = Gallery(self.root)
        (item,) = gallery.list_items(query="sky", media="image", studio="moss_image")["items"]
        self.assertEqual(item["metadata"]["seed"], "7")
        self.assertNotIn(str(self.root), json.dumps(item))
        gallery.favorite(item["id"], True)
        self.assertEqual(gallery.list_items(favorites=True)["total"], 1)
        gallery.quarantine(item["id"])
        self.assertFalse(file.exists())
        self.assertEqual(gallery.list_items()["total"], 0)

    def test_gallery_validates_only_page_files_when_listing_many_favorites(self):
        import os

        from modules_forge import aikimi_gallery

        gallery = aikimi_gallery.Gallery(self.root)
        (self.root / "outputs").mkdir()
        keys = [f"outputs/clip-{i}.wav" for i in range(200)]
        for index, key in enumerate(keys):
            path = self.root / key
            path.touch()
            os.utime(path, (index, index))
        starred = keys[::2]
        state = gallery.favorites_path
        state.parent.mkdir(parents=True)
        state.write_text(json.dumps(starred))
        for favorites, expected in ((False, keys), (True, starred)):
            page_keys = expected[3:7]
            with (
                self.subTest(favorites=favorites),
                mock.patch.object(aikimi_gallery, "managed_path", wraps=aikimi_gallery.managed_path) as validate,
            ):
                page = gallery.list_items(favorites=favorites, order="oldest", offset=3, limit=4)
                self.assertEqual(page["total"], len(expected))
                self.assertFalse(page["truncated"])
                self.assertEqual([item["id"] for item in page["items"]], page_keys)
                self.assertEqual([item["favorite"] for item in page["items"]], [key in starred for key in page_keys])
                directories = ["outputs"] if favorites else ["output", "outputs"]
                self.assertCountEqual(
                    [call.args[1] for call in validate.call_args_list],
                    [state.relative_to(gallery.root).as_posix(), *directories, *page_keys],
                )

    def test_gallery_listing_rejects_invalid_favorites_and_filters_job_inputs(self):
        from modules_forge.aikimi_gallery import Gallery

        gallery = Gallery(self.root)
        state = gallery.favorites_path
        state.parent.mkdir(parents=True)
        for values in ({}, ["outputs/a.png"] * 4097):
            state.write_text(json.dumps(values))
            with self.subTest(count=len(values)), self.assertRaisesRegex(ValueError, "お気に入りの形式"):
                gallery.list_items()
        for key in ("../outside.png", "outputs/bad?.png", "outputs/NUL.png", None):
            state.write_text(json.dumps([key]))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "無効な識別子"):
                gallery.list_items()
        state.write_text(json.dumps(["outputs/moss-image/job/reference-0.png", "outputs/a.png"]))
        self.assertEqual(gallery._favorites_for_listing(), {"outputs/a.png"})

    def test_gallery_skips_a_favorite_replaced_by_a_symlink_only_for_listing(self):
        from modules_forge.aikimi_gallery import Gallery

        gallery = Gallery(self.root)
        (self.root / "outputs").mkdir()
        good, replaced = "outputs/good.png", "outputs/replaced.png"
        for key in (good, replaced):
            Image.new("RGB", (1, 1)).save(self.root / key)
            gallery.favorite(key, True)
        path = self.root / replaced
        target = path.rename(self.root / "private.png")
        try:
            path.symlink_to(target)
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                self.skipTest("Windows symlink privilege is unavailable")
            raise
        for favorites in (False, True):
            with self.subTest(favorites=favorites):
                page = gallery.list_items(favorites=favorites)
                self.assertEqual(page["total"], 1)
                self.assertEqual([item["id"] for item in page["items"]], [good])
                self.assertTrue(page["items"][0]["favorite"])
        for operation in (
            gallery.media_path, gallery.thumbnail, lambda key: gallery.favorite(key, False), gallery.quarantine
        ):
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, "リンク"):
                operation(replaced)

    def test_gallery_writes_revalidate_all_saved_favorites(self):
        from modules_forge import aikimi_gallery

        gallery = aikimi_gallery.Gallery(self.root)
        (self.root / "outputs").mkdir()
        saved = ["outputs/a.wav", "outputs/b.wav"]
        target = "outputs/c.wav"
        for key in [*saved, target]:
            (self.root / key).touch()
        for key in saved:
            gallery.favorite(key, True)
        for operation in (lambda: gallery.favorite(target, True), lambda: gallery.quarantine(target)):
            with (
                self.subTest(operation=operation),
                mock.patch.object(gallery, "_favorites", wraps=gallery._favorites) as read,
                mock.patch.object(aikimi_gallery, "managed_path", wraps=aikimi_gallery.managed_path) as validate,
            ):
                operation()
                read.assert_called_once_with()
                for key in saved:
                    validate.assert_any_call(gallery.root, key)

    def test_gallery_reuses_metadata_across_large_searches(self):
        from modules_forge import aikimi_gallery as gallery

        folder = self.root / "outputs"
        folder.mkdir()
        resolved_folder = folder.resolve()
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("parameters", "ocean\nSteps: 20")
        image = folder / "0.png"
        Image.new("RGB", (1, 1)).save(image, pnginfo=metadata)
        png = image.read_bytes()
        for index in range(300):
            (folder / f"{index}.png").write_bytes(png)
            (folder / f"{index}.json").write_text(json.dumps({"model": f"coral-{index}", "seed": index}))
        gallery._METADATA_CACHE.clear()
        with (
            mock.patch.object(gallery, "open_regular", wraps=gallery.open_regular) as opened,
            mock.patch.object(gallery, "read_json", wraps=gallery.read_json) as read,
        ):
            first = gallery.Gallery(self.root).list_items(query="ocean", limit=40)
            self.assertEqual(first["total"], 300)
            first_opens = sum(call.args[0].parent == resolved_folder for call in opened.call_args_list)
            first_reads = sum(call.args[0].parent == resolved_folder for call in read.call_args_list)
            self.assertEqual((first_opens, first_reads), (300, 300))
            opened.reset_mock()
            read.reset_mock()
            second = gallery.Gallery(self.root).list_items(query="ocean", limit=40)
            second_opens = sum(call.args[0].parent == resolved_folder for call in opened.call_args_list)
            second_reads = sum(call.args[0].parent == resolved_folder for call in read.call_args_list)
        self.assertEqual((second_opens, second_reads), (0, 0))
        self.assertEqual(second, first)

    def test_gallery_reuses_shared_sidecars_only_during_each_folder_search(self):
        from collections import Counter

        from modules_forge import aikimi_gallery as gallery

        instance = gallery.Gallery(self.root)
        expected = Counter()
        for album in ("east", "west"):
            folder = instance.root / "outputs" / album
            folder.mkdir(parents=True)
            for index in range(3):
                (folder / f"{index}.wav").touch()
            for name in gallery._SHARED_SIDECARS:
                sidecar = folder / name
                sidecar.write_text("{" if name == "result.json" else json.dumps({"prompt": f"coral {album}"}))
                expected[sidecar] += 1

        page = instance.list_items(query="coral", limit=4)
        self.assertEqual(page["total"], 6)
        for item in page["items"]:
            path = instance.root / item["id"]
            self.assertEqual(item["metadata"]["prompt"], f"coral {path.parent.name}")
            expected.update(path.with_name(name) for name in gallery._SHARED_SIDECARS)

        with (
            mock.patch.object(gallery, "managed_path", wraps=gallery.managed_path) as validate,
            mock.patch.object(Path, "stat", autospec=True, side_effect=Path.stat) as stats,
            mock.patch.object(gallery, "_sidecar_fields", wraps=gallery._sidecar_fields) as fields,
        ):
            self.assertEqual(instance.list_items(query="coral", limit=4), page)
        checked = (instance.root / call.args[1] for call in validate.call_args_list)
        followed = (call.args[0] for call in stats.call_args_list if call.kwargs.get("follow_symlinks", True))
        self.assertEqual(Counter(path for path in checked if path in expected), expected)
        self.assertEqual(Counter(path for path in followed if path in expected), expected)
        self.assertEqual(Counter(call.args[0] for call in fields.call_args_list), expected)

        (instance.root / "outputs/east/result.json").write_text('{"prompt":"new reef"}')
        (instance.root / "outputs/west/studio-result.json").write_text('{"prompt":"deep sea"}')
        self.assertEqual(instance.list_items(query="new reef")["total"], 3)
        self.assertEqual(instance.list_items(query="deep sea")["total"], 3)
        self.assertEqual(instance.list_items(query="coral")["total"], 0)

    def test_gallery_merges_shared_fields_into_independent_metadata(self):
        from modules_forge.aikimi_gallery import Gallery

        instance = Gallery(self.root)
        folder = instance.root / "outputs"
        folder.mkdir()
        (folder / "project.json").write_text('{"prompt":"base","model":"sky token=hidden","text":"/opt/private"}')
        (folder / "result.json").write_text('{"prompt":"shared","seed":1}')
        (folder / "clip.json").write_text('{"prompt":"individual","seed":2}')
        (folder / "clip.wav").touch()
        (folder / "plain.wav").touch()
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("parameters", "embedded\nSteps: 10, Seed: 3")
        Image.new("RGB", (1, 1)).save(folder / "clip.png", pnginfo=metadata)
        files = {path.name: (instance.root / path, info, lookup) for path, info, lookup in instance._scan()}
        cache = {}
        png = instance._metadata(*files["clip.png"], shared_cache=cache)
        self.assertEqual((png["prompt"], png["seed"]), ("embedded", "3"))
        png.clear()
        clip = instance._metadata(*files["clip.wav"], shared_cache=cache)
        self.assertEqual((clip["prompt"], clip["seed"]), ("individual", "2"))
        clip["model"] = "changed"
        plain = instance._metadata(*files["plain.wav"], shared_cache=cache)
        self.assertEqual(plain, {"prompt": "shared", "seed": "1", "model": "sky token=<redacted>", "text": ""})
        self.assertNotIn("clip.json", cache)

    def test_gallery_revalidates_shared_sidecars_after_search(self):
        from modules_forge.aikimi_gallery import Gallery

        instance = Gallery(self.root)
        folder = instance.root / "outputs"
        folder.mkdir()
        (folder / "clip.wav").touch()
        project = folder / "project.json"
        project.write_text('{"model":"old"}')
        result = folder / "result.json"
        result.write_text('{"prompt":"ocean"}')
        replacement = instance.root / "new.json"
        replacement.write_text('{"prompt":"river"}')
        other = instance.root / "other"
        other.mkdir()
        scan = instance._scan

        def replace_after_scan():
            yield from scan()
            target = project.rename(other / "linked.json")
            try:
                project.symlink_to(target)
            except OSError:
                self._link_directory(other, project)
            replacement.replace(result)

        with mock.patch.object(instance, "_scan", replace_after_scan):
            (item,) = instance.list_items(query="ocean")["items"]
        self.assertEqual(item["metadata"], {"prompt": "river"})

    def test_gallery_metadata_cache_bounds_and_copies(self):
        from modules_forge.aikimi_gallery import _MetadataCache

        cache = _MetadataCache(max_entries=2)
        fields = {"prompt": "ocean"}
        cache.put(("a",), fields)
        fields.clear()
        cache.put(("b",), {})
        cached = cache.get(("a",))
        self.assertEqual(cached, {"prompt": "ocean"})
        cached.clear()
        cache.put(("c",), {})
        self.assertIsNone(cache.get(("b",)))
        self.assertEqual(cache.get(("a",)), {"prompt": "ocean"})
        self.assertEqual(cache.get(("c",)), {})

        cache = _MetadataCache(max_bytes=3000)
        for key in ("a", "b", "b"):
            cache.put((key,), {"prompt": "x" * 1500})
        self.assertIsNone(cache.get(("a",)))
        self.assertIsNotNone(cache.get(("b",)))
        self.assertLessEqual(cache._bytes, 3000)
        cache = _MetadataCache()
        cache.put(("large",), {"prompt": "x" * (64 * 1024 + 1)})
        cache.put(("utf8",), {"prompt": "海" * 12000, "negative_prompt": "空" * 12000})
        self.assertIsNone(cache.get(("large",)))
        self.assertIsNone(cache.get(("utf8",)))
        self.assertEqual(cache._bytes, 0)

    def test_gallery_refreshes_modified_and_replaced_metadata(self):
        import os

        from modules_forge import aikimi_gallery as gallery

        image = self.root / "outputs/scene.png"
        image.parent.mkdir()
        sidecar = image.with_suffix(".json")
        gallery._METADATA_CACHE.clear()
        instance = gallery.Gallery(self.root)
        for change, prompt, seed in (("initial", "sky", 1), ("modify", "sea cloud", 2), ("replace", "golden sunrise", 3)):
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("parameters", prompt + "\nSteps: 20")
            for path in (image, sidecar):
                previous = path.stat() if path.exists() else None
                target = path.with_stem("new") if change == "replace" else path
                if path == image:
                    Image.new("RGB", (1, 1)).save(target, pnginfo=metadata)
                else:
                    target.write_text(json.dumps({"seed": seed}))
                if change == "modify" and previous:
                    os.utime(target, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1_000_000_000))
                elif change == "replace" and previous:
                    os.utime(target, ns=(previous.st_atime_ns, previous.st_mtime_ns))
                if target != path:
                    target.replace(path)
            with self.subTest(change=change):
                fields = instance.list_items()["items"][0]["metadata"]
                self.assertEqual((fields["prompt"], fields["seed"]), (prompt, str(seed)))

    def test_gallery_caches_only_sanitized_public_fields(self):
        from modules_forge import aikimi_gallery as gallery

        path = self.root / "outputs/scene.png"
        path.parent.mkdir()
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("parameters", "ocean token=hidden\nSteps: 20")
        Image.new("RGB", (1, 1)).save(path, pnginfo=metadata)
        path.with_suffix(".json").write_text('{"model":"coral","text":"/opt/private","other":"hidden"}')
        gallery._METADATA_CACHE.clear()
        instance = gallery.Gallery(self.root)
        with mock.patch.object(gallery._METADATA_CACHE, "put", wraps=gallery._METADATA_CACHE.put) as put:
            self.assertEqual(instance.list_items(query="coral")["total"], 1)
            self.assertCountEqual(
                [call.args[1] for call in put.call_args_list],
                [
                    {"model": "coral", "text": ""},
                    {"prompt": "ocean token=<redacted>", "negative_prompt": "", "steps": "20"},
                ],
            )
        sidecar = path.with_suffix(".json").resolve()
        original_read_json = gallery.read_json

        def forbid_sidecar(target, *args, **kwargs):
            if target == sidecar:
                raise PermissionError
            return original_read_json(target, *args, **kwargs)

        with (
            mock.patch.object(gallery, "managed_path", wraps=gallery.managed_path) as validate,
            mock.patch.object(gallery, "open_regular", side_effect=PermissionError),
            mock.patch.object(gallery, "read_json", side_effect=forbid_sidecar),
        ):
            self.assertEqual(instance.list_items(query="ocean")["total"], 1)
            validate.assert_any_call(instance.root, "outputs/scene.json")

    def test_gallery_metadata_cache_handles_concurrent_searches(self):
        from concurrent.futures import ThreadPoolExecutor

        from modules_forge import aikimi_gallery as gallery

        folder = self.root / "outputs"
        folder.mkdir()
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("parameters", "horizon\nSteps: 10")
        image = folder / "0.png"
        Image.new("RGB", (1, 1)).save(image, pnginfo=metadata)
        png = image.read_bytes()
        for index in range(80):
            (folder / f"{index}.png").write_bytes(png)
            (folder / f"{index}.json").write_text(json.dumps({"seed": index}))
        gallery._METADATA_CACHE.clear()
        instance = gallery.Gallery(self.root)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: instance.list_items(query="horizon", limit=10), range(16)))
        expected = results[0]
        self.assertEqual(expected["total"], 80)
        for result in results[1:]:
            self.assertEqual(result, expected)
        self.assertLessEqual(len(gallery._METADATA_CACHE._entries), gallery._METADATA_CACHE._max_entries)
        self.assertLessEqual(
            gallery._METADATA_CACHE._bytes + __import__("sys").getsizeof(gallery._METADATA_CACHE._entries),
            gallery._METADATA_CACHE._max_bytes,
        )

    def test_gallery_skips_caching_when_file_changes_during_read(self):
        from modules_forge import aikimi_gallery as gallery

        path = self.root / "outputs/scene.png"
        path.parent.mkdir()
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("parameters", "ocean\nSteps: 20")
        Image.new("RGB", (1, 1)).save(path, pnginfo=metadata)
        sidecar = path.with_suffix(".json")
        sidecar.write_text('{"prompt":"coral"}')
        path = path.resolve()
        sidecar = sidecar.resolve()
        gallery._METADATA_CACHE.clear()
        info_png = path.stat()
        info_json = sidecar.stat()
        with mock.patch.object(gallery._METADATA_CACHE, "put", wraps=gallery._METADATA_CACHE.put) as put:
            gallery._png_fields(path, info_png.st_size + 1, info_png.st_mtime_ns)
            gallery._sidecar_fields(
                sidecar, (info_json.st_mtime_ns, info_json.st_ctime_ns, info_json.st_size + 1, info_json.st_ino)
            )
        put.assert_not_called()

    def test_gallery_validates_only_page_files_and_existing_sidecars(self):
        from unittest.mock import patch

        from modules_forge import aikimi_gallery

        folder = self.root / "outputs"
        folder.mkdir()
        for index in range(12):
            (folder / f"clip-{index}.wav").touch()
        gallery = aikimi_gallery.Gallery(self.root)
        with patch.object(aikimi_gallery, "managed_path", wraps=aikimi_gallery.managed_path) as validate:
            def checked_files():
                return [call.args[1] for call in validate.call_args_list if call.args[1].startswith("outputs/")]

            page = gallery.list_items(offset=3, limit=2)
            self.assertEqual(page["total"], 12)
            self.assertEqual(len(page["items"]), 2)
            self.assertCountEqual(checked_files(), [item["id"] for item in page["items"]])
            validate.reset_mock()
            self.assertEqual(gallery.list_items(query="ocean")["total"], 0)
            self.assertEqual(checked_files(), [])

            (folder / "clip-3.json").write_text('{"prompt":"ocean"}')
            validate.reset_mock()
            (item,) = gallery.list_items(query="ocean")["items"]
            self.assertEqual(item["id"], "outputs/clip-3.wav")
            self.assertEqual(set(checked_files()), {"outputs/clip-3.wav", "outputs/clip-3.json"})

    def test_gallery_finds_metadata_past_the_directory_scan_limit(self):
        import os
        from contextlib import nullcontext
        from unittest.mock import patch

        from modules_forge import aikimi_gallery

        folder = self.root / "outputs"
        folder.mkdir()
        (folder / "clip.wav").touch()
        (folder / "result.json").write_text('{"prompt":"ocean"}')
        with os.scandir(folder) as entries:
            ordered = sorted(entries, key=lambda entry: entry.name)
        with (
            patch.object(aikimi_gallery, "MAX_SCAN_ENTRIES", 1),
            patch.object(os, "scandir", return_value=nullcontext(iter(ordered))),
        ):
            result = aikimi_gallery.Gallery(self.root).list_items(query="ocean")
        self.assertTrue(result["truncated"])
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["items"][0]["metadata"]["prompt"], "ocean")

    def test_gallery_rechecks_page_after_directory_becomes_a_link(self):
        from unittest.mock import patch

        from modules_forge.aikimi_gallery import Gallery

        folder = self.root / "outputs" / "album"
        folder.mkdir(parents=True)
        (folder / "clip.wav").touch()
        other = self.root / "other"
        gallery = Gallery(self.root)
        scan = gallery._scan

        def replace_after_scan():
            yield from scan()
            folder.rename(other)
            self._link_directory(other, folder)

        with patch.object(gallery, "_scan", replace_after_scan):
            self.assertEqual(gallery.list_items()["items"], [])

    def test_gallery_rejects_symlinks_and_windows_reparse_files_before_search(self):
        import stat
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from modules_forge import aikimi_gallery

        folder = self.root / "outputs"
        folder.mkdir()
        entries = []
        for name, mode, attributes in (("link.png", stat.S_IFLNK, 0), ("reparse.png", stat.S_IFREG, 0x400)):
            (folder / name).touch()
            entry = Mock()
            entry.name = name
            entry.is_dir.return_value = False
            entry.stat.return_value = SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
            entries.append(entry)
        gallery = aikimi_gallery.Gallery(self.root)
        with (
            patch.object(aikimi_gallery.os, "scandir", side_effect=[nullcontext(iter(entries)), FileNotFoundError()]),
            patch.object(gallery, "_metadata", side_effect=AssertionError("unsafe metadata read")),
        ):
            self.assertEqual(gallery.list_items(query="secret")["total"], 0)
        for entry in entries:
            entry.stat.assert_called_once_with(follow_symlinks=False)

    def test_thumbnail_revalidates_without_decoding_and_requires_access(self):
        from unittest.mock import patch

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from modules.aikimi_workspace_api import register_workspace_routes

        key = "outputs/image.png"
        path = self.root / key
        path.parent.mkdir()
        Image.new("RGB", (32, 32)).save(path)
        app = FastAPI()
        app.auth = True
        app.tokens = {"test-session": "operator"}
        app.cookie_id = "workspace"
        with patch("modules.paths_internal.data_path", str(self.root)):
            register_workspace_routes(app)
        policy = "private, max-age=60, must-revalidate"
        with TestClient(app) as client:
            def thumbnail(validator="", identifier=key):
                return client.get(
                    "/aikimi/api/v1/gallery/thumbnail",
                    params={"id": identifier},
                    headers={"If-None-Match": validator} if validator else {},
                )

            client.cookies.set("access-token-workspace", "test-session")
            first = thumbnail()
            self.assertEqual(first.status_code, 200)
            self.assertEqual(first.headers["cache-control"], policy)
            self.assertEqual(first.headers["vary"], "Cookie, Authorization")
            etag = first.headers["etag"]
            self.assertRegex(etag, r'^"[^"]+"$')
            with patch("modules_forge.aikimi_gallery._thumbnail", side_effect=AssertionError("rendered again")):
                for validator in (etag, f'"old", W/{etag}', "*"):
                    cached = thumbnail(validator)
                    self.assertEqual(cached.status_code, 304)
                    self.assertEqual(cached.content, b"")
                    self.assertEqual(cached.headers["etag"], etag)
                    self.assertEqual(cached.headers["cache-control"], policy)
            mismatch = thumbnail('"other"')
            self.assertEqual(mismatch.status_code, 200)
            self.assertEqual(mismatch.content, first.content)
            Image.new("RGB", (64, 32), "red").save(path)
            changed = thumbnail(etag)
            self.assertEqual(changed.status_code, 200)
            self.assertNotEqual(changed.headers["etag"], etag)
            self.assertNotEqual(changed.content, first.content)

            current = changed.headers["etag"]
            with patch("modules_forge.aikimi_gallery.open_regular", side_effect=PermissionError):
                self.assertEqual(thumbnail(current).status_code, 400)
            client.cookies.clear()
            self.assertEqual(thumbnail(current).status_code, 401)
            client.cookies.set("access-token-workspace", "test-session")
            (path.parent / "song.wav").touch()
            self.assertEqual(thumbnail("*", "outputs/song.wav").status_code, 400)
            self.assertEqual(thumbnail("*", "outputs/../image.png").status_code, 400)
            path.unlink()
            self.assertEqual(thumbnail(current).status_code, 400)

    def test_thumbnail_rejects_a_replacement_between_validation_and_render(self):
        from modules_forge.aikimi_gallery import Gallery

        path = self.root / "outputs/image.png"
        path.parent.mkdir()
        Image.new("RGB", (32, 32)).save(path)
        _, render = Gallery(self.root).prepare_thumbnail("outputs/image.png")
        replacement = path.with_name("replacement.png")
        Image.new("RGB", (64, 32), "red").save(replacement)
        replacement.replace(path)
        with self.assertRaises(ValueError):
            render()

    def test_thumbnail_is_bounded_transparent_and_follows_the_current_file(self):
        import io
        from unittest.mock import patch

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from modules.aikimi_workspace_api import register_workspace_routes

        key = "outputs/ming-image/job/output.png"
        path = self.root / key
        path.parent.mkdir(parents=True)
        info = PngImagePlugin.PngInfo()
        info.add_text("parameters", "private prompt")
        Image.new("RGBA", (1536, 1024), (80, 40, 20, 120)).save(path, pnginfo=info)
        app = FastAPI()
        with patch("modules.paths_internal.data_path", str(self.root)):
            register_workspace_routes(app)
        base = "/aikimi/api/v1/gallery"
        with TestClient(app) as client:
            def thumbnail():
                return client.get(base + "/thumbnail", params={"id": key})

            original = path.read_bytes()
            response = thumbnail()
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "image/webp")
            self.assertNotIn(b"private prompt", response.content)
            with Image.open(io.BytesIO(response.content)) as image:
                self.assertEqual(image.size, (384, 256))
                self.assertEqual(image.getpixel((0, 0))[3], 120)
            self.assertEqual(client.get(base + "/media", params={"id": key}).content, original)
            with patch("PIL.Image.open", side_effect=AssertionError("decoded twice")):
                self.assertEqual(thumbnail().content, response.content)
            Image.new("RGB", (20, 60)).save(path)
            with Image.open(io.BytesIO(thumbnail().content)) as image:
                self.assertEqual(image.size, (20, 60))
            path.write_bytes(b"not an image")
            self.assertEqual(thumbnail().status_code, 400)
            path.unlink()
            self.assertEqual(thumbnail().status_code, 400)
            audio = "outputs/song.wav"
            (self.root / audio).write_bytes(original)
            self.assertEqual(client.get(base + "/thumbnail", params={"id": audio}).status_code, 400)

    def test_thumbnail_limits_pixels_before_decoding(self):
        from unittest.mock import patch

        from modules_forge.aikimi_gallery import Gallery

        path = self.root / "output/large.png"
        path.parent.mkdir()
        Image.new("RGB", (65, 65)).save(path)
        with patch("modules_forge.aikimi_gallery.MAX_THUMBNAIL_PIXELS", 4096), patch.object(
            Image.Image, "thumbnail", side_effect=AssertionError("image is too large")
        ), self.assertRaises(ValueError):
            Gallery(self.root).thumbnail("output/large.png")

    def test_gallery_rejects_job_inputs_and_intermediates(self):
        import wave

        from modules_forge.aikimi_gallery import Gallery
        from modules_forge.irodori.core import stage_references
        from modules_forge.moss_image.references import snapshot

        moss = self.root / "outputs/moss-image/job"
        voice = self.root / "outputs/irodori/job"
        moss.mkdir(parents=True)
        voice.mkdir(parents=True)
        snapshot(moss, {"images": [Image.new("RGB", (16, 16))]})
        source = self.root / "voice.wav"
        with wave.open(str(source), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(bytes([1, 0]) * 160)
        stage_references([source], voice)
        private = [moss / "reference-0.png", voice / "reference-01.wav"]
        for name in (
            "flux3-klein/job/output.tmp.png", "qwen-image-2.1/job/control.png",
            "qwen-image-2.1/job/annotation-01-layer-01.png", "irodori/job/audio.pending.wav",
            "minimax_h3/p_h3_images/.p-h3-job/image.png", "minimax_h3/inputs/personal.png",
            "yue2/job/.take-1.partial/audio.wav", "yue2/job/take-1.partial/audio.wav",
            "moss-image/job/references/output.png",
        ):
            path = self.root / "outputs" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"private")
            private.append(path)
        gallery = Gallery(self.root)
        self.assertEqual(gallery.list_items()["total"], 0)
        for path in private:
            key = path.relative_to(self.root).as_posix()
            original = path.read_bytes()
            for operation in (gallery.media_path, lambda key: gallery.favorite(key, True), gallery.quarantine):
                with self.subTest(key=key, operation=operation), self.assertRaises(ValueError):
                    operation(key)
                self.assertEqual(path.read_bytes(), original)
        from unittest.mock import patch

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from modules.aikimi_workspace_api import register_workspace_routes

        app = FastAPI()
        with patch("modules.paths_internal.data_path", str(self.root)):
            register_workspace_routes(app)
        with TestClient(app) as client:
            base = "/aikimi/api/v1/gallery"
            for path in private[:2]:
                key = path.relative_to(self.root).as_posix()
                original = path.read_bytes()
                self.assertEqual(client.get(base + "/media", params={"id": key}).status_code, 400)
                self.assertEqual(client.get(base + "/thumbnail", params={"id": key}).status_code, 400)
                self.assertEqual(client.post(base + "/favorite", json={"id": key, "enabled": True}).status_code, 400)
                self.assertEqual(client.post(base + "/quarantine", json={"id": key}).status_code, 400)
                self.assertEqual(path.read_bytes(), original)
        gallery.favorites_path.write_text(json.dumps(["outputs/moss-image/job/reference-0.png"]))
        self.assertEqual(gallery.list_items(favorites=True)["total"], 0)

    def test_gallery_excludes_forge_init_images_and_keeps_reference_named_outputs(self):
        from unittest.mock import patch

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from modules.aikimi_workspace_api import register_workspace_routes
        from modules_forge.aikimi_gallery import Gallery

        init_img = self.root / "output/init-images/abc123.png"
        forge_ref = self.root / "output/txt2img-images/reference-1.png"
        init_img.parent.mkdir(parents=True, exist_ok=True)
        forge_ref.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1, 1)).save(init_img)
        Image.new("RGB", (1, 1)).save(forge_ref)

        gallery = Gallery(self.root)
        listed = gallery.list_items()
        self.assertEqual(listed["total"], 1)
        self.assertEqual(listed["items"][0]["id"], "output/txt2img-images/reference-1.png")

        init_key = "output/init-images/abc123.png"
        original_init = init_img.read_bytes()
        for operation in (gallery.media_path, lambda key: gallery.favorite(key, True), gallery.quarantine):
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                operation(init_key)
            self.assertEqual(init_img.read_bytes(), original_init)

        app = FastAPI()
        with patch("modules.paths_internal.data_path", str(self.root)):
            register_workspace_routes(app)
        with TestClient(app) as client:
            base = "/aikimi/api/v1/gallery"
            self.assertEqual(client.get(base + "/media", params={"id": init_key}).status_code, 400)
            self.assertEqual(client.post(base + "/favorite", json={"id": init_key, "enabled": True}).status_code, 400)
            self.assertEqual(client.post(base + "/quarantine", json={"id": init_key}).status_code, 400)
            self.assertEqual(init_img.read_bytes(), original_init)
            self.assertEqual(
                client.get(base + "/media", params={"id": "output/txt2img-images/reference-1.png"}).status_code,
                200,
            )

    @staticmethod
    def _link_directory(target, link):
        import os

        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:
            if os.name != "nt":
                raise
            import _winapi

            _winapi.CreateJunction(str(target), str(link))

    def test_gallery_excludes_directory_links_and_metadata_paths(self):
        from modules_forge.aikimi_gallery import Gallery

        outputs = self.root / "outputs"
        outputs.mkdir()
        other = self.root / "other"
        other.mkdir()
        (other / "private.wav").touch()
        (outputs / "sound.wav").touch()
        (outputs / "result.json").write_text(json.dumps({"model": "/opt/private/model", "seed": 19}))
        self._link_directory(other, outputs / "redirect")
        gallery = Gallery(self.root)
        self.assertEqual(gallery.list_items()["total"], 1)
        with self.assertRaises(ValueError):
            gallery.quarantine("outputs/redirect/private.wav")
        self.assertTrue((other / "private.wav").exists())
        self.assertNotIn("/opt/private", json.dumps(gallery.list_items()))

    def test_gallery_reads_bounded_compressed_international_text_after_image_data(self):
        from modules_forge.aikimi_gallery import Gallery

        path = self.root / "outputs/art.png"
        path.parent.mkdir()
        import struct
        import zlib

        payload = json.dumps({"prompt": "雲", "seed": 15}, ensure_ascii=False).encode()
        body = b"iTXtmoss_image" + bytes((0, 1, 0, 0, 0)) + zlib.compress(payload)
        chunk = struct.pack(">I", len(body) - 4) + body + struct.pack(">I", zlib.crc32(body))
        Image.new("RGB", (2, 2)).save(path)
        png = path.read_bytes()
        path.write_bytes(png[:-12] + chunk + png[-12:])
        self.assertEqual(Gallery(self.root).list_items()["items"][0]["metadata"]["prompt"], "雲")

    def test_comfy_sidecar_and_media_pagination(self):
        from modules_forge.aikimi_gallery import Gallery

        directory = self.root / "output"
        directory.mkdir()
        (directory / "clip.mp4").touch()
        (directory / "clip.json").write_text('{"request":{"seed":42}}')
        graph = {"1": {"inputs": {"text": "sky"}}, "2": {"inputs": {"positive": ["1", 0], "seed": 43}}}
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("prompt", json.dumps(graph))
        Image.new("RGB", (1, 1)).save(directory / "sample.png", pnginfo=metadata)
        gallery = Gallery(self.root)
        self.assertEqual(gallery.list_items(query="sky")["items"][0]["metadata"]["seed"], "43")
        self.assertEqual(gallery.list_items(query="42", media="video")["total"], 1)
        self.assertEqual(len(gallery.list_items(offset=1, limit=1)["items"]), 1)

    def test_h3_parameters_and_yue_result_sidecars(self):
        from modules_forge.aikimi_gallery import Gallery

        gallery = Gallery(self.root)
        for studio, directory, media, sidecar in (
            ("minimax_h3_image", "minimax_h3/images", "result.png", "parameters.json"),
            ("yue2", "yue2", "audio.flac", "studio-result.json"),
        ):
            folder = self.root / "outputs" / directory / "job"
            folder.mkdir(parents=True)
            (folder / media).touch()
            (folder / sidecar).write_text(json.dumps({"prompt": "studio sample"}))
            self.assertEqual(gallery.list_items(query="studio sample", studio=studio)["total"], 1)

    def test_authenticated_workspace_routes(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from modules.aikimi_workspace_api import register_workspace_routes

        app = FastAPI()
        app.auth = True
        app.tokens = {"test-session": "operator"}
        app.cookie_id = "workspace"
        from unittest.mock import patch

        with patch("modules.paths_internal.data_path", str(self.root)):
            register_workspace_routes(app)
        with TestClient(app) as client:
            base = "/aikimi/api/v1/"
            for route in ("gallery", "prompt-library", "models/summary", "status"):
                self.assertEqual(client.get(base + route).status_code, 401)
            self.assertEqual(client.post(base + "gpu/release", json={}).status_code, 401)
            client.cookies.set("access-token-workspace", "test-session")
            self.assertEqual(client.get(base + "gallery").json()["total"], 0)
            self.assertEqual(client.post(base + "gpu/release").status_code, 415)
            entry = client.post(base + "prompt-library", json={"prompt": "<tag>", "title": "test"}).json()
            self.assertEqual(entry["prompt"], "<tag>")
            self.assertEqual(client.post(base + "prompt-library", json={"title": "x", "id": "../x"}).status_code, 400)
            self.assertEqual(
                client.request(
                    "DELETE", base + "prompt-library/" + entry["id"], headers={"Content-Type": "application/json"}
                ).status_code,
                200,
            )

    def test_gallery_refuses_paths(self):
        from modules_forge.aikimi_gallery import Gallery

        for key in ("outputs/../secrets/x.png", "outputs/C:/x.png", "/foo.png", "tmp/file.png", "outputs/x.txt"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                Gallery(self.root).media_path(key)

    def test_library_round_trip(self):
        from modules_forge.prompt_library import PromptLibrary

        library = PromptLibrary(self.root)
        entry = library.save({"title": "sky", "prompt": "{day|night}"})
        self.assertIn(entry, PromptLibrary(self.root).entries())
        library.save({**entry, "prompt": "sun"})
        self.assertEqual(next(x for x in library.entries() if x["id"] == entry["id"])["prompt"], "sun")
        library.delete(entry["id"])
        with self.assertRaises(ValueError):
            library.delete("../secrets")

    def test_nested_choices_and_limits(self):
        from modules_forge.prompt_library import expand_wildcards

        text = r"{red|{blue|pink}} \{keep\}"
        result, seed = expand_wildcards(text)
        self.assertEqual((result, seed), expand_wildcards(text, seed))
        self.assertIn(result.split()[0], ["red", "blue", "pink"])
        self.assertTrue(result.endswith("{keep}"))
        with self.assertRaises(ValueError):
            expand_wildcards("{" * 20000)

    def test_summary_and_capabilities(self):
        from modules.aikimi_diagnostics import DiagnosticPaths
        from modules_forge.model_summary import model_summary

        models = self.root / "models"
        (models / "Lora").mkdir(parents=True)
        (models / "Lora/test.safetensors").write_bytes(b"123")
        diffusion = models / "MiniMax-H3/diffusion_models"
        diffusion.mkdir(parents=True)
        (diffusion / "p-h3-image_w4a8.safetensors").write_bytes(b"12")
        (diffusion / "minimax_h3_ref2va.safetensors").write_bytes(b"1")
        ming = models / "Ming-Image/checkpoints"
        ming.mkdir(parents=True)
        (ming / "design.safetensors").write_bytes(b"ming")
        report = model_summary(DiagnosticPaths(self.root, models, self.root / "outputs"))
        self.assertEqual(report["loras"], 1)
        self.assertEqual(report["total_bytes"], 10)
        self.assertEqual(report["features"]["minimax_h3_image"]["checkpoints"], 1)
        self.assertEqual(report["features"]["minimax_h3"]["checkpoints"], 1)
        self.assertEqual(report["features"]["ming_image"]["checkpoints"], 1)
        self.assertEqual(report["features"]["ming_image"]["total_bytes"], 4)
        self.assertEqual(len(report["features"]), 14)

    def test_routes(self):
        from fastapi import FastAPI

        from modules.aikimi_workspace_api import register_workspace_routes

        app = FastAPI()
        register_workspace_routes(app)
        routes = {(path, method.upper()) for path, methods in app.openapi()["paths"].items() for method in methods}
        for suffix, method in [
            ("gallery", "GET"),
            ("prompt-library", "GET"),
            ("prompt-library", "POST"),
            ("prompt-library/{entry_id}", "DELETE"),
            ("models/summary", "GET"),
            ("gpu/release", "POST"),
        ]:
            self.assertIn(("/aikimi/api/v1/" + suffix, method), routes)

    def test_resident_owner_visible_across_threads(self):
        from concurrent.futures import ThreadPoolExecutor

        from modules_forge import gpu_residency

        self.enterContext(
            mock.patch.multiple(
                gpu_residency, _resources={}, _timer=None, _idle_since=None, _active=False, _current_engine=None
            )
        )
        self.addCleanup(gpu_residency.stop_after_fault)
        gpu_residency.begin("moss_image")
        try:
            with ThreadPoolExecutor() as pool:
                self.assertEqual(pool.submit(gpu_residency.residency_snapshot).result()["current_engine"], "moss_image")
        finally:
            gpu_residency.finish()


class GalleryMediaTests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from starlette.middleware.gzip import GZipMiddleware

        from modules.aikimi_workspace_api import register_workspace_routes
        from modules_forge.workspace_store import open_regular

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.key = "outputs/clip.mp4"
        self.path = root / self.key
        self.path.parent.mkdir()
        self.data = bytes(range(251)) * 270
        self.path.write_bytes(self.data)
        app = FastAPI()
        app.add_middleware(GZipMiddleware, minimum_size=1000)
        app.auth = True
        app.tokens = {"test-session": "operator"}
        app.cookie_id = "workspace"
        with mock.patch("modules.paths_internal.data_path", str(root)):
            register_workspace_routes(app)
        self.client = self.enterContext(TestClient(app))
        self.client.cookies.set("access-token-workspace", "test-session")

        def track_open(path):
            self.stream = open_regular(path)
            self.addCleanup(self.stream.close)
            self.read = self.enterContext(mock.patch.object(self.stream, "read", wraps=self.stream.read))
            return self.stream

        self.open = self.enterContext(mock.patch("modules.aikimi_workspace_api.open_regular", side_effect=track_open))

    def get(self, headers=None, key=None):
        return self.client.get("/aikimi/api/v1/gallery/media", params={"id": key or self.key}, headers=headers)

    def check_response(self, response, status, content, etag=None):
        self.assertEqual(response.status_code, status)
        self.assertEqual(response.content, content)
        self.assertTrue(self.stream.closed)
        self.assertEqual(response.headers["accept-ranges"], "bytes")
        self.assertEqual(response.headers["cache-control"], "private, max-age=60, must-revalidate")
        self.assertEqual(response.headers["vary"], "Cookie, Authorization")
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertEqual(response.headers["content-security-policy"], "sandbox")
        self.assertRegex(response.headers["etag"], r'^"[0-9a-f]{64}"$')
        if etag:
            self.assertEqual(response.headers["etag"], etag)
        if status in (200, 206):
            self.assertEqual(response.headers["content-length"], str(len(content)))
            self.assertEqual(response.headers["content-type"], "video/mp4")
        else:
            self.read.assert_not_called()
        if status == 304:
            self.assertNotIn("content-length", response.headers)
        if status in (200, 304):
            self.assertNotIn("content-range", response.headers)

    def test_full_and_single_ranges_read_only_requested_bytes(self):
        full = self.get()
        self.check_response(full, 200, self.data)
        size = len(self.data)
        for value, start, stop in (
            ("bytes=0-0", 0, 1),
            ("bytes=7-65545", 7, 65546),
            ("bytes=65536-", 65536, size),
            (f"bytes={size - 1}-{size + 50}", size - 1, size),
            ("bytes=-10", size - 10, size),
            ("bytes=-999999", 0, size),
            ("BYTES=003-005", 3, 6),
            ("bytes=" + "0" * 5000 + "4-5", 4, 6),
            ("bytes=5-" + "9" * 5000, 5, size),
        ):
            with self.subTest(value=value[:40]):
                response = self.get({"Range": value})
                self.check_response(response, 206, self.data[start:stop], full.headers["etag"])
                self.assertEqual(response.headers["content-range"], f"bytes {start}-{stop - 1}/{size}")
                expected = [mock.call(min(65536, stop - i)) for i in range(start, stop, 65536)]
                self.assertEqual(self.read.call_args_list, expected)

    def test_unsatisfiable_ranges_and_empty_file(self):
        size = len(self.data)
        for value in (f"bytes={size}-", "bytes=999999-1000000", "bytes=-0", "bytes=" + "9" * 5000 + "-"):
            with self.subTest(value=value[:40]):
                response = self.get({"Range": value})
                self.check_response(response, 416, b"")
                self.assertEqual(response.headers["content-range"], f"bytes */{size}")
        self.path.write_bytes(b"")
        self.check_response(self.get(), 200, b"")
        response = self.get({"Range": "bytes=0-"})
        self.check_response(response, 416, b"")
        self.assertEqual(response.headers["content-range"], "bytes */0")
        self.check_response(self.get({"Range": "bytes=-1"}), 200, b"")

    def test_invalid_and_multiple_ranges_return_full_media(self):
        for value in (
            "items=0-1",
            "bytes=-",
            "bytes=--1",
            "bytes=1--3",
            "bytes=5-3",
            "bytes=+1-3",
            "bytes=1 -2",
            "bytes=1-2x",
            "bytes=1-2,5-7",
        ):
            with self.subTest(value=value):
                self.check_response(self.get({"Range": value}), 200, self.data)
        self.check_response(self.get([("Range", "bytes=1-2"), ("Range", "bytes=5-7")]), 200, self.data)

    def test_revalidation_precedes_range_and_if_range_requires_a_strong_match(self):
        etag = self.get().headers["etag"]
        for headers in (
            {"If-None-Match": etag},
            {"If-None-Match": f'"old", W/{etag}'},
            {"If-None-Match": "*", "Range": "bytes=999999-"},
        ):
            self.check_response(self.get(headers), 304, b"", etag)
        for validator in ('"old"', f"W/{etag}", "Sun, 06 Nov 1994 08:49:37 GMT"):
            self.check_response(self.get({"Range": "bytes=1-3", "If-Range": validator}), 200, self.data, etag)
        response = self.get({"Range": "bytes=1-3", "If-Range": etag, "If-None-Match": '"old"'})
        self.check_response(response, 206, self.data[1:4], etag)
        self.path.write_bytes(b"changed")
        changed = self.get({"If-None-Match": etag})
        self.check_response(changed, 200, b"changed")
        self.assertNotEqual(changed.headers["etag"], etag)

    def test_conditional_and_range_requests_require_auth_and_file_access(self):
        for headers in ({"If-None-Match": "*"}, {"Range": "bytes=0-1"}, {"Range": "bytes=999999-"}):
            with self.subTest(headers=headers):
                self.client.cookies.clear()
                self.assertEqual(self.get(headers).status_code, 401)
                self.client.cookies.set("access-token-workspace", "test-session")
                self.assertEqual(self.get(headers, "outputs/../clip.mp4").status_code, 400)
                self.open.assert_not_called()
                with mock.patch("modules.aikimi_workspace_api.open_regular", side_effect=PermissionError):
                    self.assertEqual(self.get(headers).status_code, 400)

    def test_closes_stream_on_setup_and_read_errors(self):
        for operation in ("fileno", "seek", "read"):
            with (
                self.subTest(operation=operation),
                self.path.open("rb") as stream,
                mock.patch("modules.aikimi_workspace_api.open_regular", return_value=stream),
                mock.patch.object(stream, operation, side_effect=OSError("media unavailable")),
            ):
                if operation == "read":
                    with self.assertRaisesRegex(OSError, "media unavailable"):
                        self.get({"Range": "bytes=1-2"})
                else:
                    self.assertEqual(self.get({"Range": "bytes=1-2"}).status_code, 400)
                self.assertTrue(stream.closed)
