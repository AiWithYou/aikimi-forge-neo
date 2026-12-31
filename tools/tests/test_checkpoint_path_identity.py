"""Checkpoint registration, path identity and hash updates during refreshes."""

from __future__ import annotations

import ast
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, chdir, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from modules import file_identity
from modules_forge import local_assets

ROOT = Path(__file__).resolve().parents[2]


class CheckpointPathIdentityTests(unittest.TestCase):
    def setUp(self):
        source = ROOT / "modules/sd_models.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        names = {
            "CheckpointInfo",
            "CheckpointSelection",
            "model_hash",
            "checkpoint_tiles",
            "_CheckpointList",
            "_checkpoint_index",
            "_scan_checkpoints",
            "_strip_checkpoint_checksum",
            "get_closet_checkpoint_match",
            "_match_checkpoint",
            "list_models",
            "select_checkpoint",
        }
        nodes = [node for node in tree.body if getattr(node, "name", None) in names]
        self.temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.models = self.root / "models"
        self.models.mkdir()
        self.cmd_opts = SimpleNamespace(ckpt_dirs=[])
        self.files = []
        self.hashes = SimpleNamespace(sha256_from_cache=lambda *_args: None, sha256=lambda *_args: "a" * 64)
        self.loader = SimpleNamespace(load_models=lambda **_kwargs: self.files)
        self.enterContext(patch.object(local_assets, "library", return_value={}))
        self.enterContext(patch.object(local_assets, "selection", return_value={}))
        self.hash_cache = SimpleNamespace(get_many=lambda _: {}, get=Mock(return_value=None))
        self.namespace = {
            "os": os,
            "cmd_opts": self.cmd_opts,
            "model_path": str(self.models),
            "hashes": self.hashes,
            "checkpoint_roots": lambda: [self.models],
            "modelloader": self.loader,
            "cache": SimpleNamespace(cache=lambda _: self.hash_cache),
            "_checkpoint_lock": threading.Lock(),
            "_pending_registrations": None,
            "checkpoints_list": {},
            "checkpoint_aliases": {},
            "shared": SimpleNamespace(opts=SimpleNamespace(sd_model_checkpoint=""), natural_sort_key=str.lower),
        }
        exec(  # noqa: S102 - exercise real checkpoint definitions without importing the GPU application
            compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), self.namespace
        )
        self.model_hash = self.namespace["model_hash"]
        self.namespace["model_hash"] = lambda _filename: "fixture-hash"
        self.checkpoint_info = self.namespace["CheckpointInfo"]
        self.list_models = self.namespace["list_models"]

    def make_file(self, directory, name="model.ckpt"):
        path = Path(directory) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    @contextmanager
    def paused_call(self, action, owner, method, result):
        started, resume = threading.Event(), threading.Event()

        def pause(*_args, **_kwargs):
            started.set()
            self.assertTrue(resume.wait(5))
            return result

        with ThreadPoolExecutor(max_workers=1) as pool:
            with patch.object(owner, method, pause):
                future = pool.submit(action)
                self.assertTrue(started.wait(5))
            try:
                yield future
            finally:
                resume.set()
            future.result(timeout=5)

    def test_parallel_hashes_preserve_order_and_active_readers(self):
        self.files = [str(self.make_file(self.models, f"{i}.ckpt")) for i in range(8)]
        self.list_models()
        infos = list(self.namespace["checkpoints_list"].values())
        keys = self.namespace["checkpoints_list"].keys()
        before = list(keys)
        barrier = threading.Barrier(len(infos), timeout=5)

        def digest(filename, _key):
            barrier.wait()
            return Path(filename).stem * 64

        self.hashes.sha256 = digest
        with ThreadPoolExecutor(max_workers=len(infos)) as pool:
            self.assertEqual(
                list(pool.map(lambda info: info.calculate_shorthash(), infos)), [str(i) * 10 for i in range(8)]
            )
        self.assertEqual(list(keys), before)
        self.assertEqual(list(self.namespace["checkpoints_list"].items()), [(info.title, info) for info in infos])
        for info in infos:
            self.assertIs(self.namespace["checkpoint_aliases"][info.sha256], info)

    def test_late_hash_does_not_restore_deleted_or_replaced_entry(self):
        filename = str(self.make_file(self.models))
        for files in ([], [filename]):
            with self.subTest(files=files):
                old = self.checkpoint_info(filename)
                old.register()
                with self.paused_call(old.calculate_shorthash, self.hashes, "sha256", "b" * 64) as future:
                    self.files = files
                    self.list_models()
                    current = self.namespace["checkpoint_aliases"].get(filename)
                self.assertEqual(future.result(), "b" * 10)
                self.assertEqual(old.sha256, "b" * 64)
                self.assertIsNot(current, old)
                self.assertEqual(list(self.namespace["checkpoints_list"].values()), [current] if files else [])
                self.assertIs(self.namespace["checkpoint_aliases"].get(filename), current)
                self.assertNotIn(old.sha256, self.namespace["checkpoint_aliases"])

    def test_paste_uses_a_verified_first_digest_completed_after_the_scan(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, opts, _ = load_main_entry()
        match = ui.sd_models.get_closet_checkpoint_match = self.namespace["get_closet_checkpoint_match"]
        ui.sd_models.checkpoint_tiles = self.namespace["checkpoint_tiles"]
        path = str(self.make_file(self.models, "detail.ckpt"))
        self.files = [path, str(self.make_file(self.models, "base.ckpt"))]
        digest = "e" * 64
        self.list_models()
        old = match(path)
        with self.paused_call(old.calculate_shorthash, self.hashes, "sha256", digest):
            self.list_models()
            fresh = match(path)
            self.assertIsNot(fresh, old)
            self.assertIsNone(fresh.sha256)
            self.hash_cache.get.return_value = {"file_identity": fresh.file_version(), "sha256": digest}
            self.hashes.sha256_from_cache = lambda *_: digest
        for short in (False, True):
            opts.sd_checkpoint_dropdown_use_short = short
            for default in ("None", "Use same checkpoint"):
                with self.subTest(short=short, default=default):
                    update = ui.checkpoint_from_infotext(old.infotext_title(), default)
                    self.assertIsInstance(update, dict)
                    self.assertEqual(update["choices"].count(update["value"]), 1)
                    selection = self.selection(update["value"])
                    self.assertIs(selection.current(), fresh)
                    self.assertEqual(selection.sha256, digest)
        self.assertEqual(len(self.namespace["checkpoints_list"]), 2)
        self.assertIs(match(path), fresh)
        self.checkpoint_info(str(self.make_file(self.models, "detail.gguf"))).register()
        self.assertEqual(old.infotext_title(), f"detail.ckpt [{digest[:10]}]")
        self.assertIs(match(old.infotext_title(), from_infotext=True), fresh)

    def test_overlapping_first_digests_update_the_new_registration_only_once(self):
        match = self.namespace["get_closet_checkpoint_match"]
        path = str(self.make_file(self.models))
        self.files = [path]
        digest = "a" * 64
        self.list_models()
        old = match(path)
        with ExitStack() as first:
            first.enter_context(self.paused_call(old.calculate_shorthash, self.hashes, "sha256", digest))
            with self.paused_call(old.calculate_shorthash, self.hashes, "sha256", digest):
                self.list_models()
                fresh = match(path)
                self.hash_cache.get.return_value = {"file_identity": fresh.file_version(), "sha256": digest}
                self.hashes.sha256_from_cache = Mock(return_value=digest)
                first.close()
                self.assertIsNone(fresh.sha256)
                original_ids = old.ids

        self.assertIs(match(digest), fresh)
        self.assertEqual(fresh.sha256, digest)
        self.assertIsNot(old, fresh)
        self.assertIs(old.ids, original_ids)
        self.hashes.sha256_from_cache.assert_called_once()

    def test_old_calculation_cannot_undo_explicit_invalidation_on_a_new_registration(self):
        path = str(self.make_file(self.models))
        self.files = [path]
        digest = "a" * 64
        self.list_models()
        old = self.namespace["get_closet_checkpoint_match"](path)
        with self.paused_call(old.calculate_shorthash, self.hashes, "sha256", digest):
            self.list_models()
            fresh = self.namespace["get_closet_checkpoint_match"](path)
            self.hashes.sha256 = Mock(return_value=None)
            self.assertIsNone(fresh.calculate_shorthash())
            self.hash_cache.get.return_value = {"file_identity": fresh.file_version(), "sha256": digest}
            self.hashes.sha256_from_cache = Mock(return_value=digest)

        self.assertIsNone(fresh.sha256)
        self.assertNotIn(digest, self.namespace["checkpoint_aliases"])
        self.hashes.sha256_from_cache.assert_not_called()

    def test_selection_during_first_digest_validation_uses_only_the_verified_file(self):
        path = str(self.make_file(self.models))
        self.files = [path]
        digest = "b" * 64
        other = file_identity.cache_file_identity(self.make_file(self.models, "other.ckpt"))
        for mismatch in (None, "before", "during"):
            with self.subTest(mismatch=mismatch):
                self.list_models()
                old = self.namespace["checkpoint_aliases"][path]
                self.list_models()
                fresh = self.namespace["checkpoint_aliases"][path]
                stamp = fresh.file_version()
                picks = []
                if mismatch == "before":
                    with patch.object(fresh, "file_version", return_value=other):
                        self.selection(path)

                def select(*_args, fresh=fresh, mismatch=mismatch, stamp=stamp, picks=picks):
                    with patch.object(fresh, "file_version", return_value=other if mismatch == "during" else stamp):
                        picks.append(self.selection(path))
                    return digest

                self.hash_cache.get.return_value = {"sha256": digest, "file_identity": stamp}
                with (
                    patch.object(self.hashes, "sha256", return_value=digest),
                    patch.object(self.hashes, "sha256_from_cache", side_effect=select),
                ):
                    self.assertEqual(old.calculate_shorthash(), digest[:10])
                self.assertEqual(len(picks), 1)
                expected = None if mismatch else digest
                self.assertEqual(fresh.sha256, expected)
                self.assertEqual(picks[0].sha256, expected)
                self.assertIs(self.namespace["checkpoint_aliases"].get(digest), None if mismatch else fresh)

    def test_late_digest_must_still_match_the_current_file_and_registration(self):
        match = self.namespace["get_closet_checkpoint_match"]
        path = self.make_file(self.models)
        self.files = [str(path)]
        digest = "a" * 64
        for reason in ("changed", "replaced", "superseded", "unreadable"):
            with self.subTest(reason=reason):
                self.hashes.sha256_from_cache = lambda *_: None
                self.list_models()
                old = match(str(path))
                self.list_models()
                fresh = match(str(path))

                inspections = []

                def check(_filename, _key, _addnet, entry, *, reason=reason, fresh=fresh, inspections=inspections):
                    inspections.append(self.namespace["_checkpoint_lock"].locked())
                    if reason == "changed":
                        path.write_bytes(b"replaced")
                    elif reason == "replaced":
                        with patch.object(self.hashes, "sha256_from_cache", return_value=None):
                            self.checkpoint_info(str(path)).register()
                    elif reason == "superseded":
                        with patch.object(self.hashes, "sha256", return_value="b" * 64):
                            fresh.calculate_shorthash()
                    else:
                        raise OSError("cache unavailable")
                    return entry["sha256"]

                self.hash_cache.get.return_value = {"sha256": digest, "file_identity": fresh.file_version()}
                with patch.object(self.hashes, "sha256_from_cache", side_effect=check) as lookup:
                    self.assertEqual(old.calculate_shorthash(), digest[:10])
                lookup.assert_called_once()
                self.assertEqual(inspections, [False])
                self.assertNotEqual(match(str(path)).sha256, digest)
                self.assertNotIn(digest, self.namespace["checkpoint_aliases"])

    def test_late_hash_returns_latest_applied_result_for_the_same_instance(self):
        old = "a" * 64
        for cached, latest in ((None, "b" * 64), (None, "a" * 10 + "b" * 54), ("c" * 64, "c" * 64), (None, None)):
            with self.subTest(cached=cached, latest=latest):
                self.hashes.sha256_from_cache = Mock(return_value=cached)
                self.hashes.sha256 = Mock(return_value=latest)
                info = self.checkpoint_info(str(self.make_file(self.models)))
                info.register()
                expected = latest and latest[:10]
                with self.paused_call(info.calculate_shorthash, self.hashes, "sha256", old) as earlier:
                    self.assertEqual(info.calculate_shorthash(), expected)
                self.assertEqual(earlier.result(), expected)
                self.assertEqual(info.sha256, latest)
                self.assertNotIn(old, info.ids)
                self.assertNotIn(old, self.namespace["checkpoint_aliases"])
                self.assertEqual(list(self.namespace["checkpoints_list"]), [info.title])
                if latest:
                    self.assertIs(self.namespace["checkpoint_aliases"][latest], info)
                    self.assertIs(self.namespace["get_closet_checkpoint_match"](earlier.result()), info)

    def test_failed_newer_hash_does_not_discard_a_successful_result(self):
        info = self.checkpoint_info(str(self.make_file(self.models)))
        info.register()
        self.hashes.sha256 = Mock(side_effect=OSError("read failed"))
        with self.paused_call(info.calculate_shorthash, self.hashes, "sha256", "a" * 64) as earlier:
            with self.assertRaisesRegex(OSError, "read failed"):
                info.calculate_shorthash()
        self.assertEqual(earlier.result(), "a" * 10)
        self.assertIs(self.namespace["checkpoint_aliases"]["a" * 64], info)

    def test_obsolete_title_cannot_select_another_model_with_the_same_name(self):
        other = self.root / "other"
        self.cmd_opts.ckpt_dirs = [str(other)]
        self.hashes.sha256_from_cache = Mock(side_effect=["a" * 64, "b" * 64])
        first, second = (self.checkpoint_info(str(self.make_file(folder))) for folder in (self.models, other))
        first.register()
        match = self.namespace["get_closet_checkpoint_match"]
        self.assertIs(match(f"{first.name} [obsolete]"), first)
        second.register()
        old_title = second.title
        self.assertIs(match(old_title), second)
        self.hashes.sha256 = Mock(return_value="c" * 64)
        second.calculate_shorthash()
        self.assertIsNone(match(old_title))
        self.assertIs(match(first.title), first)
        self.assertIs(match(second.title), second)
        self.assertIs(match(second.filename), second)

    def test_only_a_final_nonempty_checksum_is_removed(self):
        strip = self.namespace["_strip_checkpoint_checksum"]
        for title, expected in (
            ("model.ckpt [1234567890]", "model.ckpt"),
            ("dir [v1]/model.ckpt [abc] \t", "dir [v1]/model.ckpt"),
            ("日本語　[旧名] [a[b]\n", "日本語　[旧名]"),
            ("m [x] [y]", "m [x]"),
            ("m[x\ny]", "m"),
            ("[v1]", ""),
            ("m []", "m []"),
            ("m [x] copy.ckpt", "m [x] copy.ckpt"),
            ("m   ", "m   "),
            ("m [x]\t]", "m [x]\t]"),
            ("m [x", "m [x"),
        ):
            with self.subTest(title=title):
                self.assertEqual(strip(title), expected)

    def test_moved_model_hash_in_the_title_takes_precedence_over_a_different_namesake(self):
        first = self.make_file(self.models)
        second = self.make_file(self.models / "archive")
        self.files = [str(first), str(second)]
        sha = {str(first): "a" * 64, str(second): "b" * 64}
        self.hashes.sha256_from_cache = lambda path, *_: sha[path]
        self.list_models()
        match = self.namespace["get_closet_checkpoint_match"]
        self.assertEqual(match("model.ckpt [bbbbbbbbbb]").filename, str(second))
        self.assertEqual(match("model.ckpt [aaaaaaaaaa]").filename, str(first))
        self.assertEqual(match("model.ckpt").filename, str(first))

    def test_unknown_hash_cannot_pick_the_wrong_namesake_or_a_filename_fragment(self):
        first = self.make_file(self.models)
        moved = self.make_file(self.models / "archive")
        unrelated = self.make_file(self.models, "model.ckpt [bbbbbbbbbb] copy.ckpt")
        self.files = [str(first), str(moved), str(unrelated)]
        self.hashes.sha256_from_cache = lambda path, *_: "a" * 64 if path == str(first) else None
        self.list_models()
        match = self.namespace["get_closet_checkpoint_match"]
        self.assertIsNone(match("model.ckpt [bbbbbbbbbb]"))
        self.assertIsNone(match("model.ckpt [missing]"))
        self.assertEqual(match("archive" + os.sep + "model.ckpt [missing]").filename, str(moved))
        self.assertEqual(match("copy.ckpt").filename, str(unrelated))

    def test_same_path_registration_replaces_the_entry_and_detached_hash_stays_private(self):
        filename = str(self.make_file(self.models))
        first = self.checkpoint_info(filename)
        first.register()
        first.calculate_shorthash()
        current = self.checkpoint_info(os.path.relpath(filename))
        current.register()
        self.assertEqual(list(self.namespace["checkpoints_list"].values()), [current])
        self.assertNotIn(first.sha256, self.namespace["checkpoint_aliases"])
        detached = self.checkpoint_info(filename)
        self.assertEqual(detached.calculate_shorthash(), "a" * 10)
        self.assertEqual(detached.sha256, "a" * 64)
        self.assertIs(self.namespace["checkpoint_aliases"][filename], current)
        self.assertNotIn(detached.sha256, self.namespace["checkpoint_aliases"])

    def test_rehash_retires_only_obsolete_aliases_even_with_equal_short_hashes(self):
        other = self.root / "other"
        self.cmd_opts.ckpt_dirs = [str(other)]
        self.hashes.sha256_from_cache = lambda *_args: "a" * 64
        first, second = (self.checkpoint_info(str(self.make_file(folder))) for folder in (self.models, other))
        first.register()
        second.register()
        self.assertIsNone(self.namespace["checkpoint_aliases"][first.title])
        self.hashes.sha256 = lambda *_args: "a" * 10 + "b" * 54
        self.assertEqual(first.calculate_shorthash(), "a" * 10)
        self.assertIs(self.namespace["checkpoint_aliases"][first.sha256], first)
        self.assertIs(self.namespace["checkpoint_aliases"][second.sha256], second)
        self.assertNotIn(second.sha256, first.ids)
        self.assertIsNone(self.namespace["get_closet_checkpoint_match"](first.shorthash))
        old_ids = first.sha256, first.shorthash, first.title, first.short_title
        self.hashes.sha256 = lambda *_args: "c" * 64
        first.calculate_shorthash()
        second.calculate_shorthash()
        self.assertEqual(list(self.namespace["checkpoints_list"].values()), [first, second])
        for alias in old_ids:
            self.assertNotIn(alias, self.namespace["checkpoint_aliases"])
        for alias in (first.title, first.name, first.sha256, first.shorthash):
            self.assertIsNone(self.namespace["checkpoint_aliases"][alias])
        for info in (first, second):
            self.assertIs(self.namespace["checkpoint_aliases"][info.filename], info)

    def test_scan_rechecks_only_models_hashed_after_prefetch(self):
        first, second = [str(self.make_file(self.models, f"{i}.ckpt")) for i in range(2)]
        key = self.checkpoint_info.cache_key(first)
        for initial in (None, "a" * 64):
            with self.subTest(initial=initial):
                live = self.checkpoint_info(first)
                live._set_hash(initial)
                live.register()
                self.files = [first, second]
                saved = {}
                reads = []

                def fetch(keys, reads=reads, saved=saved):
                    self.assertFalse(self.namespace["_checkpoint_lock"].locked())
                    reads.append(list(keys))
                    return saved.copy()

                def legacy(filename, saved=saved, live=live):
                    if filename == second:
                        saved[key] = "a" * 64
                        live.calculate_shorthash()
                    return "updated" if saved else "old"

                self.namespace["cache"].cache = lambda _: SimpleNamespace(get_many=fetch)
                self.namespace["model_hash"] = legacy
                self.hashes.sha256_from_cache = lambda _file, _key, _addnet, entry: entry if isinstance(entry, str) else None
                self.list_models()
                current = self.namespace["checkpoint_aliases"][first]
                self.assertEqual((current.sha256, current.hash), (saved[key], "updated"))
                self.assertIs(self.namespace["checkpoint_aliases"][saved[key]], current)
                self.assertEqual(reads, [[key, self.checkpoint_info.cache_key(second)], [key]])

    def test_bracketed_version_prefers_the_literal_filename_fragment(self):
        match = self.namespace["get_closet_checkpoint_match"]
        plain = self.make_file(self.models)
        for label in ("v1", "日本語", "v123456789"):
            with self.subTest(label=label):
                name = f"model [{label}]"
                target = self.make_file(self.models, name + ".fp16.ckpt")
                self.files = [str(plain), str(target)]
                self.list_models()
                self.assertEqual(match(name).filename, str(target))
                self.files.append(str(self.make_file(self.models, name + ".int8.ckpt")))
                self.list_models()
                self.assertIsNone(match(name))

    def test_checkpoint_tiles_can_be_selected_when_titles_collide(self):
        other = self.root / "other"
        self.cmd_opts.ckpt_dirs = [str(other)]
        first = self.make_file(self.models)
        twin = self.make_file(other)
        bracketed = self.make_file(self.models, "model [deadbeef00].ckpt")
        self.files = [str(first), str(twin), str(bracketed)]
        self.list_models()
        tiles = self.namespace["checkpoint_tiles"]
        match = self.namespace["get_closet_checkpoint_match"]
        for short in (True, False):
            with self.subTest(short=short):
                self.assertCountEqual(tiles(short), [str(first), str(twin), bracketed.name])
                self.assertCountEqual([match(tile).filename for tile in tiles(short)], self.files)

    def test_refiner_switch_keeps_the_selected_path_when_the_short_title_is_reserved(self):
        self.files = [str(self.make_file(self.models)), str(self.make_file(self.models, "model [deadbeef00].ckpt"))]
        self.hashes.sha256_from_cache = lambda path, *_: "a" * 64 if path == self.files[0] else None
        self.list_models()
        match = self.namespace["get_closet_checkpoint_match"]
        target = match(self.files[1])
        self.assertIsNone(match(target.short_title))
        loaded, params = self.switch_refiner(self.files[0], self.selection(self.files[1]))
        self.assertEqual(loaded, [target.filename])
        self.assertNotIn(str(self.root), params.extra_generation_params["Refiner"])
        self.assertIs(match(params.extra_generation_params["Refiner"]), target)

    def selection(self, name):
        return self.namespace["CheckpointSelection"](name)

    def switch_refiner(self, initial, selection, *, switch=True, resident=None):
        source = ROOT / "modules/sd_samplers_common.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        tree.body = [n for n in tree.body if getattr(n, "name", None) == "apply_refiner"]
        opts = SimpleNamespace(sd_model_checkpoint=initial, refiner_use_steps=False, refiner_fast_sd=False)
        info = self.namespace["get_closet_checkpoint_match"](initial)
        model = resident or Mock(sd_checkpoint_info=info, loaded_checkpoint=(info.sha256, local_assets.file_version(info.filename)))
        loaded = []

        def reload_model(*, selection):
            self.assertEqual(opts.sd_model_checkpoint, initial)
            current = model.sd_checkpoint_info = selection.current()
            model.loaded_checkpoint = (current.sha256, local_assets.file_version(current.filename))
            loaded.append(model.sd_checkpoint_info.filename)
            return model, True

        env = dict(
            opts=opts, shared=SimpleNamespace(opts=opts, sd_model=model), sd_models=SimpleNamespace(forge_model_reload=reload_model),
            torch=Mock(), ORIGINAL_CHECKPOINT=None, sampling_cleanup=Mock(), sampling_prepare=Mock(), dynamic_args=SimpleNamespace(),
        )
        exec(compile(tree, str(source), "exec"), env)  # noqa: S102
        params = SimpleNamespace(
            refiner_checkpoint_info=selection.info, refiner_selection=selection, refiner_switch_at=0.85,
            extra_generation_params={}, disable_extra_networks=True, setup_conds=Mock(),
        )
        cfg = SimpleNamespace(p=params, model_wrap=Mock(), update_inner_model=Mock())
        if not switch:
            self.assertFalse(env["apply_refiner"](cfg, None, 0.5))
            env["sampling_cleanup"].assert_not_called()
            return loaded, params
        self.assertTrue(env["apply_refiner"](cfg, None, 0.5))
        self.assertFalse(env["apply_refiner"](cfg, None, 0.4))
        env["sampling_cleanup"].assert_called_once()
        self.assertFalse(env["dynamic_args"].loading_refiner)
        self.assertEqual(opts.sd_model_checkpoint, initial)
        return loaded, params

    def test_selection_survives_refresh_but_not_a_new_digest_on_the_same_object(self):
        path = str(self.make_file(self.models))
        self.files = [path]
        self.hashes.sha256_from_cache = lambda *_: "a" * 64
        self.list_models()
        selection = self.selection("model [aaaaaaaaaa]")
        self.list_models()
        self.assertIsNot(selection.current(), selection.info)
        self.assertTrue(selection.matches(selection.info))
        latest = self.selection(path)
        self.hashes.sha256 = lambda *_: "a" * 10 + "b" * 54
        selection.current().calculate_shorthash()
        for captured in (selection, latest):
            with self.assertRaises(ValueError):
                captured.current()

    def test_first_hash_on_a_refreshed_entry_cannot_redirect_an_earlier_selection(self):
        path = self.make_file(self.models)
        self.files = [str(path)]
        self.list_models()
        target = self.selection(str(path))
        self.list_models()
        self.namespace["get_closet_checkpoint_match"](str(path)).calculate_shorthash()
        archive = self.make_file(self.models / "old")
        path.replace(archive)
        path.write_bytes(b"replacement")
        self.files.append(str(archive))
        self.hashes.sha256_from_cache = lambda name, *_: ("a" if name == str(archive) else "b") * 64
        self.list_models()
        with self.assertRaisesRegex(ValueError, "changed"):
            target.current()

    def test_unhashed_selection_rechecks_once_per_refresh_outside_the_registry_lock(self):
        self.files = [str(self.make_file(self.models))]
        self.list_models()
        stamp = Mock(wraps=self.checkpoint_info.file_version)

        def read(path):
            self.assertFalse(self.namespace["_checkpoint_lock"].locked())
            return stamp(path)

        with patch.object(self.checkpoint_info, "file_version", read):
            target = self.selection(self.files[0])
            self.list_models()
            active = target.current()
            self.assertIsNot(active, target.info)
            stamp.reset_mock()
            for _ in range(16):
                self.assertIs(target.current(), active)
            stamp.assert_not_called()

    def test_the_legacy_hash_must_still_identify_the_initial_selection_after_a_refresh(self):
        path = self.make_file(self.models)
        self.files = [str(path)]
        self.namespace["model_hash"] = lambda _: "11111111"
        self.list_models()
        initial = self.namespace["get_closet_checkpoint_match"]("11111111")

        def replace():
            path.write_bytes(b"replacement")
            self.namespace["model_hash"] = lambda _: "22222222"
            self.list_models()
            return file_identity.cache_file_identity(path)

        with patch.object(initial, "file_version", side_effect=replace):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.selection("11111111")

    def test_explicit_legacy_hash_must_match_the_actual_file_without_a_rescan(self):
        path = self.make_file(self.models)
        self.files = [str(path)]

        def read(filename):
            self.assertFalse(self.namespace["_checkpoint_lock"].locked())
            return self.model_hash(filename)

        self.namespace["model_hash"] = Mock(side_effect=read)
        path.write_bytes(bytes(0x100000) + b"A" * 0x10000)
        self.list_models()
        recorded = self.model_hash(path)
        self.namespace["model_hash"].reset_mock()
        self.selection(path.name)
        self.namespace["model_hash"].assert_not_called()
        labels = (recorded, f"model [{recorded}]", f"{path.name} [{recorded}]")
        for name in labels:
            choice = self.selection(name)
            for _ in range(10):
                choice.current()
        self.assertEqual(self.namespace["model_hash"].call_count, len(labels))
        path.write_bytes(bytes(0x100000) + b"B" * 0x10000)
        self.assertNotEqual(recorded, self.model_hash(path))
        for name in (*labels, f"{path.name} [{self.model_hash(path)}]"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.selection(name)

    def test_legacy_hash_is_discarded_when_the_file_changes_while_reading_it(self):
        path = self.make_file(self.models)
        self.files = [str(path)]
        self.namespace["model_hash"] = lambda _: "11111111"
        self.list_models()

        def change(_):
            path.write_bytes(b"changed during read")
            return "11111111"

        self.namespace["model_hash"] = change
        with self.assertRaises(ValueError):
            self.selection("11111111")

    def test_deferred_selection_cannot_drop_the_requested_checksum(self):
        path = str(self.make_file(self.models))
        self.files = [path]
        self.hashes.sha256_from_cache = lambda *_: "a" * 64
        self.list_models()
        original = self.selection(path).info
        self.hashes.sha256_from_cache = lambda *_: None
        Path(path).write_bytes(b"new file")
        self.list_models()
        for name in (original.title, original.short_title):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.selection(name)
        for stem in ("deadbeef", original.title, original.short_title):
            path = self.make_file(self.models, stem + ".ckpt")
            self.files = [str(path)]
            self.list_models()
            with self.subTest(stem=stem):
                tile = self.namespace["checkpoint_tiles"](True)[0]
                self.assertEqual(tile, path.name)
                self.assertEqual(self.selection(tile).info.filename, str(path))
                with self.assertRaises(ValueError):
                    self.selection(stem)

    def test_late_first_digest_survives_rescan_only_for_the_same_verified_file(self):
        path = str(self.make_file(self.models))
        self.files = [path]
        self.list_models()
        target = self.selection(path)
        version = target.info.file_version()
        self.list_models()
        fresh = self.namespace["get_closet_checkpoint_match"](path)
        self.hash_cache.get.return_value = {"file_identity": version, "sha256": "a" * 64}
        target.info.calculate_shorthash()
        self.assertIsNone(fresh.sha256)
        self.assertEqual(target.sha256, "a" * 64)
        self.hash_cache.get.reset_mock()
        self.assertIs(target.current(), fresh)
        self.hash_cache.get.assert_called_once()
        self.assertEqual(target.sha256, "a" * 64)
        self.hash_cache.get.reset_mock()
        with patch.object(fresh, "file_version", side_effect=AssertionError):
            for _ in range(100):
                self.assertIs(target.current(), fresh)
        self.hash_cache.get.assert_not_called()
        self.assertIn("aaaaaaaaaa", target.verify_switch(fresh))
        other = self.selection(path)
        self.hashes.sha256 = lambda *_: "b" * 64
        self.hash_cache.get.return_value = {"file_identity": version, "sha256": "b" * 64}
        fresh.calculate_shorthash()
        self.assertIs(other.current(), fresh)
        with self.assertRaisesRegex(ValueError, "changed"):
            target.current()

    def test_missing_digest_after_rescan_requires_the_recorded_version(self):
        path = str(self.make_file(self.models))
        self.files = [path]
        self.hashes.sha256_from_cache = lambda *_: "a" * 64
        self.list_models()
        target = self.selection(path)
        self.hashes.sha256_from_cache = lambda *_: None
        self.list_models()
        with self.assertRaisesRegex(ValueError, "changed"):
            target.current()

    def test_a_moved_checkpoint_must_still_be_unique_after_reading_the_version(self):
        path = self.make_file(self.models)
        self.files = [str(path)]
        self.hashes.sha256_from_cache = lambda *_: "a" * 64
        self.list_models()
        target = self.selection(str(path))
        moved = self.make_file(self.models / "moved")
        self.files = [str(moved)]
        self.list_models()
        entry = self.namespace["get_closet_checkpoint_match"](str(moved))

        def duplicate():
            self.files.append(str(self.make_file(self.models / "duplicate")))
            self.list_models()
            return file_identity.cache_file_identity(moved)

        with patch.object(entry, "file_version", side_effect=duplicate):
            with self.assertRaisesRegex(ValueError, "changed"):
                target.current()

    def test_a_new_registration_can_make_a_previously_unique_move_ambiguous(self):
        path = self.make_file(self.models)
        self.files = [str(path)]
        self.hashes.sha256_from_cache = lambda *_: "a" * 64
        self.list_models()
        target = self.selection(str(path))
        moved = self.make_file(self.models / "moved")
        self.files = [str(moved)]
        self.list_models()
        self.assertEqual(target.current().filename, str(moved))
        self.checkpoint_info(str(self.make_file(self.models / "duplicate"))).register()
        with self.assertRaisesRegex(ValueError, "changed"):
            target.current()

    def test_a_delayed_refresh_with_a_different_legacy_hash_rejects_the_initial_selection(self):
        self.files = [str(self.make_file(self.models))]
        self.namespace["model_hash"] = lambda _: "11111111"
        self.list_models()
        target = self.selection("11111111")
        self.namespace["model_hash"] = lambda _: "22222222"
        self.list_models()
        with self.assertRaisesRegex(ValueError, "changed"):
            target.current()

    def test_first_hash_published_while_rebinding_the_same_version_can_complete(self):
        path = self.make_file(self.models)
        self.files = [str(path)]
        self.list_models()
        target = self.selection(str(path))
        self.list_models()
        current = self.namespace["get_closet_checkpoint_match"](str(path))
        version = file_identity.cache_file_identity(path)
        self.hash_cache.get.return_value = {"sha256": "a" * 64, "file_identity": version}
        lock = self.namespace["_checkpoint_lock"]

        @contextmanager
        def publish():
            self.namespace["_checkpoint_lock"] = lock
            current.calculate_shorthash()
            with lock:
                yield

        def read():
            self.namespace["_checkpoint_lock"] = publish()
            return version

        with patch.object(current, "file_version", side_effect=read):
            self.assertIs(target.current(), current)
        self.assertEqual(target.sha256, "a" * 64)

    def test_a_refresh_cannot_pair_an_old_hash_with_replacement_file_attributes(self):
        path = self.make_file(self.models)
        self.files = [str(path)]
        self.hashes.sha256_from_cache = lambda *_: "a" * 64
        self.list_models()
        target = self.selection(str(path))
        self.list_models()
        path.write_bytes(b"other model")
        with self.assertRaisesRegex(ValueError, "changed"):
            target.current()

    def test_unchanged_rescan_during_a_version_check_keeps_the_latest_registration(self):
        path = str(self.make_file(self.models))
        self.files = [path]
        read = self.checkpoint_info.file_version

        def rescan(filename):
            stamp = read(filename)
            self.list_models()
            return stamp

        for digest in (None, "a" * 64):
            self.hashes.sha256_from_cache = Mock(return_value=digest)
            self.list_models()
            with patch.object(self.checkpoint_info, "file_version", rescan):
                target = self.selection(path)
                self.list_models()
                self.assertIs(target.current(), self.namespace["get_closet_checkpoint_match"](path))

    def test_an_unhashed_selection_does_not_adopt_a_hash_from_another_file_version(self):
        path = self.make_file(self.models)
        self.files = [str(path)]
        self.list_models()
        target = self.selection(str(path))
        other = self.make_file(self.models, "other.ckpt")
        self.hash_cache.get.return_value = {"sha256": "a" * 64, "file_identity": file_identity.cache_file_identity(other)}
        target.info.calculate_shorthash()
        self.assertIsNone(target.sha256)
        with self.assertRaisesRegex(ValueError, "changed"):
            target.current()

    def test_a_hash_computed_during_the_first_version_read_must_match_that_version(self):
        path = self.make_file(self.models)
        self.files = [str(path)]
        self.list_models()
        info = self.namespace["get_closet_checkpoint_match"](str(path))
        version = info.file_version()

        def replace(_info):
            path.write_bytes(b"new model")
            info.calculate_shorthash()
            return version

        with patch.object(self.checkpoint_info, "file_version", replace):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.selection(str(path))

    def test_fast_switch_uses_a_matching_prefetched_hash_and_drops_it_on_rehash(self):
        path = str(self.make_file(self.models))
        key = self.checkpoint_info.cache_key(path)
        record = {"sha256": "a" * 64, "file_identity": file_identity.cache_file_identity(path)}
        self.files = [path]
        self.hash_cache.get_many = lambda _: {key: record}
        self.hashes.sha256_from_cache = lambda *_: record["sha256"]
        self.list_models()
        target = self.selection(path)
        target.verify_switch(target.current())
        self.hash_cache.get.assert_not_called()
        target.current().calculate_shorthash()
        with self.assertRaisesRegex(ValueError, "changed"):
            target.verify_switch(target.current())
        self.hash_cache.get.assert_called_once_with(key)

    def test_fast_switch_rejects_a_stale_entry_even_before_selection(self):
        path = self.make_file(self.models)
        self.files = [str(path)]
        self.hashes.sha256_from_cache = lambda *_: "a" * 64
        self.hash_cache.get.return_value = {"sha256": "a" * 64, "file_identity": file_identity.cache_file_identity(path)}
        self.list_models()
        path.write_bytes(b"new model")
        target = self.selection(str(path))
        with self.assertRaisesRegex(ValueError, "changed"):
            target.verify_switch(target.current())

    def test_weak_file_version_cannot_identify_a_new_unhashed_entry(self):
        self.files = [str(self.make_file(self.models))]
        self.list_models()
        with patch.object(self.checkpoint_info, "file_version", return_value=("file", 0, 0, 0, 10, 0, None)):
            target = self.selection(self.files[0])
            self.list_models()
            with self.assertRaisesRegex(ValueError, "changed"):
                target.current()

    def test_first_digest_is_retained_for_each_unhashed_selection(self):
        path = str(self.make_file(self.models))
        self.files = [path]
        self.list_models()
        first = self.selection(path)
        same = self.selection(path)
        a, b = "a" * 64, "a" * 10 + "b" * 54
        self.hashes.sha256 = Mock(side_effect=[a, b, None, b, a])
        version = file_identity.cache_file_identity(path)
        self.hash_cache.get.side_effect = [{"file_identity": version, "sha256": digest} for digest in (a, b)]
        info = first.info
        info.calculate_shorthash()
        info.calculate_shorthash()
        self.assertIs(self.selection(path).current(), info)
        for choice in (first, same):
            with self.assertRaises(ValueError):
                choice.current()
        info.calculate_shorthash()
        other = self.selection(path)
        info.calculate_shorthash()
        self.assertIs(other.current(), info)
        info.calculate_shorthash()
        with self.assertRaises(ValueError):
            other.current()
        self.assertIs(first.current(), info)

    def test_refiner_checks_the_selection_even_if_the_original_object_is_loaded(self):
        path = str(self.make_file(self.models))
        self.files = [path]
        self.list_models()
        target = self.selection(path)
        self.hash_cache.get.return_value = {"sha256": "a" * 64, "file_identity": file_identity.cache_file_identity(path)}
        target.info.calculate_shorthash()
        self.hashes.sha256 = lambda *_: "b" * 64
        target.info.calculate_shorthash()
        with self.assertRaises(ValueError):
            self.switch_refiner(path, target)

    def test_refiner_follows_the_first_digest_and_skips_an_already_loaded_move(self):
        initial = str(self.make_file(self.models, "initial.ckpt"))
        first = str(self.make_file(self.models))
        moved = str(self.make_file(self.models / "archive"))
        self.files = [initial, first]
        self.list_models()
        target = self.selection(first)
        self.hash_cache.get.return_value = {"sha256": "a" * 64, "file_identity": file_identity.cache_file_identity(first)}
        target.info.calculate_shorthash()
        self.files.append(moved)
        self.hashes.sha256_from_cache = lambda path, *_: "a" * 64 if path == moved else "a" * 10 + "b" * 54
        self.list_models()
        self.assertEqual(self.switch_refiner(initial, target)[0], [moved])
        self.assertEqual(self.switch_refiner(moved, target, switch=False)[0], [])

        info = target.current()
        resident = Mock(sd_checkpoint_info=info, loaded_checkpoint=(info.sha256, local_assets.file_version(moved)))
        self.list_models()
        self.assertEqual(self.switch_refiner(moved, target, switch=False, resident=resident)[0], [])

    def test_refiner_uses_the_loaded_digest_even_when_the_entry_was_rehashed(self):
        path = self.make_file(self.models)
        self.files = [str(path)]
        self.list_models()
        info = self.selection(str(path)).info
        info.calculate_shorthash()
        resident = Mock(sd_checkpoint_info=info, loaded_checkpoint=(info.sha256, local_assets.file_version(path)))
        self.hashes.sha256 = lambda *_: "a" * 10 + "b" * 54
        info.calculate_shorthash()
        target = self.selection(str(path))
        self.assertEqual(self.switch_refiner(str(path), target, resident=resident)[0], [str(path)])

    def test_refiner_rechecks_the_full_digest_when_the_selected_path_changes(self):
        initial = str(self.make_file(self.models, "initial.ckpt"))
        first = str(self.make_file(self.models))
        moved = str(self.make_file(self.models / "archive"))
        self.files = [initial, first]
        hashes = {initial: "c" * 64, first: "a" * 64}
        self.hashes.sha256_from_cache = lambda f, *_: hashes[f]
        self.list_models()
        target = self.selection(first)
        hashes[moved], hashes[first] = hashes[first], "a" * 10 + "b" * 54
        self.files.append(moved)
        self.list_models()
        self.assertEqual(self.switch_refiner(initial, target)[0], [moved])
        self.files.remove(moved)
        self.list_models()
        with self.assertRaises(ValueError):
            self.switch_refiner(initial, target)

    def test_temporary_switch_and_restore_keep_registered_links(self):
        initial = self.models / "initial.ckpt"
        selected = self.models / "selected.ckpt"
        try:
            initial.symlink_to(self.make_file(self.root, "external.ckpt"))
            selected.symlink_to(self.make_file(self.root, "blob"))
        except OSError as exc:
            self.skipTest(f"Symlinks unavailable: {exc}")
        self.files = [str(initial), str(selected)]
        self.list_models()
        target = self.selection(str(selected))
        self.assertEqual(self.switch_refiner(str(initial), target)[0], [str(selected)])
        self.assertEqual([info.filename for info in self.namespace["checkpoints_list"].values()], self.files)

    def test_hires_reopens_a_unique_basename_after_the_first_hash_in_both_display_modes(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        model = self.make_file(self.models / "sub", "base [deadbeef].ckpt")
        self.files = [str(self.make_file(self.models, "base.ckpt")), str(model)]
        self.list_models()
        match = self.namespace["get_closet_checkpoint_match"]
        target = match(str(model))
        ui, opts, shared = load_main_entry()
        ui.sd_models.get_closet_checkpoint_match = match
        ui.sd_models.checkpoint_tiles = self.namespace["checkpoint_tiles"]
        ui.sd_models.CheckpointSelection = self.namespace["CheckpointSelection"]
        shared.latent_upscale_modes = {}
        shared.latent_upscale_default_mode = "nearest"
        source = ROOT / "modules/processing.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        owner = next(x for x in tree.body if getattr(x, "name", None) == "StableDiffusionProcessingTxt2Img")
        tree.body = [x for x in owner.body if getattr(x, "name", None) == "init"]
        env = {"shared": shared, "sd_models": ui.sd_models, "state": SimpleNamespace(processing_has_refined_job_count=True)}
        exec(compile(tree, str(source), "exec"), env)  # noqa: S102
        params = SimpleNamespace(
            enable_hr=True, hr_checkpoint_name=target.name, hr_additional_modules=None,
            extra_generation_params={}, hr_scheduler="Automatic", hr_upscaler=None, calculate_target_resolution=Mock(),
        )
        env["init"](params, [], [], [])
        title = params.extra_generation_params["Hires checkpoint"]
        self.assertEqual(title, model.name)
        target.calculate_shorthash()
        for short in (False, True):
            opts.sd_checkpoint_dropdown_use_short = short
            for default in ("Use same checkpoint", "None"):
                saved = ui.checkpoint_from_infotext(title, default)
                if isinstance(saved, dict):
                    self.assertIn(saved["value"], saved["choices"])
                    self.assertEqual(saved["choices"][0], default)
                    saved = saved["value"]
                self.assertIn(saved, ui.sd_models.checkpoint_tiles(short))
                self.assertIs(match(saved), target)
                self.assertEqual(ui.checkpoint_from_infotext(default, default), default)

    def test_infotext_does_not_replace_an_ambiguous_name_with_a_different_models_basename(self):
        name = "base [deadbeef].ckpt"
        other = self.make_file(self.models, name)
        model = self.make_file(self.models / "sub", name)
        self.files = [str(other), str(model)]
        self.list_models()
        match = self.namespace["get_closet_checkpoint_match"]
        target = match(str(model))
        self.assertIsNot(match(model.name), target)
        self.assertIsNone(match(target.infotext_title()))

    def test_rehash_cannot_move_a_saved_basename_to_a_shorter_title(self):
        first = self.make_file(self.models / "a")
        second = self.make_file(self.models / "b")
        self.files = [str(first), str(second)]
        self.list_models()
        match = self.namespace["get_closet_checkpoint_match"]
        target = match(str(first))
        title = target.infotext_title()
        target.calculate_shorthash()
        self.assertIsNone(match(first.name))
        self.assertIsNone(match(title))
        self.assertIs(match(target.name), target)
        self.assertIs(match(target.short_title), target)
        self.files.remove(str(second))
        self.files.append(str(self.make_file(self.models, "xmodel.ckpt")))
        self.list_models()
        self.assertEqual(match(first.name).filename, str(first))

    def test_pasting_a_saved_name_cannot_select_a_new_root_duplicate(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, opts, _ = load_main_entry()
        match = self.namespace["get_closet_checkpoint_match"]
        ui.sd_models.get_closet_checkpoint_match = match
        ui.sd_models.checkpoint_tiles = self.namespace["checkpoint_tiles"]
        for stem in ("model", "model [deadbeef]"):
            first = self.make_file(self.models / "a", stem + ".ckpt")
            other = self.make_file(self.models / "b", "model.gguf")
            self.files = [str(first), str(other)]
            self.list_models()
            recorded = match(str(first)).infotext_title()
            self.assertNotIn(str(self.root), recorded)
            self.files.append(str(self.make_file(self.models, first.name)))
            self.list_models()
            for short in (False, True):
                opts.sd_checkpoint_dropdown_use_short = short
                for default in ("None", "Use same checkpoint"):
                    with self.subTest(stem=stem, short=short, default=default):
                        self.assertEqual(ui.checkpoint_from_infotext(recorded, default), default)

    def test_pasted_checkpoint_retains_the_hash_across_a_move_and_replacement(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, opts, _ = load_main_entry()
        match = self.namespace["get_closet_checkpoint_match"]
        tiles = self.namespace["checkpoint_tiles"]
        ui.sd_models.get_closet_checkpoint_match = match
        ui.sd_models.checkpoint_tiles = tiles
        moved = str(self.make_file(self.models / "archive"))
        for directory in (self.models, self.models / "a"):
            first = str(self.make_file(directory))
            sha = {first: "a" * 64}
            self.hashes.sha256_from_cache = lambda path, *_, sha=sha: sha[path]
            self.files = [first]
            self.list_models()
            title = match(first).infotext_title()
            values = []
            for short in (False, True):
                opts.sd_checkpoint_dropdown_use_short = short
                for default in ("None", "Use same checkpoint"):
                    saved = ui.checkpoint_from_infotext(title, default)
                    if isinstance(saved, dict):
                        self.assertIn(saved["value"], saved["choices"])
                        saved = saved["value"]
                    self.assertIn(saved, tiles(short))
                    self.assertIs(match(saved), match(first))
                    values.append(saved)
            sha[moved], sha[first] = sha[first], "b" * 64
            self.files.append(moved)
            self.list_models()
            for saved in values:
                with self.subTest(original=first, saved=saved):
                    self.assertIs(match(saved), match(moved))
            self.files.remove(moved)
            self.list_models()
            for saved in values:
                with self.subTest(replacement=first, saved=saved):
                    self.assertIsNone(match(saved))

    def test_pasting_a_newly_ambiguous_refiner_clears_the_previous_choice(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        target = self.make_file(self.models, "base [deadbeef].ckpt")
        self.files = [str(target)]
        self.list_models()
        match = self.namespace["get_closet_checkpoint_match"]
        # Old images can contain the bare stem. New ones retain the extension.
        title = match(str(target)).short_title
        saved = match(str(target)).infotext_title()
        self.files.append(str(self.make_file(self.models, "base.ckpt")))
        self.list_models()
        self.assertIsNone(match(title))
        self.assertIs(match(saved), match(str(target)))
        ui, opts, _ = load_main_entry()
        ui.sd_models.get_closet_checkpoint_match = match
        for short in (False, True):
            opts.sd_checkpoint_dropdown_use_short = short
            self.assertEqual(ui.checkpoint_from_infotext(title, "None"), "None")
            self.assertEqual(ui.checkpoint_from_infotext(title, "Use same checkpoint"), "Use same checkpoint")

    def test_paste_preserves_explicit_hashes_that_would_disappear_from_the_dropdown(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, opts, _ = load_main_entry()
        match = ui.sd_models.get_closet_checkpoint_match = self.namespace["get_closet_checkpoint_match"]
        tiles = ui.sd_models.checkpoint_tiles = self.namespace["checkpoint_tiles"]
        path = self.make_file(self.models / "sub", "filter.ckpt")
        self.files = [str(path)]
        self.namespace["model_hash"] = self.model_hash
        path.write_bytes(bytes(0x100000) + b"A" * 0x10000)
        self.list_models()
        target = match(str(path))
        labels = [target.hash, *(f"{name} [{target.hash}]" for name in (target.name, path.name, path.stem))]
        captured = set()
        for name in labels:
            for short in (False, True):
                opts.sd_checkpoint_dropdown_use_short = short
                for default in ("Use same checkpoint", "None"):
                    with self.subTest(title=name, short=short, default=default):
                        update = ui.checkpoint_from_infotext(name, default)
                        self.assertIsInstance(update, dict)
                        self.assertEqual(update["value"], name)
                        self.assertEqual(update["choices"].count(name), 1)
                        refresh = ui.refresh_checkpoint_selection(name, [default, *tiles(short)])
                        self.assertEqual(refresh["value"], name)
                        self.assertIn(name, refresh["choices"])
                        self.assertIs(self.selection(name).current(), target)
                        captured.add(name)
        path.write_bytes(bytes(0x100000) + b"B" * 0x10000)
        for value in captured:
            with self.assertRaisesRegex(ValueError, "changed"):
                self.selection(value)
        self.list_models()
        for value in labels:
            self.assertEqual(ui.refresh_checkpoint_selection(value, ["None", *tiles(True)])["value"], "None")

    def test_paste_keeps_full_digest_and_a_short_digest_when_the_long_title_conflicts(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, opts, _ = load_main_entry()
        match = ui.sd_models.get_closet_checkpoint_match = self.namespace["get_closet_checkpoint_match"]
        tiles = ui.sd_models.checkpoint_tiles = self.namespace["checkpoint_tiles"]
        opts.sd_checkpoint_dropdown_use_short = False
        model = str(self.make_file(self.models))
        self.files = [model, str(self.make_file(self.models, "model.ckpt [aaaaaaaaaa].gguf"))]
        self.hashes.sha256_from_cache = lambda path, *_: "a" * 64 if path == model else None
        self.list_models()
        target = match(model)
        self.assertEqual(target.tile(), "model.ckpt")
        for title in (target.sha256, target.short_title, target.shorthash):
            with self.subTest(title=title):
                update = ui.checkpoint_from_infotext(title, "None")
                self.assertEqual(update["value"], title)
                self.assertIn(title, update["choices"])
                self.assertEqual(ui.refresh_checkpoint_selection(title, ["None", *tiles()])["value"], title)
                self.assertIs(self.selection(title).current(), target)

    def test_fast_switch_records_a_verified_checksum_even_when_stems_collide(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, opts, _ = load_main_entry()
        opts.sd_checkpoint_dropdown_use_short = True
        ui.sd_models.get_closet_checkpoint_match = self.namespace["get_closet_checkpoint_match"]
        ui.sd_models.checkpoint_tiles = self.namespace["checkpoint_tiles"]
        path = self.make_file(self.models, "filter.ckpt")
        other = self.make_file(self.models, "filter.gguf")
        self.files = [str(path), str(other)]
        self.namespace["model_hash"] = Mock(wraps=self.model_hash)
        path.write_bytes(bytes(0x100000) + b"A" * 0x10000)
        self.list_models()
        choice = self.selection(str(path))
        self.namespace["model_hash"].reset_mock()
        recorded = choice.verify_switch(choice.current())
        self.assertEqual(recorded, f"{path.name} [{choice.info.hash}]")
        self.namespace["model_hash"].assert_called_once()
        self.namespace["model_hash"].reset_mock()
        pasted = ui.checkpoint_from_infotext(recorded, "None")["value"]
        replay = self.selection(pasted)
        self.assertEqual(replay.verify_switch(replay.current()), recorded)
        self.namespace["model_hash"].assert_called_once()
        path.write_bytes(bytes(0x100000) + b"B" * 0x10000)
        stale = self.selection(str(path))
        with self.assertRaisesRegex(ValueError, "changed"):
            stale.verify_switch(stale.current())
        self.files = [str(other), str(self.make_file(self.models, "xfilter.ckpt"))]
        self.list_models()
        self.assertEqual(ui.checkpoint_from_infotext(recorded, "None"), "None")
        with self.assertRaises(ValueError):
            self.selection(pasted)

    def test_fast_switch_never_records_a_colliding_short_name(self):
        path = self.make_file(self.models / "sub")
        self.namespace["model_hash"] = lambda p: "1234abcd" if p == str(path) else "11111111"
        self.files = [str(path)]
        for label, expected in (
            ("model.ckpt [1234abcd]", "model [1234abcd]"),
            ("model [1234abcd]", "1234abcd"),
            ("1234abcd", "model.ckpt [1234abcd]"),
        ):
            with self.subTest(label=label):
                self.files.append(str(self.make_file(self.models, label + ".gguf")))
                self.list_models()
                choice = self.selection(str(path))
                title = choice.verify_switch(choice.current())
                self.assertEqual(title, expected)
                match = self.namespace["get_closet_checkpoint_match"](title, from_infotext=True)
                self.assertIn(match, (choice.info, None))

    def test_paste_requires_an_exact_name_and_the_recorded_checksum(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, opts, _ = load_main_entry()
        match = self.namespace["get_closet_checkpoint_match"]
        ui.sd_models.get_closet_checkpoint_match = match
        ui.sd_models.checkpoint_tiles = self.namespace["checkpoint_tiles"]
        checksum = "model [aaaaaaaaaa]"
        for stem, saved in (("model", checksum), (checksum, checksum), ("xmodel", "model.ckpt"), ("xmodel", "model")):
            self.files = [str(self.make_file(self.models / "sub", stem + ".ckpt"))]
            self.list_models()
            for short in (False, True):
                opts.sd_checkpoint_dropdown_use_short = short
                with self.subTest(stem=stem, saved=saved, short=short):
                    self.assertEqual(ui.checkpoint_from_infotext(saved, "None"), "None")

    def test_paste_cannot_take_another_models_extension_shaped_stem(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, opts, _ = load_main_entry()
        opts.sd_checkpoint_dropdown_use_short = False
        match = self.namespace["get_closet_checkpoint_match"]
        ui.sd_models.get_closet_checkpoint_match = match
        ui.sd_models.checkpoint_tiles = self.namespace["checkpoint_tiles"]
        first = self.make_file(self.models / "a", "model.ckpt.gguf")
        self.files = [str(first)]
        self.list_models()
        title = match(str(first)).infotext_title()
        self.files.append(str(self.make_file(self.models / "b", "model.ckpt")))
        self.list_models()
        self.assertEqual(ui.checkpoint_from_infotext("model.ckpt", "None"), "None")
        self.assertIs(match(ui.checkpoint_from_infotext(title, "None")), match(str(first)))

    def test_refresh_and_paste_reject_an_ambiguous_checksum(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, opts, _ = load_main_entry()
        tiles = self.namespace["checkpoint_tiles"]
        match = self.namespace["get_closet_checkpoint_match"]
        ui.sd_models.get_closet_checkpoint_match = match
        ui.sd_models.checkpoint_tiles = tiles
        opts.sd_checkpoint_dropdown_use_short = True
        literal = str(self.make_file(self.models, "model [aaaaaaaaaa].ckpt"))
        self.files = [literal]
        self.list_models()
        literal_tile = tiles(True)[0]
        self.assertEqual(literal_tile, "model [aaaaaaaaaa].ckpt")
        previous = "model [aaaaaaaaaa]"
        base = str(self.make_file(self.models))
        self.files.append(base)
        self.hashes.sha256_from_cache = lambda f, *_: "a" * 64 if f == base else None
        self.list_models()
        for default in ("Use same checkpoint", "None"):
            choices = [default, *tiles(True)]
            self.assertEqual(ui.refresh_checkpoint_selection(literal_tile, choices)["value"], literal_tile)
            self.assertEqual(ui.refresh_checkpoint_selection(previous, choices)["value"], default)
            self.assertEqual(ui.checkpoint_from_infotext(previous, default), default)

    def test_refresh_keeps_an_exact_registered_name_after_the_first_hash(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, opts, _ = load_main_entry()
        tiles = self.namespace["checkpoint_tiles"]
        match = self.namespace["get_closet_checkpoint_match"]
        ui.sd_models.get_closet_checkpoint_match = match
        ui.sd_models.checkpoint_tiles = tiles
        base = str(self.make_file(self.models))
        opts.sd_checkpoint_dropdown_use_short = False
        self.files = [base, str(self.make_file(self.models / "sub"))]
        self.hashes.sha256_from_cache = lambda *_: None
        self.list_models()
        current = match(base).tile(False)
        self.assertEqual(current, "model.ckpt")
        match(base).calculate_shorthash()
        for default in ("Use same checkpoint", "None"):
            updated = ui.refresh_checkpoint_selection(current, [default, *tiles(False)])
            self.assertIs(match(updated["value"]), match(base))
            self.assertEqual(ui.checkpoint_from_infotext(current, default), default)

    def test_saved_dropdown_values_resolve_after_first_hash_without_reusing_a_replaced_model(self):
        from tools.tests.test_additional_module_identity import load_main_entry
        from tools.tests.test_ui_loadsave_selection import gr, load_add_component

        ui, opts, _ = load_main_entry()
        ui.sd_models.get_closet_checkpoint_match = self.namespace["get_closet_checkpoint_match"]
        add_component = load_add_component()
        self.files = [str(self.make_file(self.models))]
        tiles = self.namespace["checkpoint_tiles"]
        for short in (False, True):
            opts.sd_checkpoint_dropdown_use_short = short
            self.hashes.sha256_from_cache = lambda *_: None
            self.list_models()
            unhashed = tiles(short)[0]
            self.hashes.sha256_from_cache = lambda *_: "a" * 64
            self.list_models()
            hashed = tiles(short)[0]
            for default in ("Use same checkpoint", "None"):
                for saved, expected in ((unhashed, hashed), (hashed, hashed), (hashed.replace("a" * 10, "b" * 10), default)):
                    with self.subTest(short=short, default=default, saved=saved):
                        dropdown = gr.Dropdown(choices=[default, hashed], value=default)
                        dropdown.resolve_saved_value = ui.saved_checkpoint_value
                        loader = SimpleNamespace(finalized_ui=False, ui_settings={"model/value": saved}, component_mapping={})
                        add_component(loader, "model", dropdown)
                        self.assertEqual(dropdown.preprocess(dropdown.value), expected)

    def test_saved_dropdown_names_are_not_resolved_as_hashes_or_flattened_paths(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, _, _ = load_main_entry()
        ui.sd_models.get_closet_checkpoint_match = self.namespace["get_closet_checkpoint_match"]
        self.files = [str(self.make_file(self.models / "sub", "base.ckpt"))]
        self.namespace["model_hash"] = lambda _: "deadbeef"
        self.hashes.sha256_from_cache = lambda *_: "a" * 64
        self.list_models()
        for value in ("deadbeef", "sub_base", "base.ckpt"):
            with self.subTest(value=value):
                self.assertEqual(ui.saved_checkpoint_value(value), value)

    def test_refresh_and_paste_do_not_use_a_flattened_api_alias_as_a_missing_short_name(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, opts, _ = load_main_entry()
        opts.sd_checkpoint_dropdown_use_short = True
        match = self.namespace["get_closet_checkpoint_match"]
        tiles = self.namespace["checkpoint_tiles"]
        ui.sd_models.get_closet_checkpoint_match = match
        ui.sd_models.checkpoint_tiles = tiles
        self.files = [str(self.make_file(self.models, "sdxl_base.ckpt"))]
        self.list_models()
        selected = tiles(True)[0]
        self.assertIs(match(selected, from_infotext=True), match(self.files[0]))
        self.files = [str(self.make_file(self.models / "sdxl", "base.ckpt"))]
        self.list_models()
        self.assertIs(match(selected), match(self.files[0]))
        for default in ("None", "Use same checkpoint"):
            with self.subTest(default=default):
                self.assertEqual(ui.refresh_checkpoint_selection(selected, [default, *tiles(True)])["value"], default)
                self.assertEqual(ui.checkpoint_from_infotext(selected, default), default)

    def test_refresh_does_not_replace_a_missing_root_file_with_a_nested_namesake(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, opts, _ = load_main_entry()
        ui.sd_models.get_closet_checkpoint_match = self.namespace["get_closet_checkpoint_match"]
        root = self.make_file(self.models)
        self.files = [str(root), str(self.make_file(self.models / "sub"))]
        self.list_models()
        root.unlink()
        self.files.pop(0)
        self.list_models()
        for short in (False, True):
            opts.sd_checkpoint_dropdown_use_short = short
            choices = ["None", *self.namespace["checkpoint_tiles"](short)]
            self.assertEqual(ui.refresh_checkpoint_selection(root.name, choices)["value"], "None")

    def test_refresh_keeps_the_selected_model_after_hashing_and_moving_it(self):
        from tools.tests.test_additional_module_identity import load_main_entry

        ui, opts, _ = load_main_entry()
        match = self.namespace["get_closet_checkpoint_match"]
        tiles = self.namespace["checkpoint_tiles"]
        ui.sd_models.get_closet_checkpoint_match = match
        ui.sd_models.checkpoint_tiles = tiles
        for short in (False, True):
            opts.sd_checkpoint_dropdown_use_short = short
            first = str(self.make_file(self.models / "a"))
            self.files = [first]
            self.hashes.sha256_from_cache = lambda *_: None
            self.list_models()
            current = tiles(short)[0]
            match(first).calculate_shorthash()
            update = ui.refresh_checkpoint_selection(current, ["None", *tiles(short)])
            self.assertIn(update["value"], update["choices"])
            self.assertIs(match(update["value"]), match(first))
            moved = str(self.make_file(self.models / "archive"))
            self.files = [first, moved]
            self.hashes.sha256_from_cache = lambda f, *_, moved=moved: ("a" if f == moved else "b") * 64
            self.list_models()
            update = ui.refresh_checkpoint_selection(update["value"], ["None", *tiles(short)])
            self.assertIn(update["value"], update["choices"])
            self.assertIs(match(update["value"]), match(moved))
            self.files = [first]
            self.list_models()
            self.assertEqual(ui.refresh_checkpoint_selection(update["value"], ["None", *tiles(short)])["value"], "None")

    def test_flattened_model_name_can_end_in_a_version_label(self):
        for label in ("v1", "日本語", "1234567z", "v123456789"):
            with self.subTest(label=label):
                model = self.make_file(self.models / "sdxl", f"base [{label}].ckpt")
                other = self.make_file(self.models, "sdxl_base.ckpt")
                self.files = [str(model), str(other)]
                self.list_models()
                match = self.namespace["get_closet_checkpoint_match"]
                advertised = f"sdxl_base [{label}]"
                self.assertEqual(match(advertised).filename, str(model))
                self.assertIn(advertised, self.namespace["checkpoint_aliases"])

    def test_ambiguous_checksum_shaped_model_name_does_not_select_an_unrelated_flat_file(self):
        for digits in ("deadbeef", "DEADBEEF00"):
            with self.subTest(digits=digits):
                nested = self.make_file(self.models / "sdxl", f"base [{digits}].ckpt")
                flat = self.make_file(self.models, "sdxl_base.ckpt")
                self.files = [str(nested), str(flat)]
                self.list_models()
                match = self.namespace["get_closet_checkpoint_match"]
                self.assertIsNone(match(f"sdxl_base [{digits}]"))
                self.assertEqual(match(str(nested)).filename, str(nested))
                self.assertEqual(match(str(flat)).filename, str(flat))

    def test_checksum_cannot_match_a_flattened_path_after_deletion(self):
        for suffix in ("", " [deadbeef00]"):
            with self.subTest(suffix=suffix):
                remaining = self.make_file(self.models / "sdxl", f"base{suffix}.ckpt")
                self.files = [str(remaining)]
                self.list_models()
                match = self.namespace["get_closet_checkpoint_match"]
                self.assertIsNone(match("sdxl_base [deadbeef00]"))
                self.assertEqual(match(remaining.stem).filename, str(remaining))
                self.assertEqual(match(remaining.name).filename, str(remaining))

    def test_reserved_flattened_name_cannot_be_claimed_by_a_different_short_title(self):
        nested = str(self.make_file(self.models / "sdxl", "base [5dc27af287].ckpt"))
        flat = str(self.make_file(self.models, "sdxl_base.ckpt"))
        digest = "5dc27af287" + "0" * 54
        self.hashes.sha256_from_cache = lambda path, *_: digest if path == flat else None
        for order in ([nested, flat], [flat, nested]):
            with self.subTest(order=order):
                infos = [self.checkpoint_info(path) for path in order]
                index = self.namespace["_checkpoint_index"]
                self.namespace["checkpoints_list"], self.namespace["checkpoint_aliases"] = index(infos)
                match = self.namespace["get_closet_checkpoint_match"]
                old = match(flat)
                self.assertEqual(match(nested).name_for_extra, "base [5dc27af287]")
                self.assertIsNone(match(old.short_title))
                self.assertIs(match(old.title), old)
                self.assertIs(match(digest[:10]), old)
                old.calculate_shorthash()
                self.assertIsNone(match("sdxl_base [5dc27af287]"))
                self.assertIsNone(match(digest[:10]))
                self.hashes.sha256 = lambda *_args, digest=digest: digest
                old.calculate_shorthash()
                self.assertIsNone(match(old.short_title))
                self.hashes.sha256 = lambda *_args: "a" * 64

    def test_retired_checksum_cannot_select_an_impostor_until_that_name_leaves_the_list(self):
        sha = "a" * 64
        original = str(self.make_file(self.models))
        for label in ("model [aaaaaaaaaa]", "model.ckpt [aaaaaaaaaa]", sha[:10], sha):
            lookalike = str(self.make_file(self.models, f"{label}.ckpt"))
            for paths in ([original, lookalike], [lookalike, original]):
                with self.subTest(label=label, order=paths):
                    self.files = []
                    self.list_models()
                    self.hashes.sha256_from_cache = lambda path, *_: sha if path == original else None
                    for path in paths:
                        self.checkpoint_info(path).register()
                    self.assertEqual([info.filename for info in self.namespace["checkpoints_list"].values()], paths)
                    match = self.namespace["get_closet_checkpoint_match"]
                    self.assertIsNone(match(label))
                    self.hashes.sha256 = lambda *_: "b" * 64
                    match(original).calculate_shorthash()
                    self.assertIsNone(match(label))
                    self.assertIsNone(self.namespace["checkpoint_aliases"][label])
                    self.assertEqual(match(f"{label}.ckpt").filename, lookalike)
                    self.files = [lookalike]
                    self.list_models()
                    self.assertIsNone(match(label))
                    self.assertEqual(match(lookalike).filename, lookalike)
                    self.files = [original]
                    self.list_models()
                    self.assertEqual(match(label).filename, original)
                    self.files = [lookalike]
                    self.list_models()
                    self.assertEqual(match(label).filename, lookalike)

    def test_checksum_like_stem_cannot_take_a_saved_title_when_the_digest_is_not_cached(self):
        for suffix in ("deadbeef", "DEADBEEF00"):
            for base in ("model", "model.ckpt"):
                with self.subTest(suffix=suffix, base=base):
                    label = f"{base} [{suffix}]"
                    first = str(self.make_file(self.models / "sub"))
                    other = str(self.make_file(self.models, f"{label}.ckpt"))
                    self.files = [first, other]
                    self.list_models()
                    match = self.namespace["get_closet_checkpoint_match"]
                    self.assertIsNone(match(label))
                    self.assertEqual(match(other).filename, other)
                    self.files = [other]
                    self.list_models()
                    self.assertEqual(match(label).filename, other)

    def test_new_collision_during_rehash_is_not_retired_as_an_ordinary_alias(self):
        original = str(self.make_file(self.models))
        label = "a" * 10
        other = str(self.make_file(self.models, f"{label}.ckpt"))
        self.files = [original, other]
        self.list_models()
        match = self.namespace["get_closet_checkpoint_match"]
        self.assertEqual(match(label).filename, other)
        self.hashes.sha256 = Mock(side_effect=["a" * 64, "b" * 64])
        for _ in range(2):
            match(original).calculate_shorthash()
            self.assertIsNone(match(label))
        self.files = []
        self.list_models()
        self.assertFalse(self.namespace["checkpoints_list"].conflicts)

    def test_scan_keeps_a_collision_discovered_while_publishing_a_removed_models_hash(self):
        label = "a" * 10
        first = str(self.make_file(self.models))
        remaining = str(self.make_file(self.models, f"{label}.ckpt"))
        self.files = [first, remaining]
        self.list_models()
        match = self.namespace["get_closet_checkpoint_match"]
        info = match(first)
        self.files = [remaining]
        index = self.namespace["_checkpoint_index"]

        def rehash_after_indexing(*args, **kwargs):
            result = index(*args, **kwargs)
            self.namespace["_checkpoint_index"] = index
            info.calculate_shorthash()
            self.assertIsNone(match(label))
            return result

        self.namespace["_checkpoint_index"] = rehash_after_indexing
        self.list_models()
        self.assertIsNone(match(label))
        self.assertEqual(match(remaining).filename, remaining)
        self.assertIsNone(match(first))

    def test_plain_duplicate_stem_recovers_when_one_model_leaves(self):
        a = str(self.make_file(self.models / "first", "named [v1].ckpt"))
        b = str(self.make_file(self.models / "last", "named [v1].ckpt"))
        self.files = [a, b]
        self.list_models()
        match = self.namespace["get_closet_checkpoint_match"]
        self.assertIsNone(match("named [v1]"))
        self.files = [b]
        self.list_models()
        self.assertEqual(match("named [v1]").filename, b)

    def test_stale_checksum_cannot_match_part_of_a_different_filename(self):
        for n in (8, 10, 64):
            with self.subTest(length=n):
                token = "d" * n
                fragment = str(self.make_file(self.models, f"other [{token}].ckpt"))
                exact = str(self.make_file(self.models, f"{token}.ckpt"))
                self.files = [fragment]
                self.list_models()
                match = self.namespace["get_closet_checkpoint_match"]
                self.assertIsNone(match(token))
                self.assertEqual(match("other").filename, fragment)
                self.files.append(exact)
                self.list_models()
                self.assertEqual(match(token).filename, exact)

    def test_scan_retries_an_invalidated_digest_and_bounds_continuous_changes(self):
        path = str(self.make_file(self.models))
        self.files = [path]
        key = self.checkpoint_info.cache_key(path)
        digest = "a" * 64
        for case, expected, count in (("same", digest, 2), ("replace", digest, 3), ("weak", None, 3), ("churn", None, 3)):
            with self.subTest(case=case):
                self.hashes.sha256_from_cache = lambda _file, _key, _addnet, entry: entry if isinstance(entry, str) else None
                live = self.checkpoint_info(path)
                live.register()
                calls = []

                def prefetch(keys, case=case, calls=calls, live=live):
                    self.assertFalse(self.namespace["_checkpoint_lock"].locked())
                    calls.append(list(keys))
                    self.assertLessEqual(len(calls), 4)
                    previous = live.sha256
                    self.hashes.sha256 = lambda *_: "b" * 64 if case == "churn" and previous == digest else digest
                    live.calculate_shorthash()
                    if case == "weak" or (case == "replace" and len(calls) == 2):
                        return {}
                    return {key: previous}

                self.namespace["cache"].cache = lambda _: SimpleNamespace(get_many=prefetch)
                self.list_models()
                current = self.namespace["checkpoint_aliases"][path]
                self.assertEqual(current.sha256, expected)
                self.assertEqual(calls, [[key]] * count)
                if expected is None:
                    self.assertIsNone(current.shorthash)
                    self.assertNotIn(digest, self.namespace["checkpoint_aliases"])
                    self.assertNotIn("b" * 64, self.namespace["checkpoint_aliases"])

    def test_slow_scan_cannot_overwrite_newer_scan(self):
        old = str(self.make_file(self.models, "old.ckpt"))
        self.files = [str(self.make_file(self.models, "new.ckpt"))]
        with self.paused_call(self.list_models, self.loader, "load_models", [old]):
            self.list_models()
        self.assertEqual([info.filename for info in self.namespace["checkpoints_list"].values()], self.files)

    def test_scan_skips_only_exact_saved_paths_already_found(self):
        scanned = str(self.make_file(self.models))
        alternate = os.path.join(str(self.models), ".", "model.ckpt")
        external = str(self.make_file(self.root, "external.ckpt"))
        self.files = [scanned]
        local_assets.library.return_value = {"forge_checkpoint": [scanned, external]}
        local_assets.selection.return_value = {"checkpoints": {"a": scanned, "b": external, "c": alternate}}

        with patch.object(os.path, "isfile", wraps=os.path.isfile) as isfile:
            self.list_models()

        self.assertEqual(isfile.call_args_list, [call(external), call(alternate)])
        filenames = [info.filename for info in self.namespace["checkpoints_list"].values()]
        self.assertCountEqual(filenames, [scanned, external])

    def test_scan_retries_missing_paths_and_includes_later_selections(self):
        missing = self.root / "missing.ckpt"
        added = str(self.make_file(self.root, "added.ckpt"))
        local_assets.library.return_value = {"forge_checkpoint": [str(missing)]}

        def select(engine):
            self.assertEqual(engine, "forge")
            missing.touch()
            return {"checkpoints": {"a": str(missing), "b": added}}

        local_assets.selection.side_effect = select
        self.list_models()
        filenames = [info.filename for info in self.namespace["checkpoints_list"].values()]
        self.assertCountEqual(filenames, [str(missing), added])

    def test_scan_does_not_ignore_invalid_saved_paths(self):
        for path in ([], {}):
            with self.subTest(path=path):
                local_assets.library.return_value = {"forge_checkpoint": [path]}
                with self.assertRaises(TypeError):
                    self.list_models()

    def test_scan_reads_a_normalized_path_once_and_resolves_absolute_spellings(self):
        filename = str(self.make_file(self.models))
        alternate = os.path.join(str(self.models), ".", "model.ckpt")
        if os.name == "nt":
            alternate = alternate.upper()
        self.files = [filename, alternate]
        read = self.namespace["model_hash"] = Mock(return_value="legacy")
        self.list_models()
        read.assert_called_once()
        (info,) = self.namespace["checkpoints_list"].values()
        for path in self.files:
            self.assertIs(self.namespace["get_closet_checkpoint_match"](path), info)
            self.namespace["shared"].opts.sd_model_checkpoint = path
            self.assertIs(self.namespace["select_checkpoint"](), info)

    def test_failed_scan_leaves_previous_list_intact(self):
        previous = self.checkpoint_info(str(self.make_file(self.models)))
        previous.register()
        self.files = [str(self.make_file(self.models, name)) for name in ("a.ckpt", "b.ckpt")]
        self.namespace["model_hash"] = Mock(side_effect=["legacy", RuntimeError("interrupted")])
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.list_models()
        self.assertEqual(list(self.namespace["checkpoints_list"].values()), [previous])
        self.assertIs(self.namespace["checkpoint_aliases"][previous.filename], previous)

    def test_scan_keeps_previous_list_visible_and_merges_manual_registration(self):
        old = self.checkpoint_info(str(self.make_file(self.models, "old.ckpt")))
        old.register()
        hand = self.checkpoint_info(str(self.make_file(self.models, "manual.ckpt")))
        extra = self.checkpoint_info(str(self.make_file(self.models, "outside.ckpt")))
        scanned = str(self.make_file(self.models, "scanned.ckpt"))
        with self.paused_call(self.list_models, self.loader, "load_models", [scanned, hand.filename]):
            self.assertEqual(list(self.namespace["checkpoints_list"].values()), [old])
            hand.register()
            extra.register()
        self.assertIs(self.namespace["checkpoint_aliases"][hand.filename], hand)
        self.assertEqual(
            [info.filename for info in self.namespace["checkpoints_list"].values()],
            [hand.filename, scanned, extra.filename],
        )

    def test_sibling_with_common_prefix_keeps_external_path(self):
        filename = self.make_file(self.root / "models-extra")
        info = self.checkpoint_info(str(filename))
        expected = os.path.abspath(filename).strip("/").strip("\\")
        self.assertEqual(info.name, expected)
        info.register()
        self.assertIs(self.namespace["checkpoint_aliases"][expected], info)

    def test_nested_checkpoint_keeps_relative_name(self):
        filename = self.make_file(self.models / "nested")
        info = self.checkpoint_info(str(filename))
        self.assertEqual(info.name, os.path.join("nested", "model.ckpt"))
        self.assertEqual(info.name_for_extra, "model")

    def test_duplicate_basename_alias_is_ambiguous_but_actual_paths_are_exact(self):
        left = self.make_file(self.models / "left")
        right = self.make_file(self.models / "right")
        first, second = self.checkpoint_info(str(left)), self.checkpoint_info(str(right))
        first.register()
        second.register()
        self.assertIsNone(self.namespace["checkpoint_aliases"]["model"])
        self.assertIs(self.namespace["checkpoint_aliases"][str(left.resolve())], first)
        self.assertIs(self.namespace["checkpoint_aliases"][str(right.resolve())], second)

    def test_missing_selected_checkpoint_does_not_load_another_installed_model(self):
        self.checkpoint_info(str(self.make_file(self.models))).register()
        self.namespace["shared"].opts.sd_model_checkpoint = str(self.root / "missing/model.ckpt")
        with self.assertRaisesRegex(FileNotFoundError, "selected checkpoint"):
            self.namespace["select_checkpoint"]()

    def test_preset_round_trip_after_relative_registration_keeps_the_same_file(self):
        selected = self.make_file(self.models)
        nested = self.make_file(self.models / "models")
        self.checkpoint_info(str(selected)).register()
        self.checkpoint_info(str(nested)).register()
        match = self.namespace["get_closet_checkpoint_match"]
        with chdir(self.root):
            registered = self.checkpoint_info(os.path.relpath(selected))
            registered.register()
            self.assertIs(match(str(selected)), registered)
            self.assertIs(match(match(str(selected)).filename), registered)
        self.assertEqual(registered.filename, str(selected))
        self.assertEqual(registered.name, selected.name)
        self.hashes.sha256 = Mock(return_value="a" * 64)
        registered.calculate_shorthash()
        self.hashes.sha256.assert_called_once_with(str(selected), registered.cache_key(str(selected)))

    def test_relative_custom_root_is_resolved_before_naming(self):
        custom = self.root / "custom"
        filename = self.make_file(custom / "nested")
        self.cmd_opts.ckpt_dirs = [os.path.relpath(custom)]
        info = self.checkpoint_info(str(filename))
        self.assertEqual(info.name, os.path.join("nested", "model.ckpt"))

    @unittest.skipUnless(os.name == "nt", "Windows checkpoint roots are case-insensitive")
    def test_windows_root_case_does_not_change_checkpoint_name(self):
        filename = self.make_file(self.models / "nested")
        self.namespace["model_path"] = str(self.models).upper()
        info = self.checkpoint_info(str(filename))
        self.assertEqual(info.name, os.path.join("nested", "model.ckpt"))

    @unittest.skipUnless(os.name == "nt", "Windows relpath can reject another drive")
    def test_other_drive_root_does_not_block_matching_default_root(self):
        filename = self.make_file(self.models / "nested")
        other_drive = "Z:" if filename.drive.upper() != "Z:" else "Y:"
        self.cmd_opts.ckpt_dirs = [other_drive + "\\checkpoints"]
        info = self.checkpoint_info(str(filename))
        self.assertEqual(info.name, os.path.join("nested", "model.ckpt"))


if __name__ == "__main__":
    unittest.main()
