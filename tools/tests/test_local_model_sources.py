"""Local asset contracts with no official denoiser, network, or CUDA requirement."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import struct
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from modules_forge import local_assets
from modules_forge.clef import local_source as clef_source
from modules_forge.qwen_image21 import core, local_source, quantized_cache, style_lora
from tools.tests.test_additional_module_identity import load_main_entry, stub_modules


def tensor_file(path, keys=None, value=1, metadata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = keys or {"weight": [1]}
    header = {"__metadata__": metadata or {}}
    payload = b""
    for key, shape in keys.items():
        count = 1
        for n in shape:
            count *= n
        data = struct.pack("<f", value) * count
        header[key] = {"dtype": "F32", "shape": shape, "data_offsets": [len(payload), len(payload) + len(data)]}
        payload += data
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    return path


def json_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def qwen_fixture(root, *, transformer=True):
    json_file(root / "model_index.json", {"_class_name": "QwenImage21Pipeline", **local_source.COMPONENTS})
    json_file(root / "text_encoder/config.json", {"model_type": "qwen3_vl"})
    json_file(root / "vae/config.json", {"_class_name": "AutoencoderKLQwenImage21"})
    json_file(root / "processor/processor_config.json", {"test": True})
    json_file(root / "scheduler/scheduler_config.json", {"_class_name": "FlowMatchEulerDiscreteScheduler"})
    for name in ("text_encoder", "vae"):
        tensor_file(root / name / "model.safetensors")
    if transformer:
        qwen_transformer(root / "transformer")
    return root


def qwen_transformer(root):
    json_file(root / "config.json", local_source.TRANSFORMER_CONFIG)
    keys = {f"transformer_blocks.{i}.attn.to_q.weight": [1, 1] for i in range(32)}
    keys.update({"img_in.weight": [1, 1], "txt_in.in_layer.weight": [1, 1]})
    tensor_file(root / "diffusion_pytorch_model.safetensors", keys)
    return root


class HashCacheBatchTests(unittest.TestCase):
    """One snapshot per model, one merged save for verified hashes, even on early exit."""

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.cache = self.root / "hashes.json"
        self.enterContext(patch.object(local_assets, "HASH_CACHE", self.cache))
        self.addCleanup(local_assets._cached_digest.cache_clear)
        self.model = self.root / "model"
        self.a = tensor_file(self.model / "a.safetensors")
        self.b = tensor_file(self.model / "b.safetensors", value=2)

    def records(self):
        return json.loads(self.cache.read_text(encoding="utf-8"))

    def test_directory_reads_full_cache_once_then_skips_disk_on_lru_hits(self):
        expected = local_assets.identity(self.model)
        json_file(self.cache, {**dict.fromkeys(map(str, range(1022)), {}), **self.records()})
        local_assets._cached_digest.cache_clear()
        with (
            patch.object(local_assets, "_hash_cache_records", wraps=local_assets._hash_cache_records) as read,
            patch.object(local_assets.hashlib, "file_digest", side_effect=AssertionError("unexpected rehash")),
            patch.object(os, "replace", wraps=os.replace) as replace,
        ):
            self.assertEqual(local_assets.identity(self.model), expected)
            read.assert_called_once_with()
            self.assertEqual(local_assets.identity(self.model), expected)
            read.assert_called_once_with()
            replace.assert_not_called()

    def test_directory_merges_once_and_keeps_last_1024_records(self):
        # A refreshed record at the front should survive eviction alongside the new file.
        old = {str(self.a): {"version": [0, 0, 0, 0], "sha256": "0" * 64}, **dict.fromkeys(map(str, range(1023)), {})}
        json_file(self.cache, old)
        with (
            patch.object(local_assets, "_hash_cache_records", wraps=local_assets._hash_cache_records) as read,
            patch.object(json, "dump", wraps=json.dump) as write,
            patch.object(os, "replace", wraps=os.replace) as replace,
        ):
            local_assets.identity(self.model)
            self.assertEqual(read.call_count, 2)  # Initial snapshot and merge before replacement.
            write.assert_called_once()
            replace.assert_called_once()
        keys = list(self.records())
        self.assertEqual(len(keys), 1024)
        self.assertEqual(keys[-2:], [str(self.a), str(self.b)])
        self.assertEqual(keys[0], "1")

    def test_nested_batches_share_pending_hashes_with_cancellable_lookups(self):
        with local_assets.hash_cache_batch():
            with local_assets.hash_cache_batch():
                first = local_assets.file_identity(self.a)
            self.assertFalse(self.cache.exists())
            with patch.object(local_assets.hashlib, "sha256", side_effect=AssertionError("unexpected rehash")):
                self.assertEqual(local_assets.file_identity(self.a, check_cancel=lambda: None), first)
        self.assertEqual(self.records()[str(self.a)]["sha256"], first["sha256"])

    def test_cancellable_hits_share_a_snapshot_and_still_check_cancellation(self):
        local_assets.identity(self.model)
        with (
            patch.object(local_assets, "_hash_cache_records", wraps=local_assets._hash_cache_records) as read,
            local_assets.hash_cache_batch(),
        ):
            local_assets.file_identity(self.a, check_cancel=lambda: None)
            with self.assertRaises(InterruptedError):
                local_assets.file_identity(self.b, check_cancel=Mock(side_effect=[None, InterruptedError]))
            read.assert_called_once_with()

    def test_cancel_flushes_completed_hashes_and_restores_standalone_saves(self):
        with self.assertRaises(InterruptedError), local_assets.hash_cache_batch():
            local_assets.file_identity(self.a)
            local_assets.file_identity(self.b, check_cancel=Mock(side_effect=[None, None, InterruptedError]))
        self.assertEqual(set(self.records()), {str(self.a)})
        local_assets.file_identity(self.b)
        self.assertEqual(set(self.records()), {str(self.a), str(self.b)})

    def test_change_during_hash_raises_and_flushes_only_verified_files(self):
        digest = local_assets.hashlib.file_digest

        def change_file(stream, algorithm):
            result = digest(stream, algorithm)
            self.b.write_bytes(b"replaced")
            return result

        with self.assertRaisesRegex(ValueError, "変更"), local_assets.hash_cache_batch():
            local_assets.file_identity(self.a)
            with patch.object(local_assets.hashlib, "file_digest", change_file):
                local_assets.file_identity(self.b)
        self.assertEqual(set(self.records()), {str(self.a)})

    def test_unconfirmed_digest_is_not_reused_after_change_time_recovers(self):
        version = local_assets.file_version(self.a)
        weak = (*version[:2], None, version[3])
        with (
            patch.object(local_assets, "file_version", side_effect=[version, weak, weak]),
            self.assertRaisesRegex(ValueError, "変更"),
        ):
            local_assets.file_identity(self.a)
        self.assertFalse(self.cache.exists())
        with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as read:
            local_assets.file_identity(self.a)
        read.assert_called_once()

    def test_conversion_digest_never_reuses_an_uncertain_version(self):
        weak = (self.a.stat().st_size, 0, None, 1)
        with (
            patch.object(local_assets, "_hash_cache_records", side_effect=AssertionError("uncertain version")),
            patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as read,
            local_assets.hash_cache_batch(),
        ):
            first = local_assets._digest(str(self.a), *weak)
            tensor_file(self.a, value=3)
            current = local_assets._digest(str(self.a), *weak)
        self.assertNotEqual(first, current)
        self.assertEqual(current, hashlib.sha256(self.a.read_bytes()).hexdigest())
        self.assertEqual(read.call_count, 2)
        self.assertFalse(self.cache.exists())

    def test_missing_change_counter_bypasses_both_caches(self):
        with (
            patch.object(local_assets, "file_version", return_value=(self.a.stat().st_size, 0, None, 0)),
            patch.object(local_assets, "_hash_cache_records", side_effect=AssertionError("unreliable version")),
            local_assets.hash_cache_batch(),
        ):
            first = local_assets.file_identity(self.a)
            tensor_file(self.a, value=3)
            self.assertNotEqual(local_assets.file_identity(self.a), first)
        self.assertFalse(self.cache.exists())

    def test_read_only_cache_does_not_break_identity_or_leave_temporary_files(self):
        with patch.object(os, "replace", side_effect=PermissionError) as replace:
            self.assertEqual(len(local_assets.identity(self.model)["files"]), 2)
            replace.assert_called_once()
        self.assertEqual(list(self.root.iterdir()), [self.model])

    def test_thread_batches_flush_independently_and_preserve_intervening_writes(self):
        def other_batch():
            with local_assets.hash_cache_batch():
                local_assets.file_identity(self.b)

        with ThreadPoolExecutor(max_workers=1) as pool, local_assets.hash_cache_batch():
            local_assets.file_identity(self.a)
            pool.submit(other_batch).result(timeout=5)
            self.assertEqual(set(self.records()), {str(self.b)})
        self.assertEqual(set(self.records()), {str(self.a), str(self.b)})

    def test_late_flush_does_not_overwrite_a_newer_version_of_the_same_path(self):
        with ThreadPoolExecutor(max_workers=1) as pool, local_assets.hash_cache_batch():
            local_assets.file_identity(self.a)
            self.a.write_bytes(b"replacement")
            current = pool.submit(local_assets.file_identity, self.a).result(timeout=5)
        self.assertEqual(self.records()[str(self.a)]["sha256"], current["sha256"])

    def test_clef_includes_official_manifest_in_one_save(self):
        manifest = {"source": "official", "files": [{"path": self.a.name}, {"path": self.b.name}]}
        json_file(self.model / "complete.json", manifest)
        with (
            patch.object(clef_source, "checkpoint_manifest", return_value=(self.model, manifest)),
            patch.object(os, "replace", wraps=os.replace) as replace,
        ):
            result = clef_source.checkpoint_identity(self.root, "flash-int8")
            replace.assert_called_once()
        self.assertEqual([item["path"] for item in result["files"]], [self.a.name, self.b.name, "complete.json"])

    def test_qwen_shares_one_save_across_transformer_and_components(self):
        pipeline = qwen_fixture(self.root / "pipeline")
        with patch.object(os, "replace", wraps=os.replace) as replace:
            result = local_source.resolve(self.root, str(pipeline), "", "bf16")
            replace.assert_called_once()
        self.assertEqual(set(result["components"]), {"text_encoder", "vae", "processor", "scheduler"})
        self.assertEqual(len(self.records()), 8)


@unittest.skipUnless(os.name == "nt", "requires Windows file time APIs")
class WindowsFileVersionTests(unittest.TestCase):
    def setUp(self):
        import ctypes

        self.path = Path(self.enterContext(TemporaryDirectory())).resolve() / "model.safetensors"
        self.path.write_bytes(b"first")
        self.enterContext(patch.object(local_assets, "HASH_CACHE", self.path.with_suffix(".json")))
        self.tick = self.changed = 100
        kernel = ctypes.windll.kernel32
        self.info = self.enterContext(patch.object(kernel, "GetFileInformationByHandleEx", side_effect=self.read_info))
        self.clock = self.enterContext(patch.object(kernel, "GetSystemTimeAsFileTime", side_effect=self.read_clock))
        self.sleep = self.enterContext(patch("time.sleep", side_effect=self.advance))
        self.timer = self.enterContext(patch("time.monotonic", return_value=0.0))

    def read_info(self, handle, kind, output, size):
        output._obj.changed = self.changed
        return 1

    def read_clock(self, output):
        output._obj.value = self.tick

    def advance(self, seconds):
        self.tick += 1

    def overwrite(self):
        original = self.path.stat()
        self.path.write_bytes(b"other")
        os.utime(self.path, ns=(original.st_atime_ns, original.st_mtime_ns))
        self.changed = self.tick

    def test_same_tick_rewrite_cannot_register_old_digest(self):
        before = local_assets.file_version(self.path)
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.overwrite()
        self.assertFalse(local_assets.record_file_digest(self.path, before, digest))
        self.assertFalse(local_assets.HASH_CACHE.exists())
        after = local_assets.file_version(self.path)
        self.assertEqual(before[:2] + before[3:], after[:2] + after[3:])
        self.assertEqual((before[2], after[2]), (100, 101))

    def test_installer_cannot_reuse_verified_bytes_after_same_tick_rewrite(self):
        from tools import aikimi_setup

        before = aikimi_setup._repair_identity(self.path)
        self.overwrite()
        after = aikimi_setup._repair_identity(self.path)
        self.assertEqual(len(before), 5)
        self.assertEqual(before[:2] + before[3:], after[:2] + after[3:])
        self.assertNotEqual(before[2], after[2])

    def test_verified_rename_blocks_writes_until_the_new_stamp_is_stable(self):
        from tools import aikimi_setup

        before = aikimi_setup._repair_identity(self.path)
        target = self.path.with_suffix(".installed")
        alias = self.path.with_suffix(".link")
        replace = os.replace
        alias.hardlink_to(self.path)
        self.sleep.reset_mock()

        def publish(source, destination):
            replace(source, destination)
            self.changed = self.tick
            with self.assertRaises(PermissionError):
                target.write_bytes(b"other")

        def attempt_write(seconds):
            with self.assertRaises(PermissionError):
                alias.write_bytes(b"other")
            self.advance(seconds)
            with self.assertRaises(PermissionError):
                target.write_bytes(b"other")

        self.sleep.side_effect = attempt_write
        with patch.object(os, "replace", side_effect=publish):
            published = aikimi_setup._replace_verified(self.path, target, before)
        self.sleep.assert_called_once()
        self.assertEqual(published, aikimi_setup._repair_identity(target))
        self.assertEqual(target.read_bytes(), b"first")
        target.write_bytes(b"other")

    def test_verified_rename_checks_the_file_held_against_writes(self):
        import _winapi

        from tools import aikimi_setup

        before = aikimi_setup._repair_identity(self.path)
        target = self.path.with_suffix(".installed")
        other = self.path.with_suffix(".other")
        other.write_bytes(b"other")
        os.utime(other, ns=(before[1], before[1]))
        create = _winapi.CreateFile
        with patch.object(_winapi, "CreateFile", side_effect=lambda path, *args: create(str(other), *args)):
            self.assertIsNone(aikimi_setup._replace_verified(self.path, target, before))
        self.assertEqual(target.read_bytes(), b"first")
        other.write_bytes(b"again")

    def test_older_stamp_needs_one_read_and_no_wait(self):
        self.tick += 1
        self.assertEqual(local_assets.file_version(self.path)[2], self.changed)
        self.info.assert_called_once()
        self.sleep.assert_not_called()

    def test_wait_rechecks_both_stat_and_change_time_on_the_open_handle(self):
        def update(seconds):
            self.tick += 1
            if self.tick == 101:
                self.path.write_bytes(b"longer")
                self.changed = self.tick

        self.sleep.side_effect = update
        with patch.object(os, "fstat", wraps=os.fstat) as read:
            version = local_assets.file_version(self.path)
        self.assertEqual(version[:3], (6, self.path.stat().st_mtime_ns, 101))
        self.assertEqual(read.call_count, 3)
        self.assertEqual(self.info.call_count, 3)
        self.assertEqual(len({call.args[0].value for call in self.info.call_args_list}), 1)

    def test_stalled_tick_never_supplies_a_cache_key(self):
        from tools import aikimi_setup

        self.sleep.side_effect = lambda _: self.assertLessEqual(self.sleep.call_count, 32)
        before = local_assets.file_version(self.path)
        self.assertIsNone(before[2])
        self.info.assert_called_once()
        self.assertFalse(local_assets.record_file_digest(self.path, before, "a" * 64))
        self.sleep.reset_mock()
        self.assertIsNone(aikimi_setup._repair_identity(self.path))

    def test_continuous_updates_share_one_deadline(self):
        def update(seconds):
            self.assertLessEqual(self.sleep.call_count, 3)
            self.timer.return_value += 0.012
            self.advance(seconds)
            self.changed = self.tick

        self.sleep.side_effect = update
        self.assertIsNone(local_assets.file_version(self.path)[2])

    def test_late_wakeup_cannot_turn_a_timeout_into_a_cache_hit(self):
        self.timer.side_effect = lambda: (self.tick - 100) * 0.040
        self.assertIsNone(local_assets.file_version(self.path)[2])

    def test_clock_failure_and_failed_reread_are_uncacheable(self):
        self.clock.side_effect = OSError
        self.assertIsNone(local_assets.file_version(self.path)[2])
        self.clock.side_effect = self.read_clock
        self.info.side_effect = lambda *args: self.read_info(*args) if self.tick == 100 else 0
        self.assertIsNone(local_assets.file_version(self.path)[2])


class LocalAssetsTests(unittest.TestCase):
    def test_disk_hash_cache_survives_process_cache_reset_but_not_overwrite(self):
        with TemporaryDirectory() as folder, patch.object(local_assets, "HASH_CACHE", Path(folder) / "hashes.json"):
            path = tensor_file(Path(folder) / "weights.safetensors")
            first = local_assets.file_identity(path)
            local_assets._cached_digest.cache_clear()
            with patch.object(local_assets.hashlib, "file_digest", side_effect=AssertionError("unexpected rehash")):
                self.assertEqual(local_assets.file_identity(path), first)
            tensor_file(path, value=9)
            self.assertNotEqual(local_assets.file_identity(path), first)

    def test_equal_header_and_same_size_content_change_never_share_identity(self):
        with TemporaryDirectory() as folder:
            first = tensor_file(Path(folder) / "one.safetensors", value=1)
            second = tensor_file(Path(folder) / "two.safetensors", value=2)
            self.assertEqual(local_assets.read_header(first), local_assets.read_header(second))
            self.assertNotEqual(
                local_assets.file_identity(first)["sha256"], local_assets.file_identity(second)["sha256"]
            )
            old = local_assets.file_identity(first)
            stamp = first.stat().st_mtime_ns
            tensor_file(first, value=3)
            os.utime(first, ns=(stamp, stamp))
            self.assertNotEqual(old["sha256"], local_assets.file_identity(first)["sha256"])

    def test_lora_rows_keep_strength_by_identity_and_reject_bad_values(self):
        self.assertEqual(
            local_assets.lora_rows(["b", "c", "a"], [["a", 0.5], ["b", 0]]), [["b", 0], ["c", 1], ["a", 0.5]]
        )
        for value in (True, float("nan"), float("inf"), 2.1, "oops"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                local_assets.lora_settings(["a"], [["a", value]])

    def test_filename_first_labels_keep_distinct_paths_and_edited_strengths(self):
        a = str((local_assets.ROOT / "a/style.safetensors").resolve())
        b = str((local_assets.ROOT / "b/style.safetensors").resolve())
        rows = local_assets.lora_rows([a, b], [[a, 0.25], [b, -0.5]])
        self.assertTrue(rows[0][0].startswith("style.safetensors · "))
        self.assertNotEqual(rows[0][0], rows[1][0])
        self.assertEqual(
            local_assets.lora_settings([b, a], rows), ({"name": b, "strength": -0.5}, {"name": a, "strength": 0.25})
        )

    def test_library_keeps_missing_selections_and_external_paths_without_copy(self):
        with TemporaryDirectory() as folder, patch.object(local_assets, "LIBRARY", Path(folder) / "library.json"):
            local_assets.remember("model", ["X:/missing/model.safetensors"])
            local_assets.save_selection("engine", {"model": "X:/missing/model.safetensors"})
            self.assertEqual(local_assets.selection("engine")["model"], "X:/missing/model.safetensors")
            self.assertEqual(len(local_assets.choices("model")), 1)

    def test_standalone_library_updates_create_once_and_skip_identical_values(self):
        for save, key, value in (
            (local_assets.remember, "model", ["missing.safetensors"]),
            (local_assets.save_selection, "selected_model", {"checkpoint": "missing.safetensors"}),
        ):
            with (
                self.subTest(key=key),
                TemporaryDirectory() as folder,
                patch.object(local_assets, "LIBRARY", Path(folder).resolve() / "library.json"),
            ):
                save("model", value)
                self.assertEqual(local_assets.library(), {key: value})
                with patch.object(Path, "write_text") as write, patch.object(os, "replace") as replace:
                    save("model", value)
                    write.assert_not_called()
                    replace.assert_not_called()


class CheckpointLibraryTests(unittest.TestCase):
    """Register the path and save the preset together, without rewriting unchanged selections."""

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(local_assets, "LIBRARY", root / "library.json"))
        self.ui, self.opts, _ = load_main_entry()
        self.refresh = self.enterContext(patch.object(self.ui, "refresh_model_loading_parameters"))
        self.current = str(tensor_file(root / "current.safetensors").resolve())
        self.other = str(tensor_file(root / "other.safetensors").resolve())
        missing = str((root / "missing.safetensors").resolve())
        records = {path: SimpleNamespace(filename=path) for path in (self.current, self.other)}
        self.ui.sd_models.get_closet_checkpoint_match = records.get
        self.opts.sd_model_checkpoint = self.current
        self.opts.data["forge_checkpoint_xl"] = self.current
        self.expected = {
            "forge_checkpoint": [missing, self.current],
            "selected_forge": {"checkpoints": {"xl": self.current, "krea": missing}, "extra": True},
            "selected_other": {"checkpoint": missing},
        }
        json_file(local_assets.LIBRARY, self.expected)

    @contextmanager
    def assert_library_io(self, reads, writes):
        with (
            patch.object(Path, "read_text", autospec=True, side_effect=Path.read_text) as read,
            patch.object(Path, "write_text", autospec=True, side_effect=Path.write_text) as write,
            patch.object(os, "replace", wraps=os.replace) as replace,
        ):
            yield
        self.assertEqual((read.call_count, write.call_count, replace.call_count), (reads, writes, writes))

    def test_reselect_reads_once_without_saving(self):
        with self.assert_library_io(reads=1, writes=0):
            self.assertFalse(self.ui.checkpoint_change(self.current, "xl"))
        self.assertEqual(self.opts.set_calls, [])
        self.assertEqual(self.opts.save_calls, [])
        self.refresh.assert_called_once_with(refresh=True)

    def test_reselect_saves_when_only_the_path_or_preset_is_missing(self):
        expected = {"forge_checkpoint": [self.current], "selected_forge": {"checkpoints": {"xl": self.current}}}
        for key, value in expected.items():
            with self.subTest(present=key):
                json_file(local_assets.LIBRARY, {key: value})
                with self.assert_library_io(reads=1, writes=1):
                    self.assertFalse(self.ui.checkpoint_change(self.current, "xl"))
                self.assertEqual(local_assets.library(), expected)
        self.assertEqual(self.opts.save_calls, [])

    def test_switch_saves_once_and_keeps_missing_paths_and_other_presets(self):
        with self.assert_library_io(reads=1, writes=1):
            self.assertTrue(self.ui.checkpoint_change(self.other, "xl"))
        self.expected["forge_checkpoint"].append(self.other)
        self.expected["selected_forge"]["checkpoints"]["xl"] = self.other
        self.assertEqual(local_assets.library(), self.expected)
        self.assertEqual(
            self.opts.set_calls, [("sd_model_checkpoint", self.other, {}), ("forge_checkpoint_xl", self.other, {})]
        )
        self.assertEqual(self.opts.save_calls, ["config.json"])
        self.refresh.assert_called_once_with(refresh=True)

    def test_restore_changes_options_without_touching_the_library(self):
        with self.assert_library_io(reads=0, writes=0):
            self.assertTrue(self.ui.checkpoint_change(self.other, "xl", save=False, refresh=False))
        self.assertEqual(self.opts.data["sd_model_checkpoint"], self.other)
        self.assertEqual(self.opts.data["forge_checkpoint_xl"], self.other)
        self.assertEqual(self.opts.save_calls, [])
        self.refresh.assert_called_once_with(refresh=False)


class QwenLocalSourceTests(unittest.TestCase):
    def test_folder_loader_rejects_missing_and_wrong_shaped_tensors(self):
        fake = SimpleNamespace(
            from_config=lambda _: SimpleNamespace(state_dict=lambda: {"weight": SimpleNamespace(shape=(2, 3))})
        )
        with (
            TemporaryDirectory() as folder,
            stub_modules({"accelerate": SimpleNamespace(init_empty_weights=nullcontext)}),
        ):
            path = Path(folder)
            json_file(path / "config.json", local_source.TRANSFORMER_CONFIG)
            for keys in ({"weight": [2, 2]}, {"other": [2, 3]}, {"weight": [2, 3], "extra": [1]}):
                tensor_file(path / "model.safetensors", keys)
                with self.assertRaisesRegex(ValueError, "部分読み込み"):
                    local_source.validate_folder_tensors(path, fake)
            tensor_file(path / "model.safetensors", {"weight": [2, 3]})
            local_source.validate_folder_tensors(path, fake)

    def test_custom_transformer_uses_shared_components_without_official_denoiser(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            shared = qwen_fixture(root / "runtime/model", transformer=False)
            custom = qwen_transformer(root / "outside/fine-tune")
            result = local_source.resolve(root / "runtime", str(custom), "", "int8")
            self.assertEqual(result["transformer"], str(custom.resolve()))
            self.assertEqual(result["model"], str(shared.resolve()))
            self.assertFalse((shared / "transformer").exists())
            self.assertEqual(
                sorted(p.name for p in custom.iterdir()), ["config.json", "diffusion_pytorch_model.safetensors"]
            )

    def test_full_pipeline_does_not_require_managed_model_or_inventory(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pipeline = qwen_fixture(root / "external")
            runtime = root / "runtime"
            python = runtime / "worker-env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            python.parent.mkdir(parents=True)
            python.write_bytes(b"test")
            json_file(runtime / "runtime.json", {"schema": 1, "diffusers_revision": core.DIFFUSERS_REVISION})
            result = core.runtime_manifest(runtime, "bf16", str(pipeline))
            self.assertEqual(result["model"], str(pipeline.resolve()))
            self.assertFalse((runtime / "model").exists())

    def test_wrong_family_missing_shard_and_profile_rejected(self):
        with TemporaryDirectory() as folder:
            root = qwen_fixture(Path(folder))
            for precision in ("turbo_bf16", "base_q4_k_m"):
                with self.subTest(precision=precision), self.assertRaises(ValueError):
                    local_source.resolve(root.parent, str(root), "", precision)
            json_file(root / "transformer/config.json", {"_class_name": "QwenImageTransformer2DModel"})
            with self.assertRaisesRegex(ValueError, "旧Qwen"):
                local_source.resolve(root.parent, str(root), "", "int8")
            json_file(root / "transformer/config.json", local_source.TRANSFORMER_CONFIG)
            json_file(
                root / "transformer/model.safetensors.index.json", {"weight_map": {"weight": "../outside.safetensors"}}
            )
            with self.assertRaises(ValueError):
                local_source.resolve(root.parent, str(root), "", "int8")

    def test_quantized_cache_binds_source_content_not_display_name(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            a = qwen_transformer(root / "a")
            b = qwen_transformer(root / "b")
            versions = dict.fromkeys(
                ("torch", "diffusers", "transformers", "bitsandbytes", "accelerate", "safetensors"), "test"
            )
            first = quantized_cache.component_identity(root, "transformer", "int8", source_path=a, versions=versions)
            second = quantized_cache.component_identity(root, "transformer", "int8", source_path=b, versions=versions)
            self.assertNotEqual(quantized_cache.cache_path(root, first), quantized_cache.cache_path(root, second))

    def test_absolute_loras_and_duplicate_real_file(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = tensor_file(
                root / "loras/style.safetensors",
                {
                    "transformer_blocks.0.attn.to_q.lora_A.weight": [1, 2],
                    "transformer_blocks.0.attn.to_q.lora_B.weight": [2, 1],
                },
            )
            self.assertEqual(style_lora.resolve(root, str(path)), path.resolve())
            self.assertEqual(style_lora.resolve(root, f'"{path}"'), path.resolve())
            request = {
                "style_loras": [{"name": "style.safetensors", "strength": 1}, {"name": str(path), "strength": 0.5}]
            }
            with self.assertRaisesRegex(ValueError, "二重"):
                style_lora.validate_installed(root, request)
            request["style_loras"][1]["strength"] = 0
            self.assertEqual(len(style_lora.validate_installed(root, request)), 1)




class ForgeLocalSelectionTests(unittest.TestCase):
    def test_external_module_with_same_basename_stays_distinct(self):
        ui, _, _ = load_main_entry()
        with TemporaryDirectory() as folder, patch.object(local_assets, "LIBRARY", Path(folder) / "library.json"):
            root = Path(folder)
            installed = tensor_file(root / "vae/shared.safetensors")
            external = tensor_file(root / "external/shared.safetensors")
            local_assets.remember("forge_module", [str(external)])
            ui._rebuild_module_registry([("VAE", str(installed.parent))])
            self.assertEqual(set(ui.module_list.values()), {str(installed.resolve()), str(external.resolve())})
            self.assertEqual(len(ui.module_list), 2)

    def test_multiple_external_loras_keep_path_identity_and_zero_skips_missing_file(self):
        from tools.tests.test_ui_loadsave_selection import load_add_component

        package = ModuleType("modules")
        package.scripts = SimpleNamespace(Script=object, AlwaysVisible=True)
        package.shared = SimpleNamespace()
        spec = importlib.util.spec_from_file_location(
            "local_stack_test", local_assets.ROOT / "scripts/local_lora_stack.py"
        )
        picker = importlib.util.module_from_spec(spec)
        with stub_modules({"modules": package}):
            spec.loader.exec_module(picker)
        networks = SimpleNamespace(available_networks={}, available_network_aliases={})
        network = SimpleNamespace(NetworkOnDisk=lambda name, filename: SimpleNamespace(name=name, filename=filename))
        with (
            TemporaryDirectory() as folder,
            patch.object(local_assets, "LIBRARY", Path(folder) / "library.json"),
            stub_modules({"network": network, "networks": networks}),
        ):
            a = str(tensor_file(Path(folder) / "a/style.safetensors"))
            b = str(tensor_file(Path(folder) / "b/style.safetensors"))
            p = SimpleNamespace(prompt=["one", "two"], all_prompts=["one", "two"], extra_generation_params={})
            picker.apply_selections(p, [a, b, "missing"], [[a, 0.5], [b, -0.7], ["missing", 0]])
            self.assertEqual(len(networks.available_networks), 2)
            self.assertEqual(p.prompt[0].count("<lora:"), 2)
            self.assertEqual(p.prompt, p.all_prompts)
            with self.assertRaisesRegex(ValueError, "同じファイル"):
                picker.apply_selections(p, [a], [[a, 1]])

            local_assets.save_selection(
                "forge_lora",
                {
                    "loras": [
                        {"name": a, "strength": 0.5},
                        {"name": b, "strength": -0.7},
                        {"name": "missing", "strength": 0},
                    ]
                },
            )
            with patch.object(picker, "available", return_value=[(name, name) for name in (a, b, "missing")]):
                with picker.gr.Blocks(analytics_enabled=False):
                    names, _rows = picker.Script().ui(False)
            defaults = SimpleNamespace(
                finalized_ui=False,
                ui_settings={"stack/value": []},
                component_mapping={},
            )
            load_add_component()(defaults, "stack", names)
            self.assertEqual(names.value, [a, b, "missing"], "Legacy UI defaults must not erase the asset selection")


if __name__ == "__main__":
    unittest.main()
