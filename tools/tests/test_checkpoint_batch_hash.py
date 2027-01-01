"""Exercise the Settings action against the real checkpoint registry and synthetic files."""

import ast
import hashlib
import io
import os
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call, patch

from modules.metadata_cache import MetadataCache
from tools.tests.test_hash_preview_efficiency import load_module
from tools.tests.test_runtime_efficiency import ROOT, load_definitions

FINISHED = "Finish calculating hash for all checkpoints\n"


class MemoryCache(dict):
    connection_scope = nullcontext


class BatchHashTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.cache = MemoryCache()
        self.caches = {"hashes": self.cache}
        self.shared = SimpleNamespace(cmd_opts=SimpleNamespace(ckpt_dirs=[], no_hashing=False), progress_print_out=io.StringIO())
        self.hashes = load_module("modules/hashes.py", self.shared, self.caches)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.errors = Mock()
        sd = self.sd = ModuleType("sd_models")
        sd.__dict__.update(
            os=os, hashes=self.hashes, cache=SimpleNamespace(cache=self.hashes.cache), cmd_opts=self.shared.cmd_opts,
            model_path=str(self.root), _checkpoint_lock=threading.Lock(), _pending_registrations=None,
            checkpoints_list={}, checkpoint_aliases={}, shared=self.shared, errors=self.errors,
        )
        load_definitions("modules/sd_models.py", {
            "CheckpointInfo", "CheckpointSelection", "_CheckpointList", "_checkpoint_index", "model_hash",
            "_match_checkpoint", "_strip_checkpoint_checksum", "get_closet_checkpoint_match", "list_models",
            "checkpoint_hash_requests", "apply_checkpoint_hashes",
        }, sd.__dict__)
        # Execute the callback and its actual button wiring without starting Gradio.
        source = ROOT / "modules/ui_settings.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "calculate_all_checkpoint_hash_fn")
        click = next(n for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                     and ast.unparse(n.value.func) == "calculate_all_checkpoint_hash.click")
        button, self.result = Mock(), object()
        self.clock = SimpleNamespace(monotonic=lambda: 0.0)
        scope = dict(sd_models=sd, cache=sd.cache, shared=self.shared, self=self, errors=self.errors,
                     ThreadPoolExecutor=ThreadPoolExecutor, as_completed=as_completed, time=self.clock,
                     calculate_all_checkpoint_hash=button, calculate_all_checkpoint_hash_threads=1)
        exec(compile(ast.Module(body=[fn, click], type_ignores=[]), str(source), "exec"), scope)  # noqa: S102
        self.action = button.click.call_args.kwargs["fn"]
        self.outputs = button.click.call_args.kwargs.get("outputs")

    def models(self, count):
        infos = []
        for i in range(count):
            path = self.root / f"{i}.ckpt"
            path.write_bytes(f"model {i}".encode())
            infos.append(self.sd.CheckpointInfo(str(path), prefetched_sha256_entry=None))
        self.scan(infos)
        return infos

    def scan(self, infos):
        self.sd._scan_checkpoints = lambda: {info._path_key: info for info in infos}
        self.sd.list_models()

    def record(self, info, digest):
        entry = {"sha256": digest, "file_identity": info.file_version()}
        self.cache[info.cache_key(info.filename)] = entry
        return entry

    def test_empty_action_reports_counts_in_settings(self):
        with patch.object(self.sd.cache, "cache") as cache:
            for workers in (1, None):
                self.assertEqual(self.action(workers), "Checkpoint hashes: 0 succeeded, 0 skipped, 0 failed.")
            cache.assert_not_called()
        self.assertEqual(self.outputs, [self.result])
        self.assertEqual(self.shared.progress_print_out.getvalue(), FINISHED * 2)

    def test_single_file_flushes_each_line_once_and_keeps_hash_output(self):
        info, = self.models(1)
        output = self.shared.progress_print_out = Mock()
        with redirect_stdout(io.StringIO()) as console:
            self.assertEqual(self.action(None), "Checkpoint hashes: 1 succeeded, 0 skipped, 0 failed.")
        self.assertEqual(output.mock_calls, [call.write("1 / 1 \n"), call.flush(), call.write(FINISHED), call.flush()])
        self.assertEqual(console.getvalue(), f"Calculating sha256 for {info.filename}: {info.sha256}\n")

    def test_fast_batch_only_reports_first_and_last_file(self):
        digest = "a" * 64

        class CacheHit:
            def read_hash(self):
                return digest, None

        self.sd.checkpoint_hash_requests = lambda: {CacheHit(): (1, digest) for _ in range(10_000)}
        self.sd.apply_checkpoint_hashes = len
        self.assertEqual(self.action(4), "Checkpoint hashes: 10000 succeeded, 0 skipped, 0 failed.")
        self.assertEqual(self.shared.progress_print_out.getvalue(), "1 / 10000 \n10000 / 10000 \n" + FINISHED)

    def test_slow_flush_does_not_make_all_completed_files_print(self):
        self.models(4)
        output = self.shared.progress_print_out = Mock()
        now = 0.0
        self.clock.monotonic = lambda: now

        def slow_flush():
            nonlocal now
            now += 1.02

        output.flush.side_effect = slow_flush
        self.assertEqual(self.action(2), "Checkpoint hashes: 4 succeeded, 0 skipped, 0 failed.")
        self.assertEqual(output.write.call_args_list, [call("1 / 4 \n"), call("4 / 4 \n"), call(FINISHED)])

    def test_broken_progress_output_does_not_prevent_publication(self):
        for method, error in (("write", ValueError("closed")), ("flush", BrokenPipeError())):
            with self.subTest(method=method):
                info, = self.models(1)
                self.shared.progress_print_out = Mock()
                getattr(self.shared.progress_print_out, method).side_effect = error
                self.assertEqual(self.action(1), "Checkpoint hashes: 1 succeeded, 0 skipped, 0 failed.")
                self.assertEqual(info.sha256, hashlib.sha256(b"model 0").hexdigest())

    def test_console_disconnect_does_not_skip_an_uncached_hash(self):
        for failure in ("start", "digest"):
            with self.subTest(failure=failure):
                info, = self.models(1)
                self.cache.clear()
                output = self.shared.progress_print_out = Mock()

                def write(value, failure=failure):
                    if failure == "start" and value.startswith("Calculating"):
                        raise BrokenPipeError()
                    if failure == "digest" and len(value) == 64:
                        raise ValueError("closed")

                output.write.side_effect = write
                with redirect_stdout(output), patch.object(
                    self.hashes, "calculate_sha256_real", wraps=self.hashes.calculate_sha256_real
                ) as calculate:
                    self.assertEqual(self.action(1), "Checkpoint hashes: 1 succeeded, 0 skipped, 0 failed.")
                calculate.assert_called_once()
                self.assertEqual(info.sha256, hashlib.sha256(b"model 0").hexdigest())
                self.errors.display.assert_not_called()

    def test_reader_connections_are_reused_and_closed_before_verification(self):
        infos = self.models(12)
        store = self.caches["hashes"] = MetadataCache(self.root)
        opened, closed = [], []
        verify = self.sd.CheckpointInfo.verified_hash

        class Connection(sqlite3.Connection):
            def close(self):
                super().close()
                closed.append(self)

        def connect():
            connection = sqlite3.connect(store.filename, factory=Connection)
            opened.append(connection)
            return connection

        def check(info, *args):
            self.assertCountEqual(opened, closed)
            return verify(info, *args)

        with patch.object(store, "_connect", connect), patch.object(self.sd.CheckpointInfo, "verified_hash", check):
            for workers in (4, 1, None):
                with self.subTest(workers=workers):
                    opened.clear()
                    closed.clear()
                    self.assertEqual(self.action(workers), "Checkpoint hashes: 12 succeeded, 0 skipped, 0 failed.")
                    self.assertLessEqual(len(opened), workers or 1)
                    self.assertGreater(len(opened), 0)
                    self.assertCountEqual(opened, closed)
                    self.assertEqual(list(self.sd.checkpoints_list.values()), infos)

    def test_slow_first_file_does_not_hold_up_other_files_or_progress(self):
        first, *_ = self.models(5)
        # Poll between completions and restart the interval after emitting each line.
        self.clock.monotonic = iter([10.0, 11.0, 11.0, 11.999, 12.0, 12.0, 12.1]).__next__
        lines = []
        progress = threading.Event()
        caller = threading.current_thread()
        read = first.read_hash

        def slow_read():
            self.assertTrue(progress.wait(5))
            return read()

        def write(line):
            self.assertIs(threading.current_thread(), caller)
            lines.append(line)
            if line.startswith("4 / 5 "):
                progress.set()

        self.shared.progress_print_out = SimpleNamespace(write=write)
        with patch.object(first, "read_hash", slow_read):
            self.assertEqual(self.action(2), "Checkpoint hashes: 5 succeeded, 0 skipped, 0 failed.")
        self.assertEqual(lines, ["1 / 5 \n", "2 / 5 \n", "4 / 5 \n", "5 / 5 \n", FINISHED])

    def test_reader_scope_failure_is_propagated(self):
        self.models(4)

        @contextmanager
        def broken_scope():
            yield
            raise RuntimeError("cannot close reader")

        with (
            patch.object(self.cache, "connection_scope", broken_scope),
            self.assertRaisesRegex(RuntimeError, "cannot close reader"),
        ):
            self.action(2)

    def test_failed_cache_initialization_only_fails_the_current_file(self):
        first, second = self.models(2)
        with patch.object(self.sd.cache, "cache", side_effect=[sqlite3.OperationalError("cannot open"), self.cache]):
            self.assertEqual(self.action(1), "Checkpoint hashes: 1 succeeded, 0 skipped, 1 failed.")
        self.assertIsNone(first.sha256)
        self.assertIsNotNone(second.sha256)
        self.assertEqual(self.shared.progress_print_out.getvalue().count(" / 2 "), 2)
        self.errors.display.assert_called_once()

    def test_isolated_errors_and_disabled_hashing_leave_existing_values_alone(self):
        first, stale, missing, broken, bad = infos = self.models(5)
        self.record(first, "a" * 64)
        self.record(stale, "b" * 64)
        stale.calculate_shorthash()
        Path(stale.filename).write_bytes(b"changed model")
        self.record(broken, 42)
        self.record(bad, "z" * 64)
        self.shared.cmd_opts.no_hashing = True
        with patch.object(self.hashes, "calculate_sha256_real", side_effect=AssertionError):
            self.assertEqual(self.action(3), "Checkpoint hashes: 1 succeeded, 2 skipped, 2 failed.")
        self.assertEqual([i._hash_applied for i in infos], [1, 1, 0, 0, 0])
        self.assertEqual([i.sha256 for i in infos], ["a" * 64, "b" * 64, None, None, None])
        self.assertEqual(self.errors.display.call_count, 2)
        self.assertEqual(self.shared.progress_print_out.getvalue(), "1 / 5 \n5 / 5 \n" + FINISHED)
        self.shared.cmd_opts.no_hashing = False
        Path(missing.filename).unlink()
        self.assertEqual(self.action(2), "Checkpoint hashes: 2 succeeded, 0 skipped, 3 failed.")
        self.assertEqual(self.errors.display.call_count, 5)
        self.assertEqual(stale.sha256, hashlib.sha256(b"changed model").hexdigest())

    def test_one_publication_in_current_order_and_no_publication_for_equal_hashes(self):
        infos = self.models(8)
        original = self.sd.checkpoints_list
        picks = [self.sd.CheckpointSelection(i.filename) for i in infos]
        entries = [self.record(i, "a" * 10 + f"{n:054x}") for n, i in enumerate(infos)]
        finished = [threading.Event() for _ in infos]
        read = self.hashes._hash_file_identity

        def concurrent_read(path):
            self.assertFalse(self.sd._checkpoint_lock.locked())
            n = int(Path(path).stem)
            if n + 1 < len(infos):
                self.assertTrue(finished[n + 1].wait(5))
            version = read(path)
            finished[n].set()
            return version

        with (
            patch.object(self.sd, "_checkpoint_index", wraps=self.sd._checkpoint_index) as index,
            patch.object(self.hashes, "_hash_file_identity", concurrent_read),
        ):
            self.action(len(infos))
            index.assert_called_once()
        listed = self.sd.checkpoints_list
        self.assertIsNot(listed.revision, original.revision)
        self.assertEqual(list(listed.values()), infos)
        self.assertIsNone(self.sd.checkpoint_aliases["a" * 10])
        for info, entry, pick in zip(infos, entries, picks, strict=True):
            self.assertIs(self.sd.checkpoint_aliases[entry["sha256"]], info)
            self.assertEqual(pick.sha256, info.sha256)
            self.assertEqual(pick.verify_switch(pick.current()), info.infotext_title())
            info._hash_entry = entry
        self.sd._pending_registrations = {infos[0]._path_key: infos[0]}
        with (
            patch.object(self.sd.CheckpointInfo, "file_version", side_effect=AssertionError("unnecessary stat")),
            patch.object(self.sd, "_checkpoint_index", side_effect=AssertionError("unnecessary rebuild")),
        ):
            self.action(2)
        self.assertIs(self.sd.checkpoints_list, listed)
        self.assertEqual(self.sd._pending_registrations, {i._path_key: i if i is infos[0] else None for i in infos})
        self.assertTrue(all(i._hash_applied == 2 and i._hash_entry is None for i in infos))

    def test_only_the_version_that_produced_the_digest_may_be_published(self):
        a, b, c, d, e = self.models(5)
        pick = self.sd.CheckpointSelection(a.filename)
        Path(a.filename).write_bytes(b"replacement A")
        original = b.file_version()
        # A -> B -> A around a cache hit. Only the version used by the hit sees B.
        self.record(b, "b" * 64)["file_identity"] = (*original[:6], original[-1] + 1)
        self.record(c, "c" * 64)
        read = self.hashes._hash_file_identity

        def version(path):
            if path == b.filename:
                return self.cache[b.cache_key(path)]["file_identity"]
            if path == d.filename:
                return (*read(path)[:6], None)
            if path == e.filename:
                return (*read(path)[:5], -1, None)
            return read(path)

        with (
            patch.object(self.hashes, "_hash_file_identity", version),
            patch.object(c, "file_version", return_value=(*c.file_version()[:6], None)),
        ):
            self.assertEqual(self.action(2), "Checkpoint hashes: 2 succeeded, 3 skipped, 0 failed.")
        self.assertIsNone(pick.sha256)
        self.assertEqual(a.sha256, hashlib.sha256(b"replacement A").hexdigest())
        self.assertIsNone(b.sha256)
        self.assertIsNone(c.sha256)
        self.assertIsNotNone(d.sha256)
        self.assertNotIn(d.cache_key(d.filename), self.cache)
        self.assertIsNone(e.sha256)
        with self.assertRaises(ValueError):
            pick.current()

    def test_rechecks_can_overlap_and_one_failed_stat_does_not_cancel_the_rest(self):
        infos = self.models(3)
        barrier = threading.Barrier(2, timeout=3)
        read = self.sd.CheckpointInfo.file_version

        def verify(info):
            self.assertFalse(self.sd._checkpoint_lock.locked())
            if info is infos[-1]:
                raise OSError("cannot verify file")
            barrier.wait()
            return read(info)

        with patch.object(self.sd.CheckpointInfo, "file_version", verify):
            self.assertEqual(self.action(2), "Checkpoint hashes: 2 succeeded, 0 skipped, 1 failed.")
        self.errors.display.assert_called_once()
        self.assertEqual([i._hash_applied for i in infos], [1, 1, 0])

    def test_single_selected_read_needs_no_second_cache_lookup(self):
        info, = self.models(1)
        pick = self.sd.CheckpointSelection(info.filename)
        self.record(info, "a" * 64)
        with patch.object(self.sd.cache, "cache", side_effect=AssertionError("redundant lookup")):
            self.assertEqual(info.calculate_shorthash(), "a" * 10)
        self.assertEqual(pick.sha256, info.sha256)
        self.assertEqual(pick.verify_switch(info), info.infotext_title())

    def calculate(self, infos):
        requests = self.sd.checkpoint_hash_requests()
        results = {}
        for n, info in enumerate(infos):
            entry = self.record(info, "a" * 10 + f"{n:054x}")
            results[info] = requests[info][0], entry["sha256"], entry["file_identity"]
        return results

    def fresh(self, info):
        return self.sd.CheckpointInfo(info.filename, prefetched_sha256_entry=None)

    def test_reversed_rescan_transfers_first_and_unchanged_digests_once(self):
        infos = self.models(8)
        entries = [self.record(i, "a" * 10 + f"{n:054x}") for n, i in enumerate(infos)]
        infos[0].calculate_shorthash()
        before = [self.sd.CheckpointSelection(i.filename) for i in infos]
        fresh = [self.fresh(i) for i in infos]
        after = []

        def rescan(progress):
            if progress.startswith("8 / 8 "):
                self.scan(reversed(fresh))
                after.extend(self.sd.CheckpointSelection(i.filename) for i in fresh)
                index.reset_mock()

        self.shared.progress_print_out = SimpleNamespace(write=rescan)
        with patch.object(self.sd, "_checkpoint_index", wraps=self.sd._checkpoint_index) as index:
            self.assertEqual(self.action(4), "Checkpoint hashes: 8 succeeded, 0 skipped, 0 failed.")
            index.assert_called_once()
        self.assertEqual(list(self.sd.checkpoints_list.values()), fresh[::-1])
        for entry, new, first, second in zip(entries, fresh, before, after, strict=True):
            self.assertEqual(new.sha256, entry["sha256"])
            self.assertEqual((new._hash_request, new._hash_applied), (0, 0))
            self.assertIs(new._hash_entry, self.cache[new.cache_key(new.filename)])
            self.assertIs(self.sd.checkpoint_aliases[new.sha256], new)
            for pick in (first, second):
                self.assertEqual(pick.sha256, new.sha256)
                self.assertIs(pick.current(), new)
                self.assertEqual(pick.verify_switch(new), new.infotext_title())

    def test_later_single_success_failure_and_explicit_invalidation_have_distinct_effects(self):
        succeeded, failed, detached, invalidated = infos = self.models(4)
        results = self.calculate(infos)
        self.record(succeeded, "b" * 64)
        succeeded.calculate_shorthash()
        new, cleared = self.fresh(detached), self.fresh(invalidated)
        self.scan([succeeded, failed, new, cleared])
        with patch.object(self.hashes, "_hash_file_identity", side_effect=OSError("unavailable")):
            for info in (failed, detached):
                with self.assertRaises(OSError):
                    info.calculate_shorthash()
        self.shared.cmd_opts.no_hashing = True
        with patch.object(self.hashes, "sha256_from_cache", return_value=None):
            cleared.calculate_shorthash()
        self.sd.apply_checkpoint_hashes(results)
        self.assertEqual(succeeded.sha256, "b" * 64)
        for info in (failed, detached):
            self.assertEqual(info.sha256, results[info][1])
            self.assertEqual((info._hash_request, info._hash_applied), (2, 1))
        self.assertIsNone(new.sha256)
        self.assertIsNone(cleared.sha256)
        self.assertEqual(cleared._hash_request, 1)

    def test_unfinished_earlier_request_cannot_make_the_starting_digest_stable(self):
        info, = self.models(1)
        a, b = "a" * 64, "b" * 64
        version = self.record(info, a)["file_identity"]
        info.calculate_shorthash()
        first, stable = self.sd.checkpoint_hash_requests()[info]
        self.assertEqual(stable, a)
        second, stable = self.sd.checkpoint_hash_requests()[info]
        self.assertIsNone(stable)
        self.sd.apply_checkpoint_hashes({info: (first, b, version)})
        self.sd.apply_checkpoint_hashes({info: (second, a, version)})
        self.assertEqual(info.sha256, a)
        self.assertNotIn(b, self.sd.checkpoint_aliases)

    def test_each_replacement_is_checked_at_most_once_even_when_other_entries_change(self):
        old, later, deleted = infos = self.models(3)
        results = self.calculate(infos)
        first, second, replaced = self.fresh(old), self.fresh(later), self.fresh(old)
        extra = self.root / "extra.ckpt"
        extra.touch()
        added = self.sd.CheckpointInfo(str(extra))
        self.scan([first, later, added])
        checked = []
        read = self.hashes.sha256_from_cache

        def verify(path, *args):
            self.assertFalse(self.sd._checkpoint_lock.locked())
            checked.append(path)
            if path == first.filename:
                self.scan([second, added, replaced])
            return read(path, *args)

        with patch.object(self.hashes, "sha256_from_cache", verify):
            self.sd.apply_checkpoint_hashes(results)
        self.assertEqual(checked, [first.filename, second.filename])
        self.assertEqual(list(self.sd.checkpoints_list.values()), [second, added, replaced])
        self.assertEqual(second.sha256, results[later][1])
        self.assertEqual(deleted.sha256, results[deleted][1])
        self.assertNotIn(deleted._path_key, self.sd.checkpoint_aliases)
        self.assertIsNone(first.sha256)
        self.assertIsNone(replaced.sha256)

    def test_no_transfer_to_an_unverified_or_reselected_registration(self):
        for reason in ("before", "during", "legacy", "weak", "missing", "other stamp", "changed", "unreadable"):
            with self.subTest(reason=reason):
                old, = self.models(1)
                results = self.calculate([old])
                new = self.fresh(old)
                self.scan([new])
                stamp = new.file_version()
                other = (*stamp[:6], stamp[-1] + 1)
                key = old.cache_key(old.filename)
                if reason == "before":
                    with patch.object(new, "file_version", return_value=other):
                        self.sd.CheckpointSelection(new.filename)
                elif reason == "legacy":
                    new.hash = "different"
                elif reason == "weak":
                    self.cache[key]["file_identity"] = (*stamp[:6], None)
                elif reason == "missing":
                    self.cache.clear()
                elif reason == "other stamp":
                    results[old] = 1, results[old][1], other

                def verify(*_, reason=reason, new=new, other=other, old=old, results=results):
                    self.assertFalse(self.sd._checkpoint_lock.locked())
                    if reason in ("before", "during"):
                        with patch.object(new, "file_version", return_value=other if reason == "during" else new.file_version()):
                            self.sd.CheckpointSelection(new.filename)
                    if reason == "unreadable":
                        raise OSError("cache unavailable")
                    if reason == "changed":
                        Path(new.filename).write_bytes(b"other model")
                    return results[old][1]

                previous = self.sd.checkpoints_list
                with patch.object(self.hashes, "sha256_from_cache", verify):
                    self.sd.apply_checkpoint_hashes(results)
                self.assertEqual(old.sha256, results[old][1])
                self.assertIsNone(new.sha256)
                self.assertIs(self.sd.checkpoints_list, previous)
