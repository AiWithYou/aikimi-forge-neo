"""Real model/hash caches refresh after timestamp-preserving Windows file writes."""

from __future__ import annotations

import ctypes
import hashlib
import io
import json
import os
import sqlite3
import stat
import struct
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from modules.metadata_cache import MetadataCache
from modules_forge import local_assets
from tools.tests import test_hash_preview_efficiency as hash_fixtures
from tools.tests import test_resident_worker_read_races as lock_fixtures
from tools.tests.test_runtime_efficiency import load_definitions


class NativeFileCacheIdentityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="file-version-日本語-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.path = self.root / "adapter.safetensors"
        header = {
            "__metadata__": {"ss_output_name": "old-alias"},
            "weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
        }
        encoded = json.dumps(header).encode()
        self.path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + struct.pack("<f", 1))
        self.caches = {name: MetadataCache(self.root / name) for name in ("hashes", "hashes-addnet")}
        self.hashes = hash_fixtures.load_module(
            "modules/hashes.py", SimpleNamespace(cmd_opts=SimpleNamespace(no_hashing=False)), self.caches
        )
        self.metadata = MetadataCache(self.root / "metadata")
        self.dump_cache = Mock()
        self.cached = load_definitions(
            "modules/cache.py",
            {"cached_data_for_file"},
            {"os": os, "cache": lambda _: self.metadata, "dump_cache": self.dump_cache},
        )["cached_data_for_file"]
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(local_assets, "LIBRARY", self.root / "assets/library.json"))
        self.enterContext(patch.object(local_assets, "HASH_CACHE", self.root / "assets/hashes.json"))

    def mutate_in_place(self, old_alias="old-alias", new_alias="new-alias", value=2):
        before = self.path.stat()
        data = self.path.read_bytes().replace(old_alias.encode(), new_alias.encode())
        self.path.write_bytes(data[:-4] + struct.pack("<f", value))
        os.utime(self.path, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = self.path.stat()
        self.assertEqual(
            (before.st_size, before.st_mtime_ns, before.st_ino), (after.st_size, after.st_mtime_ns, after.st_ino)
        )
        if os.name == "nt":
            self.assertEqual(before.st_ctime_ns, after.st_ctime_ns)

    def expected_hash(self, addnet=False):
        data = self.path.read_bytes()
        if addnet:
            data = data[8 + struct.unpack("<Q", data[:8])[0] :]
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def read_metadata(filename):
        with safe_open(str(filename), framework="numpy") as tensors:
            return tensors.metadata()

    def alternating_files(self):
        other = self.root / "second" / self.path.name
        other.parent.mkdir()
        other.write_bytes(self.path.read_bytes().replace(b"old-alias", b"new-alias"))
        return [self.path, other] * 4

    def test_get_many_connects_once_per_nonempty_call_and_restores_values(self):
        keys = [("model", i) for i in range(501)]
        value = {("alias", 1): [("日本語", None)]}
        self.metadata[keys[0]] = value
        self.metadata[keys[-1]] = False
        with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
            self.assertEqual(self.metadata.get_many([]), {})
            with self.assertRaises(TypeError):
                self.metadata.get_many([*keys, object()])
            connect.assert_not_called()
            self.assertEqual(self.metadata.get_many(keys[:-1] + keys[:2]), {keys[0]: value})
            connect.assert_called_once()
            connect.reset_mock()
            self.assertEqual(self.metadata.get_many(iter(keys)), {keys[0]: value, keys[-1]: False})
            connect.assert_called_once()

    def test_batches_expose_committed_changes_between_chunks(self):
        cache = self.metadata
        other = MetadataCache(self.root / "metadata")
        reads, writes = [], []

        class ObservedConnection(sqlite3.Connection):
            def executemany(self, sql, parameters, /):
                writes.append((len(parameters), len(other)))
                return super().executemany(sql, parameters)

            def execute(self, sql, parameters=(), /):
                reads.append(len(parameters))
                if len(reads) == 2:
                    other[500] = -1
                return super().execute(sql, parameters)

        with patch.object(cache, "_connect", lambda: sqlite3.connect(cache.filename, factory=ObservedConnection)):
            cache.set_many((i, i) for i in range(501))
            self.assertEqual(writes, [(500, 0), (1, 500)])
            self.assertEqual(other[500], 500)
            self.assertEqual(cache.get_many([*range(500), 0, 500])[500], -1)
            self.assertEqual(reads, [500, 1])

    def test_get_many_closes_connection_on_decode_error(self):
        cache = self.metadata
        with closing(cache._connect()) as connection:
            with connection:
                connection.execute("INSERT INTO metadata VALUES (?, ?)", (cache._key("bad"), "{"))
            with patch.object(cache, "_connect", return_value=connection), self.assertRaises(json.JSONDecodeError):
                cache.get_many(["bad"])
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute("SELECT 1")

    def test_set_many_connects_once_per_nonempty_call_and_restores_encoded_entries(self):
        for count, connections in ((0, 0), (1, 1), (500, 1), (501, 1)):
            with self.subTest(count=count):
                entries = {("model", i): {("alias", count): [("日本語", None), False]} for i in range(count)}
                with patch.object(self.metadata, "_connect", wraps=self.metadata._connect) as connect:
                    self.metadata.set_many(entries)
                self.assertEqual(connect.call_count, connections)
                self.assertEqual(MetadataCache(self.root / "metadata").get_many(entries), entries)

    def test_set_many_keeps_last_duplicate_across_chunks(self):
        self.metadata.set_many((i % 500, i) for i in range(501))
        self.assertEqual(len(self.metadata), 500)
        self.assertEqual(self.metadata[0], 500)

    def test_set_many_encodes_all_entries_before_connecting(self):
        items = [(i, i) for i in range(500)]
        for invalid in ((object(), 0), ("bad", object())):
            with self.subTest(invalid=invalid), patch.object(self.metadata, "_connect") as connect:
                with self.assertRaises(TypeError):
                    self.metadata.set_many([*items, invalid])
                connect.assert_not_called()

    def test_connection_scope_is_lazy_nested_and_sees_other_writers(self):
        cache = self.metadata
        other = MetadataCache(self.root / "metadata")
        with patch.object(cache, "_connect", wraps=cache._connect) as connect:
            with cache.connection_scope():
                connect.assert_not_called()
                cache["key"] = 1
                with cache.connection_scope():
                    self.assertEqual(other["key"], 1)
                    self.assertEqual(cache.get_many(["key"]), {"key": 1})
                    other["key"] = 2
                    self.assertEqual(cache["key"], 2)
                    cache.set_many({"second": 3})
                self.assertEqual(other["second"], 3)
                del cache["key"]
                self.assertEqual(list(cache), ["second"])
                self.assertEqual(len(other), 1)
                cache.clear()
                self.assertEqual(len(other), 0)
                connect.assert_called_once()
            self.assertEqual(len(cache), 0)
            self.assertIsNone(cache.get("key"))
            self.assertEqual(connect.call_count, 3)

    def test_set_many_commits_each_chunk_and_discards_failed_connection(self):
        cache = self.metadata
        with cache.connection_scope():
            with cache._connection() as failed:
                failed.execute(
                    "CREATE TEMP TRIGGER reject_value BEFORE INSERT ON metadata WHEN NEW.value = '501' "
                    "BEGIN SELECT RAISE(ABORT, 'bad value'); END"
                )
                statements = []
                failed.set_trace_callback(statements.append)
            with self.assertRaisesRegex(sqlite3.IntegrityError, "bad value"):
                cache.set_many((i, i) for i in range(502))
            self.assertEqual([sql for sql in statements if sql in ("COMMIT", "ROLLBACK")], ["COMMIT", "ROLLBACK"])
            with self.assertRaises(sqlite3.ProgrammingError):
                failed.execute("SELECT 1")
            self.assertEqual(cache.get_many(range(502)), {i: i for i in range(500)})
            cache[501] = 501
            with cache._connection() as closed:
                closed.close()
            with self.assertRaises(sqlite3.ProgrammingError):
                len(cache)
            self.assertEqual(cache[501], 501)

    def test_connection_scope_is_thread_local_and_closes_on_exit(self):
        cache = self.metadata

        def worker():
            with cache.connection_scope(), cache._connection() as connection:
                cache["worker"] = 1
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute("SELECT 1")
            return connection

        with self.assertRaises(InterruptedError), cache.connection_scope():
            with cache._connection() as main, ThreadPoolExecutor(max_workers=1) as pool:
                self.assertIsNot(pool.submit(worker).result(timeout=10), main)
            self.assertEqual(cache["worker"], 1)
            raise InterruptedError
        with self.assertRaises(sqlite3.ProgrammingError):
            main.execute("SELECT 1")

    def embedding_module(self):
        ns = load_definitions(
            "modules/textual_inversion/textual_inversion.py",
            {"Embedding", "EmbeddingDatabase", "DirWithTextualInversionEmbeddings", "create_embedding_from_data"},
            {
                "os": os,
                "stat": stat,
                "nullcontext": nullcontext,
                "torch": torch,
                "devices": SimpleNamespace(device="cpu"),
                "load_torch_file": load_file,
                "hashes": self.hashes,
                "errors": Mock(),
            },
        )
        return SimpleNamespace(**ns)

    @staticmethod
    def write_embeddings(roots, count):
        for root in roots:
            root.mkdir(parents=True)
        for i in range(count):
            path = roots[i % len(roots)] / f"embedding-{i:03}.safetensors"
            save_file({"weight": torch.full((1, 8), float(i))}, str(path))
            yield path, hashlib.sha256(path.read_bytes()).hexdigest()

    def test_embedding_full_load_only_sorts_display_names(self):
        ti = self.embedding_module()
        root = self.root / "embeddings"
        files = list(self.write_embeddings([root], 3))
        for track_snapshot in (True, False):
            with self.subTest(track_snapshot=track_snapshot):
                db = ti.EmbeddingDatabase(track_snapshot=track_snapshot)
                db.add_embedding_dir(root)
                lookup, words = db.ids_lookup, db.word_embeddings
                sort = Mock(wraps=sorted)
                with patch.dict(db.register_embedding_by_name.__globals__, sorted=sort):
                    db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
                self.assertIs(db.ids_lookup, lookup)
                self.assertIs(db.word_embeddings, words)
                self.assertEqual(list(words), [path.stem for path, _ in files])
                self.assertEqual([ids for ids, _ in lookup[0]], [[0, 0, 0]] * 3)
                self.assertEqual(len({id(ids) for ids, _ in lookup[0]}), 3)
                self.assertEqual(db.loaded_snapshot is not None, track_snapshot)
                self.assertEqual(sort.call_count, 1)

    def test_embedding_lookup_keeps_last_success_order_separate_from_display_order(self):
        ti = self.embedding_module()
        db = ti.EmbeddingDatabase()
        for index, name in enumerate(("Z", "a", "A", "Z", "a", "A")):
            root = self.root / str(index)
            root.mkdir()
            path = root / f"{name}.safetensors"
            if index == 5:
                path.write_bytes(b"broken")
            else:
                save_file({"weight": torch.full((1, 8), float(index))}, str(path))
            db.add_embedding_dir(root)
        db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        ti.errors.report.assert_called_once_with("Error loading embedding A.safetensors", exc_info=True)
        self.assertEqual(list(db.word_embeddings), ["a", "A", "Z"])
        self.assertEqual([e for _, e in db.ids_lookup[0]], [db.word_embeddings[k] for k in ("A", "Z", "a")])
        self.assertEqual([e.vec[0, 0].item() for _, e in db.ids_lookup[0]], [2, 3, 4])
        self.assertEqual(db.find_embedding_at_position([0, 0, 0], 0), (db.word_embeddings["A"], 3))

    def test_embedding_hooks_keep_incremental_lookup_references(self):
        ti = self.embedding_module()
        root = self.root / "embeddings"
        list(self.write_embeddings([root], 3))
        db = ti.EmbeddingDatabase()
        db.add_embedding_dir(root)
        for target in (db, type(db)):
            for name in ("load_from_file", "register_embedding", "register_embedding_by_name"):
                original = getattr(db, name)
                references = []

                def observe(*args, original=original, references=references, **kwargs):
                    result = original(*args, **kwargs)
                    references.append(db.ids_lookup[0])
                    return result

                with self.subTest(target=target, name=name), patch.object(target, name, side_effect=observe):
                    db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
                    self.assertEqual([len(entries) for entries in references], [2, 3, 3])

    def test_embedding_interrupted_reload_keeps_successful_entries_searchable(self):
        ti = self.embedding_module()
        db = ti.EmbeddingDatabase()
        db.add_embedding_dir(self.root)
        (self.root / "other.sft").write_bytes(self.path.read_bytes())
        read = Mock(side_effect=[load_file(self.path), KeyboardInterrupt])
        with patch.dict(db.load_from_file.__globals__, load_torch_file=read), self.assertRaises(KeyboardInterrupt):
            db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        (loaded,) = db.word_embeddings.values()
        self.assertEqual(db.find_embedding_at_position([0, 0, 0], 0), (loaded, 3))
        self.assertIsNone(db.loaded_snapshot)
        db.load_from_dir(db.embedding_dirs[self.root])
        self.assertCountEqual([e.name for _, e in db.ids_lookup[0]], ["adapter", "other"])

    def test_embedding_failed_creation_prevents_snapshot_reuse(self):
        ti = self.embedding_module()
        db = ti.EmbeddingDatabase()
        db.add_embedding_dir(self.root)
        with patch.dict(db.load_from_file.__globals__, create_embedding_from_data=Mock(return_value=None)):
            db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        ti.errors.report.assert_called_once_with("Error loading embedding adapter.safetensors", exc_info=True)
        self.assertIsNone(db.loaded_snapshot)
        self.assertEqual((db.word_embeddings, db.ids_lookup), ({}, {}))

    def test_embedding_hashes_are_batched_across_directories_per_database(self):
        ti = self.embedding_module()
        cache = self.caches["hashes"]
        for count in (256, 501):
            with self.subTest(count=count):
                roots = [self.root / str(count) / folder for folder in ("first", "second")]
                expected, entries = {}, {}
                for path, digest in self.write_embeddings(roots, count):
                    expected[path.stem] = digest
                    entries["textual_inversion/" + path.stem] = {
                        "file_identity": self.hashes._hash_file_identity(path),
                        "sha256": digest,
                    }
                cache.set_many(entries)
                batches = []
                with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
                    for _ in range(2):
                        db = ti.EmbeddingDatabase()
                        for root in roots:
                            db.add_embedding_dir(root)
                        original = db.word_embeddings
                        with patch.object(cache, "get_many", wraps=cache.get_many) as batch:
                            db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
                        self.assertIs(db.word_embeddings, original)
                        self.assertEqual([(e.name, e.hash) for e in original.values()], list(expected.items()))
                        batches.append(batch.call_count)
                # Each database load shares one connection across both get_many chunks at 501 keys.
                self.assertEqual(connect.call_count, 2)
                self.assertEqual(batches, [1, 1])

    def test_embedding_cold_load_reuses_connection_and_commits_each_hash_inside_lock(self):
        ti = self.embedding_module()
        cache = self.caches["hashes"]
        connect = cache._connect
        lock = self.hashes._hash_request_lock
        calculate = self.hashes.calculate_sha256_real

        def trace_connection():
            connection = connect()
            connection.set_trace_callback(lambda sql: events.append(sql.split()[0]))
            return connection

        @contextmanager
        def trace_lock(*args):
            with lock(*args):
                events.append("LOCK")
                yield
                events.append("UNLOCK")

        def trace_hash(path):
            events.append("HASH")
            return calculate(path)

        for count in (20, 100):
            with self.subTest(count=count):
                root = self.root / str(count)
                cache.clear()
                expected = {path.stem: digest for path, digest in self.write_embeddings([root], count)}
                db = ti.EmbeddingDatabase()
                events = []
                with (
                    patch.object(cache, "_connect", side_effect=trace_connection) as opened,
                    patch.object(self.hashes, "_hash_request_lock", trace_lock),
                    patch.object(self.hashes, "calculate_sha256_real", trace_hash),
                ):
                    db.load_from_dir(SimpleNamespace(path=root))
                ti.errors.report.assert_not_called()
                self.assertEqual({e.name: e.hash for e in db.word_embeddings.values()}, expected)
                per_file = ["LOCK", "SELECT", "HASH", "BEGIN", "INSERT", "COMMIT", "UNLOCK"]
                self.assertEqual(events, ["SELECT"] + per_file * count)
                self.assertEqual(opened.call_count, 1)

    def test_embedding_cache_without_connection_scope(self):
        self.caches["hashes"] = {}
        db = self.embedding_module().EmbeddingDatabase()
        db.load_from_dir(SimpleNamespace(path=self.root))
        self.assertEqual(db.word_embeddings["adapter"].hash, self.expected_hash())

    def test_embedding_hash_revalidated_after_prefetch(self):
        db = self.embedding_module().EmbeddingDatabase()
        db.add_embedding_dir(self.root)
        key = "textual_inversion/adapter"
        old = self.hashes.sha256(self.path, key)
        cache = self.caches["hashes"]
        get_many = cache.get_many

        def replace(keys):
            entries = get_many(keys)
            self.mutate_in_place()
            return entries

        with patch.object(cache, "get_many", side_effect=replace):
            db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        self.assertNotEqual(self.expected_hash(), old)
        self.assertEqual(db.word_embeddings["adapter"].hash, self.expected_hash())
        self.assertEqual(cache[key]["sha256"], self.expected_hash())

    def test_embedding_bad_cache_row_is_isolated(self):
        ti = self.embedding_module()
        db = ti.EmbeddingDatabase()
        db.add_embedding_dir(self.root)
        broken = self.root / "broken.sft"
        broken.write_bytes(self.path.read_bytes())
        cache = self.caches["hashes"]
        self.hashes.sha256(self.path, "textual_inversion/adapter")
        with closing(sqlite3.connect(cache.filename)) as connection, connection:
            connection.execute("INSERT INTO metadata VALUES (?, ?)", (cache._key("textual_inversion/broken"), "{"))
        with patch.object(cache, "get_many", wraps=cache.get_many) as batch:
            db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        batch.assert_called_once()
        self.assertEqual({e.name: e.hash for e in db.word_embeddings.values()}, {"adapter": self.expected_hash()})
        ti.errors.report.assert_called_once_with("Error loading embedding broken.sft", exc_info=True)

    def test_embedding_standalone_directory_keeps_known_misses_without_hashing(self):
        ti = self.embedding_module()
        db = ti.EmbeddingDatabase()
        (self.root / "other.SFT").write_bytes(self.path.read_bytes())
        (self.root / "empty.pt").touch()
        (self.root / "ignore.txt").write_bytes(b"ignored")
        self.hashes.shared.cmd_opts.no_hashing = True
        cache = self.caches["hashes"]
        with (
            patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect,
            patch.object(cache, "get_many", wraps=cache.get_many) as batch,
        ):
            db.load_from_dir(SimpleNamespace(path=self.root))
        batch.assert_called_once()
        self.assertCountEqual(batch.call_args.args[0], ["textual_inversion/adapter", "textual_inversion/other"])
        self.assertEqual(connect.call_count, 1)
        self.assertEqual({e.name: e.hash for e in db.word_embeddings.values()}, {"adapter": "", "other": ""})
        ti.errors.report.assert_not_called()

    def test_embedding_two_argument_loader_override(self):
        ti = self.embedding_module()

        class LegacyDatabase(ti.EmbeddingDatabase):
            def load_from_file(self, path, filename):
                super().load_from_file(path, filename)

        db = LegacyDatabase()
        db.add_embedding_dir(self.root)
        db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        self.assertEqual(db.word_embeddings["adapter"].hash, self.expected_hash())
        ti.errors.report.assert_not_called()

    def test_embedding_custom_directory_loader(self):
        class CustomDatabase(self.embedding_module().EmbeddingDatabase):
            def load_from_dir(self, embdir):
                self.loaded_path = embdir.path

        db = CustomDatabase()
        db.add_embedding_dir(self.root)
        db.load_textual_inversion_embeddings(force_reload=True, sync_with_sd_model=False)
        self.assertEqual(db.loaded_path, self.root)

    def test_embedding_prefetched_miss_rechecks_cache_inside_lock(self):
        key = "textual_inversion/adapter"
        digest = self.hashes.sha256(self.path, key)
        with patch.object(self.hashes, "calculate_sha256_real") as calculate:
            self.assertEqual(self.hashes.sha256(self.path, key, prefetched_entry=None), digest)
        calculate.assert_not_called()

    def listing(self, count, *, cached=True):
        from modules.file_identity import cache_file_identity

        self.caches["safetensors-metadata"] = self.metadata
        files = []
        ns = load_definitions(
            "modules/sd_models.py",
            {"CheckpointInfo", "_CheckpointList", "_checkpoint_index", "_scan_checkpoints", "list_models", "model_hash"},
            {
                "os": os,
                "cmd_opts": SimpleNamespace(ckpt_dirs=[]),
                "model_path": self.root,
                "checkpoint_roots": lambda: [self.root],
                "modelloader": SimpleNamespace(load_models=lambda **kwargs: files),
                "shared": SimpleNamespace(natural_sort_key=str.lower),
                "cache": SimpleNamespace(cache=self.caches.__getitem__, cached_data_for_file=self.cached),
                "read_metadata_from_safetensors": self.read_metadata,
                "errors": Mock(),
                "hashes": self.hashes,
                "_checkpoint_lock": threading.Lock(),
                "_pending_registrations": None,
                "checkpoints_list": {},
                "checkpoint_aliases": {},
            },
        )
        self.enterContext(patch.object(local_assets, "library", return_value={}))
        self.enterContext(patch.object(local_assets, "selection", return_value={}))
        expected = {}
        for i in range(count):
            path = self.root / f"{i}.safetensors"
            path.write_bytes(self.path.read_bytes().replace(b"old-alias", f"model-{i:03}".encode()))
            files.append(str(path))
            metadata = self.read_metadata(path)
            digest = None
            if cached:
                key = ns["CheckpointInfo"].cache_key(path)
                identity = cache_file_identity(str(path))
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                self.metadata[key] = {"file_identity": identity, "value": metadata}
                self.caches["hashes"][key] = {"file_identity": identity, "sha256": digest}
            expected[str(path)] = (metadata, digest)
        return ns, expected

    def assert_listing(self, ns, expected):
        infos = ns["checkpoints_list"].values()
        self.assertEqual({info.filename: (info.metadata, info.sha256) for info in infos}, expected)

    def test_listing_reads_each_database_once(self):
        for count in (36, 100):
            with self.subTest(count=count):
                ns, expected = self.listing(count)
                with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
                    ns["list_models"]()
                self.assert_listing(ns, expected)
                self.assertCountEqual(
                    [Path(call.args[0]).resolve() for call in connect.call_args_list],
                    [Path(self.metadata.filename).resolve(), Path(self.caches["hashes"].filename).resolve()],
                )

    def test_listing_batches_misses_and_reuses_them_after_reopen(self):
        for count in (36, 501):
            with self.subTest(count=count):
                self.metadata.clear()
                ns, expected = self.listing(count, cached=False)
                with (
                    patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect,
                    patch.object(self.metadata, "set_many", wraps=self.metadata.set_many) as save,
                ):
                    ns["list_models"]()
                self.assertEqual(connect.call_count, 3)  # Metadata and hash reads, then metadata writes.
                save.assert_called_once()
                self.dump_cache.assert_not_called()
                self.assert_listing(ns, expected)
                self.metadata = self.caches["safetensors-metadata"] = MetadataCache(self.root / "metadata")
                ns["read_metadata_from_safetensors"] = Mock()
                with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
                    ns["list_models"]()
                self.assertEqual(connect.call_count, 2)
                ns["read_metadata_from_safetensors"].assert_not_called()
                self.assert_listing(ns, expected)

    def test_listing_isolates_bad_files_and_leaves_database_writable_during_parsing(self):
        ns, expected = self.listing(3, cached=False)
        first, broken, last = expected
        Path(broken).write_bytes(b"broken")

        def read(path):
            with closing(sqlite3.connect(self.metadata.filename, timeout=0)) as connection:
                connection.execute("BEGIN IMMEDIATE")
            return self.read_metadata(path)

        ns["read_metadata_from_safetensors"] = read
        ns["list_models"]()
        ns["errors"].display.assert_called_once()
        self.assertEqual(set(self.metadata), {ns["CheckpointInfo"].cache_key(path) for path in (first, last)})
        infos = {info.filename: info.metadata for info in ns["checkpoints_list"].values()}
        self.assertEqual(infos, {first: expected[first][0], broken: {}, last: expected[last][0]})

    def test_listing_isolates_metadata_that_cannot_be_encoded(self):
        ns, expected = self.listing(3, cached=False)
        first, _, last = expected
        results = [expected[first][0], {"bad": object()}, expected[last][0]]
        ns["read_metadata_from_safetensors"] = Mock(side_effect=results)
        ns["list_models"]()
        ns["errors"].display.assert_called_once()
        self.assertEqual(set(self.metadata), {ns["CheckpointInfo"].cache_key(path) for path in (first, last)})

    def test_listing_flushes_parsed_metadata_on_interruption(self):
        ns, expected = self.listing(3, cached=False)
        ns["model_hash"] = Mock(side_effect=["legacy", RuntimeError("interrupted")])
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            ns["list_models"]()
        self.assertEqual(set(self.metadata), {ns["CheckpointInfo"].cache_key(path) for path in list(expected)[:2]})

    def test_listing_cache_write_failure_does_not_mask_interruption(self):
        ns, _ = self.listing(1, cached=False)
        ns["model_hash"] = Mock(side_effect=RuntimeError("interrupted"))
        with patch.object(self.metadata, "set_many", side_effect=sqlite3.OperationalError("read-only")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                ns["list_models"]()
        ns["errors"].display.assert_called_once()

    def test_standalone_checkpoint_writes_immediately(self):
        ns, expected = self.listing(1, cached=False)
        filename = next(iter(expected))
        info = ns["CheckpointInfo"](filename)
        self.dump_cache.assert_called_once_with()
        reopened = MetadataCache(self.root / "metadata")
        self.assertEqual(reopened[info.cache_key(filename)]["value"], expected[filename][0])

    def test_listing_does_not_query_misses_again(self):
        ns, expected = self.listing(1)
        self.metadata.clear()
        self.caches["hashes"].clear()
        with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
            ns["list_models"]()
        self.assertEqual(connect.call_count, 3)  # Two batch reads and one metadata write.
        info, = ns["checkpoints_list"].values()
        self.assertEqual(info.metadata, expected[info.filename][0])
        self.assertIsNone(info.sha256)

    def test_listing_revalidates_prefetched_entries_after_replacement(self):
        ns, expected = self.listing(1)
        path = Path(next(iter(expected)))
        path.write_bytes(self.path.read_bytes())
        ns["list_models"]()
        info, = ns["checkpoints_list"].values()
        self.assertEqual(info.metadata, self.read_metadata(path))
        self.assertIsNone(info.sha256)
        self.assertEqual(info.calculate_shorthash(), self.expected_hash()[:10])

    def test_alternating_checkpoint_roots(self):
        files = self.alternating_files()
        reads = Mock(side_effect=self.read_metadata)
        checkpoint = load_definitions(
            "modules/sd_models.py",
            {"CheckpointInfo", "_CheckpointList", "_checkpoint_index"},
            {
                "os": os,
                "cmd_opts": SimpleNamespace(ckpt_dirs=[files[1].parent]),
                "model_path": self.root,
                "model_hash": Mock(return_value="legacy"),
                "cache": SimpleNamespace(cached_data_for_file=self.cached),
                "read_metadata_from_safetensors": reads,
                "hashes": self.hashes,
                "_checkpoint_lock": threading.Lock(),
                "_pending_registrations": None,
                "checkpoints_list": {},
                "checkpoint_aliases": {},
            },
        )["CheckpointInfo"]
        cached, results = [], []
        with patch.object(self.hashes, "calculate_sha256_real", wraps=self.hashes.calculate_sha256_real) as calculate:
            for path, alias in zip(files, ["old-alias", "new-alias"] * 4, strict=True):
                info = checkpoint(str(path))
                self.assertEqual(info.name, self.path.name)
                self.assertEqual(info.metadata["ss_output_name"], alias)
                cached.append(info.sha256)
                results.append(info.calculate_shorthash())
        expected = [hashlib.sha256(path.read_bytes()).hexdigest() for path in files]
        self.assertEqual(results, [digest[:10] for digest in expected])
        self.assertEqual((calculate.call_count, reads.call_count), (2, 2))
        self.assertEqual(cached, [None, None] + expected[2:])

    def test_alternating_vaes(self):
        files = self.alternating_files()
        vae = load_definitions("modules/sd_vae.py", {"get_loaded_vae_hash"}, {"os": os, "hashes": self.hashes})
        results = []
        with patch.object(self.hashes, "calculate_sha256_real", wraps=self.hashes.calculate_sha256_real) as calculate:
            for path in files:
                vae["loaded_vae_file"] = str(path)
                results.append(vae["get_loaded_vae_hash"]())
        self.assertEqual(results, [hashlib.sha256(path.read_bytes()).hexdigest()[:10] for path in files])
        self.assertEqual(calculate.call_count, 2)

    def test_hash_cache_misses_skip_file_identity(self):
        self.caches["hashes"]["legacy"] = {"mtime": self.path.stat().st_mtime, "sha256": "legacy hash"}
        for title, kwargs in (("prefetched", {"prefetched_entry": None}), ("missing", {}), ("legacy", {})):
            with (
                self.subTest(title=title),
                patch.object(os, "stat", wraps=os.stat) as file_stat,
                patch.object(self.hashes, "_hash_file_identity", wraps=self.hashes._hash_file_identity) as identity,
                patch.object(local_assets, "file_version", wraps=local_assets.file_version) as version,
            ):
                self.assertIsNone(self.hashes.sha256_from_cache(self.path, title, **kwargs))
                file_stat.assert_called_once_with(self.path)
                identity.assert_not_called()
                version.assert_not_called()

    def test_hash_cache_miss_preserves_stat_errors(self):
        for kwargs in ({}, {"prefetched_entry": None}):
            with self.subTest(**kwargs):
                self.assertIsNone(self.hashes.sha256_from_cache(self.root / "missing", "model", **kwargs))
                for error in (PermissionError("denied"), OSError("unavailable")):
                    with patch.object(os, "stat", side_effect=error), self.assertRaises(type(error)) as raised:
                        self.hashes.sha256_from_cache(self.path, "model", **kwargs)
                    self.assertIs(raised.exception, error)

    def test_cold_hash_checks_identity_only_before_and_after_read(self):
        stamp = self.hashes._hash_file_identity(self.path)
        for addnet, name in ((False, "hashes"), (True, "hashes-addnet")):
            with self.subTest(addnet=addnet):
                expected = self.expected_hash(addnet)
                with patch.object(self.hashes, "_hash_file_identity", wraps=self.hashes._hash_file_identity) as identity:
                    self.assertEqual(self.hashes.sha256(self.path, "model", addnet), expected)
                self.assertEqual(identity.call_count, 2)
                self.assertEqual(
                    self.caches[name]["model"],
                    {"mtime": stamp[1] / 1_000_000_000, "file_identity": stamp, "sha256": expected},
                )
                self.assertEqual(self.hashes.sha256_from_cache(self.path, "model", addnet), expected)

    def test_same_size_and_mtime_inplace_write_rehashes_full_and_addnet(self):
        original = [self.hashes.sha256(self.path, "model", addnet) for addnet in (False, True)]
        self.mutate_in_place()
        for addnet, old in zip((False, True), original, strict=True):
            with self.subTest(addnet=addnet):
                self.assertNotEqual(self.expected_hash(addnet), old)
                self.assertIsNone(self.hashes.sha256_from_cache(self.path, "model", addnet))
                self.assertEqual(self.hashes.sha256(self.path, "model", addnet), self.expected_hash(addnet))

    def test_real_network_alias_refreshes_after_persistent_cache_reopen(self):
        reads = Mock(side_effect=self.read_metadata)
        network = load_definitions(
            "extensions-builtin/sd_forge_lora/network.py",
            {"NetworkOnDisk"},
            {
                "os": os,
                "sd_models": SimpleNamespace(read_metadata_from_safetensors=reads),
                "cache": SimpleNamespace(cached_data_for_file=self.cached),
                "hashes": SimpleNamespace(sha256_from_cache=Mock(return_value=None)),
                "errors": Mock(),
            },
        )["NetworkOnDisk"]
        self.assertEqual(network("adapter", str(self.path)).alias, "old-alias")
        self.assertEqual(network("adapter", str(self.path)).alias, "old-alias")
        self.assertEqual(reads.call_count, 1)
        self.mutate_in_place()
        self.metadata.close()
        self.metadata = MetadataCache(self.root / "metadata")
        self.assertEqual(self.read_metadata(self.path)["ss_output_name"], "new-alias")
        self.assertEqual(network("adapter", str(self.path)).alias, "new-alias")
        self.assertEqual(reads.call_count, 2)

    def test_directory_caller_keeps_cached_data_without_opening_it_as_a_model(self):
        directory = self.root / ".git"
        directory.mkdir()
        compute = Mock(return_value={"commit": "fixture"})
        with patch.object(local_assets, "file_version", side_effect=AssertionError("opened a directory")):
            for _ in range(2):
                self.assertEqual(self.cached("extensions-git", "extension", directory, compute), {"commit": "fixture"})
        compute.assert_called_once()

    def test_legacy_six_field_entries_are_recomputed_once(self):
        identity = self.hashes._hash_file_identity(self.path)[:6]
        self.caches["hashes"]["model"] = {"file_identity": identity, "sha256": "legacy hash"}
        with patch.object(self.hashes, "calculate_sha256_real", wraps=self.hashes.calculate_sha256_real) as calculate:
            for _ in range(2):
                self.assertEqual(self.hashes.sha256(self.path, "model"), self.expected_hash())
        calculate.assert_called_once()
        self.metadata["model"] = {"file_identity": identity, "value": "legacy metadata"}
        compute = Mock(return_value="fresh metadata")
        for _ in range(2):
            self.assertEqual(self.cached("metadata", "model", self.path, compute), "fresh metadata")
        compute.assert_called_once()

    def test_non_windows_identity_uses_stat_change_time_without_opening_file(self):
        from modules import file_identity

        info = SimpleNamespace(st_mode=stat.S_IFREG, st_size=4, st_mtime_ns=10, st_ctime_ns=20, st_ino=30, st_dev=40)
        fake_os = SimpleNamespace(name="posix", stat=Mock(return_value=info), path=os.path)
        with (
            patch.object(file_identity, "os", fake_os),
            patch.object(local_assets, "file_version", side_effect=AssertionError("native Windows helper used")),
        ):
            identity = file_identity.cache_file_identity(self.path)
        self.assertEqual(identity[1:], (10, 4, 20, 30, 40, 20))
        fake_os.stat.assert_called_once_with(self.path)

    def test_initial_stat_permission_error_keeps_existing_contract(self):
        from modules import file_identity

        error = PermissionError("fixture stat denied")
        fake_os = SimpleNamespace(name="nt", stat=Mock(side_effect=error), path=os.path)
        with patch.object(file_identity, "os", fake_os), patch.object(local_assets, "file_version") as version:
            with self.assertRaises(PermissionError) as raised:
                file_identity.cache_file_identity(self.path)
        self.assertIs(raised.exception, error)
        version.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "requires Windows file-sharing semantics")
    def test_exclusive_handle_bypasses_cache_and_preserves_no_hashing_listing(self):
        self.hashes.sha256(self.path, "model")
        original = self.hashes._hash_file_identity(self.path)
        compute = Mock(return_value="cached metadata")
        self.cached("metadata", "model", self.path, compute)
        compute.return_value = "uncached metadata"
        with lock_fixtures.exclusive_file_read(self.path):
            self.assertEqual(self.path.stat().st_size, original[2])
            with self.assertRaises(PermissionError), self.path.open("rb"):
                pass
            identity = self.hashes._hash_file_identity(self.path)
            self.assertEqual(identity[:6], original[:6])
            self.assertIsNone(identity[-1])
            self.assertIsNone(self.hashes.sha256_from_cache(self.path, "model"))
            self.hashes.shared.cmd_opts.no_hashing = True
            self.assertIsNone(self.hashes.sha256(self.path, "model"))
            self.hashes.shared.cmd_opts.no_hashing = False
            with self.assertRaises(PermissionError):
                self.hashes.sha256(self.path, "model")
            for _ in range(2):
                self.assertEqual(self.cached("metadata", "model", self.path, compute), "uncached metadata")
        self.assertEqual(compute.call_count, 3)
        self.assertEqual(self.metadata["model"]["value"], "cached metadata")

    @unittest.skipUnless(os.name == "nt", "requires the Windows file-information API")
    def test_native_information_failure_never_reuses_or_persists_weak_cache_stamp(self):
        self.hashes.sha256(self.path, "model")
        compute = Mock(side_effect=lambda: self.read_metadata(self.path))
        self.cached("metadata", "model", self.path, compute)
        with patch.object(ctypes.windll.kernel32, "GetFileInformationByHandleEx", return_value=0):
            for old_alias, new_alias, value in (("old-alias", "new-alias", 2), ("new-alias", "far-alias", 3)):
                self.mutate_in_place(old_alias, new_alias, value)
                self.assertIsNone(self.hashes.sha256_from_cache(self.path, "model"))
                self.assertEqual(self.hashes.sha256(self.path, "model"), self.expected_hash())
                self.assertEqual(self.cached("metadata", "model", self.path, compute)["ss_output_name"], new_alias)
                self.assertIsNotNone(self.caches["hashes"]["model"]["file_identity"][-1])
                self.assertIsNotNone(self.metadata["model"]["file_identity"][-1])
        self.assertEqual(compute.call_count, 3)

    @unittest.skipUnless(os.name == "nt", "requires the Windows file-information API")
    def test_native_information_recovery_during_hash_returns_fresh_uncached_value(self):
        get_info = ctypes.windll.kernel32.GetFileInformationByHandleEx
        calls = 0

        def recover(*args):
            nonlocal calls
            calls += 1
            return 0 if calls == 1 else get_info(*args)

        with patch.object(ctypes.windll.kernel32, "GetFileInformationByHandleEx", side_effect=recover):
            self.assertEqual(self.hashes.sha256(self.path, "model"), self.expected_hash())
        self.assertEqual(calls, 2)
        self.assertNotIn("model", self.caches["hashes"])

    @unittest.skipUnless(os.name == "nt", "requires native ChangeTime for restored modification times")
    def test_timestamp_preserving_write_during_hash_does_not_commit_mixed_digest(self):
        def change_file(_filename):
            self.mutate_in_place()
            return "mixed digest"

        with patch.object(self.hashes, "calculate_sha256_real", side_effect=change_file):
            with self.assertRaisesRegex(RuntimeError, "changed"):
                self.hashes.sha256(self.path, "model")
        self.assertNotIn("model", self.caches["hashes"])


if __name__ == "__main__":
    unittest.main()
