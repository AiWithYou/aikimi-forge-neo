"""LoRA scans batch SQLite I/O and validate matching metadata and AddNet hits together."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from modules.file_identity import cache_file_identity
from modules.metadata_cache import MetadataCache, _pack
from modules_forge import local_assets
from tools.tests.test_hash_preview_efficiency import load_module
from tools.tests.test_runtime_efficiency import load_definitions


class LoraMetadataReplacementTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="LoRA 日本語 "))).resolve()
        self.caches = {
            name: MetadataCache(self.root / name) for name in ("safetensors-metadata", "hashes-addnet", "hashes")
        }
        self.metadata = self.caches["safetensors-metadata"]
        self.reads = Mock(side_effect=self.read_metadata)
        self.errors = Mock()
        self.opts = SimpleNamespace(lora_dir=str(self.root / "loras"), lora_dirs=[])
        shared = SimpleNamespace(cmd_opts=self.opts, opts=SimpleNamespace(list_hidden_files=True))
        shared.walk_files = load_definitions(
            "modules/util.py", {"natural_sort_key", "walk_files"}, {"os": os, "re": re, "shared": shared}
        )["walk_files"]
        cache = SimpleNamespace(cache=self.caches.__getitem__)
        cache.cached_data_for_file = load_definitions(
            "modules/cache.py", {"cached_data_for_file"}, {"cache": cache.cache, "dump_cache": lambda: None}
        )["cached_data_for_file"]
        self.cache = cache
        self.hashes = load_module("modules/hashes.py", shared, self.caches)
        self.network = load_definitions(
            "extensions-builtin/sd_forge_lora/network.py",
            {"NetworkOnDisk"},
            {
                "os": os,
                "sd_models": SimpleNamespace(read_metadata_from_safetensors=self.reads),
                "cache": cache,
                "hashes": self.hashes,
                "errors": self.errors,
            },
        )["NetworkOnDisk"]
        self.registry = load_definitions(
            "extensions-builtin/sd_forge_lora/networks.py",
            {"process_network_files", "list_available_networks"},
            {
                "os": os,
                "shared": shared,
                "network": SimpleNamespace(NetworkOnDisk=self.network),
                "errors": self.errors,
                "available_networks": {},
                "available_network_aliases": {},
                "available_network_hash_lookup": {},
                "forbidden_network_aliases": set(),
            },
        )
        self.entries = self.registry["available_networks"]
        self.scan = self.registry["list_available_networks"]
        self.selected = []
        self.enterContext(patch.object(local_assets, "selection", return_value={"loras": self.selected}))
        self.enterContext(patch.dict(sys.modules, networks=SimpleNamespace(**self.registry)))

    def write(self, relative, alias="style", embedded=None):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".safetensors":
            metadata = {"ss_output_name": alias}
            if embedded:
                metadata["sshs_model_hash"] = embedded
            save_file({"layer.lora_up.weight": torch.ones((1, 1))}, str(path), metadata=metadata)
        else:
            path.write_bytes(b"weights")
        return path

    def cache_hash(self, name, path, digest):
        section = "hashes-addnet" if path.suffix.lower() == ".safetensors" else "hashes"
        self.caches[section]["lora/" + name] = {"file_identity": cache_file_identity(path), "sha256": digest}

    def test_persistent_lora_alias_cache_refreshes_after_same_size_same_time_replacement(self):
        filename = self.write("adapter.safetensors", "old-alias")
        self.assertEqual(self.network("adapter", str(filename)).alias, "old-alias")
        self.assertEqual(self.network("adapter", str(filename)).alias, "old-alias")
        self.assertEqual(self.reads.call_count, 1)
        old = filename.stat()
        replacement = self.write("replacement.safetensors", "new-alias")
        self.assertEqual(replacement.stat().st_size, old.st_size)
        os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
        replacement.replace(filename)
        self.assertNotEqual(filename.stat().st_ino, old.st_ino)
        self.metadata.close()
        self.caches["safetensors-metadata"] = MetadataCache(self.root / "safetensors-metadata")

        self.assertEqual(self.network("adapter", str(filename)).alias, "new-alias")
        self.assertEqual(self.reads.call_count, 2)

    def seed_cached_adapters(self):
        expected = {}
        rows = {"safetensors-metadata": {}, "hashes-addnet": {}}
        for i in range(501):
            name, alias, digest = f"adapter-{i}", f"alias-{i}", f"{i:012x}" + "0" * 52
            path = self.write(f"loras/{name}.safetensors", alias)
            identity = cache_file_identity(path)
            metadata = {"ss_output_name": alias}
            rows["safetensors-metadata"]["lora/" + name] = {"file_identity": identity, "value": metadata}
            rows["hashes-addnet"]["lora/" + name] = {"file_identity": identity, "sha256": digest}
            expected[name] = (alias, metadata, digest, digest[:12])
        # Seed each database in one transaction instead of opening 1,002 connections.
        for section, records in rows.items():
            db = self.caches[section]
            with closing(db._connect()) as connection, connection:
                connection.executemany(
                    "INSERT INTO metadata (key, value) VALUES (?, ?)",
                    ((db._key(key), json.dumps(_pack(record))) for key, record in records.items()),
                )
        return expected

    def test_cached_listing_checks_each_shared_file_version_once(self):
        expected = self.seed_cached_adapters()
        with (
            patch("modules.file_identity.os", SimpleNamespace(name="nt", stat=os.stat, path=os.path)),
            patch.object(local_assets, "file_version", wraps=local_assets.file_version) as version,
            patch.object(self.cache, "cached_data_for_file", wraps=self.cache.cached_data_for_file) as read,
            patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect,
        ):
            self.scan()
        self.assertEqual(version.call_count, 501)
        self.assertCountEqual(
            [call.args[0] for call in version.call_args_list], [e.filename for e in self.entries.values()]
        )
        self.assertEqual(connect.call_count, 2)
        self.assertEqual({e.name: (e.alias, e.metadata, e.hash, e.shorthash) for e in self.entries.values()}, expected)
        read.assert_not_called()
        self.reads.assert_not_called()

    def test_shared_identity_rejects_changed_or_unavailable_change_time(self):
        path = self.write("loras/adapter.safetensors", "new")
        fields = cache_file_identity(path)[:-1]
        key = "lora/adapter"
        for previous, changed in ((1, 2), (1, None), (None, None)):
            identity = (*fields, previous)
            self.metadata[key] = {"file_identity": identity, "value": {"ss_output_name": "old"}}
            self.caches["hashes-addnet"][key] = {"file_identity": identity, "sha256": "a" * 64}
            with (
                self.subTest(previous=previous, changed=changed),
                patch("modules.file_identity.cache_file_identity", return_value=(*fields, changed)),
                patch.object(self.hashes, "sha256_from_cache", wraps=self.hashes.sha256_from_cache) as lookup,
            ):
                self.reads.reset_mock()
                self.scan()
                lookup.assert_called_once()
                self.reads.assert_called_once()
                self.assertEqual((self.entries["adapter"].alias, self.entries["adapter"].hash), ("new", ""))
                self.assertEqual(self.metadata[key]["value"]["ss_output_name"], "old" if changed is None else "new")

    def test_shared_identity_hash_failure_rechecks_metadata_without_retry(self):
        path = str(self.write("adapter.safetensors", "fresh", "b" * 64))
        stale = (*cache_file_identity(path)[:-1], -1)
        metadata = {"file_identity": stale, "value": {"ss_output_name": "old"}}
        addnet = {"file_identity": stale, "sha256": "a" * 64}
        for failure in (None, ValueError(), TypeError(), AttributeError()):
            with (
                self.subTest(failure=failure),
                patch.object(self.hashes, "sha256_from_cache", side_effect=failure, return_value=None) as lookup,
            ):
                self.errors.reset_mock()
                entry = self.network("adapter", path, prefetched_metadata=metadata, prefetched_sha256_entry=addnet)
                lookup.assert_called_once_with(path, "lora/adapter", use_addnet_hash=True, prefetched_entry=addnet)
                self.assertEqual((entry.alias, entry.hash), ("fresh", "b" * 64))
                if failure is not None:
                    self.errors.display.assert_called_once_with(failure, f'reading cached hash of "{path}"')
        with (
            patch.object(self.hashes, "sha256_from_cache", side_effect=PermissionError),
            self.assertRaises(PermissionError),
        ):
            self.network("adapter", path, prefetched_metadata=metadata, prefetched_sha256_entry=addnet)

    def test_unpaired_or_invalid_records_use_regular_metadata_lookup(self):
        path = str(self.write("adapter.safetensors", "fresh"))
        identity = cache_file_identity(path)
        metadata = {"file_identity": identity, "value": {"ss_output_name": "cached"}}
        addnet = {"file_identity": identity, "sha256": "a" * 64}
        for record, hashed, alias, digest in (
            (None, addnet, "fresh", "a" * 64),
            ({"file_identity": identity}, addnet, "fresh", "a" * 64),
            (dict(metadata, file_identity=identity[:-1]), addnet, "fresh", "a" * 64),
            (dict(metadata, value=[]), addnet, "adapter", "a" * 64),
            (dict(metadata, value={"ss_output_name": []}), addnet, "adapter", "a" * 64),
            (dict(metadata, value={"sshs_model_hash": "embedded"}), addnet, "adapter", "embedded"),
            (metadata, None, "cached", ""),
            (metadata, {"file_identity": identity}, "cached", ""),
            (metadata, dict(addnet, sha256=""), "cached", ""),
            (metadata, dict(addnet, sha256=42), "cached", ""),
            (metadata, dict(addnet, file_identity=identity[:-1]), "cached", ""),
        ):
            with (
                self.subTest(record=record, hashed=hashed),
                patch.object(self.cache, "cached_data_for_file", wraps=self.cache.cached_data_for_file) as read,
            ):
                entry = self.network("adapter", path, prefetched_metadata=record, prefetched_sha256_entry=hashed)
                read.assert_called_once()
                self.assertEqual((entry.alias, entry.hash), (alias, digest))

    def test_mixed_listing_batches_501_addnet_hashes_and_skips_embedded_hashes(self):
        expected = self.seed_cached_adapters()
        for name, ext, digest in (("plain", "pt", "a" * 64), ("other", "ckpt", "b" * 64)):
            path = self.write(f"loras/{name}.{ext}")
            self.cache_hash(name, path, digest)
            expected[name] = (name, {}, digest, digest[:12])
        embedded = self.write("loras/embedded.SAFETENSORS", "built-in", "c" * 64)
        self.network("embedded", str(embedded))
        expected["embedded"] = (
            "built-in",
            {"ss_output_name": "built-in", "sshs_model_hash": "c" * 64},
            "c" * 64,
            "c" * 12,
        )
        self.reads.reset_mock()
        batches = {
            key: self.enterContext(patch.object(db, "get_many", wraps=db.get_many)) for key, db in self.caches.items()
        }
        with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
            self.scan()
        self.assertEqual({e.name: (e.alias, e.metadata, e.hash, e.shorthash) for e in self.entries.values()}, expected)
        self.assertEqual(len(self.registry["available_network_hash_lookup"]), len(expected))
        self.reads.assert_not_called()
        for batch in batches.values():
            batch.assert_called_once()
        self.assertCountEqual(batches["hashes-addnet"].call_args.args[0], [f"lora/adapter-{i}" for i in range(501)])
        self.assertCountEqual(batches["hashes"].call_args.args[0], ["lora/plain", "lora/other"])
        self.assertCountEqual(
            [call.args[0] for call in connect.call_args_list],
            [db.filename for db in self.caches.values()],
        )

    def test_new_embedded_hashes_skip_addnet_even_alongside_registered_embedded_files(self):
        for name in ("first", "second"):
            digest = hashlib.sha256(name.encode()).hexdigest()
            self.write(f"loras/{name}.safetensors", name, digest)
            with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
                self.scan()
            self.assertEqual([call.args[0] for call in connect.call_args_list], [self.metadata.filename] * 2)
            self.assertIs(self.registry["available_network_hash_lookup"][digest[:12]], self.entries[name])

    def test_first_missing_hash_triggers_one_addnet_batch_even_on_failure(self):
        self.write("loras/first.safetensors", embedded="a" * 64)
        second = self.write("loras/second.safetensors")
        self.cache_hash("second", second, "b" * 64)
        self.write("loras/third.safetensors")
        attempts = []

        def fail_batch(keys):
            attempts.append((self.reads.call_count, keys))
            raise sqlite3.OperationalError("unavailable")

        with patch.object(self.caches["hashes-addnet"], "get_many", side_effect=fail_batch):
            self.scan()
        self.assertEqual(attempts, [(2, ["lora/first", "lora/second", "lora/third"])])
        self.assertEqual([entry.hash for entry in self.entries.values()], ["a" * 64, "b" * 64, ""])
        self.assertIs(self.registry["available_network_hash_lookup"]["b" * 12], self.entries["second"])

    def test_registered_or_unreadable_metadata_keeps_addnet_prefetch(self):
        self.write("loras/first.safetensors", embedded="a" * 64)
        second = self.write("loras/second.safetensors")
        self.network("second", str(second))
        batches = []

        def record_batch(keys):
            batches.append((self.reads.call_count, keys))
            return {}

        with patch.object(self.caches["hashes-addnet"], "get_many", side_effect=record_batch):
            self.reads.reset_mock()
            self.scan()
            self.metadata.clear()
            self.reads.reset_mock()
            with patch.object(self.metadata, "get_many", side_effect=sqlite3.OperationalError):
                self.scan()
        self.assertEqual(batches, [(0, ["lora/first", "lora/second"])] * 2)

    def test_listing_batches_misses_and_reuses_them_after_reopen(self):
        for count in (64, 501):
            with self.subTest(count=count):
                self.metadata.clear()
                expected = {f"adapter-{i}": f"alias-{i}" for i in range(count)}
                for name, alias in expected.items():
                    self.write(f"loras/{name}.safetensors", alias)
                with (
                    patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect,
                    patch.object(self.metadata, "set_many", wraps=self.metadata.set_many) as save,
                ):
                    self.scan()
                save.assert_called_once()
                self.assertEqual(connect.call_count, 3)  # Metadata and hash reads, then metadata writes.
                self.assertEqual(self.reads.call_count, count)
                self.assertEqual({name: entry.alias for name, entry in self.entries.items()}, expected)

                self.metadata.close()
                self.metadata = self.caches["safetensors-metadata"] = MetadataCache(self.root / "safetensors-metadata")
                self.reads.reset_mock()
                with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
                    self.scan()
                self.assertEqual(connect.call_count, 2)
                self.reads.assert_not_called()
                self.assertEqual({name: entry.alias for name, entry in self.entries.items()}, expected)

    def test_listing_isolates_metadata_that_cannot_be_encoded(self):
        for name in ("first", "invalid", "last"):
            self.write(f"loras/{name}.safetensors")
        self.reads.side_effect = [{}, {"bad": object()}, {}]
        self.scan()
        self.assertEqual(set(self.metadata), {"lora/first", "lora/last"})
        self.errors.display.assert_called_once()
        self.assertEqual(self.errors.display.call_args.args[1], "saving metadata for lora/invalid")

    def test_listing_flushes_parsed_metadata_on_interruption(self):
        for i in range(3):
            self.write(f"loras/{i}.safetensors")
        with (
            patch.object(self.hashes, "sha256_from_cache", side_effect=[None, RuntimeError("interrupted")]),
            patch.object(self.metadata, "set_many", wraps=self.metadata.set_many) as save,
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            self.scan()
        save.assert_called_once()
        self.assertEqual(set(self.metadata), {"lora/0", "lora/1"})

    def test_listing_cache_write_failure_does_not_mask_interruption(self):
        self.write("loras/adapter.safetensors")
        failure = sqlite3.OperationalError("read-only")
        with (
            patch.object(self.hashes, "sha256_from_cache", side_effect=RuntimeError("interrupted")),
            patch.object(self.metadata, "set_many", side_effect=failure),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            self.scan()
        self.errors.display.assert_called_once_with(failure, "saving LoRA metadata")
        self.assertEqual(len(self.metadata), 0)

    def test_standalone_network_writes_immediately(self):
        path = self.write("adapter.safetensors", "standalone")
        self.cache_hash("adapter", path, "a" * 64)
        entry = self.network("adapter", str(path))
        reopened = MetadataCache(self.root / "safetensors-metadata")
        self.assertEqual(reopened["lora/adapter"]["value"], entry.metadata)
        self.assertEqual((entry.alias, entry.hash), ("standalone", "a" * 64))

    def test_listing_supports_two_argument_constructors(self):
        path = self.write("loras/adapter.safetensors")

        def build(name, filename):
            return SimpleNamespace(name=name, filename=filename, alias="custom")

        with patch.object(self.registry["network"], "NetworkOnDisk", build):
            self.scan()
        self.assertEqual(Path(self.entries["adapter"].filename), path)
        self.assertIs(self.registry["available_network_aliases"]["custom"], self.entries["adapter"])

    def test_known_misses_and_replacements_recheck_the_current_file(self):
        path = self.write("loras/adapter.safetensors", "old", "a" * 64)
        self.write("loras/missing.safetensors", "unhashed")
        with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
            self.scan()
        self.assertEqual(connect.call_count, 3)  # Two batch reads and one metadata write.
        self.assertEqual(self.entries["missing"].hash, "")
        self.write("replacement.safetensors", "new").replace(path)
        self.cache_hash("adapter", path, "b" * 64)
        addnet = self.caches["hashes-addnet"]
        with patch.object(addnet, "get_many", wraps=addnet.get_many) as batch:
            self.scan()
        self.assertCountEqual(batch.call_args.args[0], ["lora/adapter", "lora/missing"])
        self.assertEqual((self.entries["adapter"].alias, self.entries["adapter"].hash), ("new", "b" * 64))
        self.assertEqual(self.metadata["lora/adapter"]["value"]["ss_output_name"], "new")
        self.write("replacement.safetensors", "final", "c" * 64).replace(path)
        self.scan()
        self.assertEqual((self.entries["adapter"].alias, self.entries["adapter"].hash), ("final", "c" * 64))

    def test_collisions_selected_files_and_limited_refresh_use_resolved_keys(self):
        first = self.write("loras/one.safetensors", "Common")
        second = self.write("a/pack/one.safetensors", "Common")
        third = self.write("b/pack/one.safetensors", "one")
        external = self.write("chosen.safetensors", "outside")
        self.opts.lora_dirs = [str(second.parent), str(third.parent), self.opts.lora_dir]
        self.selected.extend(
            [{"name": str(first)}, {"name": str(external)}, {"name": str(self.write("off.safetensors")), "strength": 0}]
        )

        def local_name(path):
            return "local_" + hashlib.sha256(os.path.normcase(str(path.resolve())).encode()).hexdigest()[:16]

        outside = local_name(external)
        expected = {"one": first, "pack/one": second, local_name(third): third, outside: external}
        with patch.object(self.metadata, "get_many", wraps=self.metadata.get_many) as batch:
            self.scan()
            batch.assert_called_once()
            self.assertCountEqual(batch.call_args.args[0], ["lora/" + name for name in expected])
            self.assertEqual({name: Path(entry.filename).resolve() for name, entry in self.entries.items()}, expected)
            self.assertTrue({"common", "one"} <= self.registry["forbidden_network_aliases"])
            self.assertIs(self.registry["available_network_aliases"]["one"], self.entries["one"])
            self.assertNotIn("outside", self.registry["available_network_aliases"])
            before = self.entries.copy()
            batch.reset_mock()
            self.registry["process_network_files"](["one", outside])
            batch.assert_called_once()
            self.assertCountEqual(batch.call_args.args[0], ["lora/one", "lora/" + outside])
            for name in expected:
                self.assertEqual(self.entries[name] is before[name], name not in ("one", outside))

    def test_failed_file_does_not_reserve_a_name(self):
        first = self.write("loras/one.pt")
        second = self.write("extra/one.pt")
        self.opts.lora_dirs = [str(second.parent)]
        self.cache_hash("one", second, "b" * 64)
        real_lookup = self.hashes.sha256_from_cache

        def lookup(filename, *args, **kwargs):
            if Path(filename).resolve() == first:
                raise PermissionError
            return real_lookup(filename, *args, **kwargs)

        with patch.object(self.hashes, "sha256_from_cache", side_effect=lookup):
            self.registry["process_network_files"](["one"])
        self.errors.report.assert_called_once()
        self.assertEqual(Path(self.entries["one"].filename).resolve(), second)
        self.assertEqual(self.entries["one"].hash, "b" * 64)

    def test_corrupt_rows_do_not_hide_healthy_entries(self):
        self.write("loras/bad.safetensors", "broken")
        good = self.write("loras/good.safetensors", "healthy")
        self.cache_hash("good", good, "b" * 64)
        self.scan()
        invalid = self.write("loras/invalid.safetensors")
        self.metadata["lora/invalid"] = {"file_identity": cache_file_identity(invalid), "value": {"ss_output_name": []}}
        self.cache_hash("invalid", invalid, 42)
        for section in ("safetensors-metadata", "hashes-addnet"):
            db = self.caches[section]
            with closing(db._connect()) as connection, connection:
                connection.execute("INSERT OR REPLACE INTO metadata VALUES (?, ?)", (db._key("lora/bad"), "{"))
        self.reads.reset_mock()
        self.scan()
        self.reads.assert_not_called()
        self.assertEqual((self.entries["good"].alias, self.entries["good"].hash), ("healthy", "b" * 64))
        self.assertEqual(self.entries["bad"].alias, "bad")
        self.assertEqual(self.entries["bad"].hash, "")
        self.assertEqual((self.entries["invalid"].alias, self.entries["invalid"].hash), ("invalid", ""))
        self.assertTrue(self.errors.display.called)

    @staticmethod
    def read_metadata(filename):
        with safe_open(filename, framework="pt", device="cpu") as handle:
            return handle.metadata()


if __name__ == "__main__":
    unittest.main()
