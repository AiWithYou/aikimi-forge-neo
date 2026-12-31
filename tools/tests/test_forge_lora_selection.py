"""Forge LoRA selection, disabled weights and single-pass hashes with replacement detection."""

import hashlib
import itertools
import json
import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from modules.metadata_cache import MetadataCache
from modules_forge import local_assets
from tools.tests import test_runtime_efficiency as runtime_tests
from tools.tests.test_hash_preview_efficiency import load_module


@contextmanager
def count_weight_bytes(paths):
    """Count both chunk reads and hashlib.file_digest's readinto, excluding metadata-only opens."""
    totals = dict.fromkeys(paths, 0)
    original_open = open

    def tracked_open(filename, mode="r", *args, **kwargs):
        stream = original_open(filename, mode, *args, **kwargs)
        if mode == "rb" and (path := Path(filename)) in totals:
            read, readinto = stream.read, stream.readinto

            def counted_read(*args):
                data = read(*args)
                totals[path] += len(data)
                return data

            def counted_readinto(buffer):
                size = readinto(buffer)
                totals[path] += size
                return size

            stream.read, stream.readinto = counted_read, counted_readinto
        return stream

    with patch("builtins.open", tracked_open), patch("io.open", tracked_open):
        yield totals


class ForgeLoraSelectionTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.library = patch.object(local_assets, "LIBRARY", self.root / "library.json")
        self.library.start()
        self.addCleanup(self.library.stop)
        cache = patch.object(local_assets, "HASH_CACHE", self.root / "hashes.json")
        cache.start()
        self.addCleanup(cache.stop)

    def scan(self, aliases=None, extra_roots=()):
        aliases = aliases or {}

        def build(name, filename):
            return SimpleNamespace(name=name, filename=filename, alias=aliases.get(name, "shared-style"))

        def walk(directory, **_kwargs):
            return (str(path) for path in sorted(Path(directory).rglob("*.safetensors")))

        scope = runtime_tests.load_definitions(
            "extensions-builtin/sd_forge_lora/networks.py",
            {"process_network_files"},
            {
                "os": os,
                "itertools": itertools,
                "shared": SimpleNamespace(
                    cmd_opts=SimpleNamespace(lora_dir=str(self.root), lora_dirs=list(extra_roots)), walk_files=walk
                ),
                "network": SimpleNamespace(NetworkOnDisk=build),
                "errors": Mock(),
                "available_networks": {},
                "available_network_aliases": {},
                "forbidden_network_aliases": set(),
            },
        )
        scope["process_network_files"]()
        return scope

    def create(self, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return str(path)

    def test_nested_same_basename_cards_keep_both_exact_files(self):
        first = self.create("Anima/portraits/style.safetensors")
        second = self.create("Anima/landscapes/style.safetensors")
        scope = self.scan()
        entries = scope["available_networks"]
        self.assertEqual(
            {name: entry.filename for name, entry in entries.items()},
            {"Anima/portraits/style": first, "Anima/landscapes/style": second},
        )
        self.assertIn("shared-style", scope["forbidden_network_aliases"])
        for name, entry in entries.items():
            self.assertIs(scope["available_network_aliases"][name], entry)

    def test_metadata_alias_cannot_override_another_canonical_file(self):
        first = self.create("Anima/one.safetensors")
        second = self.create("Anima/two.safetensors")
        scope = self.scan({"Anima/one": "Anima/two", "Anima/two": "another-alias"})
        self.assertEqual(scope["available_network_aliases"]["Anima/one"].filename, first)
        self.assertEqual(scope["available_network_aliases"]["Anima/two"].filename, second)
        self.assertIn("anima/two", scope["forbidden_network_aliases"])

    def test_refreshing_the_same_file_does_not_make_its_alias_ambiguous(self):
        self.create("Anima/one.safetensors")
        scope = self.scan({"Anima/one": "unique-style"})
        scope["process_network_files"](["Anima/one"])
        self.assertEqual(scope["forbidden_network_aliases"], set())
        self.assertIs(scope["available_network_aliases"]["unique-style"], scope["available_networks"]["Anima/one"])

    def test_equal_names_in_explicit_roots_do_not_replace_the_default_file(self):
        first = self.create("style.safetensors")
        extra = TemporaryDirectory()
        self.addCleanup(extra.cleanup)
        second = Path(extra.name).resolve() / "style.safetensors"
        second.touch()
        scope = self.scan(extra_roots=(str(second.parent),))
        self.assertEqual({entry.filename for entry in scope["available_networks"].values()}, {first, str(second)})
        self.assertEqual(scope["available_networks"]["style"].filename, first)

    def test_cold_loras_read_once_and_reload_after_header_only_replacement(self):
        fixture = runtime_tests.LoraTests(methodName="test_unchanged_lora_skips_read_and_strength_change_reloads")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        safe, plain = self.root / "style.safetensors", self.root / "other.pt"
        header = b'{"__metadata__":{"id":"1"},"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        header += b" " * (-len(header) % 8)
        payload = b"data"
        files = {safe: len(header).to_bytes(8, "little") + header + payload, plain: b"plain weights"}
        caches = {name: MetadataCache(self.root / name) for name in ("hashes-addnet", "hashes")}
        shared = SimpleNamespace(cmd_opts=SimpleNamespace(no_hashing=False))
        hashes = load_module("modules/hashes.py", shared, caches)
        network = runtime_tests.load_definitions(
            "extensions-builtin/sd_forge_lora/network.py",
            {"NetworkOnDisk"},
            {"hashes": hashes, "cache": SimpleNamespace(cached_data_for_file=Mock(return_value={}))},
        )["NetworkOnDisk"]
        self.enterContext(patch.dict(sys.modules, networks=SimpleNamespace(available_network_hash_lookup={})))
        entries = {}
        for path, data in files.items():
            path.write_bytes(data)
            entries[path.stem] = network(path.stem, str(path))
        fixture.ns["available_networks"] = fixture.ns["available_network_aliases"] = entries
        load = fixture.ns["load_networks"]
        with (
            count_weight_bytes(files) as totals,
            patch.object(local_assets, "_save_hash_cache", wraps=local_assets._save_hash_cache) as save,
        ):
            self.assertEqual(load(list(entries)), {})
            self.assertEqual(totals, {path: len(data) for path, data in files.items()})
            save.assert_called_once()

        records = json.loads(local_assets.HASH_CACHE.read_text(encoding="utf-8"))
        for path, data in files.items():
            full = hashlib.sha256(data).hexdigest()
            expected = hashlib.sha256(payload).hexdigest() if path == safe else full
            section = "hashes-addnet" if path == safe else "hashes"
            self.assertEqual(entries[path.stem].hash, expected)
            self.assertEqual(MetadataCache(self.root / section)["lora/" + path.stem]["sha256"], expected)
            self.assertEqual(records[str(path)], {"version": list(local_assets.file_version(path)), "sha256": full})
            self.assertIn(full, fixture.model.current_lora_hash)

        local_assets._cached_digest.cache_clear()
        fixture.reader.reset_mock()
        with count_weight_bytes(files) as totals:
            self.assertEqual(load(list(entries)), {})
            self.assertEqual(totals, {safe: 0, plain: 0})
        fixture.reader.assert_not_called()

        old = safe.stat()
        replacement = self.root / "replacement.safetensors"
        changed = files[safe].replace(b'"id":"1"', b'"id":"2"')
        replacement.write_bytes(changed)
        os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
        replacement.replace(safe)
        self.assertEqual(local_assets.file_version(safe)[:2], (old.st_size, old.st_mtime_ns))
        self.assertEqual(load(list(entries)), {})
        fixture.reader.assert_any_call(str(safe))
        self.assertIn(hashlib.sha256(changed).hexdigest(), fixture.model.current_lora_hash)

    def test_record_file_digest_rejects_invalid_or_stale_versions(self):
        path = self.root / "adapter.pt"
        path.write_bytes(b"old")
        version = local_assets.file_version(path)
        digest = hashlib.sha256(b"old").hexdigest()
        for invalid in (list(version), version[:3], (*version[:2], None, version[3])):
            self.assertFalse(local_assets.record_file_digest(path, invalid, digest))
        for invalid in (None, digest.encode(), digest[:-1]):
            self.assertFalse(local_assets.record_file_digest(path, version, invalid))
        path.write_bytes(b"replacement")
        self.assertFalse(local_assets.record_file_digest(path, version, digest))
        self.assertFalse(local_assets.HASH_CACHE.exists())
        current = hashlib.sha256(b"replacement").hexdigest()
        self.assertTrue(local_assets.record_file_digest(path, local_assets.file_version(path), current))
        self.assertEqual(json.loads(local_assets.HASH_CACHE.read_text(encoding="utf-8"))[str(path)]["sha256"], current)

    def test_zero_strength_does_not_read_and_removes_the_previous_patch(self):
        fixture = runtime_tests.LoraTests(methodName="test_unchanged_lora_skips_read_and_strength_change_reloads")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.load()
        fixture.reader.reset_mock()
        fixture.patcher.reset_mock()
        fixture.load(0.0)
        fixture.reader.assert_not_called()
        fixture.patcher.assert_not_called()
        self.assertIs(fixture.model.forge_objects.unet, fixture.model.forge_objects_original.unet)
        self.assertEqual(fixture.ns["loaded_networks"], [])

    def test_missing_enabled_lora_stops_generation_before_reading_weights(self):
        fixture = runtime_tests.LoraTests(methodName="test_unchanged_lora_skips_read_and_strength_change_reloads")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.ns["available_networks"].clear()
        fixture.ns["available_network_aliases"].clear()
        fixture.ns["update_available_networks_by_names"] = Mock()
        fixture.ns["list_available_networks"] = Mock()
        with self.assertRaisesRegex(ValueError, "a"):
            fixture.load()
        fixture.reader.assert_not_called()
        fixture.patcher.assert_not_called()

    def test_text_encoder_only_strength_keeps_the_lora_enabled(self):
        fixture = runtime_tests.LoraTests(methodName="test_unchanged_lora_skips_read_and_strength_change_reloads")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.ns["load_networks"](["a"], [0.5], [0.0])
        fixture.reader.assert_called_once()
        self.assertEqual(fixture.patcher.call_args.args[3:5], (0.0, 0.5))

    def test_past_external_loras_are_not_added_to_the_registry(self):
        extra = TemporaryDirectory()
        self.addCleanup(extra.cleanup)
        old = Path(extra.name).resolve() / "old.safetensors"
        old.touch()
        local_assets.remember("forge_lora", [str(old)])
        self.assertEqual(self.scan()["available_networks"], {})

    def test_only_active_selected_external_loras_are_registered(self):
        extra = TemporaryDirectory()
        self.addCleanup(extra.cleanup)
        active = Path(extra.name).resolve() / "active.safetensors"
        disabled = Path(extra.name).resolve() / "disabled.safetensors"
        active.touch()
        disabled.touch()
        local_assets.save_selection(
            "forge_lora",
            {"loras": [{"name": str(active), "strength": 0.5}, {"name": str(disabled), "strength": 0}]},
        )
        entries = self.scan()["available_networks"]
        expected = "local_" + hashlib.sha256(os.path.normcase(os.path.realpath(active)).encode()).hexdigest()[:16]
        self.assertEqual({name: entry.filename for name, entry in entries.items()}, {expected: str(active.resolve())})


if __name__ == "__main__":
    unittest.main()
