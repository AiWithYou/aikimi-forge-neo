"""Native VAE exports preserve H3 attention ordering and encoder topology."""

import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from tools import aikimi_setup
from tools import h3_lightvae_convert as convert
from tools import setup_h3_lightvae as setup


class NativeExportTests(unittest.TestCase):
    def test_diffusers_encoder_names_reach_the_native_pruned_block_detector(self):
        tensor = object()
        state = convert.native_state_dict(
            {
                "encoder.down_blocks.5.resnets.0.conv_shortcut.weight": tensor,
                "encoder.down_blocks.0.resnets.0.conv1.weight": tensor,
                "encoder.down_blocks.0.downsamplers.0.conv.weight": tensor,
                "encoder.conv_in.weight": tensor,
            },
            "encoder",
        )
        self.assertIs(state["encoder.down.5.block.0.nin_shortcut.weight"], tensor)
        self.assertIs(state["encoder.down.0.block.0.conv1.weight"], tensor)
        self.assertIs(state["encoder.down.0.downsample.conv.weight"], tensor)

    def test_decoder_packs_qkv_per_head_and_swaps_the_feedforward_gate(self):
        import torch

        q, k, v = [torch.arange(4) + offset for offset in (0, 10, 20)]
        state = convert.native_state_dict(
            {
                "decoder.transformer_blocks.0.attn.to_q.bias": q,
                "decoder.transformer_blocks.0.attn.to_k.bias": k,
                "decoder.transformer_blocks.0.attn.to_v.bias": v,
                "decoder.transformer_blocks.0.ff.net.0.proj.bias": torch.arange(8),
                "decoder.proj_in.weight": torch.ones(2, 2),
                "decoder.register_tokens": torch.ones(1, 4, 2),
            },
            "decoder",
            heads=2,
        )
        self.assertEqual(
            state["decoder.transformer_blocks.0.attn.to_qkv.bias"].tolist(),
            [0, 1, 10, 11, 20, 21, 2, 3, 12, 13, 22, 23],
        )
        self.assertEqual(state["decoder.transformer_blocks.0.ff.w1.bias"].tolist(), [4, 5, 6, 7, 0, 1, 2, 3])
        self.assertIn("decoder.x_embedder.weight", state)
        self.assertEqual(state["decoder.mask_token"].shape, (1, 1, 2))

    def test_export_records_normalization_and_matches_fixed_integrity_before_promotion(self):
        import torch
        from safetensors.torch import load_file, save_file

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, expected, target = (
                root / name for name in ("source.safetensors", "expected.safetensors", "native.safetensors")
            )
            weights = {"encoder.down_blocks.5.resnets.0.conv_shortcut.weight": torch.ones(2, 2)}
            save_file(
                weights,
                source,
                metadata={
                    "architecture": json.dumps({"teacher_config": {"latents_mean": [0.25], "latents_std": [1.5]}})
                },
            )
            digest = convert.sha256(source)
            save_file(
                {
                    "encoder.down.5.block.0.nin_shortcut.weight": torch.ones(2, 2),
                    "latents_mean": torch.tensor([0.25]),
                    "latents_std": torch.tensor([1.5]),
                },
                expected,
                metadata={"source_sha256": digest},
            )
            args = (source, target, "encoder", digest, convert.sha256(expected), expected.stat().st_size)
            convert.export_native(*args)
            self.assertEqual(target.read_bytes(), expected.read_bytes())
            self.assertEqual(load_file(target)["latents_mean"].tolist(), [0.25])
            convert.export_native(*args)  # A verified existing export is reusable.
            target.unlink()
            with self.assertRaisesRegex(ValueError, "export size or SHA-256 mismatch"):
                convert.export_native(source, target, "encoder", digest, "0" * 64, expected.stat().st_size)
            self.assertFalse(target.exists())
            self.assertFalse(list(root.glob("*.tmp")))
            with self.assertRaisesRegex(ValueError, "source SHA-256 mismatch"):
                convert.export_native(source, target, "encoder", "0" * 64, "0" * 64, 1)


class CommandVerificationTests(unittest.TestCase):
    """Only unchanged files verified during this setup command can skip hashing."""

    def setUp(self):
        import torch
        from safetensors.torch import save_file

        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        (self.root / "vae").mkdir()
        manifest = json.loads(setup.MANIFEST.read_text("utf-8"))
        self.sources = {}
        self.targets = {}
        config = {"latents_mean": [0.25], "latents_std": [1.5]}
        for key, item in manifest["artifacts"].items():
            path = self.sources[key] = self.root / item["relative_path"]
            if key in manifest["native_exports"]:
                native = manifest["native_exports"][key]
                target = self.targets[key] = self.root / native["relative_path"]
                weights = {f"{native['component']}.conv_in.weight": torch.ones(2, 2)}
                save_file(weights, path, metadata={"architecture": json.dumps(config)})
                save_file(
                    {**weights, **{k: torch.tensor(v) for k, v in config.items()}},
                    target,
                    metadata={"source_sha256": convert.sha256(path)},
                )
                native.update(size=target.stat().st_size, sha256=convert.sha256(target))
            else:
                path.write_bytes(key.encode("ascii"))
            item.update(size=path.stat().st_size, sha256=convert.sha256(path))
        fixture = self.root / "manifest.json"
        fixture.write_text(json.dumps(manifest), encoding="utf-8")
        self.enterContext(mock.patch.object(setup, "MANIFEST", fixture))
        self.enterContext(mock.patch.object(setup, "configured_model_root", return_value=self.root))
        self.emit = self.enterContext(mock.patch.object(setup, "emit"))
        self.source, self.target = self.sources["encoder"], self.targets["encoder"]
        self.digest = manifest["artifacts"]["encoder"]["sha256"]
        native = manifest["native_exports"]["encoder"]
        self.args = self.source, self.target, "encoder", self.digest, native["sha256"], native["size"]
        self.original_hash = aikimi_setup._sha256
        self.install_hash = self.enterContext(mock.patch.object(aikimi_setup, "_sha256", wraps=self.original_hash))
        self.export_hash = self.enterContext(mock.patch.object(convert, "sha256", wraps=convert.sha256))

    def test_standalone_export_always_hashes_even_after_a_successful_export(self):
        for _ in range(2):
            self.target.unlink()
            self.export_hash.reset_mock()
            convert.export_native(*self.args)
            convert.export_native(*self.args)
            paths = [call.args[0] for call in self.export_hash.call_args_list]
            self.assertEqual([self.source, self.target], [p for p in paths if p.suffix != ".tmp"])
            self.assertEqual([p.suffix for p in paths], [".safetensors", ".tmp", ".safetensors"])

    def test_all_verifies_each_source_and_export_once_per_command(self):
        for target in self.targets.values():
            target.unlink()
        for existing in (False, True):
            self.install_hash.reset_mock()
            self.export_hash.reset_mock()
            self.assertEqual(setup.main(["--all"]), 0, self.emit.call_args)
            self.assertCountEqual(self.install_hash.call_args_list, [mock.call(p) for p in self.sources.values()])
            paths = [call.args[0] for call in self.export_hash.call_args_list]
            if existing:
                self.assertCountEqual(paths, self.targets.values())
            else:
                self.assertEqual([p.suffix for p in paths], [".tmp", ".tmp"])

    def test_installer_passes_verified_files_to_separate_output_and_drops_stale_entries(self):
        profile = setup.profile()
        installer = setup.Installer(self.root, {profile.name: profile})
        verified = {}
        current = {}
        installer.install(profile.name, dry_run=False, keep_source=True, _verified_out=verified)
        self.assertEqual(verified[profile.artifacts[0], self.source], aikimi_setup._repair_identity(self.source))
        self.install_hash.reset_mock()
        installer.install(
            profile.name, dry_run=False, keep_source=True, _verified_artifacts=verified, _verified_out=current
        )
        self.install_hash.assert_not_called()
        self.assertEqual(current, verified)

        with mock.patch.object(aikimi_setup, "_file_identity", return_value=None):
            installer.install(
                profile.name, dry_run=False, keep_source=True, _verified_artifacts=current, _verified_out=current
            )
        self.assertEqual(current, {})
        self.install_hash.assert_any_call(self.source)

    def test_export_uses_the_current_installers_source_verification(self):
        profile = setup.profile()
        installer = setup.Installer(self.root, {profile.name: profile})
        verified = {}
        installer.install(profile.name, dry_run=False, keep_source=True, _verified_out=verified)
        exports = {}
        records = setup.exports(profile.name)
        setup.install_exports(installer, records, verified, exports)
        self.target.unlink()
        setup.install_exports(installer, records, {}, exports)
        self.export_hash.assert_any_call(self.source)

    def test_cached_source_cannot_bypass_fixed_temporary_digest(self):
        self.target.unlink()
        verified = {(self.source, self.digest): aikimi_setup._repair_identity(self.source)}
        for sha, size in (("0" * 64, self.args[5]), (self.args[4], self.args[5] + 1)):
            self.export_hash.reset_mock()
            with self.assertRaisesRegex(ValueError, "export size or SHA-256 mismatch"):
                convert.export_native(*self.args[:4], sha, size, verified_identities=verified)
            self.assertEqual([call.args[0].suffix for call in self.export_hash.call_args_list], [".tmp"])
            self.assertFalse(self.target.exists())
            self.assertFalse(list(self.target.parent.glob("*.tmp")))
            self.assertNotIn((self.target, sha), verified)

    def test_download_reuses_verified_partial_only_after_rename(self):
        response = io.BytesIO(self.source.read_bytes())
        response.headers = {}
        response.getcode = lambda: 200
        self.source.unlink()
        self.target.unlink()
        with mock.patch.object(setup.Installer, "_request", return_value=response):
            self.assertEqual(setup.main([]), 0, self.emit.call_args)
        self.install_hash.assert_any_call(Path(f"{self.source}.part"))
        self.assertEqual([call.args[0].suffix for call in self.export_hash.call_args_list], [".tmp"])

    @unittest.skipUnless(os.name == "nt", "requires Windows file sharing")
    def test_failed_rename_guard_requires_fresh_hashes(self):
        import _winapi

        self.source.rename(f"{self.source}.part")
        self.target.unlink()
        with mock.patch.object(_winapi, "CreateFile", side_effect=PermissionError):
            self.assertEqual(setup.main(["--all"]), 0, self.emit.call_args)
        self.install_hash.assert_any_call(self.source)
        self.export_hash.assert_any_call(self.source)
        self.export_hash.assert_any_call(self.target)

    def test_rename_to_a_different_file_cannot_seed_reuse(self):
        self.source.rename(f"{self.source}.part")
        self.target.unlink()
        real_replace = os.replace

        def substitute(path, target):
            other = path.with_suffix(".other")
            shutil.copy2(path, other)
            path.unlink()
            real_replace(other, target)

        with mock.patch.object(os, "replace", side_effect=substitute):
            self.assertEqual(setup.main(["--all"]), 0, self.emit.call_args)
        self.install_hash.assert_any_call(self.source)
        self.export_hash.assert_any_call(self.source)
        self.export_hash.assert_any_call(self.target)

    def test_changes_during_verification_do_not_seed_reuse(self):
        def hash_then_replace(path):
            digest = self.original_hash(path)
            other = path.with_suffix(".new")
            shutil.copy2(path, other)
            other.replace(path)
            return digest

        self.install_hash.side_effect = hash_then_replace
        self.export_hash.side_effect = hash_then_replace
        for partial in (False, True):
            with self.subTest(partial=partial):
                if partial:
                    self.source.rename(f"{self.source}.part")
                self.target.unlink()
                self.install_hash.reset_mock()
                self.export_hash.reset_mock()
                self.assertEqual(setup.main(["--all"]), 0, self.emit.call_args)
                self.install_hash.assert_any_call(self.source)
                self.export_hash.assert_any_call(self.source)
                self.export_hash.assert_any_call(self.target)

    def test_source_is_rechecked_after_reacquiring_the_lock(self):
        self.target.unlink()
        lock = setup.Installer._mutation_lock

        @contextmanager
        def change_before_export(installer):
            with lock(installer):
                if self.install_hash.called:
                    self.source.write_bytes(b"!" * self.source.stat().st_size)
                yield

        with mock.patch.object(setup.Installer, "_mutation_lock", change_before_export):
            self.assertEqual(setup.main([]), 1)
        self.export_hash.assert_called_once_with(self.source)
        self.assertFalse(self.target.exists())

    def test_unavailable_change_time_never_allows_reuse(self):
        for result in ({"return_value": (1, 2, None, 3, 4)}, {"side_effect": OSError}):
            with self.subTest(result=result), mock.patch.object(aikimi_setup, "_file_identity", **result):
                self.target.unlink()
                self.install_hash.reset_mock()
                self.export_hash.reset_mock()
                self.assertEqual(setup.main(["--all"]), 0, self.emit.call_args)
                self.assertEqual(self.install_hash.call_args_list.count(mock.call(self.source)), 2)
                self.export_hash.assert_any_call(self.source)
                self.export_hash.assert_any_call(self.target)

    def test_dry_run_does_not_hash_or_acquire_identities(self):
        self.target.unlink()
        with mock.patch.object(aikimi_setup, "_file_identity", side_effect=AssertionError):
            self.assertEqual(setup.main(["--all", "--dry-run"]), 0)
        self.assertFalse((self.root / "tmp").exists())
        self.assertFalse(self.target.exists())
        self.install_hash.assert_not_called()
        self.export_hash.assert_not_called()

    def test_same_size_rewrite_or_replacement_with_restored_mtime_is_rechecked(self):
        for path, digest in ((self.target, self.args[4]), (self.source, self.digest)):
            if path == self.source:
                self.target.unlink()
            original = path.read_bytes()
            for replace in (False, True):
                with self.subTest(path=path.name, replace=replace):
                    identity = aikimi_setup._repair_identity(path)
                    info = path.stat()
                    other = path.with_suffix(".new") if replace else path
                    other.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
                    os.utime(other, ns=(info.st_atime_ns, info.st_mtime_ns))
                    if replace:
                        other.replace(path)
                    self.export_hash.reset_mock()
                    with self.assertRaisesRegex(ValueError, "differs|source SHA-256 mismatch"):
                        convert.export_native(*self.args, verified_identities={(path, digest): identity})
                    self.export_hash.assert_called_once_with(path)
                    path.write_bytes(original)

    def test_existing_target_requires_pinned_size_and_digest(self):
        verified = {(self.target, self.args[4]): aikimi_setup._repair_identity(self.target)}
        for sha, size in ((self.args[4], self.args[5] + 1), ("0" * 64, self.args[5])):
            with self.assertRaisesRegex(ValueError, "differs"):
                convert.export_native(*self.args[:4], sha, size, verified_identities=verified)
        self.export_hash.assert_called_once_with(self.target)

    def test_links_are_rejected_even_with_matching_identities(self):
        directory = self.root / "alias"
        link = self.root / "link.safetensors"
        try:
            directory.symlink_to(self.target.parent, target_is_directory=True)
            link.symlink_to(self.source)
        except OSError as error:
            self.skipTest(f"symlinks unavailable: {error}")
        for source, target in ((link, self.target), (self.source, directory / self.target.name)):
            verified = {
                (source, self.digest): aikimi_setup._repair_identity(self.source),
                (target, self.args[4]): aikimi_setup._repair_identity(self.target),
            }
            with self.assertRaisesRegex(ValueError, "Linked"):
                convert.export_native(source, target, *self.args[2:], verified_identities=verified)
        self.export_hash.assert_not_called()


if __name__ == "__main__":
    unittest.main()
