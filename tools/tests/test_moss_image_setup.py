"""Always verify selected files. Only unchanged data from other formats may reuse a receipt."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from modules_forge import local_assets
from tools import setup_moss_image as setup

OTHER = "other.safetensors"


class MossImageSetupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / "model"
        self.data = b"verified model"
        self.spec = {
            "path": "transformer/model.safetensors",
            "size": len(self.data),
            "sha256": hashlib.sha256(self.data).hexdigest(),
        }
        self.manifest = {
            "schema_version": 2,
            "repo_id": "OpenMOSS-Team/MOSS-Image-SFT",
            "revision": "a" * 40,
            "files": [self.spec],
            "assets": {},
        }
        self.spec.update(
            repo_id=self.manifest["repo_id"], revision=self.manifest["revision"], filename=self.spec["path"]
        )
        self.enterContext(patch.object(setup, "prepare_runtime"))
        self.enterContext(patch.object(setup.core, "runtime_ready", return_value=True))
        self.plan = self.enterContext(patch.object(setup, "download_plan", return_value=[self.spec]))

    def populate(self, data=None):
        path = self.root / self.spec["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.data if data is None else data)
        return path

    def run_setup(self):
        with patch.object(setup, "manifest", return_value=self.manifest):
            setup.run(root=self.root, download=Mock(side_effect=AssertionError("unexpected download")))
        return json.loads((self.root / setup.RECEIPT).read_text(encoding="utf-8"))

    def install_formats(self, *names):
        self.populate()
        for name in names:
            (self.root / name).write_bytes(self.data)
            self.manifest["assets"][name] = {**self.spec, "path": name, "filename": name}
        self.plan.return_value = [self.spec, *self.manifest["assets"].values()]
        receipt = self.run_setup()
        self.plan.return_value = [self.spec]
        return receipt

    def test_only_unchanged_unselected_data_skips_verification_across_runs(self):
        names = (OTHER, "config.json", "LICENSE")
        receipt = self.install_formats(*names)
        versions = {name: list(local_assets.file_version(self.root / name)) for name in (self.spec["path"], *names)}
        for name, version in versions.items():
            self.assertEqual(
                receipt["files"][name], {"size": version[0], "mtime_ns": version[1], "sha256": self.spec["sha256"]}
            )
        for _ in range(2):
            with patch.object(setup, "verified", wraps=setup.verified) as verify:
                self.assertEqual(self.run_setup(), receipt)
                verify.assert_called_once_with(self.root / self.spec["path"], self.spec)
        self.assertEqual(receipt["file_versions"], versions)

    def test_old_or_mismatched_receipts_reverify_and_refresh_unselected_files(self):
        receipt = self.install_formats(OTHER)
        version = list(local_assets.file_version(self.root / OTHER))
        entry = receipt["files"][OTHER]
        legacy = {key: value for key, value in receipt.items() if key != "file_versions"}
        cases = {
            "legacy": legacy,
            "schema": {**receipt, "schema_version": 1},
            "model": {**receipt, "model_id": "another/model"},
            "revision": {**receipt, "model_revision": "b" * 40},
            "manifest": {**receipt, "manifest_sha256": "0" * 64},
            "digest": {**receipt, "files": {OTHER: {**entry, "sha256": "0" * 64}}},
            "timestamp": {**receipt, "files": {OTHER: {**entry, "mtime_ns": 0}}},
            "extra field": {**receipt, "files": {OTHER: {**entry, "extra": 1}}},
            "invalid map": {**receipt, "file_versions": None},
            "short version": {**receipt, "file_versions": {OTHER: version[:3]}},
            "float size": {**receipt, "file_versions": {OTHER: [float(version[0]), *version[1:]]}},
            "inode": {**receipt, "file_versions": {OTHER: [*version[:3], version[3] + 1]}},
        }
        for case, previous in cases.items():
            with self.subTest(case=case), patch.object(setup, "verified", wraps=setup.verified) as verify:
                setup.atomic_json(self.root / setup.RECEIPT, previous)
                refreshed = self.run_setup()
                verify.assert_any_call(self.root / OTHER, self.manifest["assets"][OTHER])
                self.assertEqual(refreshed, receipt)

    def test_unselected_path_is_checked_before_reusing_a_matching_version(self):
        receipt = self.install_formats(OTHER)
        alias = f"../model/{OTHER}"
        self.manifest["assets"][OTHER]["path"] = alias
        for key in ("files", "file_versions"):
            receipt[key][alias] = receipt[key].pop(OTHER)
        setup.atomic_json(self.root / setup.RECEIPT, receipt)
        with self.assertRaises(setup.MossImageSetupError):
            self.run_setup()
        self.assertFalse((self.root / setup.RECEIPT).exists())

    def test_changed_or_missing_unselected_files_are_rechecked_and_invalid_entries_dropped(self):
        for change in ("overwrite", "replace", "resize", "touch", "delete"):
            with self.subTest(change=change):
                self.install_formats(OTHER)
                path = self.root / OTHER
                stat = path.stat()
                if change == "delete":
                    path.unlink()
                elif change == "touch":
                    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
                else:
                    target = path.with_suffix(".tmp") if change == "replace" else path
                    target.write_bytes(b"short" if change == "resize" else b"x" * len(self.data))
                    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                    if change == "replace":
                        target.replace(path)
                with patch.object(setup, "verified", wraps=setup.verified) as verify:
                    receipt = self.run_setup()
                    verify.assert_any_call(path, self.manifest["assets"][OTHER])
                self.assertEqual(OTHER in receipt["files"], change == "touch")
                self.assertEqual(OTHER in receipt["file_versions"], change == "touch")

    def test_scripts_and_templates_always_verify_even_with_matching_versions(self):
        names = ("model.py", "chat_template.jinja")
        receipt = self.install_formats(*names)
        for name in names:
            self.assertNotIn(name, receipt["file_versions"])
            receipt["file_versions"][name] = list(local_assets.file_version(self.root / name))
        setup.atomic_json(self.root / setup.RECEIPT, receipt)
        with patch.object(setup, "verified", wraps=setup.verified) as verify:
            refreshed = self.run_setup()
            for name in names:
                verify.assert_any_call(self.root / name, self.manifest["assets"][name])
                self.assertNotIn(name, refreshed["file_versions"])

    def test_unreliable_versions_force_verification_without_publishing_a_version(self):
        receipt = self.install_formats(OTHER)
        size, mtime, _, inode = local_assets.file_version(self.root / OTHER)
        for version in (None, (size, mtime, None, inode), (size, mtime, 1), (size + 1, mtime, 1, inode)):
            with (
                self.subTest(version=version),
                patch.object(local_assets, "file_version", return_value=version),
                patch.object(setup, "verified", wraps=setup.verified) as verify,
            ):
                setup.atomic_json(self.root / setup.RECEIPT, {**receipt, "file_versions": {OTHER: version}})
                refreshed = self.run_setup()
                verify.assert_any_call(self.root / OTHER, self.manifest["assets"][OTHER])
                self.assertEqual(refreshed["file_versions"], {})

    def test_file_changed_during_verification_does_not_publish_a_version(self):
        path = self.populate()
        version = local_assets.file_version(path)
        with patch.object(local_assets, "file_version", side_effect=[version, (*version[:3], version[3] + 1)]):
            self.assertEqual(self.run_setup()["file_versions"], {})

    def test_dry_run_has_no_download_or_filesystem_side_effect(self):
        download = Mock()
        with patch.object(setup, "manifest", return_value=self.manifest):
            result = setup.run(root=self.root, dry_run=True, download=download)
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["bytes"], len(self.data))
        self.assertFalse(self.root.exists())
        download.assert_not_called()

    def test_valid_local_asset_is_reused_and_receipt_records_verified_content(self):
        path = self.populate()
        download = Mock()
        with patch.object(setup, "manifest", return_value=self.manifest):
            result = setup.run(root=self.root, download=download)
        download.assert_not_called()
        self.assertTrue(result["ok"])
        receipt = json.loads((self.root / ".forge-moss-image.json").read_text())
        self.assertEqual(receipt["model_revision"], self.manifest["revision"])
        self.assertEqual(receipt["files"][self.spec["path"]]["sha256"], self.spec["sha256"])
        self.assertEqual(receipt["files"][self.spec["path"]]["mtime_ns"], path.stat().st_mtime_ns)

    def test_tampered_same_size_asset_never_produces_a_ready_receipt(self):
        self.populate(b"x" * len(self.data))
        download = Mock(return_value=str(self.root / self.spec["path"]))
        with patch.object(setup, "manifest", return_value=self.manifest):
            with self.assertRaises(setup.MossImageSetupError):
                setup.run(root=self.root, download=download)
        self.assertFalse((self.root / ".forge-moss-image.json").exists())
        self.assertTrue(download.call_args.kwargs["force_download"])
        self.assertEqual(download.call_args.kwargs["revision"], self.manifest["revision"])

    def test_download_is_pinned_and_verified_before_success(self):
        def download(**kwargs):
            self.assertEqual(kwargs["revision"], self.manifest["revision"])
            self.assertEqual(kwargs["filename"], self.spec["path"])
            return str(self.populate())

        with patch.object(setup, "manifest", return_value=self.manifest):
            self.assertTrue(setup.run(root=self.root, download=download)["ok"])
        receipt = json.loads((self.root / setup.RECEIPT).read_text(encoding="utf-8"))
        name = self.spec["path"]
        self.assertEqual(receipt["file_versions"][name], list(local_assets.file_version(self.root / name)))

    def test_unsafe_manifest_path_rejected_before_downloading(self):
        self.manifest["files"][0]["path"] = "../outside.safetensors"
        download = Mock()
        with patch.object(setup, "manifest", return_value=self.manifest):
            with self.assertRaises(setup.MossImageSetupError):
                setup.run(root=self.root, download=download)
        download.assert_not_called()

    def test_download_returning_same_file_with_a_path_alias_is_verified(self):
        def download(**kwargs):
            actual = self.populate()
            return str(actual.parent / ".." / actual.parent.name / actual.name)

        with patch.object(setup, "manifest", return_value=self.manifest):
            self.assertTrue(setup.run(root=self.root, download=download)["ok"])
        self.assertTrue((self.root / ".forge-moss-image.json").is_file())

    def test_failure_invalidates_an_old_ready_receipt(self):
        self.populate(b"x" * len(self.data))
        receipt = self.root / ".forge-moss-image.json"
        receipt.write_text("{}")
        with patch.object(setup, "manifest", return_value=self.manifest):
            with self.assertRaises(setup.MossImageSetupError):
                setup.run(root=self.root, download=Mock(side_effect=OSError("network unavailable")))
        self.assertFalse(receipt.exists())

    def test_checked_in_manifest_pins_all_code_and_weight_files(self):
        value = setup.manifest()
        self.assertEqual(value["repo_id"], "OpenMOSS-Team/MOSS-Image-SFT")
        self.assertRegex(value["revision"], "^[0-9a-f]{40}$")
        files = {item["path"] for item in value["files"]}
        self.assertIn("checkpoints/MOSS-Image-SFT/LICENSE", files)
        self.assertIn("checkpoints/MOSS-Image-SFT/tokenizer/chat_template.jinja", files)
        for item in [*value["files"], *value["assets"].values()]:
            self.assertRegex(item["sha256"], "^[0-9a-f]{64}$")
            self.assertGreater(item["size"], 0)

    def test_runtime_only_skips_weights_without_reporting_the_model_ready(self):
        download = Mock()
        with patch.object(setup.core, "model_ready") as model_ready:
            value = setup.run(root=self.root, runtime_only=True, download=download)
        self.assertTrue(value["ok"])
        self.assertTrue(value["runtime_ready"])
        model_ready.assert_not_called()
        self.assertIsNone(value["model_ready"])
        download.assert_not_called()
        self.assertFalse((self.root / ".forge-moss-image.json").exists())

    def test_selected_precision_is_passed_to_download_plan(self):
        with patch.object(setup, "manifest", return_value=self.manifest):
            setup.run(root=self.root, dry_run=True, precision="bf16", text_precision="w4a8")
        self.assertEqual(self.plan.call_args.kwargs, {"precision": "bf16", "text_precision": "w4a8", "with_dmd": False})

    def test_fresh_checkout_is_pinned_before_dirty_worktree_check(self):
        calls = []
        runtime = self.root / "ComfyUI"

        def command(args, **kwargs):
            calls.append(args)
            if "clone" in args:
                (runtime / ".git").mkdir(parents=True)
            return ""

        setup.prepare_comfy_checkout(runtime, command, "git")
        self.assertTrue(any("checkout" in args for args in calls))
        self.assertFalse(any("status" in args for args in calls))

    def test_dirty_comfy_checkout_is_preserved(self):
        runtime = self.root / "ComfyUI"
        (runtime / ".git").mkdir(parents=True)
        (runtime / ".git/index").touch()
        command = Mock(return_value=" M comfy/sd.py")
        with self.assertRaises(setup.MossImageSetupError):
            setup.prepare_comfy_checkout(runtime, command, "git")
        self.assertEqual(command.call_count, 1)
