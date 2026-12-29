"""Installer contracts without network traffic, model weights, or GPU imports."""

import hashlib
import io
import os
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from contextvars import Context
from pathlib import Path
from unittest.mock import Mock, patch

from tools import setup_flux3_klein as setup


class Flux3VerifiedAssetTests(unittest.TestCase):
    """Only unchanged downloads may reuse their pinned SHA-256 during one setup."""

    def setUp(self):
        self.root = Path(os.path.realpath(self.enterContext(tempfile.TemporaryDirectory())))
        specs = setup.core.model_specs({})
        for spec in specs.values():
            spec.update(size=4, sha256=hashlib.sha256(b"good").hexdigest())
        self.spec = specs["text_encoder"]
        self.target = self.root / self.spec["path"]

        def fetch(local_dir, **kwargs):
            source = local_dir / "download.bin"
            source.write_bytes(b"good")
            return source

        self.enterContext(patch.object(setup.core, "model_specs", return_value=specs))
        self.enterContext(patch.object(setup.core, "runtime_ready", return_value=True))
        self.prepare = self.enterContext(patch.object(setup, "prepare_runtime"))
        self.hub = self.enterContext(patch.object(setup, "_hub_download", side_effect=fetch))
        self.file_hash = self.enterContext(patch.object(setup.core, "_file_hash", wraps=setup.core._file_hash))

    def run_setup(self, **options):
        return setup.run(root=self.root, report=lambda *_: None, **options)

    def assert_setup_scope_released(self):
        with patch.object(setup.core, "cache_file_identity") as identify:
            self.assertTrue(setup.core.asset_ready(self.root, self.spec))
            identify.assert_not_called()
        self.file_hash.assert_called_once()

    def test_full_setup_reuses_downloads_only_until_return(self):
        with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digest:
            self.assertTrue(self.run_setup(with_pup=True)["ok"])
        self.assertEqual(self.hub.call_count, 5)
        self.assertEqual(digest.call_count, 5)
        self.file_hash.assert_not_called()
        self.assert_setup_scope_released()

    def test_components_only_reuses_both_downloads(self):
        self.assertTrue(self.run_setup(components_only=True)["ok"])
        self.assertEqual(self.hub.call_count, 2)
        self.file_hash.assert_not_called()

    def test_failed_setup_releases_verified_assets(self):
        self.prepare.side_effect = RuntimeError("runtime failed")
        with self.assertRaisesRegex(RuntimeError, "runtime failed"):
            self.run_setup()
        self.assert_setup_scope_released()

    def test_existing_asset_is_checked_independently(self):
        self.target.parent.mkdir()
        self.target.write_bytes(b"good")
        with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as digest:
            self.assertTrue(self.run_setup()["ok"])
        self.assertEqual(self.hub.call_count, 2)
        self.assertEqual(digest.call_count, 3)
        self.assertEqual([Path(call.args[0]) for call in self.file_hash.call_args_list], [self.target] * 2)

    def test_same_size_rewrite_with_restored_mtime_is_rehashed(self):
        def overwrite(*args, **kwargs):
            # An independent reader may have populated the ordinary hash cache.
            self.assertTrue(Context().run(setup.core.asset_ready, self.root, self.spec))
            self.file_hash.assert_called_once()
            self.file_hash.reset_mock()
            stat = self.target.stat()
            time.sleep(0.02)  # Allow the filesystem ChangeTime clock to advance.
            self.target.write_bytes(b"evil")
            os.utime(self.target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            self.assertEqual(self.target.stat().st_mtime_ns, stat.st_mtime_ns)

        self.prepare.side_effect = overwrite
        self.assertFalse(self.run_setup(components_only=True)["ok"])
        self.file_hash.assert_called_once()

    def test_unreliable_download_or_move_is_not_remembered(self):
        before = ("source", 1, 4, 2, 3, 4, 5)
        moved = ("target", 1, 4, 6, 3, 4, 7)
        unknown = (*before[:-1], None)
        cases = {
            "changed during read": (before, (*before[:-1], 6), moved),
            "no source change time": (unknown, unknown, moved),
            "no target change time": (before, before, (*moved[:-1], None)),
            "before error": (OSError(), before, moved),
            "after error": (before, OSError(), moved),
            "target error": (before, before, OSError()),
        }
        for field, index in (("mtime", 1), ("size", 2), ("inode", 4), ("device", 5)):
            cases[field] = (before, before, (*moved[:index], 99, *moved[index + 1 :]))
        for name, identities in cases.items():
            root = self.root / name
            with (
                self.subTest(name=name),
                setup.core.verified_assets(),
                patch.object(setup.core, "cache_file_identity", side_effect=[*identities, moved]),
                patch.object(setup.core, "remember_verified_asset") as remember,
            ):
                self.file_hash.reset_mock()
                setup.download_asset(root, self.spec)
                remember.assert_not_called()
                self.assertTrue(setup.core.asset_ready(root, self.spec))
                self.file_hash.assert_called_once()

    def test_readiness_requires_current_identity_and_expected_digest(self):
        with setup.core.verified_assets():
            setup.download_asset(self.root, self.spec)
            self.assertFalse(setup.core.asset_ready(self.root, dict(self.spec, sha256="0" * 64)))
            self.file_hash.assert_called_once()
            for current in (OSError(), ("target", 1, 4, 6, 3, 4, None)):
                with (
                    self.subTest(current=current),
                    patch.object(setup.core, "cache_file_identity", side_effect=[current]),
                ):
                    self.file_hash.reset_mock()
                    self.assertTrue(setup.core.asset_ready(self.root, self.spec))
                    self.file_hash.assert_called_once()


class Flux3SetupTests(unittest.TestCase):
    def test_components_only_omits_diffusion_model(self):
        plan = setup.download_plan(precision="bf16", components_only=True)
        self.assertEqual(len(plan), 2)
        self.assertFalse(any(entry["path"].startswith("diffusion_models/") for entry in plan))

    def test_components_only_succeeds_without_official_diffusion_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            with (
                patch.object(setup, "prepare_runtime"),
                patch.object(setup, "runtime_ready", return_value=True),
                patch.object(setup.core, "model_ready") as model_ready,
                patch.object(setup.core, "components_ready", return_value=True) as components_ready,
                patch.object(setup, "download_asset") as download,
            ):
                result = setup.run(components_only=True, root=root, report=lambda *_: None)
            self.assertTrue(result["ok"])
            self.assertTrue(result["components_ready"])
            model_ready.assert_not_called()
            self.assertIsNone(result["model_ready"])
            components_ready.assert_called_once_with(root, {"model": "distilled", "precision": "int8", "pup": False})
            self.assertEqual(download.call_count, 2)
            self.assertFalse(any("diffusion_models/" in call.args[1]["path"] for call in download.call_args_list))

    def test_full_setup_checks_components_separately_only_if_model_is_not_ready(self):
        request = {"model": "base", "precision": "bf16", "pup": True}
        for ready, components in ((True, True), (False, True), (False, False)):
            with (
                self.subTest(model_ready=ready, components_ready=components),
                tempfile.TemporaryDirectory() as temporary,
                patch.object(setup, "prepare_runtime"),
                patch.object(setup, "runtime_ready", return_value=True),
                patch.object(setup.core, "model_ready", return_value=ready) as model_ready,
                patch.object(setup.core, "components_ready", return_value=components) as components_ready,
                patch.object(setup, "download_asset"),
            ):
                root = Path(temporary).resolve()
                result = setup.run(root=root, model="base", precision="bf16", with_pup=True, report=lambda *_: None)
                model_ready.assert_called_once_with(root, request)
                if ready:
                    components_ready.assert_not_called()
                else:
                    components_ready.assert_called_once_with(root, request)
                self.assertIs(result["ok"], ready)
                self.assertIs(result["model_ready"], ready)
                self.assertIs(result["components_ready"], components)

    def test_cli_defaults_skip_pup_and_allow_explicit_opt_in(self):
        with patch.object(setup, "run", return_value={"ok": True}) as run, redirect_stdout(io.StringIO()):
            self.assertEqual(setup.main([]), 0)
            self.assertIs(run.call_args.kwargs["with_pup"], False)
            self.assertEqual(setup.main(["--without-pup"]), 0)
            self.assertIs(run.call_args.kwargs["with_pup"], False)
            self.assertEqual(setup.main(["--with-pup"]), 0)
            self.assertIs(run.call_args.kwargs["with_pup"], True)

    def test_download_plan_excludes_optional_pup_by_default(self):
        plan = setup.download_plan()
        self.assertEqual(len(plan), 3)
        self.assertFalse(any("upsampler" in entry["path"] or "system_prompts" in entry["path"] for entry in plan))

    def test_new_checkout_checks_out_pin_before_checking_dirty_worktree(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = Path(temporary) / "ComfyUI"
            calls = []

            def command(arguments, **kwargs):
                calls.append([str(part) for part in arguments])
                if "clone" in arguments:
                    (runtime / ".git").mkdir(parents=True)
                return ""

            setup.prepare_comfy_checkout(runtime, command, "git")
        self.assertTrue(any("checkout" in call and setup.core.COMFY_REVISION in call for call in calls))
        self.assertFalse(any("status" in call for call in calls))

    def test_existing_dirty_checkout_is_kept_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = Path(temporary) / "ComfyUI"
            (runtime / ".git").mkdir(parents=True)
            (runtime / ".git/index").write_bytes(b"index")
            command = Mock(return_value=" M main.py")
            with self.assertRaises(setup.Flux3SetupError):
                setup.prepare_comfy_checkout(runtime, command, "git")
            self.assertEqual(command.call_count, 1)
            self.assertIn("status", command.call_args.args[0])

    def test_model_plan_pins_every_download_and_pup_prompts(self):
        plan = setup.download_plan(model="distilled", precision="int8", with_pup=True)
        self.assertEqual(len(plan), 5)
        self.assertTrue(any(entry["path"] == "text_encoders/system_prompts.json" for entry in plan))
        for entry in plan:
            self.assertRegex(entry["revision"], r"^[0-9a-f]{40}$")
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(entry["size"], 0)
            self.assertNotIn("token", entry)

    def test_dry_run_does_not_touch_disk_or_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "models"
            with patch.object(setup, "prepare_runtime") as runtime, patch.object(setup, "download_asset") as download:
                result = setup.run(model="base", precision="bf16", with_pup=False, dry_run=True, root=root)
            self.assertTrue(result["dry_run"])
            self.assertEqual(len(result["assets"]), 3)
            self.assertFalse(root.exists())
            runtime.assert_not_called()
            download.assert_not_called()

    def test_runtime_only_never_reports_missing_models_as_ready(self):
        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch.object(setup, "prepare_runtime"),
                patch.object(setup, "runtime_ready", return_value=True),
                patch.object(setup.core, "model_ready") as model_ready,
                patch.object(setup.core, "components_ready") as components_ready,
                patch.object(setup, "download_asset") as download,
            ):
                result = setup.run(runtime_only=True, root=Path(temporary).resolve())
            self.assertTrue(result["ok"])
            self.assertTrue(result["runtime_ready"])
            model_ready.assert_not_called()
            components_ready.assert_not_called()
            self.assertIsNone(result["model_ready"])
            self.assertIsNone(result["components_ready"])
            download.assert_not_called()

    def test_verified_local_file_never_downloads_again(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "asset.bin").write_bytes(b"good")
            spec = {
                "repository": "test/model",
                "revision": "a" * 40,
                "filename": "asset.bin",
                "path": "asset.bin",
                "size": 4,
                "sha256": hashlib.sha256(b"good").hexdigest(),
            }
            with patch.object(setup, "_hub_download") as download:
                self.assertEqual(setup.download_asset(root, spec), root.resolve() / "asset.bin")
            download.assert_not_called()

    def test_hub_download_uses_pinned_revision_existing_auth_and_validates_before_publish(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "cached.bin"
            cache.write_bytes(b"good")
            spec = {
                "repository": "test/model",
                "revision": "a" * 40,
                "filename": "remote/asset.bin",
                "path": "dit/asset.bin",
                "size": 4,
                "sha256": hashlib.sha256(b"good").hexdigest(),
            }
            with patch.object(setup, "_hub_download", return_value=str(cache)) as download:
                target = setup.download_asset(root, spec)
            self.assertEqual(target.read_bytes(), b"good")
            self.assertEqual(download.call_args.kwargs["revision"], "a" * 40)
            self.assertIs(download.call_args.kwargs["token"], True)
            self.assertFalse(any("token" in str(path).lower() for path in root.rglob("*")))
            target.unlink()
            cache.write_bytes(b"evil")
            with (
                patch.object(setup, "_hub_download", return_value=str(cache)),
                self.assertRaises(setup.Flux3SetupError),
            ):
                setup.download_asset(root, spec)
            self.assertFalse(target.exists())

    def test_paths_cannot_escape_managed_root(self):
        spec = {
            "repository": "test/model",
            "revision": "a" * 40,
            "filename": "asset.bin",
            "path": "../escaped.bin",
            "size": 1,
            "sha256": "a" * 64,
        }
        with tempfile.TemporaryDirectory() as temporary, self.assertRaises(setup.Flux3SetupError):
            setup.download_asset(Path(temporary), spec)

    def test_auth_failure_is_actionable_and_never_includes_raw_exception(self):
        spec = setup.download_plan()[0]
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(
                setup, "_hub_download", side_effect=RuntimeError("Authorization: Bearer hf_private_token")
            ):
                with self.assertRaises(setup.Flux3SetupError) as caught:
                    setup.download_asset(Path(temporary), spec)
            self.assertNotIn("hf_private_token", str(caught.exception))
            self.assertIn("Hugging Face", str(caught.exception))

    def test_failed_runtime_command_is_redacted_and_does_not_use_shell(self):
        result = Mock(returncode=1, stdout="Authorization: Bearer hf_private_token", stderr="token=abc123")
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "setup.log"
            with patch.object(setup.subprocess, "run", return_value=result) as run:
                with self.assertRaises(setup.Flux3SetupError):
                    setup.runtime_command(["python", "--version"], Path(temporary), {}, log)
            self.assertNotIn("hf_private_token", log.read_text(encoding="utf-8"))
            self.assertFalse(run.call_args.kwargs.get("shell", False))


if __name__ == "__main__":
    unittest.main()
