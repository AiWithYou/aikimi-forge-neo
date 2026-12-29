from __future__ import annotations

import hashlib
import io
import os
import tempfile
import threading
import unittest
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tools import aikimi_setup
from tools.aikimi_setup import (
    ArtifactSpec,
    DiskSpaceError,
    DownloadError,
    GeneratedArtifactSpec,
    Installer,
    IntegrityError,
    ManifestError,
    ProfileSpec,
    SetupError,
)

FIXTURE_BYTES = (b"Aikimi Neo installer fixture\n" * 257) + b"complete"
FIXTURE_SHA256 = hashlib.sha256(FIXTURE_BYTES).hexdigest()


class FixtureHandler(BaseHTTPRequestHandler):
    payload = FIXTURE_BYTES
    ignore_range = False
    wrong_content_range = False
    truncate_once = False
    ranges: list[str | None] = []

    def do_GET(self) -> None:
        range_header = self.headers.get("Range")
        type(self).ranges.append(range_header)
        if range_header and not type(self).ignore_range:
            offset = int(range_header.removeprefix("bytes=").removesuffix("-"))
            body = type(self).payload[offset:]
            self.send_response(206)
            start = offset + 1 if type(self).wrong_content_range else offset
            self.send_header(
                "Content-Range",
                f"bytes {start}-{len(type(self).payload) - 1}/{len(type(self).payload)}",
            )
        else:
            body = type(self).payload
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if type(self).truncate_once and len(type(self).ranges) == 1:
            self.wfile.write(body[: len(body) // 2])
            self.close_connection = True
            return
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


@contextmanager
def fixture_server(
    *,
    ignore_range: bool = False,
    wrong_content_range: bool = False,
    truncate_once: bool = False,
):
    handler = type("ConfiguredFixtureHandler", (FixtureHandler,), {})
    handler.ignore_range = ignore_range
    handler.wrong_content_range = wrong_content_range
    handler.truncate_once = truncate_once
    handler.ranges = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def fixture_profile(url: str, *, sha256: str = FIXTURE_SHA256) -> ProfileSpec:
    artifact = ArtifactSpec(
        artifact_id="fixture",
        relative_path="models/fixture/model.bin",
        url=url,
        size=len(FIXTURE_BYTES),
        sha256=sha256,
        license_url=url.replace("artifact.bin", "LICENSE"),
    )
    return ProfileSpec(
        name="fixture",
        description="tiny local fixture",
        artifacts=(artifact,),
        licenses=(artifact.license_url,),
        legacy_peak_bytes=len(FIXTURE_BYTES),
    )


def ample_disk(_path: Path) -> SimpleNamespace:
    return SimpleNamespace(free=1024**3)


class AikimiSetupTests(unittest.TestCase):
    def test_status_reports_h3_image_profiles_independently(self):
        import json
        from contextlib import redirect_stdout

        from tools.aikimi_setup import main

        output = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as folder,
            redirect_stdout(output),
            mock.patch("modules.aikimi_capabilities.h3_image_files", return_value=(False, True, False)),
        ):
            self.assertEqual(main(["status", "--json"], repository_root=Path(folder)), 0)
        states = {item["model"]: item["available"] for item in json.loads(output.getvalue())["profiles"]}
        self.assertTrue(states["h3-image"])
        self.assertFalse(states["p-h3"])

    def make_installer(
        self,
        root: Path,
        profile: ProfileSpec,
        *,
        disk_usage=ample_disk,
    ) -> Installer:
        return Installer(
            root,
            {profile.name: profile},
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            allow_test_http=True,
            disk_usage=disk_usage,
        )

    def test_manifest_rejects_parent_traversal(self) -> None:
        with fixture_server() as (server, _handler), self.subTest("traversal"):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            unsafe = ArtifactSpec(
                "unsafe",
                "models/../outside.bin",
                url,
                len(FIXTURE_BYTES),
                FIXTURE_SHA256,
                f"http://127.0.0.1:{server.server_port}/LICENSE",
            )
            profile = ProfileSpec("unsafe", "unsafe", (unsafe,), (unsafe.license_url,), len(FIXTURE_BYTES))
            with self.assertRaises(ManifestError):
                Installer(Path.cwd(), {"unsafe": profile}, allow_test_http=True)

    def test_manifest_rejects_query_tokens_without_echoing_them(self) -> None:
        sentinel = "super-secret-token"
        artifact = ArtifactSpec(
            "unsafe-url",
            "models/model.bin",
            f"http://127.0.0.1/artifact.bin?token={sentinel}",
            len(FIXTURE_BYTES),
            FIXTURE_SHA256,
            "http://127.0.0.1/LICENSE",
        )
        profile = ProfileSpec(
            "unsafe-url",
            "unsafe-url",
            (artifact,),
            (artifact.license_url,),
            len(FIXTURE_BYTES),
        )
        with self.assertRaises(ManifestError) as raised:
            Installer(Path.cwd(), {profile.name: profile}, allow_test_http=True)
        self.assertNotIn(sentinel, str(raised.exception))

    def test_install_downloads_to_partial_then_atomically_finalizes(self) -> None:
        with fixture_server() as (server, handler), self.subTest("fresh"):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                installer = self.make_installer(root, fixture_profile(url))
                result = installer.install("fixture", dry_run=False, keep_source=False)
                target = root / "models/fixture/model.bin"
                self.assertTrue(result["ok"])
                self.assertEqual(FIXTURE_BYTES, target.read_bytes())
                self.assertFalse(Path(f"{target}.part").exists())
                self.assertEqual([None], handler.ranges)

    def test_resume_requires_and_uses_the_expected_content_range(self) -> None:
        with fixture_server() as (server, handler), self.subTest("resume"):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                partial = root / "models/fixture/model.bin.part"
                partial.parent.mkdir(parents=True)
                partial.write_bytes(FIXTURE_BYTES[:31])
                installer = self.make_installer(root, fixture_profile(url))
                installer.install("fixture", dry_run=False, keep_source=False)
                self.assertEqual(["bytes=31-"], handler.ranges)
                self.assertEqual(FIXTURE_BYTES, (root / "models/fixture/model.bin").read_bytes())

    def test_server_ignoring_range_restarts_instead_of_appending(self) -> None:
        with fixture_server(ignore_range=True) as (server, handler), self.subTest("ignored-range"):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                partial = root / "models/fixture/model.bin.part"
                partial.parent.mkdir(parents=True)
                partial.write_bytes(FIXTURE_BYTES[:17])
                installer = self.make_installer(root, fixture_profile(url))
                installer.install("fixture", dry_run=False, keep_source=False)
                self.assertEqual(["bytes=17-"], handler.ranges)
                self.assertEqual(FIXTURE_BYTES, (root / "models/fixture/model.bin").read_bytes())

    def test_interrupted_response_is_resumed_on_the_next_attempt(self) -> None:
        with fixture_server(truncate_once=True) as (server, handler):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                installer = self.make_installer(root, fixture_profile(url))
                installer.install("fixture", dry_run=False, keep_source=False)
                self.assertEqual(2, len(handler.ranges))
                self.assertIsNone(handler.ranges[0])
                self.assertRegex(handler.ranges[1] or "", r"^bytes=\d+-$")
                self.assertEqual(FIXTURE_BYTES, (root / "models/fixture/model.bin").read_bytes())

    def test_wrong_content_range_is_rejected(self) -> None:
        with fixture_server(wrong_content_range=True) as (server, _handler):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                partial = root / "models/fixture/model.bin.part"
                partial.parent.mkdir(parents=True)
                partial.write_bytes(FIXTURE_BYTES[:9])
                installer = self.make_installer(root, fixture_profile(url))
                with self.assertRaises(DownloadError):
                    installer.install("fixture", dry_run=False, keep_source=False)
                self.assertFalse((root / "models/fixture/model.bin").exists())
                self.assertEqual(FIXTURE_BYTES[:9], partial.read_bytes())

    def test_hash_mismatch_never_creates_the_final_file(self) -> None:
        with fixture_server() as (server, _handler):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                profile = fixture_profile(url, sha256="0" * 64)
                installer = self.make_installer(root, profile)
                with self.assertRaises(IntegrityError):
                    installer.install("fixture", dry_run=False, keep_source=False)
                target = root / "models/fixture/model.bin"
                self.assertFalse(target.exists())
                self.assertEqual(FIXTURE_BYTES, Path(f"{target}.part").read_bytes())

    def test_disk_preflight_stops_before_network_or_writes(self) -> None:
        with fixture_server() as (server, handler):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                installer = self.make_installer(
                    root,
                    fixture_profile(url),
                    disk_usage=lambda _path: SimpleNamespace(free=1),
                )
                with self.assertRaises(DiskSpaceError):
                    installer.install("fixture", dry_run=False, keep_source=False)
                self.assertEqual([], handler.ranges)
                self.assertFalse((root / "models").exists())

    def test_concurrent_install_is_rejected_by_the_repository_lock(self) -> None:
        with fixture_server() as (server, handler):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                first = self.make_installer(root, fixture_profile(url))
                second = self.make_installer(root, fixture_profile(url))
                with (
                    first._mutation_lock(),
                    self.assertRaisesRegex(  # noqa: SLF001
                        SetupError, "already running"
                    ),
                ):
                    second.install("fixture", dry_run=False, keep_source=False)
                self.assertEqual([], handler.ranges)

    def test_dry_run_does_not_write_or_contact_the_server(self) -> None:
        with fixture_server() as (server, handler):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                installer = self.make_installer(root, fixture_profile(url))
                report = installer.install("fixture", dry_run=True, keep_source=False)
                self.assertTrue(report["dry_run"])
                self.assertEqual([], handler.ranges)
                self.assertFalse((root / "models").exists())

    def test_dry_run_does_not_hash_an_existing_large_file(self) -> None:
        with fixture_server() as (server, handler):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                target = root / "models/fixture/model.bin"
                target.parent.mkdir(parents=True)
                target.write_bytes(FIXTURE_BYTES)
                installer = self.make_installer(root, fixture_profile(url))
                with mock.patch(
                    "tools.aikimi_setup._sha256",
                    side_effect=AssertionError("dry-run must not hash"),
                ):
                    report = installer.install("fixture", dry_run=True, keep_source=False)
                self.assertEqual([], report["planned_paths"])
                self.assertEqual([], handler.ranges)

    def test_repair_quarantines_an_invalid_final_and_reinstalls(self) -> None:
        with fixture_server() as (server, _handler):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                target = root / "models/fixture/model.bin"
                target.parent.mkdir(parents=True)
                target.write_bytes(b"corrupt")
                installer = self.make_installer(root, fixture_profile(url))
                result = installer.repair("fixture", dry_run=False, keep_source=False)
                self.assertTrue(result["ok"])
                self.assertEqual(FIXTURE_BYTES, target.read_bytes())
                quarantined = list((root / "tmp/aikimi-setup/quarantine/fixture").glob("*-model.bin"))
                self.assertEqual(1, len(quarantined))
                self.assertEqual(b"corrupt", quarantined[0].read_bytes())

    def test_repair_quarantines_an_incomplete_partial_before_retry(self) -> None:
        with fixture_server() as (server, handler):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                partial = root / "models/fixture/model.bin.part"
                partial.parent.mkdir(parents=True)
                partial.write_bytes(FIXTURE_BYTES[:19])
                installer = self.make_installer(root, fixture_profile(url))
                installer.repair("fixture", dry_run=False, keep_source=False)
                self.assertEqual([None], handler.ranges)
                self.assertEqual(FIXTURE_BYTES, (root / "models/fixture/model.bin").read_bytes())
                quarantined = list((root / "tmp/aikimi-setup/quarantine/fixture").glob("*-model.bin.part"))
                self.assertEqual(1, len(quarantined))
                self.assertEqual(FIXTURE_BYTES[:19], quarantined[0].read_bytes())

    def test_verify_reports_ready_after_install(self) -> None:
        with fixture_server() as (server, _handler):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                installer = self.make_installer(root, fixture_profile(url))
                self.assertFalse(installer.verify(["fixture"])["ok"])
                installer.install("fixture", dry_run=False, keep_source=False)
                report = installer.verify(["fixture"])
                self.assertTrue(report["ok"])
                self.assertEqual("ready", report["profiles"][0]["artifacts"][0]["state"])

    def test_repair_quarantines_orphaned_conversion_checksums_before_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generated = GeneratedArtifactSpec(
                "models/fixture/int8.safetensors", 1, (), (), "models/fixture/int8.sha256"
            )
            profile = ProfileSpec("fixture", "generated fixture", (), (), 1, generated=generated)
            sidecar = root / generated.sidecar_relative_path
            sidecar.parent.mkdir(parents=True)
            sidecar.write_text("stale checksum", encoding="ascii")
            partial = Path(f"{sidecar}.part")
            partial.write_text("interrupted checksum", encoding="ascii")
            installer = self.make_installer(root, profile)

            def retry(*_args, **_kwargs):
                self.assertFalse(sidecar.exists())
                self.assertFalse(partial.exists())
                return {"ok": True}

            with mock.patch.object(installer, "install", side_effect=retry):
                result = installer.repair("fixture", dry_run=False, keep_source=False)

            self.assertEqual(len(result["quarantined"]), 2)
            self.assertEqual(
                {(root / path).read_text(encoding="ascii") for path in result["quarantined"]},
                {"stale checksum", "interrupted checksum"},
            )

    def test_existing_symlink_escape_is_rejected(self) -> None:
        with fixture_server() as (server, _handler):
            url = f"http://127.0.0.1:{server.server_port}/artifact.bin"
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / "root"
                outside = Path(directory) / "outside"
                root.mkdir()
                outside.mkdir()
                try:
                    (root / "models").symlink_to(outside, target_is_directory=True)
                except OSError as error:
                    self.skipTest(f"directory symlink is unavailable: {error}")
                installer = self.make_installer(root, fixture_profile(url))
                with self.assertRaisesRegex(SetupError, "escapes the repository root"):
                    installer.install("fixture", dry_run=False, keep_source=False)


class RepairVerificationTests(unittest.TestCase):
    """Only the install inside one repair may reuse its successful checks."""

    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        profile = fixture_profile("https://example.com/artifact.bin")
        self.model = root / profile.artifacts[0].relative_path
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(FIXTURE_BYTES)

        header = b'{"weight": {}}'
        data = len(header).to_bytes(8, "little") + header + FIXTURE_BYTES
        generated = GeneratedArtifactSpec(
            "models/fixture/int8.safetensors", len(data), ("weight",), (), "models/fixture/int8.sha256"
        )
        self.converted = root / generated.relative_path
        self.converted.write_bytes(data)
        self.sidecar = root / generated.sidecar_relative_path
        self.sidecar.write_text(f"{hashlib.sha256(data).hexdigest()}  {self.converted.name}\n", encoding="ascii")
        self.profile = replace(profile, generated=generated)
        self.installer = Installer(root, {"fixture": self.profile}, stdout=io.StringIO(), disk_usage=ample_disk)
        self.sha256 = self.enterContext(mock.patch.object(aikimi_setup, "_sha256", wraps=aikimi_setup._sha256))

    def repair(self):
        return self.installer.repair("fixture", dry_run=False, keep_source=False)

    def test_repair_hashes_each_ready_file_once_per_operation(self) -> None:
        for _ in range(2):
            self.sha256.reset_mock()
            report = self.repair()
            self.assertEqual(report["install"]["skipped"], [self.profile.artifacts[0].relative_path])
            self.assertEqual(report["install"]["installed"], [])
            self.assertEqual(self.sha256.call_args_list, [mock.call(self.model), mock.call(self.converted)])

        self.sha256.reset_mock()
        self.assertTrue(self.installer.verify(["fixture"])["ok"])
        self.installer.install("fixture", dry_run=False, keep_source=False)
        self.assertEqual(
            self.sha256.call_args_list,
            [mock.call(self.model), mock.call(self.converted), mock.call(self.converted), mock.call(self.model)],
        )

    def test_repair_hashes_only_the_new_download_after_quarantine(self) -> None:
        with fixture_server() as (server, handler):
            bad = replace(
                self.profile.artifacts[0],
                artifact_id="broken",
                relative_path="models/fixture/broken.bin",
                url=f"http://127.0.0.1:{server.server_port}/artifact.bin",
            )
            target = self.installer.root / bad.relative_path
            target.write_bytes(b"broken")
            profile = replace(self.profile, artifacts=(*self.profile.artifacts, bad))
            self.installer = Installer(
                self.installer.root,
                {"fixture": profile},
                stdout=io.StringIO(),
                disk_usage=ample_disk,
                allow_test_http=True,
            )
            report = self.repair()
            self.assertEqual(handler.ranges, [None])
            self.assertEqual(report["install"]["installed"], [bad.relative_path])
            self.assertEqual((self.installer.root / report["quarantined"][0]).read_bytes(), b"broken")
            self.assertEqual(
                self.sha256.call_args_list,
                [mock.call(self.model), mock.call(self.converted), mock.call(Path(f"{target}.part"))],
            )

    def test_dry_run_keeps_the_existing_verification_and_planning_steps(self) -> None:
        with mock.patch.object(aikimi_setup, "_file_identity", side_effect=AssertionError("unexpected cache lookup")):
            report = self.installer.repair("fixture", dry_run=True, keep_source=False)
        self.assertEqual(report["install_plan"]["planned_paths"], [])
        self.assertEqual(self.sha256.call_args_list, [mock.call(self.model), mock.call(self.converted)])

    def test_repair_rechecks_files_that_changed_during_verification(self) -> None:
        def identity(path):
            changed = int(mock.call(path) in self.sha256.call_args_list)
            return (1, 2, changed, 3, 4)

        with mock.patch.object(aikimi_setup, "_file_identity", side_effect=identity):
            self.repair()
        self.assertEqual(self.sha256.call_args_list.count(mock.call(self.model)), 2)
        self.assertEqual(self.sha256.call_args_list.count(mock.call(self.converted)), 2)

    def test_repair_rechecks_when_identity_is_unavailable(self) -> None:
        for result in (
            {"return_value": None},
            {"return_value": (1, 2, None, 3, 4)},
            {"return_value": (1, 2, 3, None, 4)},
            {"side_effect": OSError},
        ):
            with self.subTest(result=result), mock.patch.object(aikimi_setup, "_file_identity", **result):
                self.sha256.reset_mock()
                self.repair()
                self.assertEqual(self.sha256.call_args_list.count(mock.call(self.model)), 2)
                self.assertEqual(self.sha256.call_args_list.count(mock.call(self.converted)), 2)

    @unittest.skipUnless(os.name == "nt", "requires the Windows file-information API")
    def test_windows_change_time_failure_never_uses_creation_time(self) -> None:
        import ctypes

        with mock.patch.object(ctypes.windll.kernel32, "GetFileInformationByHandleEx", return_value=0):
            self.assertIsNone(aikimi_setup._file_identity(self.model)[2])

    def repair_with_change(self, change) -> None:
        install = self.installer.install

        def retry(*args, **kwargs):
            change()
            return install(*args, **kwargs)

        with mock.patch.object(self.installer, "install", side_effect=retry):
            self.repair()

    def test_repair_rejects_same_size_rewrites_with_restored_mtime(self) -> None:
        def rewrite(path):
            info = path.stat()
            with path.open("r+b") as stream:
                stream.seek(-1, os.SEEK_END)
                stream.write(b"!")
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))

        for path in (self.model, self.converted):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                with self.assertRaises(IntegrityError):
                    self.repair_with_change(lambda path=path: rewrite(path))
                path.write_bytes(original)

    def test_repair_rechecks_replaced_sidecar_with_identical_text(self) -> None:
        replacement = self.sidecar.with_suffix(".new")
        replacement.write_bytes(self.sidecar.read_bytes())
        self.repair_with_change(lambda: replacement.replace(self.sidecar))
        self.assertEqual(self.sha256.call_args_list.count(mock.call(self.model)), 1)
        self.assertEqual(self.sha256.call_args_list.count(mock.call(self.converted)), 2)

    def test_repair_checks_sidecar_digest_even_if_identity_matches(self) -> None:
        def change_digest():
            self.sidecar.write_text(f"{'0' * 64}  {self.converted.name}\n", encoding="ascii")

        with (
            mock.patch.object(aikimi_setup, "_file_identity", return_value=(1, 2, 3, 4, 5)),
            self.assertRaises(IntegrityError),
        ):
            self.repair_with_change(change_digest)

    def test_repair_requires_the_full_spec_to_match(self) -> None:
        artifact = replace(self.profile.artifacts[0], header_markers=("other",))
        generated = replace(self.profile.generated, header_markers=("other",))
        for profile in (replace(self.profile, artifacts=(artifact,)), replace(self.profile, generated=generated)):
            with self.subTest(profile=profile), self.assertRaises(IntegrityError):
                self.repair_with_change(lambda profile=profile: self.installer.profiles.update(fixture=profile))
            self.installer.profiles["fixture"] = self.profile

    def test_repair_rejects_symlinks_to_verified_files(self) -> None:
        for path in (self.model, self.converted, self.sidecar):
            with self.subTest(path=path.name):
                original = path.with_suffix(".original")

                def link(path=path, original=original):
                    path.rename(original)
                    try:
                        path.symlink_to(original)
                    except OSError as error:
                        self.skipTest(f"file symlinks unavailable: {error}")

                with self.assertRaises(IntegrityError):
                    self.repair_with_change(link)
                path.unlink()
                original.rename(path)


if __name__ == "__main__":
    unittest.main()
