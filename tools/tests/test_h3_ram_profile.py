"""RAM profile flags stay bounded and cannot silently select another profile."""

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from modules_forge import minimax_h3_bridge as bridge


class H3RamProfileTests(unittest.TestCase):
    def test_low_commit_only_turns_off_pinning(self):
        fast = bridge._runtime_command(Path("python"), 8192, "fast")[1:]
        balanced = bridge._runtime_command(Path("python"), 8192, "low_commit")[1:]
        self.assertEqual(bridge.runtime_profile_from_args(balanced, 8192), "low_commit")
        self.assertEqual([arg for arg in balanced if arg != "--disable-pinned-memory"], fast)
        self.assertEqual(balanced[balanced.index("--async-offload") + 1], "2")
        for invalid in ("--disable-pinned-memory", "--disable-async-offload", "--cache-none", "--cache-classic"):
            with self.subTest(flag=invalid):
                self.assertIsNone(bridge.runtime_profile_from_args([*balanced, invalid], 8192))

    def test_commit_probe_handles_page_units_failure_and_non_windows(self):
        def read_info(pointer, _size):
            info = pointer._obj
            info.PageSize = 4096
            info.CommitLimit = 10 * 2**18
            info.CommitTotal = 9 * 2**18 + 2**17
            return 1

        probe = Mock(side_effect=read_info)
        windll = SimpleNamespace(psapi=SimpleNamespace(GetPerformanceInfo=probe))
        with patch.object(bridge, "os", SimpleNamespace(name="nt")), patch.object(bridge.ctypes, "windll", windll, create=True):
            self.assertEqual(bridge._local_commit_free_gib(), 0.5)
            probe.side_effect = [0, OSError("not available")]
            self.assertIsNone(bridge._local_commit_free_gib())
            self.assertIsNone(bridge._local_commit_free_gib())
            bridge.os.name = "posix"
            self.assertIsNone(bridge._local_commit_free_gib())
            self.assertEqual(probe.call_count, 3)

    def test_commit_budget_is_separate_from_free_physical_ram_and_model_specific(self):
        request = bridge.H3Request(mode="text", prompt="wind")
        physical = bridge._estimated_required_free_gib(request, "fast", for_commit=False)
        fast = bridge._estimated_required_free_gib(request, "fast", ram_total_gib=64)
        balanced = bridge._estimated_required_free_gib(request, "low_commit", ram_total_gib=64)
        self.assertAlmostEqual(physical, 4 + 864 * 480 * 73 * 12 / 1024**3)
        self.assertAlmostEqual(fast - balanced, 25.6)
        self.assertAlmostEqual(balanced - physical, 16_475_469_894 / 1024**3)
        official = replace(request, acceleration=bridge.H3Acceleration(model_variant="official_int8"))
        self.assertAlmostEqual(bridge._estimated_required_free_gib(official, "low_commit") - physical, 20_970_379_616 / 1024**3)
        files = dict.fromkeys(bridge.MODEL_FILES, True)
        ready = bridge.RuntimeReadiness(
            Path("."), bridge.H3_SERVER_URL, connected=True, h3_core_optimized=True, ck_attention_available=True,
            model_files=files, server_model_files=files, ram_total_gib=64, ram_free_gib=7, commit_free_gib=30,
        )
        with self.assertRaisesRegex(bridge.H3BridgeError, "OS commit余力"):
            bridge._validate_request_runtime_constraints(request, ready, "fast")
        bridge._validate_request_runtime_constraints(request, ready, "low_commit")
        bridge._validate_request_runtime_constraints(request, replace(ready, commit_free_gib=None), "fast")
        for profile in ("fast", "low_commit", "low_ram"):
            with self.subTest(profile=profile), self.assertRaisesRegex(bridge.H3BridgeError, "OS commit余力"):
                bridge._validate_request_runtime_constraints(request, replace(ready, commit_free_gib=0.092), profile)

    def test_auto_selects_on_commit_budget_boundary_and_respects_explicit_profiles(self):
        request = bridge.H3Request(mode="text", prompt="wind")
        budget = bridge._estimated_required_free_gib(request, "fast", ram_total_gib=64)
        with (
            patch.object(bridge, "_READINESS_CACHE", None),
            patch.object(bridge, "_local_commit_free_gib", side_effect=[budget, budget - 0.01, None]) as commit,
            patch("psutil.virtual_memory", return_value=SimpleNamespace(total=64 * 1024**3)),
        ):
            self.assertEqual(bridge.select_runtime_profile(request, Path(".")), "fast")
            self.assertEqual(bridge.select_runtime_profile(request, Path(".")), "low_commit")
            self.assertEqual(bridge.select_runtime_profile(request, Path(".")), "fast")
            for profile in bridge.RUNTIME_PROFILES:
                self.assertEqual(bridge.select_runtime_profile(request, Path("."), profile), profile)
            self.assertEqual(commit.call_count, 3)
            with self.assertRaisesRegex(bridge.H3BridgeError, "未対応"):
                bridge.select_runtime_profile(request, Path("."), "unknown")

    def test_ram_profile_requires_encoder_release(self):
        request = bridge.H3Request(mode="text", prompt="test")
        with self.assertRaisesRegex(bridge.H3BridgeError, "CLIP"):
            bridge._validate_request_runtime_constraints(
                request, SimpleNamespace(acceleration=request.acceleration), bridge.RUNTIME_PROFILE_RAM
            )

    def test_profile_roundtrip_and_other_flags_remain_rejected(self):
        command = bridge._runtime_command(Path("python"), 8192, bridge.RUNTIME_PROFILE_RAM)
        self.assertEqual(bridge.runtime_profile_from_args(command[1:], 8192), bridge.RUNTIME_PROFILE_RAM)
        self.assertIsNone(bridge.runtime_profile_from_args(command[1:] + ["--cpu"], 8192))
        fast = bridge._runtime_command(Path("python"), 8192, bridge.RUNTIME_PROFILE_FAST)
        self.assertIsNone(bridge.runtime_profile_from_args(fast[1:] + ["--disable-dynamic-vram"], 8192))
        self.assertIsNone(bridge.runtime_profile_from_args(fast[1:] + ["--cache-classic"], 8192))

    def test_low_memory_is_rejected_before_launch(self):
        with patch("psutil.virtual_memory", return_value=SimpleNamespace(total=32 * 1024**3)):
            with self.assertRaisesRegex(bridge.H3BridgeError, "64GB"):
                bridge.start_runtime(
                    Path("unused"), "http://127.0.0.1:8192", Path("unused"), runtime_profile=bridge.RUNTIME_PROFILE_RAM
                )
