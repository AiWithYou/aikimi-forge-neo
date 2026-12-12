import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from modules import launch_utils


@unittest.skipUnless(os.name == "nt", "Windows batch launcher")
class WindowsLauncherTests(unittest.TestCase):
    def run_launcher(self, *, existing=True, skip="", directory="test venv", python_exit=0):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shutil.copyfile(Path(launch_utils.script_path) / "webui.bat", root / "webui.bat")
            # Record probes and reject any attempt to use the system-wide uv.
            (root / "uv.cmd").write_text("@echo uv>>commands.txt\n@exit /b 1\n", encoding="ascii")
            (root / "python.cmd").write_text(f"@echo %MODE% %*>>commands.txt\n@exit /b {python_exit}\n", encoding="ascii")
            env = dict(os.environ, PYTHON="call python.cmd", MODE="system", SKIP_VENV=skip, VENV_DIR=directory)
            if existing:
                scripts = root / (directory or "venv") / "Scripts"
                scripts.mkdir(parents=True)
                (scripts / "Python.exe").touch()
                (scripts / "activate.bat").write_text('@set "PYTHON=call python.cmd"\n@set MODE=venv\n', encoding="ascii")
            elif not python_exit:
                env.update(PYTHON=f'"{sys.executable}"', PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
                (root / "launch.py").write_text(
                    'import sys, pathlib\n'
                    'assert pathlib.Path("test venv").samefile(sys.prefix), sys.prefix\n'
                    'pathlib.Path("commands.txt").write_text("venv " + " ".join(sys.argv))\n',
                    encoding="ascii",
                )
            result = subprocess.run(  # noqa: S603 - Run the checked-in batch file in an isolated directory.
                [os.environ["COMSPEC"], "/d", "/c", "webui.bat --exit"],
                cwd=root,
                env=env,
                input=b"\n",
                capture_output=True,
                timeout=5 if python_exit else 90,
                check=False,
            )
            self.assertEqual(result.returncode, python_exit, result.stdout + result.stderr)
            self.assertFalse((root / "tmp/stdout.txt").exists())
            self.assertFalse((root / "tmp/stderr.txt").exists())
            return (root / "commands.txt").read_text("ascii").splitlines()

    def test_existing_venv_needs_no_system_python_or_uv_probe(self):
        self.assertEqual(self.run_launcher(), ["venv launch.py --exit"])
        self.assertEqual(self.run_launcher(directory=""), ["venv launch.py --exit"])

    def test_first_launch_creates_a_venv_in_the_selected_directory(self):
        self.assertEqual(self.run_launcher(existing=False), ["venv launch.py --exit"])

    def test_silent_venv_failure_stops_before_launch(self):
        self.assertEqual(self.run_launcher(existing=False, python_exit=7), ['system -m venv "test venv"'])

    def test_application_exit_code_survives_the_pause(self):
        self.assertEqual(self.run_launcher(python_exit=9), ["venv launch.py --exit"])

    def test_skip_modes_use_the_selected_python(self):
        self.assertEqual(self.run_launcher(skip="1"), ["system launch.py --exit"])
        self.assertEqual(self.run_launcher(directory="-"), ["system launch.py --exit"])


class RequirementsMetTests(unittest.TestCase):
    def test_builtin_installers_do_not_request_unused_packages(self):
        root = Path(launch_utils.script_path)
        files = (root / "requirements.txt", root / "extensions-builtin/forge_legacy_preprocessors/requirements.txt")
        for path in files:
            with self.subTest(file=path.name):
                self.assertNotRegex(path.read_text("utf8"), r"(?im)^\s*(inflection|svglib|joblib)\b")

    def test_anima_needs_no_separate_installer_process(self):
        with patch.object(launch_utils, "run") as run:
            launch_utils.run_extension_installer(Path(launch_utils.script_path) / "extensions-builtin/anima-3-8b")
        run.assert_not_called()

    def _check(self, content, installed):
        with tempfile.TemporaryDirectory() as temp_dir:
            requirements = Path(temp_dir) / "requirements.txt"
            requirements.write_text(content, encoding="utf-8")

            def installed_version(name):
                if name not in installed:
                    from importlib.metadata import PackageNotFoundError

                    raise PackageNotFoundError(name)
                return installed[name]

            with patch("importlib.metadata.version", side_effect=installed_version):
                return launch_utils.requirements_met(requirements)

    def test_exact_pin_must_match_instead_of_accepting_a_newer_version(self):
        self.assertTrue(self._check("gradio==6.17.3\n", {"gradio": "6.17.3"}))
        self.assertFalse(self._check("gradio==6.17.3\n", {"gradio": "6.18.0"}))

    def test_specifiers_markers_and_bare_requirements_are_evaluated(self):
        requirements = """
        package-a>=2.0 # supported range
        ignored-package==1; python_version < "1.0"
        torch
        """
        self.assertTrue(self._check(requirements, {"package-a": "2.5", "torch": "2.11.0+cu130"}))
        self.assertFalse(self._check(requirements, {"package-a": "2.5"}))

    def test_invalid_requirement_fails_closed(self):
        self.assertFalse(self._check("not a valid requirement !!!\n", {}))

    def test_vendored_accelerate_requires_the_patched_build(self):
        self.assertTrue(self._check("./vendor/accelerate\n", {"accelerate": "1.15.0+aikimi.1"}))
        self.assertFalse(self._check("./vendor/accelerate\n", {"accelerate": "1.15.0"}))

    def test_gradio_requires_the_pillow_compatible_distribution(self):
        self.assertTrue(self._check("./vendor/gradio\n", {"gradio": "6.17.3+aikimi.2"}))
        self.assertFalse(self._check("./vendor/gradio\n", {"gradio": "6.17.3+aikimi.1"}))
        self.assertFalse(self._check("./vendor/gradio\n", {"gradio": "6.17.3"}))

    def test_only_previous_managed_cuda_wheels_are_automatically_upgraded(self):
        with patch.dict(os.environ, {}, clear=True):
            for version, expected in (
                ("2.11.0+cu130", True),
                ("2.12.0+cu130", True),
                ("2.13.0+cu130", False),
                ("2.11.0+cpu", False),
                ("2.11.0+rocm7.0", False),
            ):
                with patch("importlib.metadata.version", return_value=version):
                    self.assertEqual(launch_utils._managed_torch_needs_upgrade(), expected)
            with patch("importlib.metadata.version", return_value="2.11.0+cu130"):
                for override in ("TORCH_COMMAND", "TORCH_INDEX_URL"):
                    with patch.dict(os.environ, {override: "custom"}):
                        self.assertFalse(launch_utils._managed_torch_needs_upgrade())


class SafeSubprocessRunnerTests(unittest.TestCase):
    def test_run_uses_argument_list_without_a_shell_and_fixed_cwd(self):
        completed = SimpleNamespace(returncode=0, stdout="ok", stderr="")
        runner = MagicMock(return_value=completed)

        with patch.object(launch_utils.subprocess, "run", runner):
            result = launch_utils.run(
                [launch_utils.python, "-c", "print('safe')"],
                live=False,
            )

        self.assertEqual(result, "ok")
        call = runner.call_args.kwargs
        self.assertIs(call["shell"], False)
        self.assertEqual(call["cwd"], launch_utils.script_path)
        self.assertIsInstance(call["args"], list)

    def test_shell_metacharacters_remain_plain_arguments(self):
        tokens = launch_utils._split_command("install package;echo-not-executed")
        self.assertIn("package;echo-not-executed", tokens)


class PrepareEnvironmentTests(unittest.TestCase):
    @staticmethod
    def _args(**overrides):
        values = {
            "cpu": False,
            "directml": None,
            "skip_prepare_environment": False,
            "skip_python_version_check": True,
            "reinstall_torch": False,
            "skip_torch_cuda_test": True,
            "xformers": False,
            "reinstall_xformers": False,
            "sage": False,
            "flash": False,
            "bnb": False,
            "ngrok": None,
            "onnxruntime_gpu": False,
            "skip_install": True,
            "update_all_extensions": False,
            "ui_settings_file": "config.json",
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_default_packaging_and_bnb_packages_are_preserved(self):
        installed = []

        def is_installed(package):
            return package not in {"packaging", "bitsandbytes"}

        with (
            patch.object(launch_utils, "args", self._args(bnb=True)),
            patch.object(launch_utils, "is_installed", side_effect=is_installed),
            patch.object(launch_utils, "requirements_met", return_value=True),
            patch.object(launch_utils, "_torch_version", return_value=("2.11.0", "cu130")),
            patch.object(launch_utils, "run_pip", side_effect=lambda command, _label: installed.append(command)),
            patch.object(launch_utils, "git_tag", return_value="test"),
            patch.object(launch_utils.os.path, "isfile", return_value=True),
            patch.object(launch_utils.os, "remove", side_effect=OSError),
            patch.object(launch_utils.startup_timer, "record"),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("PACKAGING_PACKAGE", None)
            os.environ.pop("BNB_PACKAGE", None)
            launch_utils.prepare_environment()

        self.assertIn("install packaging==26.2", installed)
        self.assertIn("install bitsandbytes==0.49.2", installed)

    def test_normal_launch_defers_the_gpu_probe_until_device_configuration(self):
        with (
            patch.object(launch_utils, "args", self._args(skip_torch_cuda_test=False)),
            patch.object(launch_utils, "is_installed", return_value=True),
            patch.object(launch_utils, "requirements_met", return_value=True) as check_requirements,
            patch.object(launch_utils, "_torch_version", return_value=("2.13.0", "cu130")),
            patch.object(launch_utils.subprocess, "run", side_effect=AssertionError("extra Python process")),
            patch.object(launch_utils, "git_tag", return_value="test"),
            patch.object(launch_utils.os, "remove", side_effect=OSError),
            patch.object(launch_utils.startup_timer, "record"),
            patch.object(sys, "argv", ["launch.py"]),
        ):
            launch_utils.prepare_environment()
            with patch.object(launch_utils, "check_torch_gpu") as probe, self.assertRaises(SystemExit):
                sys.argv.append("--exit")
                launch_utils.prepare_environment()
            probe.assert_called_once_with()
            check_requirements.assert_not_called()

    def test_installer_rechecks_pins_after_running_extensions(self):
        with (
            patch.object(launch_utils, "args", self._args(skip_install=False)),
            patch.object(launch_utils, "is_installed", return_value=True),
            patch.object(launch_utils, "_torch_version", return_value=("2.13.0", "cu130")),
            patch.object(launch_utils, "_managed_torch_needs_upgrade", return_value=False),
            patch.object(launch_utils, "requirements_met", side_effect=[True, False]),
            patch.object(launch_utils, "run_extensions_installers") as install,
            patch.object(launch_utils, "run_pip") as pip,
            patch.object(launch_utils, "git_tag", return_value="test"),
            patch.object(launch_utils.os, "remove", side_effect=OSError),
            patch.object(launch_utils.startup_timer, "record"),
            patch.object(sys, "argv", ["launch.py"]),
        ):
            launch_utils.prepare_environment()
        install.assert_called_once()
        pip.assert_called_once()
        self.assertIn("requirements.txt", pip.call_args.args[0])

    def test_gpu_probe_reports_a_generic_compute_device_error(self):
        with (
            patch.object(launch_utils, "args", self._args(skip_torch_cuda_test=False)),
            patch.dict(sys.modules, {"torch": SimpleNamespace()}),
            self.assertRaisesRegex(RuntimeError, "any compute device"),
        ):
            launch_utils.check_torch_gpu()

    def test_old_driver_probe_keeps_the_manual_pytorch_fallback(self):
        def old_driver():
            warnings.warn("older driver", stacklevel=2)
            return False

        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=old_driver))
        with (
            patch.object(launch_utils, "args", self._args(skip_torch_cuda_test=False)),
            patch.dict(sys.modules, {"torch": torch}),
            self.assertRaisesRegex(SystemError, "manually install older version of PyTorch"),
        ):
            launch_utils.check_torch_gpu()

    def test_cpu_directml_and_explicit_skip_do_not_require_cuda(self):
        for override in ({"cpu": True}, {"directml": 0}, {"skip_prepare_environment": True}, {"skip_torch_cuda_test": True}):
            args = self._args(**{"skip_torch_cuda_test": False, **override})
            with self.subTest(override=override), patch.object(launch_utils, "args", args), patch.dict(sys.modules, {"torch": None}):
                launch_utils.check_torch_gpu()

    def test_supported_accelerators_pass_in_the_current_process(self):
        for name in ("cuda", "xpu", "mps"):
            torch = SimpleNamespace(**{name: SimpleNamespace(is_available=lambda: True)})
            with (
                self.subTest(device=name),
                patch.object(launch_utils, "args", self._args(skip_torch_cuda_test=False)),
                patch.dict(sys.modules, {"torch": torch}),
            ):
                launch_utils.check_torch_gpu()


if __name__ == "__main__":
    unittest.main()
