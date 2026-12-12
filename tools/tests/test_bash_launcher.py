import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("bash"), "Bash launcher")
class BashLauncherTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        launcher = Path(__file__).resolve().parents[2] / "webui.sh"
        shutil.copyfile(launcher, self.root / "webui.sh")
        (self.root / "webui.settings.sh").write_bytes(
            b'uv() { echo uv >> calls; }\n'
            b'system_python() { printf "%s\\n" "$@" >> calls; return 7; }\n'
            b'PYTHON=system_python\nVENV_DIR="test venv"\n'
        )

    def launch(self, *, skip=""):
        result = subprocess.run(  # noqa: S603 - Run the repository launcher with isolated test settings.
            [shutil.which("bash"), "webui.sh", "--data-dir", "test data"],
            cwd=self.root,
            env=dict(os.environ, SKIP_VENV=skip),
            capture_output=True,
            timeout=15,
        )
        return result.returncode, (self.root / "calls").read_text(encoding="utf-8").splitlines()

    def test_existing_venv_launches_once_without_probes_or_pip(self):
        scripts = self.root / "test venv/bin"
        scripts.mkdir(parents=True)
        (scripts / "activate").touch()
        python = scripts / "python"
        python.write_bytes(b'#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> calls\n')
        python.chmod(0o755)
        self.assertEqual(self.launch(), (0, ["launch.py", "--data-dir", "test data"]))

    def test_creation_failure_stops_before_launch(self):
        self.assertEqual(self.launch(), (7, ["-m", "venv", "test venv"]))

    def test_skip_venv_passes_arguments_and_exit_status_through(self):
        self.assertEqual(self.launch(skip="1"), (7, ["launch.py", "--data-dir", "test data"]))
