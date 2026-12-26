from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PWSH = shutil.which("pwsh")


@unittest.skipUnless(os.name == "nt" and PWSH, "Windows PowerShell 7 test")
class ModelSetupLauncherTests(unittest.TestCase):
    def test_ming_interactive_menu_and_documented_profile(self):
        for name in ("README.md", "README.en.md"):
            rows = (ROOT / name).read_text(encoding="utf-8").splitlines()
            for index, label in enumerate(("Irodori", "YuE2", "Clef", "Ming Image"), 9):
                self.assertTrue(any(row.startswith(f"| {index} | [{label}") for row in rows))
            self.assertTrue(any("aikimi-ming-image-setup.bat --profile vram24g_hq" in row for row in rows))
        for index, profile in enumerate(("vram24g_hq", "vram16g_hq", "comfy_org_w4a8", "comfy_org_int8"), 1):
            with self.subTest(profile=profile):
                result = self.run_ps(
                    f"$answers = [Collections.Queue]::new(@('12','{index}','')); "
                    "function Read-Host { $answers.Dequeue() }; & './aikimi-setup.ps1' -DryRun"
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"setup_ming_image.py --profile {profile}", result.stdout)
                for number, label in enumerate(("Irodori", "YuE2", "Clef", "Ming Image"), 9):
                    self.assertRegex(result.stdout, rf"(?m)^{number}  {label}")

    def test_extended_menu_plans(self):
        for model in ("h3-image", "p-h3", "qwen21", "flux3", "moss", "irodori", "yue2", "clef"):
            with self.subTest(model=model):
                result = self.run_ps(f"& './aikimi-setup.ps1' -Model {model} -DryRun -NoPause")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_h3_plan_describes_hybrid_weights(self):
        result = self.run_ps("& './aikimi-setup.ps1' -Model h3 -DryRun -NoPause")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Hybrid W4A8", result.stdout)
        self.assertIn("33.80 GB", result.stdout)
        self.assertNotIn("標準INT8モデル", result.stdout)

    def test_h3_setup_refuses_running_versioned_runtime_only_inside_neo(self):
        result = self.run_ps(r"""
. './aikimi-setup.ps1'
$root = (Get-Location).Path
function Get-CimInstance { [pscustomobject]@{ ExecutablePath=$script:exe } }
$script:exe = Join-Path $root 'repositories\minimax-h3-other\.venv\Scripts\python.exe'
Assert-SetupIdle $root
$script:exe = Join-Path (Split-Path $root -Parent) 'repositories\minimax-h3-9d14e332\.venv\Scripts\python.exe'
Assert-SetupIdle $root
foreach ($name in @('minimax-h3-9d14e332','minimax-h3-989d93d0','minimax-h3')) {
    $script:exe = Join-Path $root "repositories\$name\.venv\Scripts\python.exe"
    try { Assert-SetupIdle $root }
    catch { if ($_.Exception.Message -match '起動中') { Write-Output "blocked $name"; continue }; throw }
    throw "Active runtime accepted: $name"
}
Write-Output 'Checked'
""")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.count("blocked "), 3)

    def test_h3_download_batch_returns_from_python_cmd_launcher(self):
        with tempfile.TemporaryDirectory(prefix="python launcher ") as directory:
            launcher = Path(directory) / "python.cmd"
            launcher.write_text(f'@"{sys.executable}" %*\n', encoding="utf-8")
            environment = dict(os.environ, PATH=directory + os.pathsep + os.environ["PATH"])
            result = subprocess.run(  # noqa: S603 - 固定BATをダウンロードなしで実行する。
                [os.environ["COMSPEC"], "/d", "/c", str(ROOT / "download_minimax_h3_models.bat"), "--dry-run"],
                input=b"\r\n",
                capture_output=True,
                env=environment,
                timeout=30,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b"model_download_bytes", result.stdout)

    def run_ps(self, code: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # noqa: S603 - 固定のテストスクリプトだけを実行する。
            [
                PWSH,
                "-NoProfile",
                "-Command",
                "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); " + code,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )

    def test_all_profiles_route_and_restore_environment(self):
        with tempfile.TemporaryDirectory(prefix="Neo setup 日本語 ") as directory:
            root = Path(directory)
            for relative in (
                "launch.py",
                "tools/aikimi_setup.py",
                "tools/setup_minimax_h3.py",
            ):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            (root / "requirements.txt").write_text("starlette==1.0.0\n", encoding="utf-8")
            for model in ("krea2", "anima38", "h3"):
                for fail in (False, True):
                    with self.subTest(model=model, fail=fail):
                        result = self.run_ps(f"""
$ErrorActionPreference = 'Stop'
. '{ROOT / "aikimi-setup.ps1"}'
$script:calls = [Collections.Generic.List[object]]::new()
function Assert-SetupIdle {{}}
function Get-Command {{ [pscustomobject]@{{ Source='mock.exe' }} }}
function Invoke-SetupCommand {{
    param([string]$Executable, [string[]]$CommandArguments)
    $script:calls.Add(@($CommandArguments))
    if (${str(fail).lower()} -and $script:calls.Count -eq 3) {{ throw 'injected failure' }}
}}
$env:COMMANDLINE_ARGS = '--original-option'
$before = (Get-Location).Path
$caught = $false
try {{
    Invoke-AikimiModelSetup -RepositoryRoot '{root}' -SelectedModel '{model}' {("-PreserveSource" if model == "anima38" else "")}
}} catch {{ $caught = $true }}
@{{ calls=$script:calls.ToArray(); caught=$caught; arguments=$env:COMMANDLINE_ARGS; locationRestored=((Get-Location).Path -eq $before) }} | ConvertTo-Json -Depth 8 -Compress
""")
                        self.assertEqual(result.returncode, 0, result.stderr)
                        data = json.loads(result.stdout.strip().splitlines()[-1])
                        self.assertEqual(data["caught"], fail)
                        self.assertEqual(data["arguments"], "--original-option")
                        self.assertTrue(data["locationRestored"])
                        calls = data["calls"]
                        # PowerShell expands Windows 8.3 aliases used by the CI temp directory.
                        self.assertEqual(Path(calls[0][-1]).resolve(), (root / "venv").resolve())
                        if fail:
                            self.assertEqual(len(calls), 3)
                            continue
                        self.assertEqual(calls[3][-3:], ["--exit", "--uv", "--bnb"])
                        if model == "h3":
                            self.assertEqual(len(calls[4]), 2)
                            self.assertEqual(calls[4][0], "-B")
                            self.assertEqual(
                                Path(calls[4][1]).resolve(), (root / "tools/setup_minimax_h3.py").resolve()
                            )
                        else:
                            self.assertEqual(calls[4][2:4], ["install", model])
                        if model == "anima38":
                            self.assertEqual(calls[4][-1], "--keep-source")
                        self.assertEqual(len(calls), 5)

    def test_bat_dry_run_each_profile(self):
        for model in ("krea2", "anima38", "h3"):
            with self.subTest(model=model):
                result = self.run_ps(
                    f"& '{ROOT / 'aikimi-setup.bat'}' -Model {model} -DryRun -NoPause; exit $LASTEXITCODE"
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(model, result.stdout)
                self.assertIn("実行予定", result.stdout)

    def test_external_command_failure_is_not_ignored(self):
        result = self.run_ps(f"""
. '{ROOT / "aikimi-setup.ps1"}'
try {{ Invoke-SetupCommand '{PWSH}' @('-NoProfile', '-Command', 'exit 23') }}
catch {{ Write-Output $_.Exception.Message; exit 9 }}
exit 0
""")
        self.assertEqual(result.returncode, 9)
        self.assertIn("23", result.stdout)



if __name__ == "__main__":
    unittest.main()
