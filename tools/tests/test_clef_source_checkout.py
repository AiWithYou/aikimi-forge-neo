"""Git must preserve the exact LF bytes checked by Clef before loading weights."""

import io
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest


@pytest.mark.parametrize("autocrlf", ["true", "false"])
def test_clef_official_source_keeps_lf_in_checkout_and_archive(tmp_path, autocrlf):
    source = "modules_forge/clef/official_joint_schema_model.py.txt"
    expected = b"first line\nsecond line\n"
    target = tmp_path / source
    target.parent.mkdir(parents=True)
    target.write_bytes(expected.replace(b"\n", b"\r\n") if autocrlf == "true" else expected)
    shutil.copyfile(Path(__file__).resolve().parents[2] / ".gitattributes", tmp_path / ".gitattributes")

    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_ATTR_NOSYSTEM="1")
    executable = shutil.which("git")
    if executable is None:
        pytest.skip("checkout tests require Git")

    def git(*args):
        return subprocess.check_output(  # noqa: S603 -- Fixed commands in an isolated repository.
            [executable, "-c", f"core.autocrlf={autocrlf}", "-c", f"core.attributesFile={os.devnull}", *args],
            cwd=tmp_path,
            env=env,
        )

    git("init", "--quiet")
    git("add", "--", ".gitattributes", source)
    tree = git("write-tree").decode("ascii").strip()
    git("checkout-index", "--prefix=checkout/", "--", source)
    with zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", tree, "--", source))) as archive:
        assert archive.read(source) == expected
    assert (tmp_path / "checkout" / source).read_bytes() == expected
