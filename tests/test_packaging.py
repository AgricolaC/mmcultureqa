"""The Colab install path: ``pip install --no-deps git+<repo>`` must ship an importable package."""

import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULES = ["__init__", "postprocess", "data", "prompts", "checkpoint", "eval_utils", "inference"]
needs_uv = pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not on PATH")


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    out = tmp_path_factory.mktemp("dist")
    proc = subprocess.run(["uv", "build", "--wheel", "--out-dir", str(out), str(REPO_ROOT)],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    (whl,) = out.glob("mmcqa_tr-*.whl")
    return whl


@needs_uv
def test_wheel_contains_every_module(wheel):
    names = set(zipfile.ZipFile(wheel).namelist())
    for module in MODULES:
        assert f"mmcqa_tr/{module}.py" in names


@needs_uv
def test_no_deps_install_imports_in_fresh_env(wheel, tmp_path):
    venv = tmp_path / "venv"
    subprocess.run(["uv", "venv", "-q", str(venv)], check=True)
    python = venv / "bin" / "python"
    subprocess.run(["uv", "pip", "install", "-q", "--no-deps", "--python", str(python), str(wheel)], check=True)
    # --no-deps: Pillow/pyarrow are absent here, so only modules that defer them can import
    proc = subprocess.run([str(python), "-c", "import mmcqa_tr, mmcqa_tr.postprocess, mmcqa_tr.prompts; "
                           "print(mmcqa_tr.__version__, mmcqa_tr.postprocess.clean_tr_answer('istanbul.'))"],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["0.1.0", "İstanbul"]
