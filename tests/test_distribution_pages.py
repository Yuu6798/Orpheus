"""The distribution check must know every packaged file. Tracked files stand in for a wheel; nothing is built."""

import importlib.util
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("src/mv_pipeline", "src/orpheus_catalog")
RESOURCES = ("contracts/*.schema.json", "docs/**/*.md", "prompts/*.md")


@pytest.fixture(scope="module")
def check_wheel():
    path = ROOT / ".github/check-distribution.py"
    if not path.is_file():
        pytest.skip("配布の検査が無い環境")
    spec = importlib.util.spec_from_file_location("check_distribution", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.check_wheel


def packaged(root):
    """追跡ファイル。Git の作業コピーでない配布の環境では、実際のフォルダーを見る。"""
    if (root / ".git").exists():
        try:
            out = subprocess.run(["git", "ls-files", "-z", "--", *PACKAGES], cwd=root, check=True, capture_output=True)
            return {root / name for name in out.stdout.decode("utf-8").split("\0") if name}
        except (OSError, subprocess.CalledProcessError):
            pass
    rows = (p for package in PACKAGES for p in (root / package).rglob("*"))
    return {p for p in rows if p.is_file() and "__pycache__" not in p.parts}


def archive(path, extra=(), without=()):
    with zipfile.ZipFile(path, "w") as out:
        out.write(ROOT / "LICENSE", "x.dist-info/licenses/LICENSE")
        for file in sorted(packaged(ROOT)):
            name = file.relative_to(ROOT / "src").as_posix()
            if name not in without:
                out.write(file, name)
        for pattern in RESOURCES:
            for file in ROOT.glob(pattern):
                out.write(file, f"orpheus_catalog/_resources/{file.relative_to(ROOT).as_posix()}")
        for name in extra:
            out.writestr(name, "")
    return path


def test_every_packaged_file_is_known_to_the_distribution_check(check_wheel, tmp_path):
    check_wheel(archive(tmp_path / "all.whl"))


def test_the_distribution_check_stays_strict(check_wheel, tmp_path):
    with pytest.raises(RuntimeError, match="Unexpected wheel content: mv_pipeline/story/other.mjs"):
        check_wheel(archive(tmp_path / "more.whl", extra=["mv_pipeline/story/other.mjs"]))
    with pytest.raises(KeyError, match="page.mjs"):
        check_wheel(archive(tmp_path / "less.whl", without=["mv_pipeline/story/page.mjs"]))
    shard = next((ROOT / "src/orpheus_catalog/evaluations_d").glob("*.json"))
    with pytest.raises(KeyError, match="evaluations_d"):
        check_wheel(archive(tmp_path / "missing-records.whl", without=[shard.relative_to(ROOT / "src").as_posix()]))


def test_folders_are_read_when_git_is_absent(tmp_path):
    names = ["src/mv_pipeline/a.py", "src/mv_pipeline/b.mjs", "src/orpheus_catalog/c.json"]
    for name in (*names, "src/mv_pipeline/__pycache__/a.pyc", "src/other/d.html"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert packaged(tmp_path) == {tmp_path / name for name in names}
