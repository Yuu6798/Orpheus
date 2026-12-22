"""mv・model3d・terpsichore が、同じ環境で同じ ffmpeg を選ぶ（別々に入れるパッケージなので、共通のコードは置けない）。"""
import importlib.util
from pathlib import Path

import pytest

from mv_pipeline import ffmpeg_runtime

ROOT = Path(__file__).parents[1]
COPIES = [ROOT / "tools/model3d/src/model3d/ffmpeg_tool.py", ROOT / "tools/terpsichore/src/terpsichore/ffmpeg_tool.py"]


def load(path):
    spec = importlib.util.spec_from_file_location(f"copy_{path.parts[-4]}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_two_copies_are_the_same_text():
    assert COPIES[0].read_text(encoding="utf-8") == COPIES[1].read_text(encoding="utf-8")


@pytest.mark.parametrize("configured, bundled, system, expected", [
    (None, "good", "good", "bundled"), (None, "bad", "good", "system"), (None, None, "good", "system"),
    (None, None, None, None), ("system", "good", "good", "system"), ("system", "good", None, None),
    ("override", "good", "good", "override"), ("missing", "good", "good", None), ("blocked", "good", "good", None),
])
def test_same_choice_in_every_package(tmp_path, monkeypatch, configured, bundled, system, expected):
    paths = {name: tmp_path / name for name in ("bundled", "system", "override", "blocked")}
    for path in paths.values():
        path.write_text("fixture", encoding="utf-8")
        path.chmod(0o755)
    bad = {str(paths["blocked"])} | ({str(paths["bundled"])} if bundled == "bad" else set())
    on_path = {"ffmpeg": str(paths["system"]) if system else None}
    value = str(tmp_path / configured) if configured not in (None, "system") else configured
    if value is None:
        monkeypatch.delenv("ORPHEUS_FFMPEG", raising=False)
    else:
        monkeypatch.setenv("ORPHEUS_FFMPEG", value)
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(tmp_path / "unrelated"))

    def answer(argv, **kwargs):
        assert argv[1:] == ["-version"] and kwargs["timeout"] == 3
        ok = argv[0] not in bad
        out = "ffmpeg version 9.0 fixture\n" if ok else ""
        return type("Done", (), {"returncode": int(not ok), "stdout": out if kwargs.get("text") else out.encode()})()

    chosen = []
    monkeypatch.setattr("shutil.which", lambda name: on_path.get(name))
    monkeypatch.setattr("subprocess.run", answer)
    ffmpeg_runtime._PROBED.clear()
    wheel = str(paths["bundled"]) if bundled else None
    monkeypatch.setattr(ffmpeg_runtime, "bundled_ffmpeg", lambda: wheel)
    chosen.append(ffmpeg_runtime.resolve_ffmpeg(probe=True)["path"])
    for path in COPIES:
        module = load(path)
        monkeypatch.setattr(module, "bundled", lambda: wheel)
        chosen.append(module.resolve()[0])
    ffmpeg_runtime._PROBED.clear()
    assert chosen == [str(paths[expected].resolve()) if expected else None] * 3


def test_the_real_wheel_is_found_the_same_way(monkeypatch):
    monkeypatch.delenv("ORPHEUS_FFMPEG", raising=False)
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", "unrelated")
    assert {load(path).bundled() for path in COPIES} == {ffmpeg_runtime.bundled_ffmpeg()}
