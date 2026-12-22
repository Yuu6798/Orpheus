"""起動用スクリプトの共通の本体。通信せずに準備し、移したフォルダーと壊れた環境だけを直す。小さな合成の wheel で実際に入れる。"""

import base64
import hashlib
import importlib.util
import io
import os
import subprocess
import sys
import types
from pathlib import Path
from zipfile import ZipFile

import pytest

REPO = Path(__file__).resolve().parents[1]


def wheel(name, version, files, scripts=""):
    """pip が入れられる最小の wheel。"""
    info = f"{name}-{version}.dist-info/"
    files = {**files, info + "METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
             info + "WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    if scripts:
        files[info + "entry_points.txt"] = f"[console_scripts]\n{scripts}\n"
    rows = "".join(f"{path},sha256={base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b'=').decode()},{len(text.encode())}\n"
                   for path, text in files.items())
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for path, text in {**files, info + "RECORD": rows + info + "RECORD,,\n"}.items():
            archive.writestr(path, text)
    return data.getvalue()


@pytest.fixture()
def pack(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    from tools.preview import windows

    if importlib.util.find_spec("tkinter") is None:
        monkeypatch.setitem(sys.modules, "tkinter", types.ModuleType("tkinter"))
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    home = tmp_path / "Orpheus 試用 & 1"
    (home / "wheels").mkdir(parents=True)
    # Tk の無い Python でも試せるよう、無いときだけ使われる代わりの tkinter も入れる
    app = wheel("orpheus_mv_pipeline", windows.WHEEL.split("-")[1], {
        "mv_pipeline/__init__.py": "", "mv_pipeline/start.py": "import sys\ndef main():\n    print('started', *sys.argv[1:])\nif __name__ == '__main__':\n    main()\n",
        "tkinter/__init__.py": ""}, "orpheus-start = mv_pipeline.start:main")
    demo = wheel("demo", "1.0", {"demo.py": "VALUE = 1\n"})
    (home / "wheels/demo-1.0-py3-none-any.whl").write_bytes(demo)
    files = {windows.WHEEL: app, "requirements.txt": windows._requirements(f"demo==1.0 --hash=sha256:{hashlib.sha256(demo).hexdigest()}\n".encode(), app),
             **windows._launchers()}
    files["prepare.py"] = windows._script(files)
    for name, data in files.items():
        (home / name).write_bytes(data)
    return home


def body(home):
    spec = importlib.util.spec_from_file_location("orpheus_prepare", home / "prepare.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verified(home):
    return subprocess.run([str(body(home).env_python()), "-I", "-X", "utf8", "prepare.py", "--verify"], cwd=home, capture_output=True, timeout=60).returncode


def launch(home):
    """準備の済んだ環境を、本物の起動用スクリプトで開く。uv も別の Python も見えない場所から。"""
    system = [os.environ["COMSPEC"], "/d", "/c", r"call .\Start-Orpheus.cmd --check"] if os.name == "nt" else ["/bin/sh", str(home / "Start-Orpheus.command"), "--check"]
    path = os.environ["SystemRoot"] + r"\System32" if os.name == "nt" else "/usr/bin:/bin"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ORPHEUS_", "PYTHONPATH", "VIRTUAL_ENV"))}
    done = subprocess.run(system, cwd=home, env={**env, "PATH": path}, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    return done.returncode, done.stdout.decode("utf-8", "replace")


def test_first_start_offline_then_move_and_repair(pack, capfd):
    module = body(pack)
    assert module.PACKED and module.ROOT == pack
    module.prepare(None)
    assert "wheels フォルダーから" in capfd.readouterr().out
    assert verified(pack) == 0
    code, text = launch(pack)
    assert code == 0 and "started --check" in text and "Preparing" not in text

    moved = pack.with_name("移動先")
    pack.rename(moved)
    (moved / "wheels/demo-1.0-py3-none-any.whl").unlink()          # 移動の修理に、依存も別の Python も要らない
    code, text = launch(moved)
    assert code == 0 and "移動" in text and "started --check" in text
    assert "移動" not in launch(moved)[1]
    script = next((moved / ".venv-orpheus").rglob("orpheus-start*"))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    assert subprocess.run([str(script)], env=env, capture_output=True, timeout=60).stdout.split() == [b"started"]


def test_repair_only_its_own_broken_environment(pack):
    module = body(pack)
    module.prepare(None)
    config = module.ENV / "pyvenv.cfg"
    config.write_text(config.read_text(encoding="utf-8").replace("home = ", "home = missing-"), encoding="utf-8")
    if os.name != "nt":
        for link in (module.ENV / "bin").glob("python*"):
            link.unlink()
    assert not module.works() and verified(pack) not in (0, 1)
    module.prepare(None)
    assert module.works() and verified(pack) == 0

    (module.ENV / ".orpheus").write_text("another", encoding="ascii")
    (module.ENV / "keep").write_bytes(b"unchanged")
    with pytest.raises(ValueError, match="別の環境"):
        module.prepare(None)
    assert (module.ENV / "keep").read_bytes() == b"unchanged"


def test_a_failed_reinstall_after_a_move_asks_for_the_repair(pack):
    body(pack).prepare(None)
    moved = pack.with_name("移した先")
    pack.rename(moved)
    main = next((moved / ".venv-orpheus").rglob("site-packages/pip/__main__.py"))
    main.write_text("raise SystemExit(5)\n", encoding="utf-8")
    module = body(moved)
    assert verified(moved) == module.REPAIR        # 1（直せない問題）では、起動用スクリプトが修理へ進まない
    module.prepare(None)
    assert verified(moved) == 0


def test_offline_folder_never_falls_back_to_the_network(pack, capfd):
    data = (pack / "wheels/demo-1.0-py3-none-any.whl").read_bytes()
    (pack / "wheels/demo-1.0-py3-none-any.whl").rename(pack / "wheels/other-1.0-py3-none-any.whl")
    module = body(pack)
    with pytest.raises(subprocess.CalledProcessError) as stopped:
        module.prepare(None)
    assert "--no-index" in stopped.value.cmd and not (module.ENV / ".ready").exists()
    capfd.readouterr()
    # 足りない wheel を置けば、残った途中の環境から続けられる
    (pack / "wheels/demo-1.0-py3-none-any.whl").write_bytes(data)
    module.prepare(None)
    assert verified(pack) == 0


def test_changed_files_are_refused_before_anything_is_made(pack):
    module = body(pack)
    original = (pack / "requirements.txt").read_bytes()
    (pack / "requirements.txt").write_bytes(b"")
    with pytest.raises(ValueError, match="requirements"):
        module.prepare(None)
    (pack / "requirements.txt").write_bytes(original)
    (pack / module.WHEEL).write_bytes(b"other")
    with pytest.raises(ValueError, match="whl"):
        module.prepare(None)
    (pack / module.WHEEL).unlink()
    with pytest.raises(ValueError, match="ありません"):
        module.prepare(None)
    module.ENV.mkdir()
    (module.ENV / "keep").write_bytes(b"unchanged")
    assert [path.name for path in module.ENV.iterdir()] == ["keep"]


def test_source_checkout_uses_the_lock_and_asks_for_uv(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO))
    from tools.preview import prepare

    assert not prepare.PACKED and prepare.ROOT == REPO
    assert len(prepare.check_files()) == 128
    monkeypatch.setattr(prepare.subprocess, "run", lambda *a, **k: pytest.fail("must not run anything"))
    with pytest.raises(ValueError, match="uv"):
        prepare.prepare(None)
