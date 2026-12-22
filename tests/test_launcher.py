"""起動用スクリプトの共通の本体。通信せずに準備し、移したフォルダーと壊れた環境だけを直す。小さな合成の wheel で実際に入れる。"""

import base64
import hashlib
import importlib.util
import io
import os
import subprocess
import sys
import types
import venv
from pathlib import Path
from zipfile import ZipFile

import pytest

REPO = Path(__file__).resolve().parents[1]
TK = importlib.util.find_spec("tkinter") is not None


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

    if not TK:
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


def damage(env, how):
    """使えなくなった環境。base: 元の Python が消えた。missing: 実行ファイルが無い。unusable: 実行できないファイルになった。"""
    if how == "base":
        config = env / "pyvenv.cfg"
        config.write_text(config.read_text(encoding="utf-8").replace("home = ", "home = missing-"), encoding="utf-8")
    programs = list((env / ("Scripts" if os.name == "nt" else "bin")).glob("python*"))
    assert programs
    for program in programs:
        if how != "base":
            program.unlink()
        elif os.name != "nt":                      # POSIX の環境はリンクなので、元が消えるとリンク切れになる
            assert program.is_symlink()
            program.unlink()
            program.symlink_to(env / "missing-python")
        if how == "unusable":
            program.write_bytes(b"x")
            program.chmod(0o644)


def launch(home, **changed):
    """準備の済んだ環境を、本物の起動用スクリプトで開く。uv も別の Python も見えない場所から。"""
    system = [os.environ["COMSPEC"], "/d", "/c", r"call .\Start-Orpheus.cmd --check"] if os.name == "nt" else ["/bin/sh", str(home / "Start-Orpheus.command"), "--check"]
    path = os.environ["SystemRoot"] + r"\System32" if os.name == "nt" else "/usr/bin:/bin"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ORPHEUS_", "PYTHONPATH", "VIRTUAL_ENV"))}
    done = subprocess.run(system, cwd=home, env={**env, "PATH": path, **changed}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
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
    for how in ("base", "missing", "unusable"):
        damage(module.ENV, how)
        assert not module.works(), how
        code, text = launch(pack, ORPHEUS_PYTHON=sys.executable)        # 起動用スクリプトが、自分で修理まで進む
        assert "Preparing" in text, (how, text)
        if TK:
            assert code == 0 and "started --check" in text, (how, text)
        else:                                                           # Tk の無い Python では準備だけが断られるので、ここから先は直接動かす
            module.prepare(None)
        assert module.works() and verified(pack) == 0, how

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


def test_an_environment_of_an_unsupported_python_asks_for_the_repair(pack):
    # OS の更新で、リンクの先の Python が対象外の版に替わったとき
    program = "import runpy, sys; sys.version_info = (3, 14); sys.argv[1:] = ['--verify']; runpy.run_path('prepare.py', run_name='__main__')"
    assert subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", program], cwd=pack, capture_output=True, timeout=60).returncode == body(pack).REPAIR


@pytest.mark.parametrize("how", ["missing", "unusable"])
def test_source_checkout_replaces_only_its_own_unusable_environment(pack, monkeypatch, how):
    monkeypatch.syspath_prepend(str(REPO))
    from tools.preview import prepare

    env = pack / ".venv-orpheus"
    venv.EnvBuilder(symlinks=os.name != "nt").create(env)
    calls = []
    monkeypatch.setattr(prepare, "ROOT", pack)
    monkeypatch.setattr(prepare, "ENV", env)
    monkeypatch.setattr(prepare, "works", lambda: True)
    run = subprocess.run

    def sync(command, **options):
        if command[0] != "uv":
            return run(command, **options)
        calls.append(env.exists())
        env.mkdir(exist_ok=True)

    monkeypatch.setattr(prepare.subprocess, "run", sync)
    prepare._source("uv", "key")                    # 動く環境は残す
    damage(env, how)
    prepare._source("uv", "key")                    # uv が断る形に壊れた、自分の環境は消して作り直させる
    assert calls == [True, False] and [path.name for path in env.iterdir()] == [".ready"]
    (env / ".ready").rename(env / "keep")
    prepare._source("uv", "key")                    # 準備を終えた印の無いものは、消さない
    assert calls == [True, False, True] and (env / "keep").is_file()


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
