"""起動用スクリプトの共通の本体。専用の環境（.venv-orpheus）を用意し、壊れたり移したりしたものを直す（Python 3.11–3.13）。

ソース版は uv.lock から、配布版は SHA-256 を固定した一覧から入れる。配布版で wheels/ があれば、通信せずそこだけから入れる。
終了コードは 0 が使える、1 が直せない問題、3 が準備か修理が要る（--verify だけ）。標準ライブラリだけで動く。
"""

import argparse
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

REQUIREMENTS = "__REQUIREMENTS__"
WHEEL = "__WHEEL__"
WHEEL_HASH = "__DIGEST__"
PACKED = not WHEEL.startswith("__")
ROOT = Path(__file__).resolve().parents[0 if PACKED else 2]
ENV = ROOT / ".venv-orpheus"
REPAIR = 3


def check(condition, message):
    if not condition:
        raise ValueError(message)


def env_python():
    return ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def supported():
    return (3, 11) <= sys.version_info[:2] <= (3, 13)


def check_files():
    """配布時のままか確かめ、環境の中身を決める目印を返す。"""
    check(supported(), "Python 3.11–3.13 が必要です。")
    if not PACKED:
        for name in ("pyproject.toml", "uv.lock"):
            check((ROOT / name).is_file(), f"{name} がありません。ソース一式を新しい場所に展開してください。")
        return digest(ROOT / "uv.lock") + digest(ROOT / "pyproject.toml")
    for name, expected in (("requirements.txt", REQUIREMENTS), (WHEEL, WHEEL_HASH)):
        check((ROOT / name).is_file(), f"{name} がありません。新しい場所に展開してください。")
        check(digest(ROOT / name) == expected, f"{name} が配布時から変わっています。新しい場所に展開してください。")
    return REQUIREMENTS


def works():
    """環境の Python と、入れた Orpheus が動くか。元の Python を消すと、環境の Python は起動しない。"""
    try:
        return subprocess.run([str(env_python()), "-I", "-c", "import mv_pipeline, tkinter"], cwd=ROOT, capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _starts():
    """環境の Python だけは起動するか。無い・リンク切れ・実行できないものは、どれも起動しない。"""
    try:
        return subprocess.run([str(env_python()), "-I", "-c", "pass"], cwd=ROOT, capture_output=True, timeout=60).returncode == 0
    except OSError:
        return False


def ready_text(key):
    # 編集できる形で入れたソース版は場所を覚えているので、フォルダーを移したら入れ直す。
    # 配布版の起動は場所によらない。環境の中の orpheus-mv などだけが古い場所を指す
    return f"{key}\n{ROOT}\n"


def verify(key):
    """いまの Python（環境の中）で開いてよいか。"""
    check(Path(sys.prefix).samefile(ENV), "準備した環境と一致しません。")
    try:
        known = (ENV / ".ready").read_text(encoding="utf-8")
        if known != ready_text(key):
            if not PACKED or known.partition("\n")[0] != key:
                return False
            _moved(key)
        __import__("tkinter")
        __import__("mv_pipeline")
        return True
    except (ImportError, OSError, subprocess.SubprocessError):      # 入れ直しの失敗も、環境を作り直す修理で直す
        return False


def _moved(key):
    """移した配布版。同梱の wheel から入れ直して、環境の中の命令の入口に新しい場所を覚えさせる。通信しない。"""
    if importlib.util.find_spec("pip") is None:
        return               # uv で作った環境。画面は命令の入口を使わないので、そのまま開ける
    print("フォルダーの移動に合わせて、環境を直しています。", flush=True)
    subprocess.run([sys.executable, "-I", "-m", "pip", "--disable-pip-version-check", "--no-input", "install", "--quiet",
                    "--no-index", "--no-deps", "--force-reinstall", "./" + WHEEL], cwd=ROOT, check=True)
    (ENV / ".ready").write_text(ready_text(key), encoding="utf-8")


def _source(uv, key):
    check(bool(uv), "ソース版の準備には uv 0.13.5 以上が必要です。")
    command = [uv, "sync", "--locked", "--inexact", "--no-dev", "--extra", "fx"]
    if python := os.environ.get("ORPHEUS_PYTHON"):
        command += ["--python", python]
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": ".venv-orpheus"}
    # 元の Python が無くなった環境は、uv が作り直す。起動しないファイルに変わったものは uv が断るので、
    # ここで準備を終えた印のある環境だけを、先に消しておく
    if (ENV / ".ready").is_file() and not ENV.is_symlink() and not _starts():
        shutil.rmtree(ENV)
    subprocess.run(command, cwd=ROOT, check=True, env=env)
    if not python and not works() and importlib.util.find_spec("tkinter"):
        # Tk の無い Python で作った環境。いま動いている Tk 付きの Python に替える
        subprocess.run([*command, "--python", sys.executable], cwd=ROOT, check=True, env=env)
    (ENV / ".ready").write_text(ready_text(key), encoding="utf-8")


def _packed(uv, key):
    __import__("tkinter")
    import venv

    owner = ENV / ".orpheus"
    if ENV.exists() or ENV.is_symlink():
        # 中身を消して作り直すのは、この配布版が作った印のある環境だけ
        check(not ENV.is_symlink() and owner.is_file() and owner.read_text(encoding="ascii") == key,
              "別の環境が同じ場所にあります。新しい場所に展開してください。")
    else:
        ENV.mkdir()
        owner.write_text(key, encoding="ascii")
    python = str(env_python())
    if uv:
        install = [uv, "--config-file", "uv.toml", "pip", "install", "--python", python]
    else:
        install = [python, "-I", "-m", "pip", "--disable-pip-version-check", "--no-input", "install"]
    for item in ENV.iterdir():
        if item != owner:
            shutil.rmtree(item) if item.is_dir() and not item.is_symlink() else item.unlink()
    # Windows 以外はリンクにする（python -m venv と同じ）。写しだと、元の Python が消えたとき終了コード 1 で落ち、修理に進めない
    venv.EnvBuilder(with_pip=not uv, symlinks=os.name != "nt").create(ENV)
    if any((ROOT / "wheels").glob("*.whl")):
        print("wheels フォルダーから、通信せずに準備しています。", flush=True)
        install += ["--no-index", "--find-links", "wheels"]
    install += ["--only-binary", ":all:", "--require-hashes", "-r", "requirements.txt"]
    subprocess.run(install, cwd=ROOT, check=True)
    check(works(), "入れた環境が動きません。")
    (ENV / ".ready").write_text(ready_text(key), encoding="utf-8")


def prepare(uv):
    key = check_files()
    (_packed if PACKED else _source)(uv, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--uv")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    try:
        if not args.verify:
            prepare(args.uv)
        elif not supported() or not verify(check_files()):      # OS の更新で、環境の Python が対象外の版に替わることがある
            sys.exit(REPAIR)
    except (ImportError, OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
