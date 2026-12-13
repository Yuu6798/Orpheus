"""Prepare a private runtime from the release's hash-locked wheels (Python 3.11–3.13)."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

REQUIREMENTS = "__REQUIREMENTS__"
WHEEL = "__WHEEL__"
WHEEL_HASH = "__DIGEST__"
ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv-orpheus"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_files():
    check((3, 11) <= sys.version_info[:2] <= (3, 13), "Python 3.11–3.13 が必要です。")
    for name, expected in (("requirements.txt", REQUIREMENTS), (WHEEL, WHEEL_HASH)):
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        check(actual == expected, f"{name} が配布時から変わっています。新しい場所に展開してください。")


def prepare(uv, verify):
    check_files()
    owner = ENV / ".orpheus"
    ready = ENV / ".ready"
    python = ENV / "Scripts" / "python.exe"
    if ENV.exists():
        check(
            owner.is_file() and owner.read_text(encoding="ascii") == REQUIREMENTS,
            "別の環境が同じ場所にあります。新しい場所に展開してください。",
        )
    if verify:
        check(
            ready.read_text(encoding="ascii") == REQUIREMENTS and Path(sys.prefix).samefile(ENV),
            "準備した環境と一致しません。新しい場所に展開してください。",
        )
        return

    __import__("tkinter")
    import venv

    if not ENV.exists():
        ENV.mkdir()
        owner.write_text(REQUIREMENTS, encoding="ascii")
    venv.EnvBuilder(with_pip=not uv).create(ENV)
    if uv:
        command = [uv, "--config-file", "uv.toml", "pip", "install", "--python", str(python)]
    else:
        command = [str(python), "-I", "-m", "pip", "--disable-pip-version-check", "--no-input", "install"]
    command.extend(["--only-binary", ":all:", "--require-hashes", "-r", "requirements.txt"])
    subprocess.run(command, cwd=ROOT, check=True)
    ready.write_text(REQUIREMENTS, encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--uv")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    try:
        prepare(args.uv, args.verify)
    except (ImportError, OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
