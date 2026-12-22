"""ssh と scp と docker の代役。/srv を手元のフォルダーに読み替えて、本物の agent.py を動かす。

FAKE_HOST に置くファイルで失敗を起こす: down（つながらない）、drop（次の n 回の ssh を切る）、cut（次の n 個のコピーを途中で切る）。
"""

import os
import runpy
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

HOST = Path(os.environ["FAKE_HOST"])


def count(name):
    """残り回数を 1 つ使う。"""
    file = HOST / name
    left = int(file.read_text()) if file.exists() else 0
    if left > 0:
        file.write_text(str(left - 1))
    return left > 0


def here(word):
    return word.replace("/srv", HOST.as_posix()) if word.startswith("/srv") or "=/srv" in word else word


def note(*words):
    with open(HOST / "calls.txt", "a", encoding="utf-8") as log:
        log.write(shlex.join(words) + "\n")


def options(argv):
    """本物と同じ約束（BatchMode、-- のあとに接続先）で呼ばれているかを見る。"""
    head, tail = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    assert "BatchMode=yes" in head
    return tail


def ssh(argv):
    target, command = options(argv)
    note("ssh", target, command)
    if (HOST / "down").exists() or count("drop"):
        print("ssh: connect to host: Connection refused", file=sys.stderr)
        return 255
    for part in command.split(" && "):
        words = [here(w) for w in shlex.split(part)]
        if words[0] == "umask":
            continue
        if words[0] == "mkdir":
            Path(words[-1]).mkdir(parents=True, exist_ok=True)
        elif words[0] == "test":
            return 0 if Path(words[-1]).exists() else 1
        elif words[0] == "rm":
            Path(words[-1]).unlink(missing_ok=True)
        elif words[0] == "rmdir":
            Path(words[-1]).rmdir()
        else:
            assert words[0] == "python3"
            sys.argv = words[1:]
            try:
                runpy.run_path(words[1], run_name="__main__")
            except SystemExit as done:
                if done.code:
                    return done.code
    return 0


def scp(argv):
    words = options(argv)
    note("scp", *words)
    if (HOST / "down").exists():
        return 255
    dest = words[-1]
    for word in words[:-1]:
        source = Path(here(word.split(":", 1)[1])) if ":" in word else Path(word)
        target = Path(here(dest.split(":", 1)[1])) if ":" in dest else Path(dest)
        if not target.is_dir():
            print("scp: no such directory", file=sys.stderr)
            return 1
        if count("cut"):
            data = source.read_bytes()
            (target / source.name).write_bytes(data[:len(data) // 2])
            print("scp: Connection closed", file=sys.stderr)
            return 1
        shutil.copyfile(source, target / source.name)
    return 0


def docker(argv):
    """run: 印を残し、割り当てたフォルダーを作業場所にして中の命令を動かす。"""
    note("docker", *argv)
    if argv[0] != "run":
        return 0
    at = next(i for i, w in enumerate(argv) if "@sha256:" in w)
    work = Path(argv[argv.index("-v") + 1].rsplit(":", 1)[0])
    words = [w.replace("/job", work.as_posix()) for w in argv[at + 1:]]
    env = {**os.environ, **{k: os.environ[k].replace("/job", work.as_posix()) for k in ("JOB_INPUTS", "JOB_OUTPUTS", "JOB_PROGRESS")}}
    return subprocess.run([sys.executable, *words[1:]], cwd=work, env=env, check=False).returncode


if __name__ == "__main__":
    sys.exit({"ssh": ssh, "scp": scp, "docker": docker}[sys.argv[1]](sys.argv[2:]))
