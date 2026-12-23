"""実行先とのつなぎ。agent.py を呼ぶことと、断片を運ぶことだけをする。"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .agent import MARK, JobError, digest_of, require
from .bundle import agent_bytes
from .common import TransportError
from .processes import WINDOWS, end_tree

HOST = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._:%-]*")
REMOTE_PATH = re.compile(r"(/[A-Za-z0-9_][A-Za-z0-9._-]*)+")
LOCAL_ENV = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE",
             "LANG", "LC_ALL", "PYTHONUTF8", "NUMBER_OF_PROCESSORS", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")


class Link:
    root: str
    check: Any = None  # 待つ間に見る、続けてよいかの条件（やめるなら例外を出す）

    def reply(self, code, stdout, stderr):
        lines = [x for x in stdout.decode("utf-8", "replace").splitlines() if x.startswith(MARK)]
        if not lines:
            last = stderr.decode("utf-8", "replace").strip().splitlines()[-1:]
            raise JobError(f"実行先の道具から返事がありません（終了コード {code}）{': ' + last[0][:300] if last else ''}")
        try:
            data = json.loads(lines[-1][len(MARK):])
        except ValueError:
            raise TransportError("実行先の返事が途中で切れました") from None
        if not data.pop("ok", False):
            raise JobError(f"実行先: {data.get('error', '不明な失敗')}")
        return data

    def arguments(self, command, stdin, options):
        words = ["--root", self.root]
        for name, value in options.items():
            words.append(f"--{name}={value}")
        return [*words, *(["--stdin"] if stdin is not None else []), command]


class LocalLink(Link):
    """手元の別のプロセス。環境変数は要るものだけ渡すので、契約に書いていない鍵は見えない。"""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.root = str(folder)

    def prepare(self, bundle, tag, left=lambda most: most):
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "agent.py").write_bytes(agent_bytes())
        (self.folder / "manifest.json").write_bytes(bundle.raw)
        self.call("init", tag=tag, timeout=left(60))

    def call(self, command, stdin=None, timeout=60, **options):
        argv = [sys.executable, "-B", str(self.folder / "agent.py"), *self.arguments(command, stdin, options)]
        data = None if stdin is None else json.dumps(stdin).encode()
        window: dict = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        try:
            done = subprocess.run(argv, input=data if data is not None else b"", capture_output=True, timeout=timeout,
                                  env={k: os.environ[k] for k in LOCAL_ENV if k in os.environ}, check=False, **window)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TransportError(f"手元の実行先が応答しません（{type(exc).__name__}）") from None
        return self.reply(done.returncode, done.stdout, done.stderr)

    def send(self, folder, names, sub, timeout=None):
        for name in names:
            shutil.copyfile(Path(folder) / name, self.folder / sub / name)

    def fetch(self, sub, names, folder, timeout=None):
        for name in names:
            shutil.copyfile(self.folder / sub / name, Path(folder) / name)


class SshLink(Link):
    """利用者の ssh と scp（または rsync）を呼ぶ。鍵の受け渡しや接続の設定は、利用者の ssh の設定に従う。"""

    def __init__(self, host, root, user=None, port=22, identity=None, python="python3", options=(), programs=None, copy="scp"):
        require(isinstance(host, str) and HOST.fullmatch(host), "ssh の接続先が不正です")
        require(user is None or (isinstance(user, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9._-]*", user)), "ssh の利用者名が不正です")
        require(isinstance(root, str) and REMOTE_PATH.fullmatch(root), "実行先の場所は英数字と ._- だけの絶対パスです")
        require(isinstance(python, str) and re.fullmatch(r"[A-Za-z0-9._/-]+", python), "実行先の python の指定が不正です")
        require(copy in ("scp", "rsync"), "copy は scp か rsync です")
        self.host, self.user, self.port, self.root = host, user, int(port), root
        self.python, self.copy = python, copy
        self.programs = {"ssh": ["ssh"], "scp": ["scp"], "rsync": ["rsync"], **(programs or {})}
        self.options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
                        "-o", "ServerAliveCountMax=4", *options, *(["-i", str(identity)] if identity else [])]

    @property
    def target(self):
        return f"{self.user}@{self.host}" if self.user else self.host

    @property
    def copy_target(self):
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{self.user}@{host}" if self.user else host

    def execute(self, argv, stdin=b"", timeout=60, cwd=None):
        """外部プログラムを動かす。待つ間も 1 秒ごとに check を見て、時間切れや停止の指示なら子ごと止める。"""
        name, limit = Path(argv[0]).name, time.monotonic() + timeout
        group: dict = {} if WINDOWS else {"start_new_session": True}
        try:
            child = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd, **group)
        except FileNotFoundError:
            raise JobError(f"{name} が見つかりません") from None
        except OSError as exc:
            raise TransportError(f"{name} を始められません（{type(exc).__name__}）") from None
        data: Any = stdin
        try:
            while True:
                try:
                    out, err = child.communicate(data, timeout=max(0.1, min(1.0, limit - time.monotonic())))
                    return subprocess.CompletedProcess(argv, child.returncode, out, err)
                except subprocess.TimeoutExpired:
                    data = None  # 続きを待つ。入力は 1 回目に渡してある
                if time.monotonic() >= limit:
                    raise TransportError(f"{name} が時間内に終わりません")
                if self.check:
                    self.check()
        except OSError as exc:
            raise TransportError(f"{name} とやり取りできません（{type(exc).__name__}）") from None
        finally:
            if child.poll() is None:
                end_tree(child)

    def ssh(self, remote, stdin=b"", timeout=60):
        done = self.execute([*self.programs["ssh"], *self.options, "-p", str(self.port), "--", self.target, remote], stdin, timeout)
        if done.returncode == 255:  # ssh 自身の失敗
            last = done.stderr.decode("utf-8", "replace").strip().splitlines()[-1:]
            raise TransportError(f"ssh でつながりません{': ' + last[0][:300] if last else ''}")
        return done

    def prepare(self, bundle, tag, left=lambda most: most):
        try:  # 復旧のとき、動いている道具を上書きしない
            if self.call("init", tag=tag, timeout=left(60))["agent"] == digest_of(agent_bytes()):
                self.call("have", expect=bundle.digest, timeout=left(600))
                return
        except TransportError:
            raise
        except JobError:
            pass
        done = self.ssh(f"umask 077 && mkdir -p {shlex.quote(self.root + '/incoming')}", timeout=left(60))
        require(done.returncode == 0, "実行先に作業場所を作れません")
        with tempfile.TemporaryDirectory(prefix="gpujob-") as folder:
            (Path(folder) / "agent.py").write_bytes(agent_bytes())
            self.send(folder, ["agent.py"], "", left(600))
        self.send(bundle.folder, ["manifest.json"], "", left(600))
        self.call("init", tag=tag, timeout=left(60))

    def call(self, command, stdin=None, timeout=60, **options):
        words = [self.python, f"{self.root}/agent.py", *self.arguments(command, stdin, options)]
        done = self.ssh(shlex.join(words), b"" if stdin is None else json.dumps(stdin).encode(), timeout)
        return self.reply(done.returncode, done.stdout, done.stderr)

    def transfer(self, words, folder, timeout):
        """手元の側はフォルダーへ移って名前だけで渡す（Windows の C: を接続先と読ませない）。"""
        if self.copy == "rsync":
            shell = shlex.join([*self.programs["ssh"], *self.options, "-p", str(self.port)])
            argv = [*self.programs["rsync"], "--partial", "-e", shell, "--", *words]
        else:
            argv = [*self.programs["scp"], "-q", *self.options, "-P", str(self.port), "--", *words]
        done = self.execute(argv, timeout=timeout, cwd=folder)
        if done.returncode:
            last = done.stderr.decode("utf-8", "replace").strip().splitlines()[-1:]
            raise TransportError(f"{self.copy} が失敗しました（終了コード {done.returncode}）{': ' + last[0][:300] if last else ''}")

    def send(self, folder, names, sub, timeout=600):
        dest = f"{self.root}/{sub}/" if sub else f"{self.root}/"
        self.transfer([*(f"./{name}" for name in names), f"{self.copy_target}:{dest}"], folder, timeout)

    def fetch(self, sub, names, folder, timeout=600):
        self.transfer([*(f"{self.copy_target}:{self.root}/{sub}/{name}" for name in names), "./"], folder, timeout)
