"""提供元の口。作る・つなぐ・状態を読む・期限を延ばす・止める、をそろえる。

状態は starting / running / stopped / gone。読めないときは TransportError にし、「止まった」とは決して言わない。
"""

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .agent import LIVE, JobError, require
from .common import TransportError, fields, money, plain
from .links import REMOTE_PATH, LocalLink, SshLink


class NotReady(JobError):
    """まだ準備中。待てばよい。"""


class NotCreated(JobError):
    """作られていないと確かに分かる失敗。"""


class PriceChanged(JobError):
    """見積もりより高い単価で作られた。"""


def argv_of(value, where):
    require(isinstance(value, list) and value and all(isinstance(w, str) and w for w in value), f"{where} は引数の配列です")
    return value


class Provider:
    paid = False       # この道具が起動の課金を扱うか
    can_list = False   # 提供元に一覧を聞けるか
    machine = False    # state が機械そのものの状態か（False なら命令の状態）
    capacity_wait = 5.0
    settle = 0.0       # 返事の無い作成の要求が、あとから通るかもしれない秒数。0 なら、返事が無ければ作られていない
    stopped = ("stopped", "gone")  # 止まったと認める状態
    key_id = known_key = None
    image_used = False
    check_gpu = True

    def __init__(self, config):
        self.config = config
        self.container = config.get("container") and argv_of(config["container"], "container")
        self.extra = {k: config[k] for k in ("nvidia_smi",) if k in config}

    def check(self, contract):
        require(not self.container or contract["image"], "container を使うには契約の image が要ります")

    def before_post(self, unsure=False):
        """作成の要求を送る直前に、送り直しも含めて毎回呼ぶ。止めるべきなら例外を出す（呼ぶ側が差し替える）。

        unsure は、返事の分からない要求が前にあるか。False なら、ここまでの要求は全部、確かに断られている。
        """

    def connect(self, ident, folder) -> Any:
        raise NotImplementedError

    def renew(self, ident, until_ms):
        """提供元の側の自動停止の期限を延ばす。無い提供元では何もしない。"""

    def cleanup(self, ident, tag):
        """回収を終えた、自分の作業場所だけを片付ける。できなくても結果には影響しない。"""

    def job_state(self, ident):
        got = self.connect(ident, None).call("poll")
        state = got["state"]
        if state == "supervisor_lost":
            raise TransportError("見張り役が落ちていて、命令が止まったか分かりません")
        if state not in LIVE and not got.get("cleared", True):
            raise TransportError("命令は終わりましたが、子のプロセスかコンテナが残っているおそれがあります")
        return "running" if state in LIVE else "stopped"


class LocalProvider(Provider):
    """手元の別のプロセスで本当に命令を動かす。課金なし。通し試験と、手元の GPU での実行に使う。"""

    name = "local"

    def __init__(self, config):
        fields(config, "提供元の設定", ["provider"], ["root", "container", "nvidia_smi", "check_gpu"])
        super().__init__(config)
        self.root = plain(config.get("root", "projects/gpu_jobs"))
        self.config = {**config, "root": str(self.root)}   # 台帳に残す。別のフォルダーから止めても同じ場所を見る
        self.check_gpu = config.get("check_gpu", False)

    def quote(self, contract):
        self.check(contract)
        return {"per_hour": None, "source": "課金なし（手元のプロセス）", "gpu": [], "notes": [] if self.container else [
            "契約の image は使わず、この PC の環境で動かします"]}

    def create(self, tag, label, contract, quote, until_ms):
        (self.root / tag).mkdir(parents=True)
        return {"id": tag, "per_hour": None}

    def connect(self, ident, folder):
        require((self.root / ident).is_dir(), "作業場所がありません")
        return LocalLink(self.root / ident)

    def state(self, ident):
        if not (self.root / ident).exists():
            return "gone"
        return self.job_state(ident) if (self.root / ident / "agent.py").exists() else "stopped"

    def stop(self, ident):
        if (self.root / ident / "agent.py").exists():
            self.connect(ident, None).call("stop", timeout=90)

    def cleanup(self, ident, tag):
        try:
            self.connect(ident, None).call("clean", tag=tag)
            shutil.rmtree(self.root / ident, ignore_errors=True)
        except JobError:
            pass


class SshProvider(Provider):
    """利用者が用意した機械。借りた機械なら、止める・状態を読むための外部プログラムを指定してもらう。"""

    name = "ssh"

    def __init__(self, config):
        fields(config, "提供元の設定", ["provider", "host", "root"],
               ["user", "port", "identity_file", "python", "copy", "options", "programs", "container", "nvidia_smi", "check_gpu",
                "per_hour", "stop_command", "state_command"])
        super().__init__(config)
        require(REMOTE_PATH.fullmatch(str(config["root"])), "root は英数字と ._- だけの絶対パスです")
        self.check_gpu = config.get("check_gpu", True)
        self.rate = money(config["per_hour"], "per_hour") if config.get("per_hour") is not None else None
        self.paid = self.machine = bool(self.rate)
        self.commands = {k: argv_of(config[k], k) for k in ("stop_command", "state_command") if k in config}
        require(not self.paid or len(self.commands) == 2,
                "課金のある機械には stop_command と state_command が要ります（止めたことを確かめるため）")

    def quote(self, contract):
        self.check(contract)
        notes = [] if self.container else ["契約の image は使わず、接続先の環境で動かします"]
        if not self.paid:
            notes.append("接続先の機械そのものは止めません。借りた機械なら per_hour と停止の命令を指定してください")
        return {"per_hour": self.rate, "source": "利用者の指定", "gpu": [], "notes": notes}

    def create(self, tag, label, contract, quote, until_ms):
        return {"id": tag, "per_hour": self.rate}

    def connect(self, ident, folder):
        c = self.config
        return SshLink(c["host"], f"{c['root']}/{ident}", c.get("user"), c.get("port", 22), c.get("identity_file"),
                       c.get("python", "python3"), c.get("options", ()), c.get("programs"), c.get("copy", "scp"))

    def external(self, name):
        try:
            done = subprocess.run(self.commands[name], capture_output=True, stdin=subprocess.DEVNULL, timeout=120, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TransportError(f"{name} を実行できません（{type(exc).__name__}）") from None
        if done.returncode:
            raise TransportError(f"{name} が終了コード {done.returncode} で終わりました")
        return done.stdout.decode("utf-8", "replace").strip()

    def state(self, ident):
        if self.paid:
            word = self.external("state_command").lower()
            if word not in ("starting", "running", "stopped", "gone"):
                raise TransportError("state_command は starting / running / stopped / gone のどれかを出してください")
            return word
        try:
            return self.job_state(ident)
        except TransportError:
            raise
        except JobError:  # agent.py がまだ無い = 何も始めていない。無いことも読んで確かめる
            link = self.connect(ident, None)
            if link.ssh(f"test -e {link.root}/agent.py").returncode == 1:
                return "gone"
            raise

    def stop(self, ident):
        try:
            self.connect(ident, None).call("stop", timeout=90)
        except JobError:
            if not self.paid and self.state(ident) != "gone":
                raise
        if self.paid:
            self.external("stop_command")

    def cleanup(self, ident, tag):
        if self.paid:
            return
        try:
            link = self.connect(ident, None)
            link.call("clean", tag=tag)
            link.ssh(f"rm -f {link.root}/agent.py && rmdir {link.root}")
        except JobError:
            pass


def build(config, per_hour=None):
    require(isinstance(config, dict) and isinstance(config.get("provider"), str), "提供元の設定に provider が要ります")
    require(re.fullmatch("[a-z]+", config["provider"]), "provider が不正です")
    from .runpod import RunPodProvider
    table = {p.name: p for p in (LocalProvider, SshProvider, RunPodProvider)}
    require(config["provider"] in table, f"provider は {', '.join(sorted(table))} のどれかです（Colab は colab-export）")
    if per_hour is not None:
        config = {**config, "per_hour": per_hour}
    if config["provider"] == "local" and "root" not in config:
        config = {**config, "root": str(Path("projects/gpu_jobs").resolve())}
    return table[config["provider"]](config)
