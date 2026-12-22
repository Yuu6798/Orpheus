"""命令と、その子孫とコンテナを止めて、残っていないことを確かめる。

実行先へは agent.py の中に埋め込んで送るので、ここも標準ライブラリだけ・Python 3.8 以上で、ほかの部品を使わずに書く。
"""

import os
import signal
import subprocess
import time
from pathlib import Path

WINDOWS = os.name == "nt"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PROC = Path("/proc")
ROOM_ENV = "GPUJOB_ROOM"  # 命令とその子孫の環境変数に残る、この作業場所の印


def stat_of(pid):
    """/proc の stat の、名前より後ろ（名前には空白も括弧も入るので、最後の閉じ括弧から後ろを読む）。

    0 状態・2 グループ・3 セッション・19 開始時刻。無ければ None。
    """
    try:
        words = (PROC / str(pid) / "stat").read_text(errors="replace").rpartition(")")[2].split()
        return words if len(words) > 19 else None
    except OSError:
        return None


def boot():
    try:
        return (PROC / "sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def pid_mark(pid):
    """同じ番号の別のプロセスを間違えて止めないための印。PC の起動と開始時刻（Linux だけ）。"""
    words = stat_of(pid)
    return f"{words[19]}@{boot()}" if words else None


def relatives(pid, mark, room, sure, known=()):
    """命令とその子孫で、まだ動いているもの {番号: 印} と、自分のものか分からないものがあるか。

    親が先に終わっても子孫は残る。命令のグループかセッションに居るもの、環境変数に作業場所の印を持つものを探す。
    番号 pid は、そのグループかセッションに誰か居る間は使い回されない。だから別の印のプロセスが pid を持っていれば、元の
    グループにはもう誰も居ない。pid を誰も持っていないときは、一度使い回された後かもしれないので、環境変数の印が無い
    ものには触らない（sure は、命令が終わった直後に見張り役自身が調べるとき。使い回される間が無い）。known は、前に自分のものと
    確かめた (番号, 印)。
    """
    leader = pid_mark(pid)
    reused = None not in (leader, mark) and leader != mark
    entry, found, doubt = f"{ROOM_ENV}={room}".encode(), {}, False
    for name in os.listdir(PROC):
        words = stat_of(name) if name.isdigit() and int(name) != os.getpid() else None
        if words is None:
            continue
        # 終わって片付けを待つだけのもの（ゾンビ）は数えない。片付け役の init が無いコンテナでは、いつまでも残る。
        # 主スレッドだけが終わり、ほかのスレッドが動いているときも Z になるので、スレッドの数も見る。
        try:
            if words[0] in "ZXx" and len(os.listdir(PROC / name / "task")) < 2:
                continue
            ours = entry in (PROC / name / "environ").read_bytes().split(b"\0")
        except OSError:
            ours = False
        grouped, seen = not reused and str(pid) in words[2:4], f"{words[19]}@{boot()}"
        if ours or (int(name), seen) in known or (grouped and (sure or leader is not None)):
            found[int(name)] = seen
        elif grouped:
            doubt = True
    if not reused and not WINDOWS:
        try:
            os.killpg(pid, 0)
        except PermissionError:  # 見えないが、別の利用者として動いているものがいる
            doubt = True
        except ProcessLookupError:
            pass
    return found, doubt


def listed(room):
    """/proc の無い OS（macOS）で、環境変数に作業場所の印を持つもの {番号: 開始時刻}。調べられなければ None。

    別のセッションへ移った子孫は、命令のグループを見ても分からない。ps -E は、自分のプロセスの環境変数をコマンドの後ろに出す
    （OS に付属のプログラムの環境変数は、OS が見せない）。
    """
    try:
        # この ps 自身を数えないよう、印の無い環境変数で呼ぶ
        seen = subprocess.run(["ps", "-A", "-E", "-ww", "-o", "pid=,lstart=,command="], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=20, check=False,
                              env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C"})
    except (OSError, subprocess.TimeoutExpired):
        return None
    if seen.returncode:
        return None
    entry, found, pid, began = f" {ROOM_ENV}={room} ".encode(), {}, 0, b""
    for line in seen.stdout.splitlines():
        words = line.split(None, 6)
        if len(words) > 5 and words[0].isdigit() and words[4].count(b":") == 2:  # 環境変数の値の改行で、行が分かれることがある
            pid, began = int(words[0]), b" ".join(words[1:6])
        if pid and pid != os.getpid() and entry in b" " + line + b" ":
            found[pid] = began
    return found


def kill_tree(pid, mark, room, grace=5.0, sure=False):
    """命令と子孫を全部止める。誰も残っていないと確かめられたときだけ True。"""
    if WINDOWS or not pid:
        return False
    linux, asked, known, calm, puzzled, began = stat_of("self") is not None, set(), set(), 0, 0, time.monotonic()
    before = (mark or "").rpartition("@")[2]
    if linux and before and boot() and before != boot():
        return True  # PC ごと起動し直されている
    if not (sure or (linux and mark)):
        return False
    while time.monotonic() - began < grace + 5:
        sig = signal.SIGTERM if time.monotonic() - began < grace else signal.SIGKILL
        try:
            os.waitpid(pid, os.WNOHANG)  # 自分の子なら、終わったものを片付ける
        except ChildProcessError:
            pass
        doubt = False
        if linux:
            found, doubt = relatives(pid, mark, room, sure, known)
            known.update(found.items())
        else:
            try:
                os.killpg(pid, 0)
                found = {pid: None}
            except ProcessLookupError:
                found = {}
            except PermissionError:  # 終わったばかりの親だけのときもこうなる。片付くまで読み直す
                found = {pid: None}
            strays = listed(room)
            doubt = strays is None
            found = {**(strays or {}), **found}
        # 数えている間に生まれたものを見落とさないよう、2 回続けて見る
        calm = 0 if found or doubt else calm + 1
        puzzled += bool(doubt and not found)  # 入れ替わりの一瞬だけ印が読めないことがある
        if calm == 2 or puzzled == 20:
            return calm == 2
        for one, seen in found.items():
            if (one, sig) in asked and sig == signal.SIGTERM:
                continue
            asked.add((one, sig))
            try:
                if seen is None:
                    os.killpg(pid, sig)
                elif not linux:
                    os.kill(one, sig)  # 番号は、たった今 ps で見たもの
                elif pid_mark(one) == seen:
                    os.kill(one, sig)
            except (ProcessLookupError, PermissionError):
                pass
        time.sleep(0.05)
    return False


class WindowsJob:
    """見張り役ごと 1 つのジョブ（OS の囲い）に入れる。命令の子孫は必ず中に生まれ、見張り役が落ちれば OS が全部止める。"""

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        load = getattr(ctypes, "WinDLL", None)
        if load is None:
            raise OSError("ジョブは Windows にしか無い")
        self.c, self.api = ctypes, load("kernel32")
        for name, kinds in (("CreateJobObjectW", "HH"), ("GetCurrentProcess", ""), ("OpenProcess", "DDD"), ("CloseHandle", "H"),
                            ("AssignProcessToJobObject", "HH"), ("TerminateProcess", "HD"),
                            ("SetInformationJobObject", "HDHD"), ("QueryInformationJobObject", "HDHDH")):
            getattr(self.api, name).argtypes = [wintypes.HANDLE if k == "H" else wintypes.DWORD for k in kinds]
            getattr(self.api, name).restype = wintypes.HANDLE
        self.job = self.api.CreateJobObjectW(None, None)
        limits = (ctypes.c_uint32 * (36 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28))()
        limits[4] = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        self.ok = bool(self.job and self.api.SetInformationJobObject(self.job, 9, limits, ctypes.sizeof(limits))
                       and self.api.AssignProcessToJobObject(self.job, self.api.GetCurrentProcess()))

    def others(self):
        """中に居る、見張り役以外の番号。読めなければ None。"""
        rows = (self.c.c_size_t * 4097)()
        if not self.api.QueryInformationJobObject(self.job, 3, rows, self.c.sizeof(rows), None):
            return None
        head = self.c.cast(rows, self.c.POINTER(self.c.c_uint32))
        start = 8 // self.c.sizeof(self.c.c_size_t)
        return [p for p in rows[start:start + head[1]] if p != os.getpid()]

    def clear(self, wait=10.0):
        limit = time.monotonic() + wait
        while self.ok and time.monotonic() < limit:
            left = self.others()
            if left == []:
                return True
            for pid in left or []:
                handle = self.api.OpenProcess(1, 0, pid)
                if handle:
                    self.api.TerminateProcess(handle, 1)
                    self.api.CloseHandle(handle)
            time.sleep(0.05)
        return False


def remove_container(tool, name):
    """コンテナを消し、一覧に無いことを読み直す。コンテナの中のものは、命令の子孫ではないので別に止める。"""
    quiet: dict = {"stdin": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "timeout": 20, "check": False}
    for _ in range(2):
        try:
            subprocess.run([*tool, "rm", "-f", name], stdout=subprocess.DEVNULL, **quiet)
            seen = subprocess.run([*tool, "ps", "-a", "--filter", f"name={name}", "--format", "{{.ID}}"], stdout=subprocess.PIPE, **quiet)
            if seen.returncode == 0 and not seen.stdout.strip():
                return True
        except (OSError, subprocess.TimeoutExpired):
            pass
        time.sleep(0.5)
    return False


def end_tree(child):
    """自分が起動した、まだ終わっていない外部プログラムを、子ごと止める。"""
    try:
        if WINDOWS:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(child.pid)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=False)
        else:
            os.killpg(child.pid, signal.SIGKILL)
    except (OSError, subprocess.TimeoutExpired):
        pass
    child.kill()
    child.wait()
