"""実行先で動く側。標準ライブラリだけ・Python 3.8 以上で書く。

送るときは、下の processes の import を processes.py の中身に置き換えて 1 ファイルにする（bundle.agent_bytes）。

手元の側も、分割・照合・署名・伏せ字の部品をここから import する（両側で食い違わせない）。
"""

import argparse
import base64
import hashlib
import hmac
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

if __package__:
    from .processes import NO_WINDOW, ROOM_ENV, WINDOWS, WindowsJob, end_tree, kill_tree, pid_mark, remove_container
else:
    from processes import NO_WINDOW, ROOM_ENV, WINDOWS, WindowsJob, end_tree, kill_tree, pid_mark, remove_container  # ty: ignore[import-not-found]

MARK = "@@GPUJOB "
RESULT_VERSION = "gpu-job-result/0.1"
CHUNK = 1024 * 1024
LOG_LIMIT = 50 * CHUNK
RESERVED = {"con", "prn", "aux", "nul"} | {f"{n}{i}" for n in ("com", "lpt") for i in range(1, 10)}
LIVE = ("running", "sealing")
SILENT = 30  # 見張り役の印がこの秒数だけ途絶えたら、落ちたとみなす


class JobError(Exception):
    """利用者に見せる理由。鍵や URL を入れない。"""


def require(ok, message):
    if not ok:
        raise JobError(message)


# ---- 名前・JSON・署名 ----

def safe_path(name):
    """どの OS でも同じ場所を指す、安全な相対パスだけを通す。"""
    require(isinstance(name, str) and 0 < len(name) <= 240, "相対パスは 1〜240 文字で指定してください")
    require(unicodedata.normalize("NFC", name) == name, f"名前を NFC に直してください: {name!r}")
    for piece in name.split("/"):
        require(piece not in ("", ".", "..") and not re.search(r'[\x00-\x1f\x7f<>:"|?*\\]', piece)
                and piece[-1] not in " ." and piece.split(".")[0].strip().lower() not in RESERVED,
                f"安全な相対パスではありません: {name!r}")
    return name


def unique_paths(names):
    """大文字小文字を区別しない先で重なる名前と、ファイルとフォルダーの衝突を断る。"""
    seen = {}
    for name in names:
        key = name.casefold()
        require(key not in seen, f"名前が重なります: {name!r}")
        seen[key] = name
    for key in seen:
        parts = key.split("/")
        for i in range(1, len(parts)):
            require("/".join(parts[:i]) not in seen, f"ファイルとフォルダーの名前が重なります: {seen[key]!r}")


def is_link(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def walk(top):
    """リンクをたどらず、(相対パス, パス, 種類) を名前順に返す。リンクと特殊ファイルは断る。"""
    top = Path(top)
    pending = [("", top)]
    while pending:
        base, folder = pending.pop()
        entries = sorted(os.scandir(folder), key=lambda e: e.name)
        if not entries and base:
            yield base, folder, "empty"
        for entry in entries:
            info = os.lstat(entry.path)
            name = f"{base}/{entry.name}" if base else entry.name
            require(not is_link(info), f"リンクは渡せません: {name!r}")
            if stat.S_ISDIR(info.st_mode):
                pending.append((name, Path(entry.path)))
            else:
                require(stat.S_ISREG(info.st_mode), f"通常のファイルではありません: {name!r}")
                yield name, Path(entry.path), "file"


def encode(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False) + "\n").encode("utf-8")


def digest_of(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            value.update(block)
    return value.hexdigest()


def sign(key, kind, data):
    return hmac.new(key, kind.encode() + b"\0" + data, hashlib.sha256).hexdigest()


def run_key(key, tag):
    """ジョブの鍵そのものは実行先へ渡さない。1 回の起動だけに使う鍵を作る。"""
    return hmac.new(key, b"gpu-job-run\0" + tag.encode(), hashlib.sha256).digest()


def write_file(path, data):
    """読み手が途中の内容を見ない置き換え。Windows で読み手が開いている間は少し待つ。"""
    path = Path(path)
    temp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temp.write_bytes(data)
    for attempt in range(50):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.02)


def read_json(path, default=None):
    for attempt in range(50):
        try:
            return json.loads(Path(path).read_bytes().decode("utf-8"))
        except FileNotFoundError:
            return default
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.02)


# ---- 分割と復元 ----

def part_name(index):
    return f"{index:05d}.part"


def pack_blob(items, target, part_bytes, on_block=None):
    """(相対パス, 実ファイル) を順につないで決まった大きさに切る。中身の一覧と断片の一覧を返す。"""
    target = Path(target)
    files, parts = [], []
    out: Any = None
    part: Any = None
    room = 0

    def close():
        out.close()
        parts[-1]["sha256"] = part.hexdigest()

    try:
        for name, path in items:
            size = os.stat(path).st_size
            whole, count = hashlib.sha256(), 0
            with open(path, "rb") as stream:
                while True:
                    if out is None or room == 0:
                        if out is not None:
                            close()
                        parts.append({"name": part_name(len(parts)), "bytes": 0})
                        out, part, room = open(target / parts[-1]["name"], "xb"), hashlib.sha256(), part_bytes  # noqa: SIM115 （断片が終わった所で閉じる）
                    block = stream.read(min(CHUNK, room))
                    if not block:
                        break
                    if on_block:
                        on_block(name, count, block)
                    whole.update(block)
                    part.update(block)
                    out.write(block)
                    count += len(block)
                    room -= len(block)
                    parts[-1]["bytes"] += len(block)
            require(count == size, f"読み取り中に大きさが変わりました: {name!r}")
            files.append({"path": name, "bytes": size, "sha256": whole.hexdigest()})
        if out is not None:
            close()
    finally:
        if out is not None:
            out.close()
    if parts and parts[-1]["bytes"] == 0:  # 最後が空のファイルなら、空の断片は要らない
        (target / parts.pop()["name"]).unlink()
    return files, parts


def unpack_blob(files, parts, source, dest, consume=False):
    """断片から元のファイルを作り、1 つずつ sha256 を確かめる。dest は空であること。"""
    source, dest = Path(source), Path(dest)
    unique_paths([safe_path(row["path"]) for row in files])
    require(sum(r["bytes"] for r in files) == sum(p["bytes"] for p in parts), "一覧と断片の合計が合いません")
    queue = list(parts)
    stream = None
    try:
        for row in files:
            path = dest.joinpath(*row["path"].split("/"))
            path.parent.mkdir(parents=True, exist_ok=True)
            value, left = hashlib.sha256(), row["bytes"]
            with open(path, "xb") as out:
                while left:
                    if stream is None:
                        require(queue, "断片が足りません")
                        stream = open(source / queue[0]["name"], "rb")  # noqa: SIM115 （断片が終わった所で閉じる）
                    block = stream.read(min(CHUNK, left))
                    if not block:
                        stream.close()
                        stream = None
                        done = queue.pop(0)
                        if consume:
                            (source / done["name"]).unlink()
                        continue
                    value.update(block)
                    out.write(block)
                    left -= len(block)
            require(value.hexdigest() == row["sha256"], f"内容が記録と違います: {row['path']!r}")
    finally:
        if stream is not None:
            stream.close()


def check_parts(rows):
    require(isinstance(rows, list) and len(rows) <= 100_000, "断片の一覧が不正です")
    for i, row in enumerate(rows):
        require(isinstance(row, dict) and row.get("name") == part_name(i) and type(row.get("bytes")) is int
                and row["bytes"] > 0 and re.fullmatch("[0-9a-f]{64}", str(row.get("sha256"))), "断片の一覧が不正です")


def missing(rows, incoming, ready):
    """届いた断片のうち正しいものだけを ready へ移し、まだ足りない名前を返す。途中で切れた断片は残らない。"""
    incoming, ready = Path(incoming), Path(ready)
    ready.mkdir(parents=True, exist_ok=True)
    left = []
    for row in rows:
        if (ready / row["name"]).is_file():
            continue
        path = incoming / row["name"]
        if path.is_file() and path.stat().st_size == row["bytes"] and file_digest(path) == row["sha256"]:
            os.replace(path, ready / row["name"])
        else:
            left.append(row["name"])
    return left


# ---- 秘密の値を消す ----

class Redactor:
    """流れてくるログから値を消す。値が 2 回の読み取りにまたがっても漏らさない。"""

    def __init__(self, values):
        self.values = sorted({v if isinstance(v, bytes) else v.encode("utf-8") for v in values if v}, key=len, reverse=True)
        self.any = re.compile(b"|".join(map(re.escape, self.values)))
        self.rest = b""

    def feed(self, block, last=False):
        data, out, at = self.rest + block, [], 0
        if not self.values:
            return data
        while True:
            # 値の途中まで届いた所からは、続きが来るまで出さない（短い値が長い値の中にあっても、長い方を優先する）
            hold = len(data) if last else next((i for i in range(max(at, len(data) - len(self.values[0]) + 1), len(data))
                                                if any(len(v) > len(data) - i and v.startswith(data[i:]) for v in self.values)),
                                               len(data))
            hit = self.any.search(data, at)
            if not hit or hit.start() >= hold:
                self.rest = data[hold:]
                return b"".join([*out, data[at:hold]])
            out += [data[at:hit.start()], b"***"]
            at = hit.end()

    def text(self, value):
        return Redactor(self.values).feed(value.encode("utf-8", "replace"), last=True).decode("utf-8", "replace")


# ---- 物置き（S3 互換など）を経由する受け渡し ----

def direct_opener():
    """別の場所への転送に従わない。鍵や署名を付けたまま、知らない相手へ送らないため。"""
    import urllib.request  # 読み込みが重いので、通信するときだけ

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    return urllib.request.build_opener(NoRedirect)


def checked_url(url):
    try:
        where = urlsplit(url)
        host = where.hostname
    except ValueError:
        host = None
    require(host and (where.scheme == "https" or (where.scheme == "http" and host in ("127.0.0.1", "localhost", "::1"))),
            "URL は https で指定してください")
    return url


class Halted(JobError):
    """やり直しても無駄な終わり（期限・停止の指示）。"""


class Watch:
    """転送の途中で、期限と停止の指示を 1 秒に 1 回まで見る。check は、止めるべきなら例外を出す。"""

    def __init__(self, limit=None, check=None):
        self.limit, self.check, self.next = limit, check, 0.0

    def __call__(self):
        now = time.monotonic()
        if self.limit is not None and now >= self.limit:
            raise Halted("転送が時間内に終わりません")
        if self.check and now >= self.next:
            self.check()
            self.next = time.monotonic() + 1

    def left(self, most):
        return most if self.limit is None else max(0.1, min(most, self.limit - time.monotonic()))

    def sleep(self, seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            self()
            time.sleep(self.left(max(0.0, min(0.5, until - time.monotonic()))))
        self()


class Watched:
    """送る中身を読むたびに watch を呼ぶ。"""

    def __init__(self, stream, watch):
        self.stream, self.watch = stream, watch

    def read(self, size=-1):
        self.watch()
        return self.stream.read(size)


def run_mover(argv, env, watch, timeout=1800):
    until = time.monotonic() + timeout
    group: dict = {} if WINDOWS else {"start_new_session": True}
    try:
        done = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, **group)
    except OSError as exc:
        raise JobError(f"転送の外部プログラムを実行できません（{type(exc).__name__}）") from None
    try:
        while done.poll() is None:
            watch()
            require(time.monotonic() < until, "転送の外部プログラムが時間内に終わりません")
            try:
                done.wait(0.2)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if done.poll() is None:
            end_tree(done)
    require(done.returncode == 0, f"転送の外部プログラムが終了コード {done.returncode} で終わりました")


def move_part(leg, index, file, upload, env=None, watch=None):
    """1 断片を送る・受け取る。leg は {"urls": [...]} か {"command": [...]}。URL は署名を含むので表示しない。"""
    file, watch = Path(file), watch or Watch()
    if "command" in leg:
        return run_mover([a.replace("{file}", str(file)).replace("{name}", file.name) for a in leg["command"]], env, watch)
    require(index < len(leg["urls"]), f"事前署名 URL が足りません（断片 {index + 1} 個目が無い）")
    url = checked_url(leg["urls"][index])
    import http.client
    import urllib.error
    import urllib.request
    opener = direct_opener()
    try:
        if upload:
            with open(file, "rb") as stream:
                body: Any = Watched(stream, watch)
                request = urllib.request.Request(url, data=body, method="PUT", headers={
                    "Content-Length": str(file.stat().st_size), "Content-Type": "application/octet-stream"})
                opener.open(request, timeout=watch.left(300)).close()
            return
        # 途中まで届いていれば続きから。範囲指定を無視する相手なら最初から書き直す。
        have = file.stat().st_size if file.is_file() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        with opener.open(urllib.request.Request(url, headers=headers), timeout=watch.left(300)) as reply:
            with open(file, "ab" if have and reply.status == 206 else "wb") as out:
                for block in iter(lambda: reply.read1(CHUNK), b""):  # 届いた分ずつ。遅い相手でも途中で見られる
                    out.write(block)
                    watch()
        require(reply.length in (None, 0), "物置きからの受け取りが途中で切れました")
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and file.is_file():
            file.unlink()
        raise JobError(f"物置きが HTTP {exc.code} を返しました") from None
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise JobError(f"物置きと通信できません（{type(exc).__name__}）") from None


def move_all(leg, rows, folder, ready, upload, env=None, tries=3, wait=1.0, sent=None, limit=None, check=None):
    """全断片を運ぶ。受け取る側は sha256 が合ったものだけを ready へ移し、合わないものだけをやり直す。

    limit（monotonic の時刻）と check は、断片の間・やり直しの待ち・1 断片の途中で見る。
    """
    folder, watch = Path(folder), Watch(limit, check)
    order = {row["name"]: i for i, row in enumerate(rows)}
    if upload:
        sent = Path(sent or folder / "sent.json")
        done = set(read_json(sent, []))
        for row in rows:
            if row["name"] in done:
                continue
            for attempt in range(tries):
                watch()
                try:
                    move_part(leg, order[row["name"]], folder / row["name"], True, env, watch)
                    break
                except Halted:
                    raise
                except JobError:
                    if attempt == tries - 1:
                        raise
                    watch.sleep(wait * 2 ** attempt)
            done.add(row["name"])
            write_file(sent, encode(sorted(done)))
        return
    folder.mkdir(parents=True, exist_ok=True)
    error = None
    for attempt in range(tries):
        left = missing(rows, folder, ready)
        if not left:
            return
        if attempt:
            watch.sleep(wait * 2 ** (attempt - 1))
        size = {row["name"]: row["bytes"] for row in rows}
        for name in left:
            watch()
            path = folder / name
            if path.is_file() and path.stat().st_size >= size[name]:
                path.unlink()  # 大きさは足りるのに中身が違う。続きからでは直らない
            try:
                move_part(leg, order[name], path, False, env, watch)
            except Halted:
                raise
            except JobError as exc:
                error = exc
    left = missing(rows, folder, ready)
    if left:
        raise error or JobError(f"断片 {len(left)} 個の sha256 が合いません")


# ---- 実行先の作業場所 ----

class Room:
    """<実行先の場所>/<札>/ の中。ここから外は触らない。"""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest_file = self.root / "manifest.json"
        self.state_file = self.root / "state.json"
        self.work = self.root / "work"
        self.out = self.root / "out"
        self.log = self.root / "log.txt"

    def manifest(self):
        data = self.manifest_file.read_bytes()
        return json.loads(data.decode("utf-8")), digest_of(data)

    def state(self):
        return read_json(self.state_file, {"state": "new"})

    def put(self, **values):
        write_file(self.state_file, encode({**self.state(), **values}))

    def beat(self):
        """見張り役が生きている印。state.json を書き換えると、ほかの書き込みと食い違うので分ける。"""
        file, now = self.root / "beat", time.time()
        with open(file, "ab"):
            pass
        os.utime(file, (now, now))

    def silent(self):
        """見張り役の印が途絶えている。"""
        last = self.state().get("beat", 0)
        try:
            last = max(last, os.stat(self.root / "beat").st_mtime)
        except OSError:
            pass
        return time.time() - last > SILENT

    def lease(self, seconds):
        write_file(self.root / "lease.json", encode({"until": time.time() + seconds}))


def gpus(program=("nvidia-smi",), halted=lambda: False):
    """GPU の名前とメモリ。読めないとき、60 秒で答えないとき、停止の指示が来たときは None。"""
    limit = time.monotonic() + 60
    try:
        asked = subprocess.Popen([*program, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:
        return None
    while True:
        try:
            answer, _ = asked.communicate(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            if halted() or time.monotonic() >= limit:
                asked.kill()
                return None
    if asked.returncode:
        return None
    rows = [line.rsplit(",", 1) for line in answer.decode("utf-8", "replace").splitlines() if "," in line]
    return [{"name": name.strip(), "memory_mib": int(float(size))} for name, size in rows
            if re.fullmatch(r"[0-9.]+", size.strip())]


def gpu_problem(want, found):
    if not want:
        return None
    if found is None:
        return "nvidia-smi で GPU を確認できません"
    if len(found) < want["count"]:
        return f"GPU が {want['count']} 枚必要ですが {len(found)} 枚です"
    floor = want.get("min_vram_gb", 0) * 1024 * 0.93  # 24 GB の製品でも表示は少し小さい
    if any(row["memory_mib"] < floor for row in found[:want["count"]]):
        return f"GPU のメモリが {want['min_vram_gb']} GB に足りません"
    return None


def tree_size(top):
    total = 0
    for base, _, names in os.walk(top):
        for name in names:
            try:
                total += os.lstat(os.path.join(base, name)).st_size
            except OSError:
                pass
    return total


def select_outputs(rules, folder, limit):
    """約束した出力だけを選び、足りないもの・約束と違うものを理由として返す。中身の形式は手元で調べる。"""
    problems, chosen, used = [], [], set()
    found = {name: (path, os.stat(path).st_size) for name, path, kind in walk(folder) if kind == "file"}
    for name in found:
        safe_path(name)
    unique_paths(found)
    for rule in rules:
        top = rule["path"]
        if rule["type"] == "file":
            names = [top] if top in found else []
        else:
            names = sorted(n for n in found if n.startswith(top + "/"))
        if not names:
            if rule["required"]:
                problems.append(f"{top}: 出力がありません")
            continue
        used.update(names)
        size = sum(found[n][1] for n in names)
        if size > rule["max_bytes"]:
            problems.append(f"{top}: {size} バイトで、上限 {rule['max_bytes']} を超えました")
        small = [n for n in names if found[n][1] < rule["min_bytes"]]
        if small:
            problems.append(f"{top}: {len(small)} ファイルが {rule['min_bytes']} バイト未満です（{small[0]}）")
        if rule["type"] == "dir" and not rule["min_files"] <= len(names) <= rule["max_files"]:
            problems.append(f"{top}: {len(names)} ファイルで、{rule['min_files']}〜{rule['max_files']} の範囲外です")
        wrong = [n for n in names if rule["suffixes"] and not n.lower().endswith(tuple(rule["suffixes"]))]
        if wrong:
            problems.append(f"{top}: 拡張子が約束と違います（{wrong[0]}）")
        chosen += [(n, found[n][0]) for n in names]
    total = sum(found[n][1] for n in used)
    if total > limit:
        problems.append(f"出力の合計 {total} バイトが上限 {limit} を超えました")
    return chosen, sorted(set(found) - used), problems


class Supervisor:
    """命令を 1 回だけ動かし、時間・見張り・停止の指示・出力の大きさを見る。"""

    def __init__(self, room, config):
        self.room, self.config = room, config
        self.manifest, self.digest = room.manifest()
        self.contract = self.manifest["contract"]
        self.secrets = config.get("secrets", {})
        self.last_output = time.monotonic()
        self.child: Any = None
        self.container: Any = None
        self.mark: Any = None
        self.job: Any = None

    def environment(self):
        env = {**os.environ, "PYTHONUNBUFFERED": "1", **self.contract["env"], **self.secrets}
        env["JOB_INPUTS"], env["JOB_OUTPUTS"] = str(self.room.work / "inputs"), str(self.room.work / "outputs")
        env["JOB_PROGRESS"] = str(self.room.work / "progress.json")
        env[ROOM_ENV] = str(self.room.root)
        return env

    def command(self, env):
        tool = self.config.get("container")
        inside = "/job" if tool else str(self.room.work)
        swap = {"{inputs}": f"{inside}/inputs", "{outputs}": f"{inside}/outputs"}
        argv = []
        for word in self.contract["command"]:
            word = ("python3" if tool else sys.executable) if word == "{python}" else word
            for old, new in swap.items():
                word = word.replace(old, new)
            argv.append(word)
        if not tool:
            return argv
        self.container = f"gpujob-{self.config['tag']}"
        env.update({"JOB_INPUTS": "/job/inputs", "JOB_OUTPUTS": "/job/outputs", "JOB_PROGRESS": "/job/progress.json"})
        names = ["JOB_INPUTS", "JOB_OUTPUTS", "JOB_PROGRESS", "PYTHONUNBUFFERED", *self.contract["env"], *self.secrets]
        head = [*tool, "run", "--rm", "--name", self.container, "-v", f"{self.room.work}:/job", "-w", "/job"]
        if self.contract["gpu"]:
            head += ["--gpus", "all"]
        # 値は引数に書かず名前だけ渡す（プロセス一覧に出さない）
        return head + [w for name in names for w in ("-e", name)] + [self.contract["image"], *argv]

    def pump(self, stream):
        hide = Redactor(self.secrets.values())
        size = 0
        with open(self.room.log, "ab", buffering=0) as log:
            while True:
                block = os.read(stream.fileno(), 65536)
                self.last_output = time.monotonic()
                clean = hide.feed(block, last=not block)
                if size < LOG_LIMIT:
                    log.write(clean[:LOG_LIMIT - size])
                    if size + len(clean) >= LOG_LIMIT:
                        log.write("\n[ログが上限に達したため、以後は記録しません]\n".encode())
                size += len(clean)
                if not block:
                    return

    def reason_to_stop(self, started):
        limits, stop = self.contract["limits"], self.contract["stop"]
        if (self.room.root / "stop").exists():
            return "stopped"
        if time.monotonic() - started >= limits["run_seconds"]:
            return "timed_out"
        if time.time() >= read_json(self.room.root / "lease.json", {"until": 0})["until"]:
            return "lease_expired"
        quiet = stop["stall_seconds"]
        if quiet and time.monotonic() - self.last_output >= quiet:
            try:
                if time.time() - os.stat(self.room.work / "progress.json").st_mtime < quiet:
                    return None
            except OSError:
                pass
            return "stalled"
        return None

    def while_sealing(self, *_):
        require(not (self.room.root / "stop").exists(), "停止の指示を受けました")

    def end_child(self):
        """命令と子孫とコンテナを止める。全部終わったと確かめたかを cleared に残す（do_stop と、手元の停止の確認が見る）。"""
        if WINDOWS:
            clear = bool(self.job and self.job.clear())
        else:
            clear = kill_tree(self.child.pid, self.mark, self.room.root, sure=True)
        if self.container:
            clear = remove_container(self.config["container"], self.container) and clear
        self.room.put(cleared=clear)

    def run(self):
        room, contract = self.room, self.contract
        halted = (room.root / "stop").exists
        found = gpus(self.config.get("nvidia_smi", ["nvidia-smi"]), halted) if self.config.get("check_gpu") else None
        info = {"gpus": found, "gpu_checked": bool(self.config.get("check_gpu")),
                "image_used": bool(self.config.get("image_used") or self.config.get("container"))}
        if halted():
            return self.finish("stopped", None, info, [])
        problem = gpu_problem(contract["gpu"], found) if info["gpu_checked"] else None
        if problem:
            return self.finish("gpu_mismatch", None, info, [problem])
        env = self.environment()
        argv = self.command(env)
        group: dict = {"creationflags": NO_WINDOW} if WINDOWS else {"start_new_session": True}
        started = time.monotonic()
        room.put(cleared=False, container=self.container and [self.config["container"], self.container])
        # 印を付けてから指示を見る。do_stop は逆に、指示を置いてから印を見るので、「止まった」と答えたあとに命令が始まることは無い
        if halted():
            room.put(cleared=True)
            return self.finish("stopped", None, info, [])
        try:
            self.child = subprocess.Popen(argv, cwd=room.work, env=env, stdin=subprocess.DEVNULL,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **group)
        except OSError as exc:
            room.put(cleared=True)
            return self.finish("failed", None, info, [f"命令を始められません（{type(exc).__name__}）"])
        self.mark = pid_mark(self.child.pid)
        room.put(child=self.child.pid, child_mark=self.mark)
        reader = threading.Thread(target=self.pump, args=(self.child.stdout,), daemon=True)
        reader.start()
        cause, scan = None, started
        while self.child.poll() is None:
            now = time.monotonic()
            cause = self.reason_to_stop(started)
            if cause is None and now >= scan:  # 出力が多いほど数える間隔を空ける
                if tree_size(room.work / "outputs") > contract["limits"]["max_output_bytes"]:
                    cause = "output_limit"
                scan = time.monotonic() + max(1.0, 20 * (time.monotonic() - now))
            if cause:
                break
            time.sleep(0.1)
        info["run_seconds"] = round(time.monotonic() - started, 3)
        self.end_child()  # 正常に終わっても、残った子プロセスに GPU を持たせない
        code = self.child.wait()
        reader.join(10)
        if cause:
            return self.finish(cause, None, info, [])
        if code:
            return self.finish("failed", code, info, [f"命令が終了コード {code} で終わりました"])
        return self.finish("completed", code, info, [])

    def finish(self, state, code, info, problems):
        """結果の一覧を作ってから終わりにする。成功以外では出力を送らない（ログは残る）。"""
        room = self.room
        room.put(state="sealing")
        files, parts, extra = [], [], []
        shutil.rmtree(room.out, ignore_errors=True)
        (room.out / "parts").mkdir(parents=True)
        if state == "completed":
            try:
                chosen, extra, problems = select_outputs(self.contract["outputs"], room.work / "outputs",
                                                         self.contract["limits"]["max_output_bytes"])
                if not problems:
                    files, parts = pack_blob(chosen, room.out / "parts", self.manifest["part_bytes"],
                                             self.while_sealing)
            except (JobError, OSError) as exc:
                problems = [str(exc)]
            if problems:
                state = "stopped" if (room.root / "stop").exists() else "output_invalid"
                files, parts = [], []
        hide = Redactor(self.secrets.values())
        result = encode({"schema_version": RESULT_VERSION, "tag": self.config["tag"], "job_digest": self.digest,
                         "state": state, "exit_code": code, "problems": [hide.text(p) for p in problems],
                         "undeclared": len(extra), "undeclared_names": extra[:20], "files": files, "parts": parts, **info})
        write_file(room.out / "result.json", result)
        key = self.config.get("key")
        if key:
            write_file(room.out / "result.sig", sign(bytes.fromhex(key), "result", result).encode())
        room.put(state=state, exit_code=code, problems=[hide.text(p) for p in problems], ended=time.time())
        return state


# ---- 手元から呼ばれる命令 ----

def do_init(room, ns, _):
    owner = room.root / ".gpujob"
    if owner.exists():
        require(owner.read_text() == ns.tag, "別のジョブの作業場所です")
    else:
        owner.write_text(ns.tag)
    (room.root / "incoming").mkdir(exist_ok=True)
    return {"agent": file_digest(__file__), "python": sys.version.split()[0]}


def do_have(room, ns, _):
    manifest, digest = room.manifest()
    require(digest == ns.expect, "届いた一覧が手元のものと違います")
    if (room.root / "unpacked").exists():
        return {"missing": []}
    return {"missing": missing(manifest["parts"], room.root / "incoming", room.root / "parts")}


def watching(room, ns):
    """手元の接続が切れても、期限と停止の指示で転送をやめる。"""
    def check():
        if (room.root / "stop").exists():
            raise Halted("停止の指示を受けました")
    return {"limit": time.monotonic() + ns.limit if ns.limit > 0 else None, "check": check}


def do_fetch(room, ns, config):
    manifest, _ = room.manifest()
    if not (room.root / "unpacked").exists():
        move_all(config["leg"], manifest["parts"], room.root / "incoming", room.root / "parts", False,
                 {**os.environ, **config.get("secrets", {})}, **watching(room, ns))
    return {}


def do_unpack(room, ns, _):
    if (room.root / "unpacked").exists():
        return {}
    manifest, digest = room.manifest()
    require(digest == ns.expect, "届いた一覧が手元のものと違います")
    shutil.rmtree(room.work, ignore_errors=True)
    for name in ("inputs", "outputs"):
        (room.work / name).mkdir(parents=True)
    for name in manifest["dirs"]:
        room.work.joinpath("inputs", *safe_path(name).split("/")).mkdir(parents=True, exist_ok=True)
    unpack_blob(manifest["files"], manifest["parts"], room.root / "parts", room.work / "inputs")
    shutil.rmtree(room.root / "parts", ignore_errors=True)
    (room.root / "unpacked").touch()
    return {}


def do_start(room, ns, config):
    """見張り役を切り離して起動する。鍵は標準入力だけで渡し、ファイルにも引数にも書かない。"""
    require((room.root / "unpacked").exists(), "入力がそろっていません")
    require(room.manifest()[1] == ns.expect, "届いた一覧が手元のものと違います")
    try:
        with open(room.root / "started", "x"):
            pass
    except FileExistsError:
        return do_poll(room, ns, config)
    room.lease(ns.lease)
    extra: dict = {"creationflags": NO_WINDOW} if WINDOWS else {"start_new_session": True}
    boss = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--root", str(room.root), "supervise"],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            cwd=str(room.root), close_fds=True, **extra)
    pipe: Any = boss.stdin
    pipe.write(json.dumps(config).encode("utf-8"))
    pipe.close()
    limit = time.monotonic() + 30
    while room.state()["state"] == "new":
        require(boss.poll() is None or room.state()["state"] != "new", "見張り役を起動できません")
        require(time.monotonic() < limit, "見張り役が応答しません")
        time.sleep(0.05)
    return do_poll(room, ns, config)


def do_supervise(room, ns, config):
    room.put(state="running", supervisor=os.getpid(), beat=time.time(), started=time.time())
    ended = threading.Event()

    def beating():
        """命令の間も、後片付けと結果をまとめる間も、同じ間隔で印を付ける。"""
        while not ended.wait(1):
            try:
                room.beat()
            except OSError:
                pass

    threading.Thread(target=beating, daemon=True).start()
    boss = Supervisor(room, config)
    try:
        if WINDOWS:
            boss.job = WindowsJob()
        boss.run()
    except BaseException as exc:
        if boss.child is not None:
            boss.end_child()
        room.put(state="failed", problems=[f"見張り役が失敗しました（{type(exc).__name__}）"], ended=time.time())
        raise
    finally:
        ended.set()
    return {}


def do_poll(room, ns, _):
    if ns.lease and room.state()["state"] in LIVE:
        room.lease(ns.lease)
    state = room.state()
    if state["state"] in LIVE and room.silent():
        state["state"] = "supervisor_lost"
    data = b""
    if ns.offset >= 0 and room.log.exists():
        with open(room.log, "rb") as stream:
            stream.seek(ns.offset)
            data = stream.read(ns.max)
    progress = None
    try:
        progress = json.loads((room.work / "progress.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if not isinstance(progress, dict):
        progress = None
    else:
        progress = {k: progress[k] for k in ("done", "total") if type(progress.get(k)) in (int, float)}
    keep = {k: state[k] for k in ("state", "exit_code", "problems", "cleared") if k in state}
    began = state.get("started")
    return {**keep, "signed": (room.out / "result.sig").exists(), "progress": progress, "log": base64.b64encode(data).decode(),
            "log_bytes": room.log.stat().st_size if room.log.exists() else 0,
            "elapsed": round((state.get("ended") or time.time()) - began, 1) if began else 0}


def do_stop(room, ns, _):
    """止まったことを読み直してから返す。確かめられなければ stopped: false。"""
    (room.root / "stop").touch()
    limit = time.monotonic() + ns.wait
    while time.monotonic() < limit:
        state = room.state()
        if state["state"] not in LIVE:
            if state["state"] == "new" and (room.root / "started").exists():
                time.sleep(0.1)
                continue
            if state.get("cleared", True):
                return {"stopped": True, "state": state["state"]}
            break  # 命令は終わったが、子孫かコンテナが残っている
        if room.silent():
            break
        time.sleep(0.1)
    # 見張り役が落ちたか、止め切れなかった。命令・子孫・コンテナを自分で止め、誰も残っていないと確かめたときだけ「止まった」
    state = room.state()
    clear = state.get("cleared", not state.get("child")) or kill_tree(state.get("child"), state.get("child_mark"), room.root)
    if state.get("container"):
        clear = remove_container(*state["container"]) and clear
    if clear:
        room.put(cleared=True, **({"state": "stopped", "ended": time.time()} if state["state"] in LIVE else {}))
    return {"stopped": clear, "state": room.state()["state"]}


def do_push(room, ns, config):
    result = read_json(room.out / "result.json")
    require(result, "結果がありません")
    move_all(config["leg"], result["parts"], room.out / "parts", None, True, {**os.environ, **config.get("secrets", {})},
             **watching(room, ns))
    return {"parts": len(result["parts"])}


def do_clean(room, ns, _):
    require((room.root / ".gpujob").read_text() == ns.tag, "別のジョブの作業場所です")
    require(room.state()["state"] not in LIVE and room.state().get("cleared", True), "動作中の作業場所は消せません")
    for path in room.root.iterdir():
        if path.name != Path(__file__).name:
            shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
    return {}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--expect", default="")
    parser.add_argument("--lease", type=float, default=0)
    parser.add_argument("--offset", type=int, default=-1)
    parser.add_argument("--max", type=int, default=256 * 1024)
    parser.add_argument("--wait", type=float, default=30)
    parser.add_argument("--limit", type=float, default=0)
    parser.add_argument("--stdin", action="store_true")
    table = {"init": do_init, "have": do_have, "fetch": do_fetch, "unpack": do_unpack, "start": do_start,
             "supervise": do_supervise, "poll": do_poll, "stop": do_stop, "push": do_push, "clean": do_clean}
    parser.add_argument("command", choices=sorted(table))
    ns = parser.parse_args(argv)
    config = {}
    try:
        if ns.stdin or ns.command == "supervise":
            config = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        reply = {"ok": True, **table[ns.command](Room(ns.root), ns, config)}
    except (JobError, OSError, ValueError) as exc:
        text = str(exc) if isinstance(exc, JobError) else type(exc).__name__
        reply = {"ok": False, "error": Redactor(config.get("secrets", {}).values()).text(text)}
    print(MARK + json.dumps(reply), flush=True)
    return 0 if reply["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
