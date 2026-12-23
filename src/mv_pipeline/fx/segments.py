"""区間ごとの描画: 変わっていない区間を描き直さない（--reuse-shots）、離れた区間を別のプロセスで同時に描く（--jobs）。

どちらも、区間のコマを可逆（FFV1）で中間ファイルに置き、順に読み戻して、最後の 1 本を従来と同じ符号化に渡す。渡す画素の列は 1 本で
描いたときと同じなので、同じ PC・同じ ffmpeg なら書き出した動画も同じになる（区間ごとの MP4 を継ぐ方法では、継ぎ目の前後の圧縮が変わる）。

    chunks = split(n_frames, bounds, longest)             bounds はショットの頭など、区切りたいコマ
    render = Segments(opener, chunks, keys, size, out, owner, jobs=…, reuse=…, deep=…)      owner は設定ファイルと版の名前
    for image in render.frames(): …                       uint8（deep なら uint16）RGB
    render.warnings / render.extra                        描き手が残した注意と、コマごとの記録（顔の枠など）を、コマの順に集めたもの

opener は (モジュール, 関数の名前, 引数の辞書)。関数は {frame(i), extra(i), notes(first, last), close()} を持つ描き手を返す。別のプロセスで開くので、
引数は pickle できるものだけにし、描き手は入力とコマの番号だけで絵が決まること（hooks も同じ。前のコマを覚える hooks は使えない）。

keys は区間の絵を決める入力すべての sha256。reuse のとき <out>/segments/<key>.mkv と .json に残し、同じ key を使い回す。残すのは
owner ごとに今回と前回の run の分だけ。中間ファイルは可逆なので大きい（1080p で 1 コマ 1〜4 MB ほど。粒状感が強いほど増える）。書く前に空きを確かめる。
"""
import hashlib
import importlib
import json
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import media, process
from ..io import PipelineError, atomic_json, read_json, sha256
from . import probe

SCHEMA = "fx-segment/0.2"
OWN = re.compile(r"[0-9a-f]{64}\.(mkv|json)")
LONGEST = 96                      # 1 区間のコマの上限（長いショットも分けて、並列の待ちと描き直しの幅を抑える）
WORKER_BYTES = 350 * 1024 * 1024  # 描き手 1 つの下駄（Python・OpenCV・復号）
FRAME_PLANES = 30                 # 描き手が同時に持つ float32 RGB の画面の数の見積もり


def split(n_frames, bounds=(), longest=LONGEST):
    """0..n_frames を、bounds（区切りたいコマ）と longest で分けた [(始め, 終わり)]。区切りごとに頭から数えるので、前の区切りの長さは後ろに響かない。"""
    edges = sorted({0, n_frames, *(b for b in bounds if 0 < b < n_frames)})
    return [(a, min(a + longest, last)) for first, last in zip(edges, edges[1:]) for a in range(first, last, longest)]


def key_of(payload):
    from .spec import canonical_json
    return hashlib.sha256(canonical_json({"schema": SCHEMA, **payload}).encode("utf-8")).hexdigest()


def available_memory():
    """今空いている物理メモリ（バイト）。分からなければ None。"""
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            *((name, ctypes.c_ulonglong) for name in ("total", "free", "pt", "pf", "vt", "vf", "ext"))]
            status = Status()
            status.length = ctypes.sizeof(Status)
            return int(status.free) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
        with open("/proc/meminfo", encoding="ascii") as stream:
            return next(int(line.split()[1]) * 1024 for line in stream if line.startswith("MemAvailable"))
    except (OSError, StopIteration, ValueError, AttributeError):
        return None


def worker_count(jobs, size, chunks):
    """--jobs の値（数か "auto"）→ 実際の数。auto は、CPU の数・空きメモリの 6 割に収まる数・区間の数のいちばん小さいもの。"""
    if jobs in (None, 1):
        return 1
    if jobs != "auto":
        if jobs < 1:
            raise PipelineError(f"--jobs は 1 以上か auto にしてください: {jobs}")
        return min(jobs, max(1, chunks))
    free = available_memory()
    each = WORKER_BYTES + size[0] * size[1] * 3 * 4 * FRAME_PLANES
    fits = 2 if free is None else int(free * 0.6 // each)
    return max(1, min(os.cpu_count() or 1, fits, chunks))


# ---- 可逆の中間ファイル --------------------------------------------------------

def _write(path, frames, size, deep):
    """コマを FFV1 で書き、RGB のバイト列の sha256 を返す。"""
    raw, stored = ("rgb48le", "gbrp16le") if deep else ("rgb24", "bgr0")
    command = [media.ffmpeg(), "-y", "-hide_banner", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", raw,
               "-s", f"{size[0]}x{size[1]}", "-framerate", "25", "-i", "pipe:0", "-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "4",
               "-pix_fmt", stored, str(path)]
    digest, wanted = hashlib.sha256(), np.uint16 if deep else np.uint8
    with tempfile.TemporaryFile() as log:
        with process.Stream(command, stderr=log, writing=True) as proc:
            for image in frames:
                if image.dtype != wanted or image.shape != (size[1], size[0], 3):
                    raise PipelineError(f"区間のコマの形が違います: {image.dtype} {image.shape}")
                buffer = np.ascontiguousarray(image)
                digest.update(buffer.data)
                proc.write(buffer.data)
            code = proc.wait()
        if code != 0:
            log.seek(0)
            raise PipelineError(f"区間の中間ファイルを書けませんでした（{code}）: {log.read()[-600:].decode('utf-8', 'replace')}")
    return digest.hexdigest()


def _read(path, count, size, deep, wanted):
    reader = probe.RawFrames(path, (size[1], size[0], 6 if deep else 3), ["-map", "0:v:0", "-fps_mode", "passthrough"], "null",
                             "rgb48le" if deep else "rgb24", "中間ファイル ")
    digest = hashlib.sha256()
    try:
        for _ in range(count):
            image = reader.read()
            digest.update(image.data)
            yield image.reshape(size[1], size[0], 6).view("<u2") if deep else image
    finally:
        reader.close()
    if digest.hexdigest() != wanted:
        raise PipelineError(f"中間ファイルの画素が記録と違います: {path.name}。segments フォルダーを消してやり直してください")


def metered(frames, meter):
    """コマをそのまま流し、流した枚数を meter に知らせる（meter は None でもよい）。"""
    for count, image in enumerate(frames, 1):
        yield image
        if meter is not None:
            meter(count)


# ---- 描き手（別のプロセスでも動く） ----------------------------------------------

_OPENED: dict = {}


def _open(opener):
    module, name, options = opener
    key = json.dumps([module, name, options], sort_keys=True, default=str)
    if key not in _OPENED:
        for old in _OPENED.values():
            old.close()
        _OPENED.clear()
        _OPENED[key] = getattr(importlib.import_module(module), name)(**options)
    return _OPENED[key]


def _close():
    for source in _OPENED.values():
        source.close()
    _OPENED.clear()


def _threads(count):
    import cv2
    cv2.setNumThreads(count)


def _draw(opener, first, last, size, deep, path, stop):
    """区間 [first, last) を描いて path に書き、記録を返す。止める印（stop のファイル）があれば途中でやめる。"""
    source = _open(opener)
    extra: list = []

    def frames():
        for i in range(first, last):
            if stop is not None and os.path.exists(stop):
                raise PipelineError("描画を止めました")
            yield source.frame(i)
            extra.append(source.extra(i))

    pixels = _write(path, frames(), size, deep)
    # 注意は、この区間のものだけを残す（ほかの区間の素材の注意を残すと、直した後も使い回した記録から出てくる）。重複は集める側で除く
    return {"schema_version": SCHEMA, "frames": last - first, "pixels": pixels, "sha256": sha256(path), "deep": deep, "size": list(size),
            "warnings": source.notes(first, last), "extra": extra}


def _task(*args):
    try:
        return _draw(*args), None
    except PipelineError as error:
        return None, str(error)


class Segments:
    def __init__(self, opener, chunks, keys, size, out, owner, *, jobs=1, reuse=False, deep=False, say=None):
        self.opener, self.chunks, self.keys = opener, chunks, keys
        self.size, self.out, self.deep, self.say = tuple(size), Path(out), deep, say or (lambda message: None)
        self.reuse, self.owner = reuse, owner
        self.jobs = worker_count(jobs, size, len(chunks))
        if reuse:
            self._check_ledger(self.out / "segments" / "index.json")
        self.warnings, self.extra = [], []
        self.report = {"segments": len(chunks), "reused": 0, "drawn": 0, "frames_drawn": 0, "jobs": self.jobs}

    @staticmethod
    def _check_ledger(path):
        """segments/ の index.json が区間の記録でなければ（素材のフォルダーなど）、描く前に止める。壊れた記録は作り直す。"""
        try:
            data = read_json(path)
        except (PipelineError, OSError, ValueError):
            return
        if not isinstance(data, dict) or not str(data.get("schema_version")).startswith("fx-segment/"):
            raise PipelineError(f"{path} は区間の記録ではありません。--reuse-shots は {path.parent} を使うので、別の --out を指定してください")

    def _room(self, folder, frames):
        need = int(frames * self.size[0] * self.size[1] * 3 * (2 if self.deep else 1) * 0.7)
        if not self.reuse:       # 使い終えた区間はすぐ消すので、待っている分だけ
            need = min(need, need // max(1, len(self.chunks)) * (2 * self.jobs + 2))
        free = shutil.disk_usage(folder).free
        if free < need + 512 * 1024 * 1024:
            raise PipelineError(f"中間ファイルの空きが足りません（見積もり {need / 1e9:.1f} GB / 空き {free / 1e9:.1f} GB）。"
                                f"--reuse-shots を外すか、--duration で区間を分けてください")

    def _stored(self, folder, index):
        """使い回せる区間の記録（無ければ None）。"""
        if not self.reuse:
            return None
        path = folder / f"{self.keys[index]}.mkv"
        try:
            record = read_json(path.with_suffix(".json"))
            first, last = self.chunks[index]
            if (record["schema_version"] == SCHEMA and record["frames"] == last - first and record["size"] == list(self.size)
                    and record["deep"] == self.deep and path.is_file() and sha256(path) == record["sha256"]):
                return record
        except (PipelineError, OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def frames(self):
        """全コマを順に返す。最後まで読むと warnings・extra・report がそろう。"""
        with tempfile.TemporaryDirectory(prefix=".segments-", dir=self.out) as temp:
            temp = Path(temp)
            folder = self.out / "segments" if self.reuse else temp
            folder.mkdir(exist_ok=True)
            records = [self._stored(folder, index) for index in range(len(self.chunks))]
            missing = [index for index, record in enumerate(records) if record is None]
            self.report["reused"] = len(self.chunks) - len(missing)
            self.report["drawn"] = len(missing)
            self.report["frames_drawn"] = sum(self.chunks[i][1] - self.chunks[i][0] for i in missing)
            self._room(folder, self.report["frames_drawn"])
            if self.reuse or self.jobs > 1:
                self.say(f"区間 {len(self.chunks)}: 使い回す {self.report['reused']}・描く {len(missing)}（同時に {min(self.jobs, max(1, len(missing)))}）")
            for index, record in self._drawn(temp, folder, records, missing):
                path = folder / f"{self.keys[index]}.mkv"
                first, last = self.chunks[index]
                self.warnings += [w for w in record["warnings"] if w not in self.warnings]
                self.extra += record["extra"]
                yield from _read(path, last - first, self.size, self.deep, record["pixels"])
                if not self.reuse and self.keys[index] not in self.keys[index + 1:]:
                    path.unlink()
            if self.reuse:
                self._prune(folder)

    def _drawn(self, temp, folder, records, missing):
        """区間の番号と記録を順に返す。無い区間は、ここで描く（並列なら、先の区間を裏で描いておく）。"""
        stop = temp / "stop"

        def args(index):
            part = temp / f"{index:05d}.part.mkv"
            first, last = self.chunks[index]
            return (self.opener, first, last, self.size, self.deep, str(part), str(stop)), part

        def install(index, result, part):
            record, problem = result
            if problem is not None:
                raise PipelineError(problem)
            path = folder / f"{self.keys[index]}.mkv"
            os.replace(part, path)
            if self.reuse:
                atomic_json(path.with_suffix(".json"), record)
            return record

        if min(self.jobs, len(missing)) <= 1:
            try:
                for index in range(len(self.chunks)):
                    if records[index] is None:
                        task, part = args(index)
                        records[index] = install(index, (_draw(*task), None), part)
                    yield index, records[index]
            finally:
                _close()
            return
        workers = min(self.jobs, len(missing))
        threads = max(1, (os.cpu_count() or 1) // workers)
        queue, waiting = deque(missing), {}
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=_threads, initargs=(threads,))
        try:
            for index in range(len(self.chunks)):
                while queue and len(waiting) < 2 * workers:      # 先に描いておく数を限り、置き場所を使いすぎない
                    ahead = queue.popleft()
                    task, part = args(ahead)
                    waiting[ahead] = pool.submit(_task, *task), part
                if records[index] is None:
                    job, part = waiting.pop(index)
                    try:
                        result = job.result()
                    except PipelineError:
                        raise
                    except Exception as error:
                        raise PipelineError(f"区間を描くプロセスが止まりました（{type(error).__name__}: {error}）。"
                                            f"メモリが足りないときは --jobs を減らしてください") from error
                    records[index] = install(index, result, part)
                yield index, records[index]
        finally:
            stop.touch()
            pool.shutdown(wait=True, cancel_futures=True)

    def _prune(self, folder):
        """owner（設定ファイルと版）ごとに、今回と前回の run の区間だけを残す。"""
        ledger = folder / "index.json"
        try:
            sets = {name: [list(keys) for keys in rows] for name, rows in read_json(ledger)["sets"].items()}
        except (PipelineError, OSError, ValueError, KeyError, TypeError, AttributeError):
            sets = {}
        current, kept = sorted(set(self.keys)), sets.get(self.owner, [])
        if kept and kept[0] == current:
            return
        sets[self.owner] = [current, *kept[:1]]
        keep = {key for rows in sets.values() for keys in rows for key in keys}
        for path in folder.iterdir():
            if OWN.fullmatch(path.name) and path.stem not in keep:           # 自分が書いた名前だけ（素材のフォルダーと重なっても消さない）
                path.unlink()
        atomic_json(ledger, {"schema_version": SCHEMA, "sets": sets})
