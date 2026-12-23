"""ワークベンチから動かす命令。別のプロセスで動かし、進捗を読み、中止を受け付ける。"""

import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from .. import process
from ..io import RecoveryError

LINES, OUTPUT, GRACE, AT_ONCE = 3000, 32 * 1024 * 1024, 8, 2


class Job:
    def __init__(self, number, argv, title, *, meta=None, cwd=None):
        self.number, self.argv, self.title, self.meta = number, argv, title, meta or {}
        self.started, self.finished = time.time(), None
        self.status, self.response, self.stopping = "running", None, False
        self.lines, self.count = deque(maxlen=LINES), 0
        self._lock = threading.Lock()
        package = str(Path(__file__).resolve().parents[2])
        inherited = os.environ.get("PYTHONPATH")
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1",
               "PYTHONPATH": os.pathsep.join([package, *([inherited] if inherited else [])])}
        # -P: 作業フォルダーにある同じ名前の .py を読み込まない。制作画面と同じプロセスで動くときも、制作画面の中止とは分ける
        with process.apart():
            self._child, self._job = process._launch([sys.executable, "-P", "-m", "mv_pipeline.workbench.child"], env=env, cwd=cwd,
                                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._child.stdin.write(json.dumps(argv).encode() + b"\n")
        self._child.stdin.flush()
        self._output = b""
        self._threads = [threading.Thread(target=target, name="orpheus-job", daemon=True) for target in (self._progress, self._result)]
        for thread in self._threads:
            thread.start()
        threading.Thread(target=self._wait, name="orpheus-job-wait", daemon=True).start()

    def _progress(self):
        for raw in self._child.stderr:
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                with self._lock:
                    self.lines.append(line)
                    self.count += 1

    def _result(self):
        self._output = self._child.stdout.read(OUTPUT + 1)
        while self._child.stdout.read(65536):
            pass

    def _wait(self):
        code = self._child.wait()
        for thread in self._threads:
            thread.join(10)
        if self._job:
            self._job.close()
        try:
            response = json.loads(self._output) if len(self._output) <= OUTPUT else None
        except ValueError:
            response = None
        if not isinstance(response, dict):
            response = {"ok": False, "exit_code": code, "error": {"code": "INTERNAL_ERROR", "message": "処理が結果を返さずに終わりました。進捗の最後の行を確認してください。",
                                                                    "details": {}, "recovery": {"required_inputs": [], "next_actions": []}}}
        with self._lock:
            self.response, self.finished = response, time.time()
            self.status = "stopped" if self.stopping and not response.get("ok") else "done" if response.get("ok") else "failed"

    def stop(self):
        """まず中へ知らせて一時ファイルを片付けさせ、終わらなければ子ごと止める。"""
        with self._lock:
            if self.status != "running" or self.stopping:
                return
            self.stopping = True
        try:
            self._child.stdin.write(b"stop\n")
            self._child.stdin.flush()
        except OSError:
            pass
        threading.Thread(target=self._force, name="orpheus-job-stop", daemon=True).start()

    def _force(self, grace=GRACE):
        try:
            self._child.wait(grace)
        except subprocess.TimeoutExpired:
            process._stop(self._child, self._job)

    def view(self, since=0):
        with self._lock:
            skipped = max(0, self.count - len(self.lines))
            lines = list(self.lines)[max(0, since - skipped):]
            return {"id": self.number, "title": self.title, "status": "stopping" if self.stopping and self.status == "running" else self.status,
                    "seconds": round((self.finished or time.time()) - self.started, 1), "lines": lines, "count": self.count,
                    "response": self.response, "meta": self.meta}


class Jobs:
    def __init__(self, cwd=None):
        self.cwd = cwd            # 欄に相対の場所を書いたときの基準
        self.all, self._lock, self._closed = {}, threading.Lock(), False

    def start(self, argv, title, *, meta=None):
        with self._lock:
            if self._closed:
                raise RecoveryError("ワークベンチを終了しています。", code="INTERRUPTED")
            if sum(job.status == "running" for job in self.all.values()) >= AT_ONCE:
                raise RecoveryError(f"同時に動かせるのは {AT_ONCE} つまでです。終わるのを待つか、中止してください。", code="OUTPUT_LOCKED")
            number = len(self.all) + 1
            self.all[number] = job = Job(number, argv, title, meta=meta, cwd=self.cwd)
            return job

    def get(self, number):
        if number not in self.all:
            raise RecoveryError("この処理の記録がありません。", code="FILE_NOT_FOUND")
        return self.all[number]

    def close(self):
        with self._lock:
            self._closed = True
            running = [job for job in self.all.values() if job.status == "running"]
        for job in running:
            job.stop()
        for job in running:
            job._force()
