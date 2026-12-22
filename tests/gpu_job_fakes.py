"""gpu_job のテスト用の代役。どれも 127.0.0.1 だけで動き、本物の提供元へはつながない。"""

import io
import json
import os
import re
import runpy
import subprocess
import sys
import threading
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

HOST_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFakeFakeFakeFakeFakeFakeFakeFakeFakeFakeFake"
KEY = "rpa-test-0123456789"
CREATE_FIELDS = {"name", "cloud", "gpu", "cpu", "dataCenterIds", "globalNetworking", "mounts", "startJupyter", "startSsh",
                 "templateId", "queue", "stopAt", "restarts", "image", "args", "entrypoint", "cmd", "disk", "env", "ports", "registry"}
GPU_FIELDS = {"id", "count", "allowedCudaVersions", "minCudaVersion", "minRamPerGpu", "minVcpuCountPerGpu"}


class FakeRunPod:
    """公式文書の /v2 の形に合わせた最小の Pod サーバー。文書にない項目を送ると、本物と同じく 422 で断る。"""

    def __init__(self, host):
        self.host = Path(host)
        self.pods, self.keys, self.requests, self.patches = {}, {}, [], []
        self.price, self.created_price, self.memory = 0.5, None, 24
        self.full, self.boot_reads, self.refuse_create = 0, 1, None
        self.lose_create, self.delete_errors, self.ignore_delete = 0, 0, False
        self.lock = threading.Lock()

    def running(self):
        return [p["id"] for p in self.pods.values() if p["status"] != "TERMINATED"]

    def end(self, ident):
        """機械が消えると、中の命令も終わり、ssh もつながらない。"""
        self.pods[ident]["status"] = "TERMINATED"
        room = self.host / "jobs" / ident
        if room.exists():
            (room / "stop").touch()
        (self.host / "down").touch()

    def problem(self, status, detail, code=None, headers=()):
        return status, {"title": "problem", "status": status, "detail": detail, **({"code": code} if code else {})}, dict(headers)

    def create(self, body, key):
        extra = (set(body) - CREATE_FIELDS) | (set(body.get("gpu", {})) - GPU_FIELDS)
        if extra or not body.get("name") or not body.get("image") or not body.get("gpu", {}).get("id"):
            return self.problem(422, f"unknown or missing fields {sorted(extra)}")
        if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", body["stopAt"]):
            return self.problem(422, "stopAt")
        if datetime.fromisoformat(body["stopAt"]) <= datetime.now(UTC) - timedelta(seconds=2):
            return self.problem(400, "stopAt is in the past")
        if self.refuse_create:
            return self.problem(self.refuse_create, "refused")
        if key in self.keys:
            ident, first = self.keys[key]
            return (201, self.pods[ident], {}) if first == body else self.problem(409, "idempotency key was used")
        if self.full:
            self.full -= 1
            return self.problem(400, "no capacity for this GPU")
        ident = f"pod{len(self.pods) + 1:03d}"
        self.pods[ident] = {"id": ident, "name": body["name"], "status": "PROVISIONING", "createdAt": "2026-01-01T00:00:00Z",
                            "cost": self.price if self.created_price is None else self.created_price, "ssh": {"proxy": None, "direct": None},
                            "restarts": {**body["restarts"], "count": 0, "lastExitCode": None}, "stopAt": body["stopAt"],
                            "reads": 0, "body": body}
        self.keys[key] = ident, body
        (self.host / "down").unlink(missing_ok=True)
        (self.host / "jobs").mkdir(exist_ok=True)
        return 201, self.pods[ident], {}

    def answer(self, method, path, query, body, headers):
        if headers.get("Authorization") != f"Bearer {KEY}":
            return self.problem(401, "bad token")
        if path.startswith("/v2/catalog/gpus/"):
            name = unquote(path.rsplit("/", 1)[1])
            if not name.startswith("Fake GPU"):
                return self.problem(404, "no such GPU")
            assert query["product"] == ["POD"] and query["include"] == ["AVAILABILITY"]
            return 200, {"id": name, "memory": self.memory, "price": {"secure": self.price, "community": self.price / 2},
                         "availability": "LOW"}, {}
        if path == "/v2/pods" and method == "POST":
            return self.create(body, headers["Idempotency-Key"])
        live = [p for p in self.pods.values() if p["status"] != "TERMINATED"]
        if path == "/v2/pods":  # 1 件ずつのページにして、続きを読むことも確かめる
            at = int(query.get("cursor", ["0"])[0])
            more = at + 1 < len(live)
            return 200, {"pods": live[at:at + 1], "pagination": {"hasNextPage": more, "nextCursor": str(at + 1) if more else None}}, {}
        ident, _, action = path.removeprefix("/v2/pods/").partition("/")
        pod = self.pods.get(ident)
        if pod is None or pod["status"] == "TERMINATED":
            return self.problem(404, "not found")
        if action == "exec":
            return 200, {"stdout": HOST_KEY + " root@pod\n", "stderr": "", "exitCode": 0, "timedOut": False}, {}
        if method == "DELETE":
            if self.delete_errors:
                self.delete_errors -= 1
                return self.problem(500, "try again")
            if not self.ignore_delete:
                self.end(ident)
            return 204, None, {}
        if method == "PATCH":
            assert set(body) == {"stopAt"}
            self.patches.append(body["stopAt"])
            pod["stopAt"] = body["stopAt"]
            return 200, pod, {}
        pod["reads"] += 1
        if pod["status"] == "PROVISIONING" and pod["reads"] > self.boot_reads:
            pod["status"] = "RUNNING"
            pod["ssh"]["direct"] = {"host": "127.0.0.1", "port": 2222, "username": "root", "command": ""}
        return 200, pod, {}


class Store:
    """事前署名 URL の物置き。Range に応え、fail の回数だけ途中で切る。"""

    def __init__(self):
        self.files, self.fail, self.ranges = {}, 0, []


def inline(argv, stdin=b"", cwd=None):
    """agent.py と ssh / scp の代役を、起動の時間を省くため、このプロセスの中で同じ引数のまま動かす。

    起動を伴う部分（見張り役と命令）は、この場合も本当に別のプロセスになる。
    """
    out, err, code = io.StringIO(), io.StringIO(), 0
    saved = sys.stdin, sys.argv, os.getcwd()
    sys.stdin, sys.argv = io.TextIOWrapper(io.BytesIO(stdin)), list(argv)
    try:
        os.chdir(cwd or saved[2])
        with redirect_stdout(out), redirect_stderr(err):
            runpy.run_path(argv[0], run_name="__main__")
    except SystemExit as done:
        code = done.code or 0
    except Exception as exc:  # 別のプロセスなら traceback を出して 1 で終わる
        err.write(f"{type(exc).__name__}: {exc}")
        code = 1
    finally:
        sys.stdin, sys.argv = saved[:2]
        os.chdir(saved[2])
    return subprocess.CompletedProcess(argv, code, out.getvalue().encode(), err.getvalue().encode())


@contextmanager
def serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def runpod_server(fake):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def handle_any(self):
            where = urlsplit(self.path)
            size = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(size)) if size else None
            with fake.lock:
                fake.requests.append((self.command, where.path))
                status, doc, extra = fake.answer(self.command, where.path, parse_qs(where.query), body, self.headers)
                if self.command == "POST" and where.path == "/v2/pods" and fake.lose_create:
                    fake.lose_create -= 1
                    self.close_connection = True
                    return  # 作ったのに返事が届かない
            data = b"" if doc is None else json.dumps(doc).encode()
            self.send_response(status)
            for name, value in {**extra, "Content-Length": str(len(data))}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_DELETE = do_PATCH = handle_any

    with serve(Handler) as base:
        yield base + "/v2"


@contextmanager
def store_server(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def allowed(self):
            if "sig=good" in self.path:
                return True
            self.send_error(403)
            return False

        def do_PUT(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if self.allowed():
                store.files[urlsplit(self.path).path] = data
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        def do_GET(self):
            if not self.allowed():
                return
            data, start = store.files[urlsplit(self.path).path], 0
            if self.headers.get("Range"):
                start = int(self.headers["Range"][6:-1])
                store.ranges.append(start)
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            if store.fail and not start:
                store.fail -= 1
                self.wfile.write(data[:len(data) // 2])
                self.close_connection = True
                return
            self.wfile.write(data[start:])

    with serve(Handler) as base:
        yield base
