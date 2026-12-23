"""この PC の中だけで動くワークベンチのサーバー。

- 127.0.0.1 だけで待ち、Host が自分の番地と違う要求は断る（別の名前から引き込む DNS の付け替えを防ぐ）。
- 操作（POST）には、起動ごとの鍵のヘッダーと、同じ番地からの Origin が要る。鍵はページの # の後ろで渡し、ここへは届かない。
- 開いた画面とファイルは、推測できない番号の道でだけ読める。画面は別の生まれの枠に閉じ込め、鍵には触れられない。
"""

import hmac
import json
import os
import re
import secrets
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote

from .. import features, i18n, page
from ..cli_response import error_code
from ..io import RecoveryError
from ..locks import output_lock
from ..validate import require
from . import commands
from .edits import TARGETS, View
from .files import MEDIA, Folders
from .jobs import Jobs

LIMIT = 32 * 1024 * 1024
CHUNK = 256 * 1024
# 編集画面の外側で作られた画面（story・terpsichore など）の「保存」を、ダウンロードの代わりにワークベンチへ渡す
_BRIDGE = """<script>(()=>{"use strict";
const made=new Map(),create=URL.createObjectURL;
URL.createObjectURL=function(value){const url=create.call(URL,value);if(value instanceof Blob&&/json|text/.test(value.type))made.set(url,value);return url};
const view=location.pathname.split("/")[2]??null,tell=data=>parent.postMessage({orpheus:"page",view,...data},"*");
const waiting=new Map();let number=0;
const save=(name,text)=>new Promise(done=>{const id=++number;waiting.set(id,done);tell({type:"save",id,name,text})});
// 画面が結果を待つときに使う。残せたら true
window.orpheusSave=save;
const pass=async link=>save(link.download,await made.get(link.href).text());
const click=HTMLAnchorElement.prototype.click;
HTMLAnchorElement.prototype.click=function(){if(this.download&&made.has(this.href))pass(this);else click.call(this)};
document.addEventListener("click",event=>{const link=event.target.closest?.("a[download]");
if(link&&made.has(link.href)){event.preventDefault();pass(link)}},true);
let leaving=false;addEventListener("beforeunload",event=>{if(leaving)event.stopImmediatePropagation()});
const unsaved=()=>{const event=document.createEvent("BeforeUnloadEvent");event.initEvent("beforeunload",false,true);dispatchEvent(event);
return event.defaultPrevented||event.returnValue!==""};
addEventListener("message",({source,data})=>{if(source!==parent||data?.orpheus!=="workbench")return;
if(data.type==="saved"){waiting.get(data.id)?.(!data.error);waiting.delete(data.id)}
if(data.type==="flush"){const answer=()=>waiting.size?setTimeout(answer,20):tell({type:"flushed",id:data.id,safe:!unsaved()});answer()}
if(data.type==="leave"){leaving=true;tell({type:"left",id:data.id})}});
tell({type:"here",answers:true});
})()</script>"""


class Bench:
    """1 回の起動の状態。通信の形は持たない。"""

    def __init__(self, folders, edits=None):
        self.folders = Folders(folders)
        self.edits = Path(edits).resolve() if edits else self.folders.roots[0] / "orpheus-edits"
        require(any(self.edits.is_relative_to(root) for root in self.folders.roots), "編集の控えは、開くフォルダーの中に置いてください")
        self.jobs = Jobs(self.folders.roots[0])
        self.views, self.files = {}, {}
        self.guard = threading.Lock()

    def grant(self, path):
        """1 つのファイルだけを読める番号。"""
        with self.guard:
            for token, known in self.files.items():
                if known == path:
                    return token
            token = secrets.token_urlsafe(18)
            self.files[token] = path
            return token

    # ---- 操作。名前は /api/ の後ろと同じ --------------------------------------------
    def state(self, _):
        return {"folders": [{"path": str(i), "name": root.name or str(root)} for i, root in enumerate(self.folders.roots)],
                "edits": self.folders.name(self.edits), "features": features.report()["features"], **self.folders.screens()}

    def list(self, data):
        return self.folders.list(data.get("path", "0"))

    def commands(self, _):
        groups = commands.catalog()
        for group in groups:
            group["title"] = i18n.t(group["title"])
        return {"groups": groups}

    def open(self, data):
        path = self.folders.find(data.get("path"))
        require(path.suffix.lower() == ".html", "画面の HTML を選んでください")
        view = View(path, self.edits, secrets.token_urlsafe(18))
        with self.guard:
            self.views[view.token] = view
        state = view.draft()
        if (number := data.get("version")) is not None:
            state = json.loads(view.version(number).read_text(encoding="utf-8"))
        index = view.index
        return {"view": view.token, "url": f"/view/{view.token}/{quote(path.name)}", "kind": view.kind, "title": view.title,
                "path": self.folders.name(path), "state": state, "editable": view.kind in TARGETS, "defaults": self._defaults(view, index),
                **self._versions(view, index)}

    def arrive(self, view):
        """枠が本当に移った。ここで初めて、同じ画面を前に開いた所からの保存を断る（移るのをやめた画面は、そのまま使える）。"""
        with self.guard:
            if not view.live:
                view.live = True
                for other in self.views.values():
                    if other is not view and other.live and other.folder == view.folder:
                        other.closed = True

    def _view(self, data):
        view = self.views.get(data.get("view"))
        if view is None:
            raise RecoveryError("この画面は開かれていません。開き直してください。", code="FILE_NOT_FOUND")
        self.arrive(view)
        return view

    def _versions(self, view, index=None):
        rows = (index or view.index)["versions"]
        return {"folder": self.folders.name(view.folder) if view.folder.exists() else None,
                "versions": [{key: row[key] for key in ("number", "file", "how", "saved")} for row in reversed(rows)]}

    def _defaults(self, view, index):
        """短い試写の入力欄の初期値。前に使った値があればそれ。"""
        if index["preview"]:
            return index["preview"]
        if view.kind == "cue-editor":
            sound = view.page.with_name("audio.wav")
            return {"audio": self.folders.name(sound) if sound.is_file() else "", "fps": str(view.model["fps"])}
        return {}

    def edit(self, data):
        view, revision = self._view(data), data.get("revision")
        require(type(revision) is int and revision > 0, "自動保存の番号がありません。ワークベンチのページを読み込み直してください")
        with self.guard:
            return {**view.edit(data.get("state"), revision), **self._versions(view)}

    def save(self, data):
        view = self._view(data)
        with self.guard:
            return {"version": view.save(data.get("name"), data.get("text")), **self._versions(view)}

    def versions(self, data):
        return self._versions(self._view(data))

    def preview(self, data):
        """いま画面にある内容の短い試写。全編の同じ番号のコマと同じ絵になる命令を使う。"""
        view, values = self._view(data), data.get("values")
        require(isinstance(values, dict) and all(isinstance(v, str) for v in values.values()), "入力の形が違います")
        with self.guard:
            number = view.current()["number"]
            used = {k: v for k, v in values.items() if k in ("base", "audio", "mouth", "mouth_track", "font", "fps")}
            script = view.use(number, used)
        out = view.folder / "previews" / f"{number:04d}-{secrets.token_hex(3)}"
        span = f"{values.get('start', '')} {values.get('end', '')}"
        if view.kind == "cue-editor":
            chosen = {"timing": str(script), "base": values.get("base"), "audio": values.get("audio"), "silent": not values.get("audio"),
                      "mouth": values.get("mouth"), "mouth_track": values.get("mouth_track"), "font": values.get("font"),
                      "fps": values.get("fps"), "prepare_base": True, "range": span, "out": str(out)}
            argv = commands.arguments("cue-movie", chosen, self.folders)
        else:
            chosen = {"project": str(view.page.parent), "lyrics": str(script), "range": span, "font": values.get("font"), "out": str(out)}
            argv = commands.arguments("song-clip", chosen, self.folders)
        return self._start(argv, i18n.t("試写　版 {number}", number=number), {"view": view.token, "version": number})

    def run(self, data):
        argv = commands.arguments(data.get("command"), data.get("values"), self.folders)
        return self._start(argv, data["command"])

    def _start(self, argv, title, meta=None):
        """画面から頼まれた命令は、必ずここを通って動く。"""
        return self.jobs.start(commands.verify(argv, self.folders), title, meta=meta).view()

    def job(self, data):
        since = data.get("since", 0)
        view = self.jobs.get(data.get("id")).view(since if type(since) is int else 0)
        if view["response"] and view["response"].get("ok"):
            view["outputs"] = self._outputs(view["response"].get("result"))
        elif view["response"]:
            view["response"] = {**view["response"], "error": self._spoken(view["response"]["error"])}
        view["lines"] = [i18n.message(line) for line in view["lines"]]
        return view

    @staticmethod
    def _spoken(error):
        """失敗の記録の、読む文だけを選ばれた言葉にする。"""
        recovery = error.get("recovery") or {}
        return {**error, "message": i18n.message(error.get("message")), "recovery": {
            **recovery,
            "required_inputs": [{**item, "reason": i18n.message(item["reason"])} for item in recovery.get("required_inputs", ())],
            "next_actions": [{**item, "description": i18n.message(item["description"])} for item in recovery.get("next_actions", ())]}}

    def jobs_list(self, _):
        return {"jobs": [{key: value for key, value in job.view(job.count).items() if key not in ("lines", "response")}
                         for job in reversed(self.jobs.all.values())]}

    def stop(self, data):
        job = self.jobs.get(data.get("id"))
        job.stop()
        return job.view(job.count)

    def _outputs(self, result):
        """結果に書かれた場所のうち、許したフォルダーの中に今あるもの。"""
        found, stack = {}, [result]
        while stack and len(found) < 24:
            item = stack.pop()
            if isinstance(item, dict):
                stack.extend(reversed(item.values()))
            elif isinstance(item, list):
                stack.extend(reversed(item[:200]))
            elif isinstance(item, str) and len(item) < 1024 and Path(item).suffix.lower() in {*MEDIA, ".html"} and Path(item).is_absolute():
                try:
                    path = self.folders.find(item)
                except RecoveryError:
                    continue
                found.setdefault(path, self.describe(path))
        return list(found.values())

    def describe(self, path):
        suffix = path.suffix.lower()
        kind = "page" if suffix == ".html" else MEDIA[suffix].split("/")[0]
        return {"path": self.folders.name(path), "name": path.name, "kind": kind,
                "url": None if kind == "page" else f"/file/{self.grant(path)}/{'media' + suffix}"}

    def show(self, data):
        """再生して見るファイル。"""
        path = self.folders.find(data.get("path"))
        require(path.suffix.lower() in MEDIA, "音源・動画・画像を選んでください")
        return self.describe(path)


ACTIONS = {"state": "state", "list": "list", "commands": "commands", "open": "open", "edit": "edit", "save": "save", "versions": "versions",
           "preview": "preview", "run": "run", "job": "job", "jobs": "jobs_list", "stop": "stop", "show": "show"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "Orpheus", ""
    timeout = 60
    taken = False           # この要求の本文を読み終えたか

    @property
    def here(self) -> "Server":
        return self.server  # ty: ignore[invalid-explicit-return] - Server だけがこの Handler を使う

    def log_message(self, format, *args):
        pass                 # 道の番号を画面や記録に残さない

    def _headers(self, status, kind, length, extra=()):
        self.send_response(status)
        for name, value in (("Content-Type", kind), ("Content-Length", str(length)), ("X-Content-Type-Options", "nosniff"),
                            ("Referrer-Policy", "no-referrer"), ("Cache-Control", "no-store"), *extra):
            self.send_header(name, value)
        self.end_headers()

    def _json(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self._headers(status, "application/json; charset=utf-8", len(body))
        if self.command != "HEAD":
            self.wfile.write(body)

    def _refuse(self, status, message):
        # 読んでいない本文を次の要求と取り違えないよう閉じる。小さい本文は、断りが相手に届くように読み捨てる
        self.close_connection = True
        length = self.headers.get("Content-Length", "")
        if self.command == "POST" and not self.taken and re.fullmatch(r"\d{1,6}", length):
            self.rfile.read(int(length))
        self._json(status, {"ok": False, "error": {"code": "REFUSED", "message": i18n.message(message)}})

    def _known_host(self):
        if self.headers.get_all("Host") == [self.here.address]:
            return True
        self._refuse(HTTPStatus.MISDIRECTED_REQUEST, "この番地ではありません")
        return False

    # ---- 読み出し -------------------------------------------------------------------
    def do_GET(self):
        if not self._known_host():
            return
        path = self.path.partition("?")[0]
        if path == "/":
            self._index()
            return
        found = re.fullmatch(r"/(view|file)/([\w-]{20,40})/([^/].*)", path)
        target = self._target(*found.groups()) if found else None
        if target is None:
            self._refuse(HTTPStatus.NOT_FOUND, "見つかりません")
        elif target.suffix.lower() == ".html":
            if found and self.command == "GET":
                self.here.bench.arrive(self.here.bench.views[found[2]])
            self._page(target)
        else:
            self._media(target)

    do_HEAD = do_GET

    def _target(self, place, token, rest):
        if place == "file":
            path = self.here.bench.files.get(token)
            return path if path and path.is_file() else None
        view = self.here.bench.views.get(token)
        name = unquote(rest)
        if view is None or "\\" in name or ":" in name or "\0" in name:
            return None
        try:
            path = (view.page.parent / name).resolve()
        except (OSError, RuntimeError):
            return None
        # 画面の隣のファイルだけ。リンクで外へ出る道は、ここで外れる
        if not path.is_relative_to(view.page.parent) or path.suffix.lower() not in {*MEDIA, ".html"} or not path.is_file():
            return None
        return path

    def _index(self):
        nonce = secrets.token_urlsafe(18)
        body = page.build("workbench", {"language": i18n.language()}).replace("<script", f'<script nonce="{nonce}"').encode()
        policy = (f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; connect-src 'self'; frame-src 'self'; "
                  "media-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        self._headers(HTTPStatus.OK, "text/html; charset=utf-8", len(body),
                      (("Content-Security-Policy", policy), ("Cross-Origin-Opener-Policy", "same-origin")))
        if self.command != "HEAD":
            self.wfile.write(body)

    def _page(self, path):
        text = path.read_text(encoding="utf-8")
        if 'orpheus:"page"' not in text and 'orpheus: "page"' not in text:
            # head を省いた HTML では、文書の宣言のすぐ後ろ（宣言より前に置くと表示の決まりが変わる）
            place = re.search(r"<head\b[^>]*>", text, re.I) or re.match(r"\ufeff?\s*<!doctype[^>]*>", text, re.I)
            at = place.end() if place else 0
            text = text[:at] + _BRIDGE + text[at:]
        body = text.encode()
        # 枠の外で直に開かれても、別の生まれのまま。ワークベンチの鍵や操作には届かない
        policy = "sandbox allow-scripts allow-modals allow-downloads; frame-ancestors 'self'"
        self._headers(HTTPStatus.OK, "text/html; charset=utf-8", len(body), (("Content-Security-Policy", policy),))
        if self.command != "HEAD":
            self.wfile.write(body)

    def _media(self, path):
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            start, end, status, extra = 0, size - 1, HTTPStatus.OK, [("Accept-Ranges", "bytes")]
            if wanted := self.headers.get("Range"):
                found = re.fullmatch(r"bytes=(\d*)-(\d*)", wanted.strip())
                if found and (found[1] or found[2]):
                    if found[1]:
                        start = int(found[1])
                        end = min(size - 1, int(found[2])) if found[2] else size - 1
                    else:
                        start = max(0, size - int(found[2]))
                    if start > end:
                        self._headers(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, MEDIA[path.suffix.lower()], 0,
                                      (("Content-Range", f"bytes */{size}"),))
                        return
                    status = HTTPStatus.PARTIAL_CONTENT
                    extra.append(("Content-Range", f"bytes {start}-{end}/{size}"))
            extra.append(("Content-Security-Policy", "sandbox; default-src 'none'"))
            self._headers(status, MEDIA[path.suffix.lower()], end - start + 1, extra)
            if self.command == "HEAD":
                return
            stream.seek(start)
            left = end - start + 1
            try:
                while left > 0 and (chunk := stream.read(min(CHUNK, left))):
                    self.wfile.write(chunk)
                    left -= len(chunk)
            except (ConnectionError, TimeoutError):
                left = 1                   # 再生位置を変えたブラウザが、途中で切った
            if left:
                self.close_connection = True

    # ---- 操作 -----------------------------------------------------------------------
    def do_POST(self):
        self.taken = False
        if not self._known_host():
            return
        server = self.here
        if self.headers.get("Origin") != f"http://{server.address}" or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin":
            self._refuse(HTTPStatus.FORBIDDEN, "別のページからの操作は受け付けません")
            return
        if not hmac.compare_digest(self.headers.get("X-Orpheus-Key", "").encode(), server.key.encode()):
            self._refuse(HTTPStatus.FORBIDDEN, "鍵が違います。起動したときに開いたページから操作してください")
            return
        length = self.headers.get("Content-Length", "")
        if self.headers.get_content_type() != "application/json" or not re.fullmatch(r"\d{1,9}", length) or int(length) > LIMIT:
            self._refuse(HTTPStatus.BAD_REQUEST, "要求の形か大きさが違います")
            return
        raw = self.rfile.read(int(length))
        self.taken = True
        name = self.path.removeprefix("/api/")
        if name == "quit":
            self._json(HTTPStatus.OK, {"ok": True, "result": {}})
            threading.Thread(target=server.shutdown, daemon=True).start()
            return
        if not self.path.startswith("/api/") or name not in ACTIONS:
            self._refuse(HTTPStatus.NOT_FOUND, "この操作はありません")
            return
        try:
            data = json.loads(raw)
            require(isinstance(data, dict), "要求の形が違います")
            result = getattr(server.bench, ACTIONS[name])(data)
            self._json(HTTPStatus.OK, {"ok": True, "result": result})
        except Exception as exc:
            code = error_code(exc)
            message = str(exc) if code != "INTERNAL_ERROR" else f"想定していない内部エラーです（{type(exc).__name__}: {exc}）"
            self._json(HTTPStatus.CONFLICT if code == "OUTPUT_CONFLICT" else HTTPStatus.BAD_REQUEST,
                       {"ok": False, "error": {"code": code, "message": i18n.message(message)}})


class Server(ThreadingHTTPServer):
    # Windows の SO_REUSEADDR は、ほかの処理に同じ番号を横取りさせてしまう
    allow_reuse_address = os.name != "nt"
    daemon_threads = True

    def __init__(self, bench, port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.bench, self.key = bench, secrets.token_urlsafe(32)
        self.address = f"127.0.0.1:{self.server_address[1]}"

    @property
    def url(self):
        return f"http://{self.address}/#key={self.key}"

    def handle_error(self, request, client_address):
        pass                 # 切れた接続。操作の失敗は do_POST が返している


def serve(folders, *, edits=None, port=0, ready=lambda server: None):
    """終了の操作か Ctrl+C まで動く。動いている処理は、終わるときに止める。"""
    require(type(port) is int and 0 <= port <= 65535, "--port は 0〜65535 の整数にしてください")
    bench = Bench(folders, edits)
    with output_lock(bench.edits):
        try:
            server = Server(bench, port)
        except OSError as exc:
            raise RecoveryError(f"番号 {port} で待ち受けられません。--port を省くと空いている番号を使います。", code="IO_ERROR") from exc
        try:
            ready(server)
            server.serve_forever(poll_interval=.2)
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            bench.jobs.close()
    return {"edits": str(bench.edits), "saved": bench.edits.is_dir()}
