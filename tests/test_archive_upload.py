"""Drive API への直接の退避と取り戻し、外部プログラムでの暗号化。手元に立てた偽の Drive とだけ通信する。"""
import base64
import hashlib
import json
import random
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from mv_pipeline import archive, archive_seal, archive_upload, cli
from mv_pipeline import archive_drive as drive
from mv_pipeline import archive_paths as paths
from mv_pipeline.io import PipelineError, sha256

TOKEN = "fake-token"
CHUNK = 256 * 1024


class FakeDrive(ThreadingHTTPServer):
    """再開可能アップロード・一覧・Range つきの取得をまねる。plan に入れた失敗を、順に 1 回ずつ起こす。"""
    daemon_threads = True

    def __init__(self, shared_drive=None):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.shared_drive, self.files, self.sessions, self.plan, self.log = shared_drive, {}, {}, [], []
        self.token = TOKEN

    @property
    def base(self):
        return f"http://127.0.0.1:{self.server_port}"

    def meta(self, item):
        owner = ({"driveId": self.shared_drive} if self.shared_drive else
                 {"ownedByMe": True, "shared": False, "permissions": [{"type": "user", "role": "owner"}]})
        return {"trashed": False, **owner, **item}

    def listed(self, key):
        name, data = self.files[key]
        return self.meta({"id": key, "name": name, "size": str(len(data)), "sha256Checksum": hashlib.sha256(data).hexdigest(),
                          "parents": ["folder"]})


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def _reply(self, status, body=b"", headers=()):
        self.send_response(status)
        for key, value in headers:
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle(self):
        server, url = self.server, urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        kind = "list" if url.path == "/drive/v3/files" else "session" if self.command == "POST" else "media" if "alt" in query else \
            "query" if (self.headers.get("Content-Range") or "").startswith("bytes */") else "chunk" if self.command == "PUT" else "folder"
        server.log.append((kind, self.headers.get("Content-Range") or self.headers.get("Range"), len(body)))
        if self.headers.get("Authorization") != f"Bearer {server.token}":
            return self._reply(401)
        if server.shared_drive and "/upload/" not in url.path and query.get("supportsAllDrives") != "true":
            return self._reply(404)
        fault = server.plan.pop(0) if server.plan and server.plan[0][0] == kind else (None, None)
        if isinstance(fault[1], int):
            return self._reply(fault[1], b"rateLimitExceeded" if fault[1] == 403 else b"", [("Retry-After", "7")] if fault[1] == 429 else [])
        if kind == "folder":
            return self._reply(200, json.dumps(server.meta({"id": "folder", "name": "f", "mimeType": drive.FOLDER})).encode())
        if kind == "list":
            return self._reply(200, json.dumps({"files": [server.listed(key) for key in server.files]}).encode())
        if kind == "session":
            assert query["uploadType"] == "resumable"
            meta = json.loads(body)
            key = f"s{len(server.sessions)}"
            server.sessions[key] = {"name": meta["name"], "size": int(self.headers["X-Upload-Content-Length"]), "data": b""}
            return self._reply(200, headers=[("Location", f"{server.base}/upload/drive/v3/files?upload_id={key}")])
        if kind in ("query", "chunk"):
            return self._put(server.sessions.get(query["upload_id"]), body, fault[1])
        return self._media(server.files[url.path.rsplit("/", 1)[1]][1], fault[1])

    def _put(self, session, body, fault):
        if session is None or fault == "expired":
            return self._reply(404)
        if body:
            first, last, total = map(int, re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", self.headers["Content-Range"]).groups())
            assert first == len(session["data"]) and last - first + 1 == len(body) and total == session["size"]
            assert last + 1 == total or len(body) % CHUNK == 0
            session["data"] += body[:CHUNK] if fault == "short" else body
        if len(session["data"]) == session["size"] and "file" not in session:
            session["file"] = f"id{len(self.server.files)}"
            self.server.files[session["file"]] = (session["name"], session["data"])
        if fault == "drop":                                    # 受け取ったが、返事の前に接続が切れる
            self.close_connection = True
            return self.connection.close()
        if len(session["data"]) == session["size"]:
            return self._reply(200, b'{"id": "x"}')
        got = len(session["data"])
        return self._reply(308, headers=[("Range", f"bytes=0-{got - 1}")] if got else [])

    def _media(self, data, fault):
        first = int((self.headers.get("Range") or "bytes=0-")[6:-1])
        part = data[first:]
        self.send_response(206 if first else 200)
        self.send_header("Content-Length", str(len(part)))
        if first:
            self.send_header("Content-Range", f"bytes {first}-{len(data) - 1}/{len(data)}")
        self.end_headers()
        self.wfile.write(part[:len(part) // 2] if fault == "cut" else b"x" * len(part) if fault == "damaged" else part)
        self.close_connection = fault == "cut" or self.close_connection

    do_GET = do_POST = do_PUT = _handle


@pytest.fixture
def cloud(monkeypatch):
    servers, waits = [], []

    def start(shared_drive=None):
        server = FakeDrive(shared_drive)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        monkeypatch.setattr(drive, "API", server.base)
        server.waits = waits
        return server

    monkeypatch.setenv("ORPHEUS_DRIVE_TOKEN", TOKEN)
    monkeypatch.setattr(archive_upload, "sleep", waits.append)
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path.resolve() / "studio"
    for name, data in (("trial/a.wav", random.Random(1).randbytes(2 * 1024**2)), ("trial/b.wav", b"clip"), ("trial/c/d.wav", b"other")):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data + hashlib.sha512(name.encode()).digest() * (30_000 if name.endswith("b.wav") else 1))
    plan = tmp_path.resolve() / "plan.json"
    paths.plan(root, ["trial"], [], [], 0, plan)
    out = tmp_path.resolve() / "bundle"
    archive.pack(root, plan, out, 1)
    return out


def _upload(bundle, **options):
    return archive_upload.upload(bundle, "folder", bundle.parent / "state.json", chunk_mib=options.pop("chunk_mib", 1), wait=0, **options)


def test_upload_then_unchanged_release_checks_and_fetch(cloud, bundle):
    server = cloud()
    result = _upload(bundle)
    names = {name for name, _ in server.files.values()}
    assert result["status"] == "uploaded" and names == {p.name for p in bundle.iterdir()} and drive.MARKER in names
    assert not (bundle.parent / "state.json").exists()
    # 続けて、これまでの照合と原本の削除が、条件を変えずにそのまま動く
    assert drive.verify_drive(bundle, folder_id="folder")["drive"]["source"] == "api"
    puts = len([row for row in server.log if row[0] == "chunk"])
    assert _upload(bundle)["skipped"] == len(names) and len([row for row in server.log if row[0] == "chunk"]) == puts
    out = bundle.parent / "back"
    server.plan = [("media", None), ("media", "cut"), ("media", 503)]
    got = archive_upload.fetch("folder", out)
    assert got["verified"] and {p.name: sha256(p) for p in out.iterdir()} == {p.name: sha256(p) for p in bundle.iterdir()}
    assert any(kind == "media" and span for kind, span, _ in server.log)            # 切れた所から続けた
    assert got["downloaded"] == got["files"] and archive_upload.fetch("folder", out)["downloaded"] == 0
    root = bundle.parent / "studio"
    confirm = archive.digest(archive.load(bundle))
    assert drive.release(bundle, root, confirm, bundle.parent / "receipt.jsonl", folder_id="folder")["released"] == 3
    assert not (root / "trial/a.wav").exists()


@pytest.mark.parametrize("plan", [
    [("session", 503), ("chunk", "drop")], [("chunk", 503), ("query", 500)], [("chunk", None), ("chunk", "expired")],
    [("session", 429)], [("session", 403)], [("chunk", "short")],
])
def test_upload_goes_on_after_transient_failures(cloud, bundle, plan):
    server = cloud()
    server.plan = list(plan)
    _upload(bundle)
    assert server.plan == [] and {name: hashlib.sha256(data).hexdigest() for name, data in server.files.values()} == {
        p.name: sha256(p) for p in bundle.iterdir()}
    if ("session", 429) in plan:
        assert server.waits == [7.0]


def _positions(monkeypatch, answer, limit=200):
    """_put を、answer(送った範囲, 本文) の返す位置に替える。止まらなければ limit 回で落とす。"""
    calls = []

    def put(session, span, body):
        calls.append(span)
        assert len(calls) < limit, "止まりません"
        return answer(span, body)

    monkeypatch.setattr(archive_upload, "_put", put)
    monkeypatch.setattr(archive_upload, "sleep", lambda _: None)
    return calls


def _send(path, session="s"):
    archive_upload._send_file(path, path.stat().st_size, session, lambda: "new", lambda _: None, lambda: False, 10)


@pytest.mark.parametrize("session", ["s", None])
def test_upload_stops_when_only_the_position_query_succeeds(tmp_path, monkeypatch, session):
    (tmp_path / "a").write_bytes(b"x" * 100)

    def answer(span, body):
        if body:
            raise archive_upload._Retry
        return 0

    calls = _positions(monkeypatch, answer)
    with pytest.raises(PipelineError, match="続けて失敗"):
        _send(tmp_path / "a", session)
    assert len([span for span in calls if "*" not in span]) == archive_upload.ATTEMPTS


def test_upload_that_keeps_falling_back_stops(tmp_path, monkeypatch):
    """10 進んでは 0 に戻る返事。前にも届いた所までの進みでは、回数を戻さない。"""
    (tmp_path / "a").write_bytes(b"x" * 100)
    calls = _positions(monkeypatch, lambda span, body: 10 if span.startswith("bytes 0-") else 0)
    with pytest.raises(PipelineError, match="続けて失敗"):
        _send(tmp_path / "a", None)
    assert len(calls) == 2 * archive_upload.ATTEMPTS


def test_upload_goes_back_to_the_position_drive_reports(tmp_path, monkeypatch):
    """失敗を挟んでも、進んでいる間は続ける。戻った位置からは送り直す。"""
    (tmp_path / "a").write_bytes(b"x" * 100)
    got, seen = [0], []

    def answer(span, body):
        seen.append(span)
        if body and seen.count(span) == 1 and len(seen) % 3 == 0:
            raise archive_upload._Retry
        if span.startswith("bytes 50-") and "back" not in seen:
            seen.append("back")
            got[0] = 20
            return 20
        if body:
            assert int(span[6:].split("-")[0]) == got[0]
            got[0] += len(body)
        return None if got[0] == 100 else got[0]

    _positions(monkeypatch, answer)
    _send(tmp_path / "a", None)
    assert got == [100] and seen.count("bytes 20-29/100") >= 2


def test_download_that_restarts_without_getting_further_stops(tmp_path, monkeypatch):
    """Range を無視して初めから返し、長く切れる・短く切れるを繰り返す。"""
    calls = []

    def receive(url, partial, have, size):
        calls.append(have)
        assert len(calls) < 200, "止まりません"
        partial.write_bytes(b"x" * (80 if len(calls) % 2 else 50))
        raise archive_upload._Retry

    monkeypatch.setattr(archive_upload, "_receive", receive)
    monkeypatch.setattr(archive_upload, "sleep", lambda _: None)
    with pytest.raises(PipelineError, match="続けて失敗"):
        archive_upload._download({"name": "a", "id": "i", "size": "100", "sha256Checksum": "0" * 64}, tmp_path / "a")
    assert len(calls) == archive_upload.ATTEMPTS


def test_a_finished_file_is_not_sent_twice_when_its_session_is_gone(cloud, bundle):
    """最後の返事が届かず、問い合わせのときにはセッションも消えていた。同じ名前のファイルを 2 つ作らない。"""
    server = cloud()
    server.plan = [("chunk", "drop"), ("query", "expired")]
    assert _upload(bundle)["status"] == "uploaded"
    names = [name for name, _ in server.files.values()]
    assert len(names) == len(set(names)) and len(server.sessions) == len(names)


def test_upload_resumes_from_the_received_position_after_a_stop(cloud, bundle, monkeypatch):
    server = cloud()
    big = max(bundle.glob("*.zip"), key=lambda p: p.stat().st_size)
    monkeypatch.setattr(archive_upload, "CHUNK_UNIT", CHUNK)
    real = archive_upload._put
    seen = []

    def stop(session, span, body):
        if len(body) == CHUNK:
            seen.append(span)
            if len(seen) == 3:
                raise KeyboardInterrupt
        return real(session, span, body)

    size = big.stat().st_size
    assert size > 4 * CHUNK
    monkeypatch.setattr(archive_upload, "_put", stop)
    send = archive_upload._send_file
    monkeypatch.setattr(archive_upload, "_send_file", lambda *args: send(*args[:-1], CHUNK))
    with pytest.raises(KeyboardInterrupt):
        _upload(bundle)
    state = json.loads((bundle.parent / "state.json").read_text(encoding="utf-8"))
    assert list(state["sessions"]) == [big.name]
    monkeypatch.setattr(archive_upload, "_put", real)
    server.log.clear()
    _upload(bundle)
    assert ("query", f"bytes */{size}", 0) in server.log
    assert [row[1] for row in server.log if row[0] == "chunk"][0].startswith(f"bytes {2 * CHUNK}-")


def test_expired_token_stops_with_a_resumable_message_and_the_file_is_read_again(cloud, bundle, monkeypatch):
    server = cloud()
    monkeypatch.delenv("ORPHEUS_DRIVE_TOKEN")
    token = bundle.parent / "token.txt"
    monkeypatch.setenv("ORPHEUS_DRIVE_TOKEN_FILE", str(token))
    token.write_text(TOKEN + "\n", encoding="ascii")
    real = archive_upload._open_session

    def expire(*args):
        server.token = "second"
        return real(*args)

    monkeypatch.setattr(archive_upload, "_open_session", expire)
    with pytest.raises(PipelineError, match="再開") as stopped:
        _upload(bundle)
    assert TOKEN not in str(stopped.value)
    token.write_text("second", encoding="ascii")
    assert _upload(bundle)["status"] == "uploaded"


def test_uploads_do_not_overwrite_or_mix(cloud, bundle):
    server = cloud()
    server.files["x"] = ("index.html", b"another")
    with pytest.raises(PipelineError, match="同名の異なる"):
        _upload(bundle)
    server.files["x"] = ("photo.png", b"another")
    with pytest.raises(PipelineError, match="別のファイル"):
        _upload(bundle)
    server.files.clear()
    server.plan = [("session", 400)]
    with pytest.raises(PipelineError, match="HTTP 400"):
        _upload(bundle)
    (bundle.parent / "state.json").write_text('{"format": "orpheus-upload/1", "bundle": "0", "folder_id": "folder", "sessions": {}}')
    with pytest.raises(PipelineError, match="途中経過"):
        _upload(bundle)


def test_a_session_on_another_host_never_gets_the_token(cloud, bundle):
    cloud()
    with pytest.raises(PipelineError, match="以外の宛先"):
        archive_upload._put("https://example.com/upload/x", "bytes */1", b"")


def test_shared_drive_needs_its_id_and_never_releases(cloud, bundle, capsys):
    server = cloud("team")
    with pytest.raises(PipelineError):
        _upload(bundle)
    with pytest.raises(PipelineError, match="共有ドライブ"):
        _upload(bundle, drive_id="another")
    assert _upload(bundle, drive_id="team")["drive"]["source"] == "api"
    assert cli.main(["archive", "check-drive", str(bundle), "--folder-id", "folder", "--live", "--shared-drive", "team"]) == 0
    capsys.readouterr()
    root = bundle.parent / "studio"
    with pytest.raises(PipelineError):
        drive.release(bundle, root, archive.digest(archive.load(bundle)), bundle.parent / "receipt.jsonl", folder_id="folder")
    assert (root / "trial/a.wav").exists() and not (bundle.parent / "receipt.jsonl").exists()
    assert server.files


def test_fetch_only_what_a_path_needs_and_reject_damage(cloud, bundle):
    server = cloud()
    _upload(bundle)
    out = bundle.parent / "part"
    got = archive_upload.fetch("folder", out, path="trial/c")
    need = archive.select(bundle, path="trial/c")["parts"]
    assert got["files"] == 3 + len(need) and {p.name for p in out.glob("*.zip")} == set(need)
    assert archive.select(out, path="trial/c", out=bundle.parent / "restored")["verified"]
    server.plan = [("media", "damaged")]
    with pytest.raises(PipelineError, match="SHA-256"):
        archive_upload.fetch("folder", bundle.parent / "bad")
    assert not list((bundle.parent / "bad").iterdir())


CRYPT = """
import base64, sys
mode, source, target = sys.argv[1:]
data = open(source, "rb").read()
open(target, "wb").write(base64.b85encode(data[::-1]) if mode == "encrypt" else data if mode == "copy" else base64.b85decode(data)[::-1])
"""


def _crypt(folder: Path, encrypt="encrypt", decrypt="decrypt"):
    (folder / "crypt.py").write_text(CRYPT, encoding="utf-8")
    config = folder / "crypt.json"
    config.write_text(json.dumps({"format": "orpheus-crypt/1", "suffix": ".enc", **{
        key: [sys.executable, str(folder / "crypt.py"), mode, "{input}", "{output}"]
        for key, mode in (("encrypt", encrypt), ("decrypt", decrypt))}}), encoding="utf-8")
    return config


def test_sealed_bundle_hides_names_and_comes_back(cloud, bundle, capsys):
    server = cloud()
    base, config = bundle.parent, _crypt(bundle.parent)
    assert cli.main(["archive", "seal", str(bundle), "--out", str(base / "sealed"), "--crypt", str(config)]) == 0
    capsys.readouterr()
    stored = b"".join(p.read_bytes() for p in (base / "sealed").iterdir())
    assert b"trial" not in stored and base64.b85decode((base / "sealed/index.json.enc").read_bytes())[::-1].count(b"trial")
    result = archive_upload.upload(base / "sealed", "folder", base / "state.json", wait=0)
    assert result["sealed"] and all(not name.endswith((".zip", ".html")) for name, _ in server.files.values())
    assert archive_upload.fetch("folder", base / "got")["sealed"]
    done = archive_seal.unseal(base / "got", base / "open", config)
    assert done["verified"] and {p.name: sha256(p) for p in (base / "open").iterdir()} == {p.name: sha256(p) for p in bundle.iterdir()
                                                                                           if p.name != drive.MARKER}
    (base / "got/index.html.enc").write_bytes(b"broken")
    with pytest.raises(PipelineError, match="照合"):
        archive_seal.unseal(base / "got", base / "open2", config)
    assert not (base / "open2").exists() and not list(base.glob(".*seal-*"))


@pytest.mark.parametrize("encrypt, decrypt, message", [("copy", "copy", "暗号化されていません"), ("encrypt", "copy", "元と違います"),
                                                        ("bad", "decrypt", "失敗|元と違います")])
def test_seal_refuses_a_program_that_does_not_round_trip(bundle, encrypt, decrypt, message):
    config = _crypt(bundle.parent, encrypt, decrypt)
    if encrypt == "bad":
        (bundle.parent / "crypt.py").write_text("raise SystemExit(3)")
    with pytest.raises(PipelineError, match=message):
        archive_seal.seal(bundle, bundle.parent / "sealed", config)
    assert not (bundle.parent / "sealed").exists() and not list(bundle.parent.glob(".seal-*"))
