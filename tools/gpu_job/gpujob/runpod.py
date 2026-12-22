"""RunPod の公式 REST API v2（https://api.runpod.io/v2、2026-12 に文書で確認）で Pod を扱う。

実際の API へつないだ確認はしていない。テストは偽のサーバーだけ。文書にない挙動は決めつけず、読めなければ「不明」にする。
"""

import hashlib
import http.client
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote as urlquote
from urllib.parse import urlencode, urlsplit
from uuid import uuid4

from .agent import JobError, Redactor, direct_opener, require
from .common import TransportError, fields, money, stamp
from .links import SshLink
from .providers import NotCreated, NotReady, PriceChanged, Provider, argv_of

API = "https://api.runpod.io/v2"
KEY_LINE = re.compile(r"(ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp(?:256|384|521)) ([A-Za-z0-9+/=]+)")


class ApiError(JobError):
    def __init__(self, status, code, detail):
        super().__init__(f"RunPod が HTTP {status} を返しました: {detail}")
        self.status, self.code = status, code
        self.after, self.unsure = "", False


class Api:
    """鍵を付けたまま別の場所へ転送されないようにし、応答に鍵が混ざっても表示しない。"""

    def __init__(self, base, key):
        where = urlsplit(base)
        require(where.scheme == "https" or (where.scheme == "http" and where.hostname in ("127.0.0.1", "localhost")),
                "api は https で指定してください")
        self.base, self.key = base.rstrip("/"), key
        self.opener = direct_opener()
        self.wait = 1.0

    def once(self, method, path, body, headers):
        data = None if body is None else json.dumps(body).encode()
        head = {"Authorization": f"Bearer {self.key}", "Accept": "application/json", "User-Agent": "orpheus-gpu-job",
                **({"Content-Type": "application/json"} if data else {}), **headers}
        request = urllib.request.Request(self.base + path, data=data, headers=head, method=method)
        try:
            with self.opener.open(request, timeout=60) as reply:
                raw = reply.read(32 * 1024 * 1024)
                doc = json.loads(raw) if raw else {}
                if not isinstance(doc, dict):
                    raise TransportError("RunPod の応答の形が違います")
                return reply.status, doc
        except urllib.error.HTTPError as exc:
            try:
                doc = json.loads(exc.read(64 * 1024))
            except (ValueError, OSError):
                doc = {}
            doc = doc if isinstance(doc, dict) else {}
            detail = Redactor([self.key]).text(str(doc.get("detail") or doc.get("title") or exc.reason))[:500]
            error = ApiError(exc.code, doc.get("code"), detail)
            error.after = exc.headers.get("Retry-After") or ""
            raise error from None
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise TransportError(f"RunPod と通信できません（{type(exc).__name__}）") from None

    def __call__(self, method, path, body=None, headers=None, tries=4, before=None):
        """429 は指示どおり待つ。5xx と通信断は、繰り返しても二重にならない呼び出しだけをここへ渡す。

        途中で返事を失ったことがあれば、最後の失敗に unsure を付ける（前の依頼が通ったかもしれない）。
        before は、送り直しも含めて送る直前に毎回呼ぶ。例外を出せば、その回は送らない。
        """
        unsure = False
        for attempt in range(tries):
            if before:
                before(unsure)
            try:
                return self.once(method, path, body, headers or {})
            except ApiError as exc:
                exc.unsure = unsure = unsure or exc.status >= 500
                if attempt == tries - 1 or not (exc.status == 429 or exc.status >= 500):
                    raise
                try:
                    pause = min(60.0, float(exc.after))
                except (TypeError, ValueError):
                    pause = self.wait * 2 ** attempt
            except TransportError:
                unsure = True
                if attempt == tries - 1:
                    raise
                pause = self.wait * 2 ** attempt
            time.sleep(pause)


class RunPodProvider(Provider):
    name = "runpod"
    paid = can_list = image_used = True
    machine = True
    min_lease = 180  # stopAt は 90 秒ほど遅れて効くと文書にある
    stopped = ("gone",)  # EXITED は計算の課金だけが止まった状態。消えたことまで確かめる
    capacity_wait = 30.0
    settle = 240.0  # 切れた作成の要求が遅れて通るまでの長さは文書に無い。手元の待ち（60 秒）より十分長く選んだ値

    def __init__(self, config):
        fields(config, "提供元の設定", ["provider"],
               ["api", "key_env", "cloud", "data_centers", "root", "python", "identity_file", "cmd", "registry", "host_key",
                "copy", "programs", "nvidia_smi", "per_hour", "extra_per_hour"])
        super().__init__(config)
        self.key_env = config.get("key_env", "RUNPOD_API_KEY")
        key = os.environ.get(self.key_env, "")
        require(len(key) >= 8, f"RunPod の鍵がありません（環境変数 {self.key_env}）")
        self.key_id = hashlib.sha256(b"gpu-job-key-id\0" + key.encode()).hexdigest()[:12]
        self.api = Api(config.get("api", API), key)
        self.cloud = config.get("cloud", "SECURE")
        require(self.cloud in ("SECURE", "COMMUNITY"), "cloud は SECURE か COMMUNITY です")
        self.host_key = config.get("host_key", "exec")
        require(self.host_key in ("exec", "accept-new"), "host_key は exec か accept-new です")
        self.extra_rate = money(config.get("extra_per_hour", 0), "extra_per_hour")
        self.deleted = set()

    # ---- 計画 ----

    def quote(self, contract):
        """候補ごとの単価と空きを読む。見積もりには一番高い候補を使う。"""
        gpu = contract["gpu"]
        require(gpu, "RunPod には契約の gpu が要ります")
        require(contract["stop"]["lease_seconds"] >= self.min_lease, f"RunPod では lease_seconds を {self.min_lease} 以上にしてください")
        require(contract["image"], "RunPod には digest で固定した image が要ります")
        require(contract["currency"] == "USD", "RunPod の単価は USD です。契約の currency を USD にしてください")
        rows, notes = [], ["単価は計算の分だけです。ディスクの分は extra_per_hour で足せます"]
        for name in gpu["types"]:
            query = urlencode({"include": "AVAILABILITY", "product": "POD", "count": gpu["count"], "cloud": self.cloud})
            try:
                _, doc = self.api("GET", f"/catalog/gpus/{urlquote(name, safe='')}?{query}")
            except ApiError as exc:
                require(exc.status in (400, 404), str(exc))
                notes.append(f"{name}: 一覧にありません")
                continue
            memory, price = doc.get("memory"), (doc.get("price") or {}).get(self.cloud.lower())
            if type(memory) is not int or memory < gpu["min_vram_gb"]:
                notes.append(f"{name}: メモリが足りないので候補から外します")
                continue
            if not price:
                notes.append(f"{name}: 単価が読めないので候補から外します")
                continue
            rows.append({"type": name, "memory_gb": memory, "availability": doc.get("availability"),
                         "per_hour": str(money(price, "単価") * gpu["count"])})
        require(rows, "条件に合う GPU がありません。" + " / ".join(notes[1:]))
        rate, source = max(money(r["per_hour"], "単価") for r in rows), "RunPod の応答（候補のうち一番高いもの）"
        if self.config.get("per_hour") is not None:
            rate, source = money(self.config["per_hour"], "per_hour"), "利用者の指定"
        return {"per_hour": rate + self.extra_rate, "source": source, "gpu": rows, "notes": notes}

    # ---- 作る ----

    def body(self, label, contract, gpu_type, until_ms):
        gpu = contract["gpu"]
        spec = {"id": gpu_type, "count": gpu["count"]}
        if gpu["min_ram_gb"]:
            spec["minRamPerGpu"] = math.ceil(gpu["min_ram_gb"] / gpu["count"])
        if gpu["min_vcpu"]:
            spec["minVcpuCountPerGpu"] = math.ceil(gpu["min_vcpu"] / gpu["count"])
        if gpu["min_cuda"]:
            spec["minCudaVersion"] = gpu["min_cuda"]
        body = {"name": label, "cloud": self.cloud, "gpu": spec, "image": contract["image"], "disk": contract["disk_gb"],
                "ports": ["22/tcp"], "startSsh": True, "stopAt": stamp(until_ms),
                "restarts": {"policy": "NEVER", "terminateOnExit": True}}
        if self.config.get("data_centers"):
            body["dataCenterIds"] = self.config["data_centers"]
        if self.config.get("registry"):
            body["registry"] = self.config["registry"]
        if self.config.get("cmd"):
            body["cmd"] = argv_of(self.config["cmd"], "cmd")
        return body

    def create(self, tag, label, contract, quote, until_ms):
        """候補を順に 1 回ずつ試す。空きが無いだけなら NotReady（呼ぶ側が queue_seconds まで待つ）。

        次へ進むのは、確かに断られたときだけ。返事が分からなければ、そこで例外にする。
        Idempotency-Key は要求ごとに新しくする。同じ値で本文（期限の stopAt など）が違うと 409 になる。通信のやり直しでは変えない。
        """
        refused = []
        for row in quote["gpu"]:
            body = self.body(label, contract, row["type"], until_ms)
            try:
                status, pod = self.api("POST", "/pods", body, {"Idempotency-Key": f"{tag}-{uuid4().hex}"}, before=self.before_post)
            except ApiError as exc:
                if exc.unsure:
                    raise
                if exc.status == 400:  # この GPU を今は置けない
                    refused.append(f"{row['type']}: {exc}")
                    continue
                if exc.status in (401, 402, 403, 404, 413, 422, 429) or (exc.status == 409 and exc.code):
                    raise NotCreated(str(exc)) from None
                raise
            require(status == 201 and isinstance(pod.get("id"), str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", pod["id"]),
                    "RunPod の作成の応答が文書と違います")
            rate = money(pod.get("cost"), "作成後の単価") + self.extra_rate if type(pod.get("cost")) in (int, float) else None
            made = {"id": pod["id"], "per_hour": rate if rate is not None else quote["per_hour"], "gpu_type": row["type"]}
            made["problem"] = PriceChanged(f"作成後の単価 {rate} が見積もり {quote['per_hour']} を超えました") \
                if rate is not None and rate > quote["per_hour"] * money("1.001", "余裕") else None
            return made
        raise NotReady("空きのある GPU がありません。" + " / ".join(refused))

    # ---- 状態 ----

    def pod(self, ident):
        try:
            return self.api("GET", f"/pods/{ident}")[1]
        except ApiError as exc:
            if exc.status == 404:
                raise
            raise TransportError(str(exc)) from None

    def state(self, ident):
        try:
            status = self.pod(ident).get("status")
        except ApiError:
            # 404 は「見る権限がない」でも返る。作った時と同じ鍵で消えているか、自分の削除が通ったときだけ信じる
            if ident in self.deleted or (self.known_key == self.key_id and all(p["id"] != ident for p in self.listing())):
                return "gone"
            raise TransportError("Pod が見えませんが、作ったときと鍵が違うので消えたとは言えません") from None
        table = {"PROVISIONING": "starting", "STARTING": "starting", "RUNNING": "running", "EXITED": "stopped",
                 "ERROR": "stopped", "TERMINATED": "gone"}
        if status not in table:
            raise TransportError(f"Pod の状態が文書と違います: {str(status)[:40]}")
        return table[status]

    def listing(self):
        rows, cursor = [], None
        for _ in range(100):
            _, doc = self.api("GET", "/pods?" + urlencode({"limit": 1000, **({"cursor": cursor} if cursor else {})}))
            page, more = doc.get("pods"), doc.get("pagination") or {}
            if not isinstance(page, list):
                raise TransportError("Pod の一覧の形が文書と違います")
            rows += [{"id": p.get("id"), "name": p.get("name"), "status": p.get("status"), "created_at": p.get("createdAt"),
                      "per_hour": p.get("cost")} for p in page if isinstance(p, dict)]
            if not more.get("hasNextPage"):
                return rows
            cursor = more.get("nextCursor")
            if not cursor:
                raise TransportError("Pod の一覧の続きが読めません")
        raise TransportError("Pod の一覧が長すぎます")

    def renew(self, ident, until_ms):
        self.api("PATCH", f"/pods/{ident}", {"stopAt": stamp(until_ms)})

    def stop(self, ident):
        try:
            self.api("DELETE", f"/pods/{ident}")
            self.deleted.add(ident)
        except ApiError as exc:
            if exc.status != 404:
                raise TransportError(str(exc)) from None

    def cleanup(self, ident, tag):
        """Pod ごと消えるので、することはない。"""

    # ---- つなぐ ----

    def connect(self, ident, folder):
        pod = self.pod(ident)
        status = pod.get("status")
        if status in ("EXITED", "ERROR", "TERMINATED"):
            code = (pod.get("restarts") or {}).get("lastExitCode")
            raise JobError(f"Pod が始まる前に終わりました（{status}、終了コード {code}）。image が動き続けるか確かめてください")
        direct = (pod.get("ssh") or {}).get("direct")
        if status != "RUNNING" or not direct:
            raise NotReady("Pod の準備を待っています")
        options = ["-o", f"UserKnownHostsFile={self.trust(ident, direct, Path(folder))}", "-o", "GlobalKnownHostsFile=none",
                   "-o", f"StrictHostKeyChecking={'yes' if self.host_key == 'exec' else 'accept-new'}"]
        return SshLink(direct["host"], f"{self.config.get('root', '/root/gpu_jobs')}/{ident}", direct.get("username", "root"),
                       direct["port"], self.config.get("identity_file"), self.config.get("python", "python3"), options,
                       self.config.get("programs"), self.config.get("copy", "scp"))

    def trust(self, ident, direct, folder):
        """接続先のホスト鍵を、鍵付きの HTTPS の API 越しに読んでおく。最初の接続を無条件には信じない。"""
        file = folder / "known_hosts"
        if self.host_key == "exec" and not file.exists():
            command = ["sh", "-c", "cat /etc/ssh/ssh_host_*_key.pub"]
            try:
                _, done = self.api("POST", f"/pods/{ident}/exec", {"command": command}, tries=1)
            except ApiError as exc:
                if exc.status in (409, 429, 500, 502, 503, 504):
                    raise NotReady("ホスト鍵を読めるのを待っています") from None
                raise JobError(f"ホスト鍵を読めません（{exc}）。鍵を確かめずにつなぐなら host_key を accept-new にしてください") from None
            keys = [m.groups() for m in map(KEY_LINE.match, str(done.get("stdout")).splitlines()) if m]
            if not keys:
                raise NotReady("sshd の準備を待っています")
            host = direct["host"] if direct["port"] == 22 else f"[{direct['host']}]:{direct['port']}"
            file.write_text("".join(f"{host} {kind} {key}\n" for kind, key in keys), encoding="ascii", newline="\n")
        # ssh の -o の値では空白が区切りになるので、必ず引用符で囲む
        return f'"{file.as_posix()}"'
