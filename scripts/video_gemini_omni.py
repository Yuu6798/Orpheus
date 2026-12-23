r"""Gemini Omni 1.2 Flash 向けの標準ライブラリ単体・動画生成アダプタ（**画像と指示文を Google の Gemini API へ送る**）。

Orpheus 本体はネットワークを呼ばない。本スクリプトは利用者が明示的に `--allow-send` を
付けたときのみ Interactions API（v1beta）へ送信し、生成された MP4 を原子的置換で保存する。

- **依存追加なし**: Python 標準ライブラリのみで動作する（任意で Pillow がある場合のみ `--resize-1080p` の縮小・JPEG 圧縮を使用）。
- **鍵と接続先の厳格制限**: 環境変数 `GEMINI_API_KEY` のみから鍵を読み、鍵を付ける通信先は
  `https://generativelanguage.googleapis.com`（ポート 443）のみに限定する。`@` / `\` を含む URL・他ホストの `uri`・3xx 転送をすべて拒否する。
- **作り直しは明示だけ**: 依頼の指紋（モデル・指示文・入力画像・出力設定）を `<out>.result.json` に残す。同じ依頼の動画は送らずに使い、
  依頼が変わったとき・記録の無い動画があるときは理由を出して止まる（`--regenerate-changed` / `--adopt-existing` / `--force`）。
- **続きから**: 送る前に `<out>.job.json` を書く。受け付け済みの依頼は、もう一度実行すると送り直さずに続きを待つ・取りに行く。
  受け付けられたか分からない依頼は、二重の課金を避けて送り直さない（`--force` で作り直す）。
- **課金・日次上限の暴走防止**: HTTP 402 や日次レート上限（`requests per day` 等）は致命エラーとしてリトライせず即停止し、残りの投入を打ち切る。
  生成の送り直しは 429 と 503 だけ。上限と累計の台帳は `--max-calls` / `--max-tokens` / `--max-cost` / `--ledger`（docs/external-api.md）。
- **生返答の保全と記録**: HTTP 200 の返答は解析前に `<out>.response_raw.json` へ保存し、成功時は巨大 base64 を伏せた構造控えに置換、異常時は生返答を残す。
  `<out>.result.json`（`video-job-result/0.1`）には経過秒・SHA-256・バイト数・トークン数（`usage`）だけを記録し、料金や秘密情報は書かない。
- **生成直後の目視**: 保存した MP4 は `uv run mv sheet OUT.mp4 --out OUT_qa8.jpg --count 8 --brief` で 8 コマ確認する。

使い方（単発）:
    python scripts/video_gemini_omni.py --image start.png --prompt "..." --out clip.mp4 --duration 5s --allow-send
    python scripts/video_gemini_omni.py --image start.png --prompt "..." --out clip.mp4 --dry-run

使い方（マニフェスト並列投入・既存 MP4 の照合・投入間隔制御）:
    python scripts/video_gemini_omni.py --manifest jobs.json --out-dir clips --workers 2 --stagger-s 6 --allow-send

使い方（`mv handoff run` のアダプタ。送信の許可は mv handoff run --allow-send が確かめる）:
    python scripts/video_gemini_omni.py --allow-send --request REQ --output OUT --outputs-dir DIR
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request  # noqa: F401  （偽の応答を使うテストの差し替え口）
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_api as ext  # noqa: E402
import gemini_common as gc  # noqa: E402
from gemini_common import (  # noqa: E402
    API_BASE,
    BLOCKED_STATUSES,
    MIME_BY_EXT,
    PENDING_STATUSES,
    is_allowed_api_url,
    is_fatal_quota_or_billing_error,
)

DEFAULT_MODEL = "gemini-omni-1.2-flash"
DEFAULT_DURATION = "5s"
DEFAULT_RESOLUTION = "1080p"
DEFAULT_ASPECT_RATIO = "16:9"
DEFAULT_TIMEOUT_S = 300.0
DEFAULT_POLL_TIMEOUT_S = 1800.0
DEFAULT_STAGGER_S = 6.0
RESULT_SCHEMA = "video-job-result/0.1"
PACKET_REQUEST_SCHEMA = "video-job-request/0.1"
PACKET_RESULT_SCHEMA = "video-job-result/0.2"
TOOL_NAME = "video_gemini_omni"

# 公式の動画の設定（2026-12 の文書）。3〜15 秒の整数、始点と終点を渡すときは 10 秒まで、参照画像は 6 枚まで。
ALLOWED_ASPECT_RATIOS = frozenset({"16:9", "9:16"})
ALLOWED_RESOLUTIONS = frozenset({"360p", "720p", "1080p", "4k"})
MIN_SECONDS, MAX_SECONDS, MAX_BETWEEN_SECONDS, MAX_REFERENCES = 3, 15, 10, 6
GOOD_STATUSES = frozenset({"ok", "dry_run", "skipped_existing", "adopted_existing", "submitted"})
_default_open = gc.default_open


def _load_image_b64(path: Path, *, resize_1080p: bool = False, jpeg_quality: int = 95) -> tuple[str, str, str]:
    """画像を読み込み (mime_type, base64_str, raw_sha256) を返す。"""
    raw = path.read_bytes()
    src_sha = hashlib.sha256(raw).hexdigest()
    if resize_1080p:
        try:
            from PIL import Image, ImageOps
        except ImportError as exc:
            raise RuntimeError("--resize-1080p には Pillow が必要です") from exc
        with Image.open(io.BytesIO(raw)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            box = (1920, 1080) if img.width >= img.height else (1080, 1920)     # 縦の絵は縦の 1080p に収める
            if img.width > box[0] or img.height > box[1]:
                img.thumbnail(box, Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=jpeg_quality)
            encoded = buf.getvalue()
        return "image/jpeg", base64.standard_b64encode(encoded).decode("ascii"), src_sha
    mime = MIME_BY_EXT.get(path.suffix.lower(), "image/png")
    return mime, base64.standard_b64encode(raw).decode("ascii"), src_sha


def _validate_duration(duration: str, *, between: bool = False) -> str:
    d = str(duration).strip().lower()
    if not d.endswith("s") or not d[:-1].isdigit():
        raise ValueError(f"duration は '4s'・'5s' のような秒指定にしてください: {duration!r}")
    secs = int(d[:-1])
    limit = MAX_BETWEEN_SECONDS if between else MAX_SECONDS
    if secs < MIN_SECONDS or secs > limit:
        raise ValueError(f"duration の秒数が範囲外です ({MIN_SECONDS}..{limit}s{'、始点と終点の 2 枚を渡すとき' if between else ''}): {duration!r}")
    return f"{secs}s"


def _duration_text(seconds) -> str:
    """束の duration_s（数）→ '5s'。5.0 は 5 と同じ。端数のある秒はそのまま渡し、_validate_duration が断る。"""
    return f"{int(seconds) if isinstance(seconds, float) and seconds.is_integer() else seconds}s"


def build_payload(
    *,
    prompt: str,
    image_path: Path | None = None,
    end_image_path: Path | None = None,
    reference_paths: list[Path] | None = None,
    model: str = DEFAULT_MODEL,
    duration: str = DEFAULT_DURATION,
    resolution: str = DEFAULT_RESOLUTION,
    aspect_ratio: str = DEFAULT_ASPECT_RATIO,
    delivery: str = "uri",
    store: bool = False,
    resize_1080p: bool = False,
    background: bool = False,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Interactions API（v1beta）向け動画生成ペイロードと入力ハッシュ記録を組み立てる。"""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt は空にできません")
    if end_image_path is not None and image_path is None:
        raise ValueError("終点の画像だけでは送れません。始点の画像も指定してください")
    references = list(reference_paths or [])
    if references and image_path is not None:
        raise ValueError("参照画像と始点・終点の画像は同時に使えません")
    if len(references) > MAX_REFERENCES:
        raise ValueError(f"参照画像は {MAX_REFERENCES} 枚までです（現在 {len(references)} 枚）")
    dur = _validate_duration(duration, between=end_image_path is not None)
    if resolution not in ALLOWED_RESOLUTIONS:
        raise ValueError(f"resolution は {sorted(ALLOWED_RESOLUTIONS)} のいずれかを指定してください: {resolution!r}")
    if aspect_ratio not in ALLOWED_ASPECT_RATIOS:
        raise ValueError(f"aspect_ratio は {sorted(ALLOWED_ASPECT_RATIOS)} のいずれかを指定してください: {aspect_ratio!r}")
    if delivery not in {"uri", "inline"}:
        raise ValueError(f"delivery は 'uri' または 'inline' にしてください: {delivery!r}")
    if background and not store:
        raise ValueError("--background には --store が必要です（公式仕様で、履歴を残さない依頼は裏で動かせません）")

    inputs: list[dict[str, Any]] = []
    input_meta: list[dict[str, str]] = []
    for role, path in (("start_frame", image_path), ("end_frame", end_image_path), *(("reference", p) for p in references)):
        if path is None:
            continue
        mime, b64, sha = _load_image_b64(path, resize_1080p=resize_1080p)
        inputs.append({"type": "image", "mime_type": mime, "data": b64})
        input_meta.append({"role": role, "name": path.name, "sha256": sha, "mime_type": mime})
    inputs.append({"type": "text", "text": prompt.strip()})

    payload: dict[str, Any] = {
        "model": model,
        "input": inputs,
        "store": bool(store),
        "response_format": {
            "type": "video",
            "delivery": delivery,
            "aspect_ratio": aspect_ratio,
            "duration": dur,
            "resolution": resolution,
        },
    }
    if background:
        payload["background"] = True
    if references:
        payload["generation_config"] = {"video_config": {"task": "reference_to_video"}}
    return payload, input_meta


def request_record(payload: dict[str, Any], input_meta: list[dict[str, str]], resize_1080p: bool) -> dict[str, Any]:
    """結果の絵を決める依頼の中身。届け方（store・delivery・background）とファイル名は含めない。"""
    return {
        "model": payload["model"],
        "prompt_sha256": hashlib.sha256(payload["input"][-1]["text"].encode("utf-8")).hexdigest(),
        "inputs": [{"role": m["role"], "sha256": m["sha256"]} for m in input_meta],
        "response_format": {k: v for k, v in payload["response_format"].items() if k != "delivery"},
        "resize_1080p": bool(resize_1080p and input_meta),
    }


# ---- 既にある動画 ----------------------------------------------------------------------------------

_LABELS = {"model": "モデル", "prompt_sha256": "指示文", "inputs": "入力画像", "response_format": "出力設定", "resize_1080p": "入力の縮小"}


def existing_state(out_mp4: Path, record: dict[str, Any]) -> tuple[str, str | None]:
    """出力先の動画を今の依頼と照らす。→ (new / same / changed / unverified, 理由)。"""
    if not out_mp4.exists():
        return "new", None
    try:
        old = json.loads(out_mp4.with_suffix(".result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = None
    if not isinstance(old, dict) or old.get("status") != "ok":
        return "unverified", "この動画を作った依頼の記録がありません"
    before = old.get("request")
    if not isinstance(before, dict):       # 指紋を残す前の記録。分かる所だけ比べる
        output = old.get("response_format")
        before = {"model": old.get("model"),
                  "inputs": [{"role": m.get("role"), "sha256": m.get("sha256")} for m in old.get("inputs") or []]}
        if isinstance(output, dict):
            before["response_format"] = {k: v for k, v in output.items() if k != "delivery"}
    changed = [_LABELS[key] for key in _LABELS if key in before and before[key] != record[key]]
    if changed:
        return "changed", f"前の動画と {'・'.join(changed)} が違います"
    if not old.get("request_sha256"):
        return "unverified", "前の記録に指示文の指紋がなく、同じ依頼か確かめられません"
    if hashlib.sha256(out_mp4.read_bytes()).hexdigest() != old.get("sha256"):
        return "unverified", "記録の後で動画の中身が変わっています"
    return "same", None


def _archive_previous(out_mp4: Path) -> str | None:
    """作り直す前の動画と記録を history/ へ移す（同じ絵は二度と作れないので消さない）。"""
    if not out_mp4.exists():
        return None
    folder = out_mp4.parent / "history"
    folder.mkdir(parents=True, exist_ok=True)
    number = 1
    while (folder / f"{out_mp4.stem}_{number:03d}.mp4").exists() or (folder / f"{out_mp4.stem}_{number:03d}.result.json").exists():
        number += 1
    name = f"{out_mp4.stem}_{number:03d}"
    result = out_mp4.with_suffix(".result.json")
    if result.exists():
        ext.write_atomic(folder / f"{name}.result.json", result.read_bytes())
    os.replace(out_mp4, folder / f"{name}.mp4")
    return f"history/{name}.mp4"


# ---- 応答 ------------------------------------------------------------------------------------

def _strip_large_base64(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: f"<omitted base64 len={len(v)}>" if k == "data" and isinstance(v, str) and len(v) > 256
                else _strip_large_base64(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_large_base64(x) for x in obj]
    return obj


def _extract_video_ref(resp: dict[str, Any]) -> tuple[str | None, str | None]:
    """応答 JSON から (uri, base64_data) を取り出す。"""
    blocks: list[Any] = [resp.get("output_video")]
    for container_key in ("outputs", "steps"):
        items = resp.get(container_key)
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict) or item.get("type") in ("user_input", "thought"):
                continue
            if item.get("type") == "video":
                blocks.append(item)
            content = item.get("content")
            if isinstance(content, list):
                blocks.extend(b for b in content if isinstance(b, dict) and b.get("type") == "video")
    for block in blocks:
        if isinstance(block, dict):
            uri = block.get("uri") if isinstance(block.get("uri"), str) else None
            data = block.get("data") if isinstance(block.get("data"), str) else None
            if uri or data:
                return uri, data
    return None, None


def _file_urls(uri: str) -> tuple[str | None, str]:
    """Files の uri から (状態を読む URL, ダウンロードの URL)。Files の形でなければ状態は None。"""
    url = uri if uri.startswith(("https://", "http://")) else f"{API_BASE}/{uri.lstrip('/').removeprefix('v1beta/')}"
    found = re.search(r"/v1beta/files/([A-Za-z0-9_-]+)", url)
    if found is None or not is_allowed_api_url(url):
        return None, url
    name = f"{API_BASE}/files/{found[1]}"
    return name, f"{name}:download?alt=media"


class _RequestFailure(RuntimeError):
    def __init__(self, message: str, *, fatal: bool = False, uncertain: bool = False, pending: bool = False):
        super().__init__(message)
        self.fatal, self.uncertain, self.pending = fatal, uncertain, pending


class _Finished(ValueError):
    """サーバー側の結末は分かったが、動画が得られない（途中の控えは要らない）。"""


class _Cancelled(Exception):
    pass


def _call(method: str, url: str, key: str, *, stop_event=None, sleep_fn=time.sleep, **options) -> bytes:
    """要求して 200 の本文を返す。生成（POST）の送り直しの待ちは、ほかの依頼の致命エラーで打ち切る。"""
    posting = method == "POST" and stop_event is not None

    def pause(delay):
        if not posting:
            sleep_fn(delay)
        elif stop_event.wait(delay):
            raise _Cancelled

    if posting and stop_event.is_set():
        raise _Cancelled
    try:
        status, _, body = gc.http(method, url, key, sleep_fn=pause, give_up=gc.give_up, paid=method == "POST", **options)
    except ext.UncertainSend as exc:
        raise _RequestFailure(str(exc), uncertain=True) from exc
    except OSError as exc:
        raise _RequestFailure(f"{type(exc).__name__}: {exc}") from exc
    except ValueError as exc:                      # 許可外の宛先・3xx
        raise _RequestFailure(str(exc), fatal=True) from exc
    if status != 200:
        text = body.decode("utf-8", errors="replace")
        raise _RequestFailure(f"HTTP {status}: {text[:500]}", fatal=is_fatal_quota_or_billing_error(status, text),
                              uncertain=method == "POST" and not ext.refused(status))
    return body


class _Job:
    """1 本の動画の送信・待ち・取得。途中の状態は控え（JobNote）に残す。"""

    def __init__(self, *, key: str, note: ext.JobNote, raw_path: Path, request_sha256: str, budget: ext.Budget,
                 poll_timeout_s: float, wait: bool, timeout_s: float, retries: int, opener, sleep_fn, stop_event):
        self.key, self.note, self.raw_path, self.sha, self.budget = key, note, raw_path, request_sha256, budget
        self.poll_timeout_s, self.wait, self.sleep = poll_timeout_s, wait, sleep_fn
        self.options = dict(timeout_s=timeout_s, retries=retries, opener=opener, sleep_fn=sleep_fn, stop_event=stop_event)
        self.ticket: str | None = None
        self.usage: Any = None
        self.interaction_id: str | None = None

    def _get(self, url: str) -> bytes:
        return _call("GET", url, self.key, headers={"Api-Revision": gc.API_REVISION}, **self.options)

    def submit(self, payload: dict[str, Any], seconds: float, discard_note: bool) -> dict[str, Any]:
        ticket = self.ticket = self.budget.reserve(tool=TOOL_NAME, model=payload["model"], request_sha256=self.sha, seconds=seconds)
        try:
            if discard_note:                     # 上限で送らないときは、前の控えを残す
                self.note.clear()
            self.note.begin(self.sha, **self.budget.note_fields(ticket))
        except OSError:
            self.budget.settle(ticket, "refused")
            raise
        headers = {"Content-Type": "application/json"}
        if payload.get("background"):
            headers["Api-Revision"] = gc.API_REVISION
        try:
            raw = _call("POST", f"{API_BASE}/interactions", self.key, body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                        headers=headers, **self.options)
        except (_RequestFailure, _Cancelled) as exc:
            uncertain = getattr(exc, "uncertain", False)
            self.budget.settle(ticket, "unknown" if uncertain else "refused")
            if not uncertain:
                self.note.clear()
            raise
        self.budget.settle(ticket, "done")
        return self._keep(raw)

    def _keep(self, raw: bytes) -> dict[str, Any]:
        """解析の前に生の返答を保存し、控えに指紋を残してから読む。"""
        ext.write_atomic(self.raw_path, raw)
        self.note.accepted(raw_sha256=hashlib.sha256(raw).hexdigest())
        return self._parse(raw)

    def _parse(self, raw: bytes) -> dict[str, Any]:
        response = json.loads(raw.decode("utf-8"))
        if not isinstance(response, dict):
            raise ValueError("API の応答は JSON オブジェクトではありません")
        self.usage = response.get("usage")
        ident = response.get("id")
        if isinstance(ident, str) and ident:
            self.interaction_id = ident
            self.note.accepted(interaction_id=ident)
        if self.ticket and isinstance(self.usage, dict):
            self.budget.settle(self.ticket, "done", self.usage)
        return response

    def resume(self, note: dict[str, Any]) -> dict[str, Any]:
        """受け付け済みの依頼の続き。手元に全文があればそれを、無ければ受け付け番号で読む。"""
        self.budget.require(note.get("ledger_ticket"))
        self.ticket = note.get("ledger_ticket")
        if self.raw_path.is_file():
            raw = self.raw_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() == note.get("raw_sha256"):
                try:
                    return self._parse(raw)
                except ValueError:                       # 壊れた返答。受け付け番号があれば読み直す
                    if not note.get("interaction_id"):
                        raise
        if note.get("interaction_id"):
            self.interaction_id = note["interaction_id"]
            return {"id": self.interaction_id, "status": "in_progress"}
        raise ValueError(f"受け付け済みの依頼の続きを読む手がかりがありません（控え: {self.note.path.name}）")

    def finish(self, response: dict[str, Any]) -> dict[str, Any]:
        """終わるまで待って、最後の応答を返す。"""
        def running():
            return str(response.get("status", "")).lower() in PENDING_STATUSES and self.interaction_id

        if running() and not self.wait:
            raise _RequestFailure("受け付けられました。同じコマンドで続きを取りに行けます", pending=True)
        began, pause = time.monotonic(), 5.0
        while running():
            if time.monotonic() - began >= self.poll_timeout_s:
                raise _RequestFailure(f"{self.poll_timeout_s:g} 秒待っても終わりません。同じコマンドで続きを待てます", pending=True)
            self.sleep(pause)
            pause = min(30.0, pause * 1.5)
            response = self._keep(self._get(f"{API_BASE}/interactions/{urllib.parse.quote(str(self.interaction_id), safe='')}"))
        if self.ticket:
            self.budget.finish(self.ticket, self.usage if isinstance(self.usage, dict) else None)
        return response

    def fetch(self, response: dict[str, Any]) -> bytes:
        """応答の動画のバイト列。Files の uri は、処理が終わって ACTIVE になってから取る。"""
        uri, b64_data = _extract_video_ref(response)
        if uri:
            state_url, url = _file_urls(uri)
            if not is_allowed_api_url(url):
                raise _RequestFailure("許可外ホストの uri を拒否しました", fatal=True)
            if state_url is not None:
                self._wait_active(state_url)
            data = _call("GET", url, self.key, **self.options)
        elif b64_data:
            data = base64.b64decode(b64_data, validate=True)
        else:
            raise _Finished("応答に動画データ（uri/data）が含まれていません（生返答を response_raw.json に保持）")
        if not data:
            raise ValueError("空の動画データを受信しました")
        return data

    def _wait_active(self, url: str) -> None:
        began, pause = time.monotonic(), 5.0
        while True:
            info = json.loads(self._get(url).decode("utf-8"))
            state = str(info.get("state", "")).upper() if isinstance(info, dict) else ""
            if state in ("", "ACTIVE"):
                return
            if state == "FAILED":
                raise _Finished(f"動画の処理が失敗しました（Files state=FAILED）: {json.dumps(info.get('error'), ensure_ascii=False)[:300]}")
            if time.monotonic() - began >= self.poll_timeout_s:
                raise _RequestFailure("動画の準備が終わりません。同じコマンドで続きを待てます", pending=True)
            self.sleep(pause)
            pause = min(30.0, pause * 1.5)


def run_one(
    *,
    out_mp4: Path,
    prompt: str,
    image_path: Path | None = None,
    end_image_path: Path | None = None,
    reference_paths: list[Path] | None = None,
    model: str = DEFAULT_MODEL,
    duration: str = DEFAULT_DURATION,
    resolution: str = DEFAULT_RESOLUTION,
    aspect_ratio: str = DEFAULT_ASPECT_RATIO,
    delivery: str = "uri",
    store: bool = False,
    resize_1080p: bool = False,
    background: bool = False,
    wait: bool = True,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    poll_timeout_s: float = DEFAULT_POLL_TIMEOUT_S,
    retries: int = 2,
    allow_send: bool = False,
    dry_run: bool = False,
    discard_note: bool = False,
    api_key: str | None = None,
    budget: ext.Budget | None = None,
    note_path: Path | None = None,
    raw_path: Path | None = None,
    opener: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    stop_event: threading.Event | None = None,
    save_result: Callable[[dict[str, Any]], None] | None = None,
    recorded_inputs: list[tuple[str, str | None]] | None = None,
) -> dict[str, Any]:
    """1 本の動画生成を実行し、video-job-result/0.1 辞書を返す（既にある動画は見ない。照合は run_checked）。

    途中の控えがあれば、受け付け済みの依頼は続きから、受付不明の依頼は送らずに止まる。discard_note で控えを捨てて送る。
    控えは、動画と結果（save_result。既定は <out>.result.json）を書き終えてから消す。
    recorded_inputs（送る順の (名前, sha256)）を渡すと、読んだ画像が記録と違うときに送らず ValueError にする。"""
    payload, input_meta = build_payload(
        prompt=prompt, image_path=image_path, end_image_path=end_image_path, reference_paths=reference_paths, model=model,
        duration=duration, resolution=resolution, aspect_ratio=aspect_ratio, delivery=delivery, store=store,
        resize_1080p=resize_1080p, background=background,
    )
    if recorded_inputs is not None:
        for meta, (name, recorded) in zip(input_meta, recorded_inputs, strict=True):
            gc.check_input_digest(name, meta["sha256"], recorded)
    record = request_record(payload, input_meta, resize_1080p)
    request_sha = ext.fingerprint(record)
    res: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA,
        "status": "failed",
        "model": model,
        "inputs": input_meta,
        "response_format": payload["response_format"],
        "request_sha256": request_sha,
        "request": record,
    }
    if dry_run:
        return {**res, "status": "dry_run", "output_name": out_mp4.name, "store": payload["store"],
                "endpoint": f"{API_BASE}/interactions"}
    res["fatal"] = False
    if not allow_send:
        raise PermissionError("外部 API への送信には --allow-send が必要です（無送信確認は --dry-run）")
    key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("環境変数 GEMINI_API_KEY が設定されていません")

    raw_path = raw_path or out_mp4.with_suffix(".response_raw.json")
    note = ext.JobNote(note_path or out_mp4.with_suffix(".job.json"))
    before = None if discard_note else note.load()
    if before and (before["request_sha256"] != request_sha or before["state"] != "accepted"):
        why = "別の依頼の送信が途中です" if before["request_sha256"] != request_sha else "前回の送信が受け付けられたか不明です"
        res.update(status="uncertain", error=f"{why}（{before['at']}、控え {note.path.name}）。二重の課金を避けて送りません。"
                                             "送信先の履歴を確かめ、作り直すなら --force を付けてください")
        return res

    t0 = time.monotonic()
    closed, kept = False, None               # 結末が分かって控えが要らないか、成功した応答の構造控え
    job = _Job(key=key, note=note, raw_path=raw_path, request_sha256=request_sha, budget=budget or ext.Budget(),
               poll_timeout_s=poll_timeout_s, wait=wait, timeout_s=timeout_s, retries=retries,
               opener=opener or _default_open, sleep_fn=sleep_fn, stop_event=stop_event)
    try:
        response = job.resume(before) if before else job.submit(payload, float(payload["response_format"]["duration"][:-1]), discard_note)
        response = job.finish(response)
        api_status = str(response.get("status", "")).lower()
        if api_status in BLOCKED_STATUSES:
            res.update(status="blocked", error=f"API status={api_status}")
            closed = True
        elif api_status in {"failed", "cancelled", "incomplete", "requires_action"}:
            closed = True
            detail = json.dumps(response.get("errors") or response.get("error") or api_status, ensure_ascii=False)
            raise _RequestFailure(f"API status={api_status}: {detail[:400]}", fatal=is_fatal_quota_or_billing_error(429, detail))
        else:
            mp4_bytes = job.fetch(response)
            previous = _archive_previous(out_mp4)
            ext.write_atomic(out_mp4, mp4_bytes)
            closed, kept = True, _strip_large_base64(response)
            res.update(status="ok", output_name=out_mp4.name, sha256=hashlib.sha256(mp4_bytes).hexdigest(), bytes=len(mp4_bytes))
            if previous:
                res["archived_previous"] = previous
    except _Cancelled:
        return {"status": "aborted_fatal"}
    except ext.BudgetExceeded as exc:
        if stop_event is not None:
            stop_event.set()
        res.update(status="budget_exceeded", fatal=True, error=str(exc))
        return res
    except _RequestFailure as exc:
        if exc.fatal and stop_event is not None:
            stop_event.set()
        message = str(exc).replace(key, "<redacted>")
        if message.startswith("HTTP 400") and delivery == "uri" and not store:
            message += "（公式仕様では delivery=uri に履歴の保存が要ります。--store か --delivery inline を試してください）"
        res.update(status=("pending" if wait else "submitted") if exc.pending else "failed", fatal=exc.fatal, error=message)
        if exc.uncertain:
            res["uncertain"] = True
    except (OSError, ValueError) as exc:
        closed = isinstance(exc, _Finished)
        res["error"] = f"{type(exc).__name__}: {exc}".replace(key, "<redacted>")

    res["usage"] = job.usage
    res["interaction_id"] = job.interaction_id
    res["elapsed_s"] = round(time.monotonic() - t0, 3)
    if res["status"] == "failed" and not closed and (note.load() or {}).get("state") == "accepted":
        res["error"] += "（受け付け済み。もう一度実行すると、送り直さずに続きを取ります。作り直すなら --force）"
    if save_result is not None:
        save_result(res)
    elif res["status"] == "ok" or not out_mp4.exists():     # 作り直しに失敗しても、残っている前の動画の記録は消さない
        ext.write_json(out_mp4.with_suffix(".result.json"), res)
    if closed:
        note.clear()
    if kept is not None:
        ext.write_json(raw_path, kept)
    return res


def run_checked(*, out_mp4: Path, force: bool = False, regenerate_changed: bool = False, adopt_existing: bool = False,
                send: Callable[..., dict[str, Any]] | None = None, **options) -> dict[str, Any]:
    """既にある動画を依頼と照らしてから run_one を呼ぶ。課金を伴う作り直しは、force か regenerate_changed のときだけ。"""
    send = send or run_one
    look = ("prompt", "image_path", "end_image_path", "reference_paths", "model", "duration", "resolution", "aspect_ratio", "resize_1080p")
    payload, input_meta = build_payload(**{k: options[k] for k in look if k in options})
    record = request_record(payload, input_meta, bool(options.get("resize_1080p")))
    state, reason = existing_state(out_mp4, record)
    found = {"output_name": out_mp4.name, "existing": state, **({"reason": reason} if reason else {})}
    if options.get("dry_run"):
        return {**send(out_mp4=out_mp4, **options), **found}
    if force or state == "new" or (state == "changed" and regenerate_changed):
        return send(out_mp4=out_mp4, **({"discard_note": True} if force else {}), **options)
    if state == "same":
        return {"status": "skipped_existing", **found}
    if state == "unverified" and adopt_existing:
        data = out_mp4.read_bytes()
        ext.write_json(out_mp4.with_suffix(".result.json"), {
            "schema_version": RESULT_SCHEMA, "status": "ok", "model": payload["model"], "inputs": input_meta,
            "response_format": payload["response_format"], "request_sha256": ext.fingerprint(record), "request": record,
            "output_name": out_mp4.name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "adopted": reason})
        return {"status": "adopted_existing", **found}
    choice = ("--regenerate-changed（変わった物だけ作り直す。課金あり）" if state == "changed"
              else "--adopt-existing（今の依頼の動画として記録する。送信なし）")
    return {"status": f"{state}_existing", **found, "error": f"{reason}。送信していません。{choice} か --force を選んでください"}


def run_manifest(
    *,
    manifest_path: Path,
    out_dir: Path,
    workers: int = 2,
    stagger_s: float = DEFAULT_STAGGER_S,
    force: bool = False,
    dry_run: bool = False,
    model: str = DEFAULT_MODEL,
    **options,
) -> list[dict[str, Any]]:
    """マニフェスト JSON の配列を並列投入する。402/RPD 致命エラーと予算の上限で残りの投入を即停止する。"""
    jobs = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(jobs, list):
        raise ValueError("manifest JSON はジョブ辞書の配列にしてください")

    # 課金を伴う 1 件目を投入する前に、保存先をすべて確かめる
    destinations = set()
    for i, item in enumerate(jobs):
        if not isinstance(item, dict) or not isinstance(item.get("id"), (str, int)):
            raise ValueError(f"manifest[{i}]: id が必要です")
        cid = str(item["id"])
        if not cid.strip() or any(c in cid for c in "/\\:\0"):
            raise ValueError(f"manifest[{i}]: id はファイル名に使える値にしてください")
        target = out_dir / f"{cid}.mp4"
        if target in destinations:
            raise ValueError(f"manifest[{i}]: id が重複しています")
        destinations.add(target)

    base_dir = manifest_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    last_submit = [0.0]
    stop_event = threading.Event()

    def _send(**kwargs) -> dict[str, Any]:
        """送る直前に、投入の間隔を空ける（送らない依頼は待たせない）。"""
        if not dry_run and stagger_s > 0:
            with lock:
                gap = stagger_s - (time.monotonic() - last_submit[0])
                if stop_event.is_set() or (gap > 0 and stop_event.wait(gap)):
                    return {"status": "aborted_fatal"}
                last_submit[0] = time.monotonic()
        if stop_event.is_set():
            return {"status": "aborted_fatal"}
        return run_one(**kwargs)

    def _exec(item: dict[str, Any]) -> dict[str, Any]:
        cid = str(item["id"])
        if stop_event.is_set():
            return {"id": cid, "status": "aborted_fatal"}
        images = {arg: (base_dir / item[name]).resolve() for arg, name in (("image_path", "image"), ("end_image_path", "end_image"))
                  if item.get(name)}
        res = run_checked(
            out_mp4=out_dir / f"{cid}.mp4",
            force=force,
            send=_send,
            stop_event=stop_event,
            prompt=str(item["prompt"]),
            reference_paths=[(base_dir / p).resolve() for p in item.get("references") or []],
            model=str(item.get("model", model)),
            duration=str(item.get("duration", DEFAULT_DURATION)),
            resolution=str(item.get("resolution", DEFAULT_RESOLUTION)),
            aspect_ratio=str(item.get("aspect_ratio", DEFAULT_ASPECT_RATIO)),
            dry_run=dry_run,
            **images,
            **options,
        )
        res["id"] = cid
        if res.get("fatal"):
            stop_event.set()
        return res

    max_w = max(1, min(int(workers), 4))
    with ThreadPoolExecutor(max_workers=max_w) as ex:
        return list(ex.map(_exec, jobs))


def run_packet(request_path: Path, result_path: Path, out_dir: Path, **options) -> dict[str, Any]:
    """`mv handoff run` の束（video-job-request/0.1）を 1 件送り、video-job-result/0.2 を書く。

    単発と同じく、options の allow_send が無ければ送らず、dry_run なら何も書かずに依頼の要約を返す。"""
    raw = request_path.read_bytes()
    request = json.loads(raw.decode("utf-8"))
    if request.get("schema_version") != PACKET_REQUEST_SCHEMA:
        raise ValueError(f"{PACKET_REQUEST_SCHEMA} の束を指定してください")
    packet = request_path.parent.resolve()
    items: dict[str, list[dict[str, Any]]] = {"start_frame": [], "end_frame": [], "reference": []}
    for item in request["inputs"]:
        items[item["role"]].append(item)
    used = [*items["start_frame"][:1], *items["end_frame"][:1], *items["reference"]]          # build_payload が並べる順
    files = {role: [(packet / item["file"]).resolve() for item in rows] for role, rows in items.items()}
    settings = request.get("settings") or {}

    def save(res):
        good = res["status"] == "ok"
        ext.write_json(result_path, {
            "schema_version": PACKET_RESULT_SCHEMA, "request_sha256": hashlib.sha256(raw).hexdigest(),
            "status": res["status"] if res["status"] in ("ok", "blocked") else "failed", "reason": res.get("error"),
            "tool": {"name": TOOL_NAME, "version": "0.2", "model": res["model"]},
            "outputs": [{"file": (out_dir / "out_00.mp4").resolve().relative_to(packet).as_posix(), "sha256": res["sha256"],
                         "bytes": res["bytes"]}] if good else [],
            "usage": res.get("usage"), "elapsed_s": res.get("elapsed_s"), "interaction_id": res.get("interaction_id"),
        })

    res = run_one(
        out_mp4=out_dir / "out_00.mp4", prompt=request["prompt"], image_path=next(iter(files["start_frame"]), None),
        end_image_path=next(iter(files["end_frame"]), None), reference_paths=files["reference"],
        duration=_duration_text(settings["duration_s"]) if "duration_s" in settings else DEFAULT_DURATION, resolution=settings.get("resolution", DEFAULT_RESOLUTION),
        aspect_ratio=settings.get("aspect_ratio", DEFAULT_ASPECT_RATIO),
        note_path=packet / "pending.json", raw_path=packet / "response_raw.json", save_result=save,
        recorded_inputs=[(item["file"], item.get("sha256")) for item in used], **options)
    if res["status"] == "dry_run":
        return res
    save(res)                      # 上限と受付不明で送らなかったときの理由もここで残す
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gemini Omni 1.2 Flash 動画生成アダプタ（標準ライブラリ単体）")
    parser.add_argument("--image", type=Path, help="始点フレーム画像（PNG/JPEG/WebP）")
    parser.add_argument("--end-image", type=Path, help="任意の終点フレーム画像")
    parser.add_argument("--reference", type=Path, action="append", default=[], help="見た目の参照画像（最大 6 枚。始点・終点とは併用しない）")
    parser.add_argument("--prompt", type=str, help="動作・カメラ・音の指示文")
    parser.add_argument("--out", type=Path, help="単発出力 MP4 パス")
    parser.add_argument("--manifest", type=Path, help="バッチ投入マニフェスト JSON パス")
    parser.add_argument("--out-dir", type=Path, help="マニフェスト時の出力ディレクトリ")
    parser.add_argument("--request", type=Path, help="mv handoff の束の request.json（アダプタとして動く）")
    parser.add_argument("--output", type=Path, help="--request の結果 JSON")
    parser.add_argument("--outputs-dir", type=Path, help="--request の動画の保存先")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"モデル名（既定: {DEFAULT_MODEL}）")
    parser.add_argument("--duration", default=DEFAULT_DURATION, help="尺（3s〜15s の整数秒。始点と終点を渡すときは 10s まで）")
    parser.add_argument("--resolution", default=DEFAULT_RESOLUTION, help="解像度（360p / 720p / 1080p / 4k）")
    parser.add_argument("--aspect-ratio", default=DEFAULT_ASPECT_RATIO, help="縦横比（16:9 / 9:16。既定: 16:9）")
    parser.add_argument("--delivery", choices=("uri", "inline"), default="uri", help="動画の受け取り方（既定 uri）")
    parser.add_argument("--resize-1080p", action="store_true", help="入力画像を 1080p JPEG(q=95) に縮小して送信")
    parser.add_argument("--workers", type=int, default=2, help="マニフェスト並列数（1..4、既定 2）")
    parser.add_argument("--stagger-s", type=float, default=DEFAULT_STAGGER_S, help="マニフェスト投入間隔秒（既定 6.0）")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="HTTP タイムアウト秒（既定 300）")
    parser.add_argument("--retries", type=int, default=2, help="一時エラー時の最大リトライ回数（既定 2）")
    parser.add_argument("--store", action="store_true", help="Interactions API 側へ履歴を残す（既定 false）")
    parser.add_argument("--background", action="store_true", help="サーバーの裏で動かし、受け付け番号で待つ（--store が必要）")
    parser.add_argument("--no-wait", action="store_true", help="受け付けられたら待たずに終わる（同じコマンドで続きを取りに行く）")
    parser.add_argument("--poll-timeout", type=float, default=DEFAULT_POLL_TIMEOUT_S, help="終わるのを待つ上限秒（既定 1800）")
    parser.add_argument("--force", action="store_true", help="既存 MP4 と途中の控えを使わず、すべて作り直す（前の動画は history/ へ）")
    parser.add_argument("--regenerate-changed", action="store_true", help="依頼が変わった動画だけを作り直す")
    parser.add_argument("--adopt-existing", action="store_true", help="記録の無い既存 MP4 を、今の依頼の動画として記録する（送信なし）")
    parser.add_argument("--allow-send", action="store_true", help="外部 Gemini API への送信を明示許可する")
    parser.add_argument("--dry-run", action="store_true", help="送信せずにペイロード構成だけ検証して表示する")
    ext.add_budget_arguments(parser)
    args = parser.parse_args(argv)

    if args.request:                 # 予算の台帳を作る前に、引数の組を確かめる
        if not args.output or not args.outputs_dir:
            parser.error("--request 使用時は --output と --outputs-dir が必要です")
        unused = [name for name in ("image", "end_image", "reference", "prompt", "out", "manifest", "out_dir", "force", "regenerate_changed",
                                    "adopt_existing") if getattr(args, name)]
        if unused:
            parser.error("--request では使えません（黙って無視しません）: " + "・".join(f"--{name.replace('_', '-')}" for name in unused))
        if not (args.allow_send or args.dry_run):
            parser.error("--request の送信には --allow-send が必要です（無送信確認は --dry-run）。mv handoff run のアダプタとして使うなら、"
                         "設定の argv に --allow-send を書いてください（送る前の確認は、mv handoff run の --allow-send がします）")

    sending: dict[str, Any] = dict(
        allow_send=args.allow_send, dry_run=args.dry_run,
        store=args.store, background=args.background, wait=not args.no_wait, delivery=args.delivery, resize_1080p=args.resize_1080p,
        timeout_s=args.timeout, poll_timeout_s=args.poll_timeout, retries=args.retries, model=args.model,
        budget=None if args.dry_run else ext.budget_from_args(args))
    if args.request:
        res = run_packet(args.request, args.output, args.outputs_dir, **sending)
        if args.dry_run:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["status"] in ("ok", "dry_run") else 1

    policy = dict(force=args.force, regenerate_changed=args.regenerate_changed, adopt_existing=args.adopt_existing)
    if args.manifest:
        if not args.out_dir:
            parser.error("--manifest 使用時は --out-dir が必要です")
        results = run_manifest(manifest_path=args.manifest, out_dir=args.out_dir, workers=args.workers, stagger_s=args.stagger_s,
                               **policy, **sending)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0 if all(r.get("status") in GOOD_STATUSES for r in results) else 1

    if not args.prompt or not args.out:
        parser.error("単発実行では --prompt と --out（または --manifest）が必要です")
    res = run_checked(out_mp4=args.out, prompt=args.prompt, image_path=args.image, end_image_path=args.end_image,
                      reference_paths=args.reference, duration=args.duration, resolution=args.resolution,
                      aspect_ratio=args.aspect_ratio, **policy, **sending)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("status") in GOOD_STATUSES else 1


if __name__ == "__main__":
    raise SystemExit(main())
