r"""Gemini Omni 1.2 Flash 向けの標準ライブラリ単体・動画生成アダプタ（**画像と指示文を Google の Gemini API へ送る**）。

Orpheus 本体はネットワークを呼ばない。本スクリプトは利用者が明示的に `--allow-send` を
付けたときのみ Interactions API（v1beta）へ送信し、生成された MP4 を原子的置換で保存する。

- **依存追加なし**: Python 標準ライブラリのみで動作する（任意で Pillow がある場合のみ `--resize-1080p` の縮小・JPEG 圧縮を使用）。
- **鍵と接続先の厳格制限**: 環境変数 `GEMINI_API_KEY` のみから鍵を読み、鍵を付ける通信先は
  `https://generativelanguage.googleapis.com`（ポート 443）のみに限定する。`@` / `\` を含む URL・他ホストの `uri`・3xx 転送をすべて拒否する。
- **課金・日次上限の暴走防止**: HTTP 402 や日次レート上限（`requests per day` 等）は致命エラーとしてリトライせず即停止する。
  バッチ投入（`--manifest`）時も致命エラーを検知したら残りの投入を打ち切る。
- **生返答の保全と記録**: HTTP 200 の返答は解析前に `<out>.response_raw.json` へ保存し、成功時は巨大 base64 を伏せた構造控えに置換、異常時は生返答を残す。
  `<out>.result.json`（`video-job-result/0.1`）には経過秒・SHA-256・バイト数・トークン数（`usage`）だけを記録し、料金や秘密情報は書かない。
- **生成直後の目視**: 保存した MP4 は `uv run mv sheet OUT.mp4 --out OUT_qa8.jpg --count 8 --brief` で 8 コマ確認する。

使い方（単発）:
    python scripts/video_gemini_omni.py --image start.png --prompt "..." --out clip.mp4 --duration 5s --allow-send
    python scripts/video_gemini_omni.py --image start.png --prompt "..." --out clip.mp4 --dry-run

使い方（マニフェスト並列投入・既存 MP4 スキップ・投入間隔制御）:
    python scripts/video_gemini_omni.py --manifest jobs.json --out-dir clips --workers 2 --stagger-s 6 --allow-send
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

API_HOST = "generativelanguage.googleapis.com"
API_BASE = f"https://{API_HOST}/v1beta"
DEFAULT_MODEL = "gemini-omni-1.2-flash"
DEFAULT_DURATION = "5s"
DEFAULT_RESOLUTION = "1080p"
DEFAULT_ASPECT_RATIO = "16:9"
DEFAULT_TIMEOUT_S = 300.0
DEFAULT_STAGGER_S = 6.0
RESULT_SCHEMA = "video-job-result/0.1"

ALLOWED_ASPECT_RATIOS = frozenset({"16:9", "9:16", "1:1", "4:3", "3:4"})
ALLOWED_RESOLUTIONS = frozenset({"720p", "1080p"})
BLOCKED_STATUSES = frozenset({"blocked", "refused", "safety", "content_filter"})

MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """3xx 転送を一切追わない（他ホストへ x-goog-api-key が持ち出されるのを防ぐ）。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def is_allowed_api_url(url: str) -> bool:
    """鍵付き通信を許可する URL か（https://generativelanguage.googleapis.com のみ。@ や \\ を含む URL は拒否）。"""
    if not isinstance(url, str) or "@" in url or "\\" in url:
        return False
    try:
        parsed = urllib.parse.urlparse(url)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if (parsed.hostname or "").lower() != API_HOST:
        return False
    if port not in (None, 443):
        return False
    return True


def is_fatal_quota_or_billing_error(status_code: int | None, body: str) -> bool:
    """リトライしても回復しない課金残高切れ・日次レート上限エラーかを判定する。"""
    if status_code == 402:
        return True
    low = (body or "").lower()
    if status_code == 429 and ("requestsperday" in "".join(low.split()) or "rpd" in low or "daily" in low):
        return True
    if "payment required" in low or "insufficient" in low and "credit" in low:
        return True
    return False


def _default_open(req: urllib.request.Request, timeout: float):
    opener = urllib.request.build_opener(_NoRedirectHandler())
    return opener.open(req, timeout=timeout)


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _load_image_b64(path: Path, *, resize_1080p: bool = False, jpeg_quality: int = 95) -> tuple[str, str, str]:
    """画像を読み込み (mime_type, base64_str, raw_sha256) を返す。"""
    raw = path.read_bytes()
    src_sha = _sha256_bytes(raw)
    if resize_1080p:
        try:
            from PIL import Image, ImageOps
        except ImportError as exc:
            raise RuntimeError("--resize-1080p には Pillow が必要です") from exc
        with Image.open(io.BytesIO(raw)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            w, h = img.size
            if w > 1920 or h > 1080:
                img.thumbnail((1920, 1080), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=jpeg_quality)
            encoded = buf.getvalue()
        return "image/jpeg", base64.standard_b64encode(encoded).decode("ascii"), src_sha
    ext = path.suffix.lower()
    mime = MIME_BY_EXT.get(ext, "image/png")
    return mime, base64.standard_b64encode(raw).decode("ascii"), src_sha


def _validate_duration(duration: str) -> str:
    d = str(duration).strip().lower()
    if not d.endswith("s") or not d[:-1].isdigit():
        raise ValueError(f"duration は '4s'・'5s' のような秒指定にしてください: {duration!r}")
    secs = int(d[:-1])
    if secs < 1 or secs > 12:
        raise ValueError(f"duration の秒数が範囲外です (1..12s): {duration!r}")
    return f"{secs}s"


def build_payload(
    *,
    prompt: str,
    image_path: Path | None = None,
    end_image_path: Path | None = None,
    model: str = DEFAULT_MODEL,
    duration: str = DEFAULT_DURATION,
    resolution: str = DEFAULT_RESOLUTION,
    aspect_ratio: str = DEFAULT_ASPECT_RATIO,
    delivery: str = "uri",
    store: bool = False,
    resize_1080p: bool = False,
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Interactions API（v1beta）向け動画生成ペイロードと入力ハッシュ記録を組み立てる。"""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt は空にできません")
    dur = _validate_duration(duration)
    if resolution not in ALLOWED_RESOLUTIONS:
        raise ValueError(f"resolution は {sorted(ALLOWED_RESOLUTIONS)} のいずれかを指定してください: {resolution!r}")
    if aspect_ratio not in ALLOWED_ASPECT_RATIOS:
        raise ValueError(f"aspect_ratio は {sorted(ALLOWED_ASPECT_RATIOS)} のいずれかを指定してください: {aspect_ratio!r}")
    if delivery not in {"uri", "inline"}:
        raise ValueError(f"delivery は 'uri' または 'inline' にしてください: {delivery!r}")

    inputs: list[dict[str, Any]] = []
    input_meta: list[dict[str, str]] = []
    if image_path is not None:
        mime, b64, sha = _load_image_b64(image_path, resize_1080p=resize_1080p)
        inputs.append({"type": "image", "mime_type": mime, "data": b64})
        input_meta.append({"role": "start_frame", "name": image_path.name, "sha256": sha, "mime_type": mime})
    if end_image_path is not None:
        mime, b64, sha = _load_image_b64(end_image_path, resize_1080p=resize_1080p)
        inputs.append({"type": "image", "mime_type": mime, "data": b64})
        input_meta.append({"role": "end_frame", "name": end_image_path.name, "sha256": sha, "mime_type": mime})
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
    return payload, input_meta


def _strip_large_base64(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "data" and isinstance(v, str) and len(v) > 256:
                out[k] = f"<omitted base64 len={len(v)}>"
            else:
                out[k] = _strip_large_base64(v)
        return out
    if isinstance(obj, list):
        return [_strip_large_base64(x) for x in obj]
    return obj


def _extract_video_ref(resp: dict[str, Any]) -> tuple[str | None, str | None]:
    """応答 JSON から (uri, base64_data) を取り出す。"""
    ov = resp.get("output_video")
    if isinstance(ov, dict):
        uri = ov.get("uri") if isinstance(ov.get("uri"), str) else None
        data = ov.get("data") if isinstance(ov.get("data"), str) else None
        if uri or data:
            return uri, data
    for container_key in ("outputs", "steps"):
        items = resp.get(container_key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "video":
                uri = item.get("uri") if isinstance(item.get("uri"), str) else None
                data = item.get("data") if isinstance(item.get("data"), str) else None
                if uri or data:
                    return uri, data
            content = item.get("content")
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "video":
                        uri = blk.get("uri") if isinstance(blk.get("uri"), str) else None
                        data = blk.get("data") if isinstance(blk.get("data"), str) else None
                        if uri or data:
                            return uri, data
    return None, None


def _normalize_file_uri(uri: str) -> str:
    """Gemini Files URI をダウンロード URL へ正規化する（すでに https:// ならそのまま返す）。"""
    if uri.startswith("https://") or uri.startswith("http://"):
        if "alt=media" not in uri and "/files/" in uri:
            sep = "&" if "?" in uri else "?"
            return f"{uri}{sep}alt=media"
        return uri
    rel = uri.lstrip("/")
    if not rel.startswith("v1beta/"):
        rel = f"v1beta/{rel}"
    return f"https://{API_HOST}/{rel}?alt=media"


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    _write_bytes(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


class _RequestFailure(RuntimeError):
    def __init__(self, message: str, *, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


class _Cancelled(Exception):
    pass


def _request(req, *, opener, timeout_s, retries, sleep_fn, stop_event):
    """Retry this request only. A response or an ambiguous POST never re-enters generation."""
    generating = req.get_method() == "POST"
    attempts = max(1, int(retries) + 1)
    for attempt in range(1, attempts + 1):
        if generating and stop_event is not None and stop_event.is_set():
            raise _Cancelled
        try:
            with opener(req, timeout_s) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                body = ""
            finally:
                exc.close()
            if 300 <= exc.code < 400:
                raise _RequestFailure(f"3xx 転送を拒否しました (HTTP {exc.code})", fatal=True) from exc
            message = f"HTTP {exc.code}: {body[:500]}"
            fatal = is_fatal_quota_or_billing_error(exc.code, body)
            if fatal or (exc.code != 429 and not 500 <= exc.code < 600):
                raise _RequestFailure(message, fatal=fatal) from exc
        except (OSError, http.client.HTTPException) as exc:
            # A timeout does not say whether the server already accepted a paid job.
            message = f"{type(exc).__name__}: {exc}"
            if generating:
                raise _RequestFailure(message) from exc
        if attempt == attempts:
            raise _RequestFailure(message)
        delay = min(60.0, 10.0 * attempt)
        if generating and stop_event is not None:
            if stop_event.wait(delay):
                raise _Cancelled
        else:
            sleep_fn(delay)


def run_one(
    *,
    out_mp4: Path,
    prompt: str,
    image_path: Path | None = None,
    end_image_path: Path | None = None,
    model: str = DEFAULT_MODEL,
    duration: str = DEFAULT_DURATION,
    resolution: str = DEFAULT_RESOLUTION,
    aspect_ratio: str = DEFAULT_ASPECT_RATIO,
    delivery: str = "uri",
    store: bool = False,
    resize_1080p: bool = False,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    retries: int = 2,
    allow_send: bool = False,
    dry_run: bool = False,
    api_key: str | None = None,
    opener: Callable[[urllib.request.Request, float], Any] = _default_open,
    sleep_fn: Callable[[float], None] = time.sleep,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """1 本の動画生成を実行し、video-job-result/0.1 辞書を返す。"""
    payload, input_meta = build_payload(
        prompt=prompt,
        image_path=image_path,
        end_image_path=end_image_path,
        model=model,
        duration=duration,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        delivery=delivery,
        store=store,
        resize_1080p=resize_1080p,
    )
    result_path = out_mp4.with_suffix(".result.json")
    raw_path = out_mp4.with_suffix(".response_raw.json")

    if dry_run:
        return {
            "schema_version": RESULT_SCHEMA,
            "status": "dry_run",
            "model": model,
            "output_name": out_mp4.name,
            "inputs": input_meta,
            "response_format": payload["response_format"],
            "store": payload["store"],
            "endpoint": f"{API_BASE}/interactions",
        }

    if not allow_send:
        raise PermissionError("外部 API への送信には --allow-send が必要です（無送信確認は --dry-run）")

    key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("環境変数 GEMINI_API_KEY が設定されていません")

    endpoint = f"{API_BASE}/interactions"
    assert is_allowed_api_url(endpoint)
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": key,
    }
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    t0 = time.monotonic()
    options = dict(opener=opener, timeout_s=timeout_s, retries=retries, sleep_fn=sleep_fn, stop_event=stop_event)
    res = {
        "schema_version": RESULT_SCHEMA,
        "status": "failed",
        "fatal": False,
        "model": model,
        "inputs": input_meta,
        "response_format": payload["response_format"],
    }
    try:
        req = urllib.request.Request(endpoint, data=body_bytes, headers=headers, method="POST")
        raw = _request(req, **options)
        _write_bytes(raw_path, raw)
        response = json.loads(raw.decode("utf-8"))
        if not isinstance(response, dict):
            raise ValueError("API の応答は JSON オブジェクトではありません")
        res["usage"] = response.get("usage")
        api_status = str(response.get("status", "")).lower()
        if api_status in BLOCKED_STATUSES:
            res.update(status="blocked", error=f"API status={api_status}")
        else:
            uri, b64_data = _extract_video_ref(response)
            if uri:
                url = _normalize_file_uri(uri)
                if not is_allowed_api_url(url):
                    raise _RequestFailure("許可外ホストの uri を拒否しました", fatal=True)
                download = urllib.request.Request(url, headers={"x-goog-api-key": key}, method="GET")
                mp4_bytes = _request(download, **options)
            elif b64_data:
                mp4_bytes = base64.b64decode(b64_data, validate=True)
            else:
                raise ValueError("応答に動画データ（uri/data）が含まれていません（生返答を response_raw.json に保持）")
            if not mp4_bytes:
                raise ValueError("空の動画データを受信しました")
            _write_bytes(out_mp4, mp4_bytes)
            _write_json(raw_path, _strip_large_base64(response))
            res.update(status="ok", output_name=out_mp4.name,
                       sha256=_sha256_bytes(mp4_bytes), bytes=len(mp4_bytes))
    except _Cancelled:
        return {"status": "aborted_fatal"}
    except _RequestFailure as exc:
        if exc.fatal and stop_event is not None:
            stop_event.set()
        res.update(fatal=exc.fatal, error=str(exc).replace(key, "<redacted>"))
    except (OSError, ValueError) as exc:
        res["error"] = f"{type(exc).__name__}: {exc}".replace(key, "<redacted>")

    res["elapsed_s"] = round(time.monotonic() - t0, 3)
    _write_json(result_path, res)
    return res


def run_manifest(
    *,
    manifest_path: Path,
    out_dir: Path,
    workers: int = 2,
    stagger_s: float = DEFAULT_STAGGER_S,
    force: bool = False,
    store: bool = False,
    allow_send: bool = False,
    dry_run: bool = False,
    resize_1080p: bool = False,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    retries: int = 2,
    model: str = DEFAULT_MODEL,
) -> list[dict[str, Any]]:
    """マニフェスト JSON の配列を並列投入する。402/RPD 致命エラーで残りの投入を即停止する。"""
    jobs = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(jobs, list):
        raise ValueError("manifest JSON はジョブ辞書の配列にしてください")

    # Check all destinations before scheduling even the first paid request.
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

    def _exec(item: dict[str, Any]) -> dict[str, Any]:
        cid = str(item["id"])
        out_mp4 = out_dir / f"{cid}.mp4"
        if out_mp4.exists() and not force and not dry_run:
            return {"id": cid, "status": "skipped_existing", "output_name": out_mp4.name}
        if stop_event.is_set():
            return {"id": cid, "status": "aborted_fatal"}
        if not dry_run and stagger_s > 0:
            with lock:
                if stop_event.is_set():
                    return {"id": cid, "status": "aborted_fatal"}
                gap = stagger_s - (time.monotonic() - last_submit[0])
                if gap > 0 and stop_event.wait(gap):
                    return {"id": cid, "status": "aborted_fatal"}
                last_submit[0] = time.monotonic()

        img = (base_dir / item["image"]).resolve() if item.get("image") else None
        end_img = (base_dir / item["end_image"]).resolve() if item.get("end_image") else None
        if stop_event.is_set():
            return {"id": cid, "status": "aborted_fatal"}
        res = run_one(
            out_mp4=out_mp4,
            stop_event=stop_event,
            prompt=str(item["prompt"]),
            image_path=img,
            end_image_path=end_img,
            model=str(item.get("model", model)),
            store=store,
            duration=str(item.get("duration", DEFAULT_DURATION)),
            resolution=str(item.get("resolution", DEFAULT_RESOLUTION)),
            aspect_ratio=str(item.get("aspect_ratio", DEFAULT_ASPECT_RATIO)),
            resize_1080p=resize_1080p,
            timeout_s=timeout_s,
            retries=retries,
            allow_send=allow_send,
            dry_run=dry_run,
        )
        res["id"] = cid
        if res.get("fatal"):
            stop_event.set()
        return res

    max_w = max(1, min(int(workers), 4))
    with ThreadPoolExecutor(max_workers=max_w) as ex:
        return list(ex.map(_exec, jobs))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gemini Omni 1.2 Flash 動画生成アダプタ（標準ライブラリ単体）")
    parser.add_argument("--image", type=Path, help="始点フレーム画像（PNG/JPEG/WebP）")
    parser.add_argument("--end-image", type=Path, help="任意の終点フレーム画像")
    parser.add_argument("--prompt", type=str, help="動作・カメラ・音の指示文")
    parser.add_argument("--out", type=Path, help="単発出力 MP4 パス")
    parser.add_argument("--manifest", type=Path, help="バッチ投入マニフェスト JSON パス")
    parser.add_argument("--out-dir", type=Path, help="マニフェスト時の出力ディレクトリ")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"モデル名（既定: {DEFAULT_MODEL}）")
    parser.add_argument("--duration", default=DEFAULT_DURATION, help="尺（例: 4s, 5s, 6s）")
    parser.add_argument("--resolution", default=DEFAULT_RESOLUTION, help="解像度（720p / 1080p）")
    parser.add_argument("--aspect-ratio", default=DEFAULT_ASPECT_RATIO, help="縦横比（既定: 16:9）")
    parser.add_argument("--resize-1080p", action="store_true", help="入力画像を 1080p JPEG(q=95) に縮小して送信")
    parser.add_argument("--workers", type=int, default=2, help="マニフェスト並列数（1..4、既定 2）")
    parser.add_argument("--stagger-s", type=float, default=DEFAULT_STAGGER_S, help="マニフェスト投入間隔秒（既定 6.0）")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="HTTP タイムアウト秒（既定 300）")
    parser.add_argument("--retries", type=int, default=2, help="一時エラー時の最大リトライ回数（既定 2）")
    parser.add_argument("--store", action="store_true", help="Interactions API 側へ履歴を残す（既定 false）")
    parser.add_argument("--force", action="store_true", help="既存 MP4 を上書き再生成する")
    parser.add_argument("--allow-send", action="store_true", help="外部 Gemini API への送信を明示許可する")
    parser.add_argument("--dry-run", action="store_true", help="送信せずにペイロード構成だけ検証して表示する")
    args = parser.parse_args(argv)

    if args.manifest:
        if not args.out_dir:
            parser.error("--manifest 使用時は --out-dir が必要です")
        results = run_manifest(
            manifest_path=args.manifest,
            out_dir=args.out_dir,
            workers=args.workers,
            stagger_s=args.stagger_s,
            force=args.force,
            store=args.store,
            allow_send=args.allow_send,
            dry_run=args.dry_run,
            resize_1080p=args.resize_1080p,
            timeout_s=args.timeout,
            retries=args.retries,
            model=args.model,
        )
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0 if all(r.get("status") in {"ok", "dry_run", "skipped_existing"} for r in results) else 1

    if not args.prompt or not args.out:
        parser.error("単発実行では --prompt と --out（または --manifest）が必要です")

    res = run_one(
        out_mp4=args.out,
        prompt=args.prompt,
        image_path=args.image,
        end_image_path=args.end_image,
        model=args.model,
        duration=args.duration,
        resolution=args.resolution,
        aspect_ratio=args.aspect_ratio,
        store=args.store,
        resize_1080p=args.resize_1080p,
        timeout_s=args.timeout,
        retries=args.retries,
        allow_send=args.allow_send,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("status") in {"ok", "dry_run"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
