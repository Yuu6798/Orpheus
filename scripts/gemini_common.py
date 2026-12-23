r"""Gemini API を呼ぶ `scripts/` の共通部分（標準ライブラリだけ）。接続先の制限・HTTP・画像の寸法・伏せ字・既定の指示文。

鍵を付ける通信先は `https://generativelanguage.googleapis.com` だけ。`@` / `\` を含む URL と 3xx の転送は拒否する。
再試行は `external_api` の決まりに従う（課金を伴う生成は、受け付け前に断られたと分かる 429・503 だけ）。
"""
from __future__ import annotations

import json
import os
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from http.client import HTTPException
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_api as ext

API_HOST = "generativelanguage.googleapis.com"
API_BASE = f"https://{API_HOST}/v1beta"
API_REVISION = "2026-05-20"
DEFAULT_IMAGE_MODEL = "gemini-nano-banana-3"
PENDING_STATUSES = frozenset({"in_progress", "queued", "running", "pending", "processing"})
BLOCKED_STATUSES = frozenset({"blocked", "refused", "safety", "content_filter"})
HIGH_THINKING_KINDS = frozenset({"layers", "depth", "normal"})
AUTO_RATIO_2K_KINDS = frozenset({"layers", "cutout", "depth", "normal"})

ASPECT_RATIOS = (
    "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4",
    "9:16", "16:9", "21:9", "1:4", "4:1", "1:8", "8:1",
)
_ASPECT_VALUES = tuple((label, int(label.split(":")[0]) / int(label.split(":")[1])) for label in ASPECT_RATIOS)

# マスク編集の元絵: 512×512 以上・2K のパッチの枠以下・8:1 以下（公式文書）。枠の数値は文書に無いので、2K の出力寸法の表
# （2048×2048・2720×1530・1024×4096 など）がどれも収まる 32 px 角 4,096 枚とした。
MASK_EDIT_MIN_SIDE = 512
MASK_EDIT_MAX_PATCHES = 4096
MASK_EDIT_MAX_ASPECT = 8.0
PATCH_SIDE = 32
UPSCALE_SIDES = (16, 16384)
UPSCALE_MAX_PIXELS = 8192 * 8192

MIME_BY_EXT = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
EXT_BY_MIME = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}

DEFAULT_PROMPTS = {
    "layers": (
        "Decompose this image into separate full-canvas registered PNG layers. "
        "Layer 0 must be the clean inpainted background with foreground elements removed. "
        "Subsequent layers must be individual foreground elements on transparent backgrounds aligned to the original canvas."
    ),
    "cutout": (
        "Isolate the main subject from this image on a clean transparent background (RGBA PNG). "
        "Preserve fine edges, hair, and details without altering colors or proportions of the subject."
    ),
    "depth": (
        "Estimate a pixel-aligned monocular metric depth map of this image and output it as a lossless rainbow color-coded RGB PNG."
    ),
    "normal": (
        "Estimate a pixel-aligned camera-space 3D surface normal map of this image and output it as a lossless RGB PNG "
        "mapping surface normal XYZ components from [-1, 1] to [0, 255]."
    ),
}
DEPTH_PROMPTS = {
    "metric-rainbow": (
        "[TASK: MONOCULAR_METRIC_DEPTH] Produce a pixel-aligned metric depth visualization of this image as a lossless RGB PNG, "
        "using only this continuous color path by distance: black 0 m, red 0.80 m, yellow 1.83 m, green 3.23 m, cyan 5.28 m, "
        "blue 8.71 m, magenta 16.5 m, white at infinity. No original colors, textures, or shadows."
    ),
    **{name: (
        f"Estimate a pixel-aligned monocular depth map of this image and output it as a lossless RGB PNG using exactly the {label} "
        f"colormap, with the nearest surface at the {near} end and the farthest at the {far} end. No textures or shadows."
    ) for name, label, near, far in (
        ("turbo", "Google Turbo", "dark red", "dark blue"), ("jet", "Jet", "dark red", "dark blue"),
        ("viridis", "Viridis", "yellow", "dark purple"), ("plasma", "Plasma", "yellow", "dark blue"))},
}


# ---- 通信 ------------------------------------------------------------------------------------

class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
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
    return (parsed.scheme == "https" and parsed.username is None and parsed.password is None
            and (parsed.hostname or "").lower() == API_HOST and port in (None, 443))


def default_open(req: urllib.request.Request, timeout: float):
    return urllib.request.build_opener(NoRedirectHandler()).open(req, timeout=timeout)


def http_once(method: str, url: str, api_key: str, *, body: bytes | None = None, headers: dict[str, str] | None = None,
              timeout_s: float, opener=None, include_key: bool = True) -> tuple[int, dict[str, str], bytes]:
    """1 回だけ要求する。→ (HTTP の番号, 小文字の見出し, 本文)。3xx と許可外の宛先は ValueError、通信の失敗は OSError。"""
    if not is_allowed_api_url(url):
        raise ValueError(f"許可されていない通信先のためリクエストを中止しました: {url}")
    sent = dict(headers or {})
    if include_key:
        sent["x-goog-api-key"] = api_key
    req = urllib.request.Request(url, data=body, headers=sent, method=method)
    try:
        try:
            with (opener or default_open)(req, timeout=timeout_s) as resp:
                status, raw = int(getattr(resp, "status", 200)), resp.read()
                got = getattr(resp, "headers", None) or {}
        except urllib.error.HTTPError as err:
            status, got = int(err.code), err.headers or {}
            raw = err.read() if err.fp is not None else b""
            err.close()
    except HTTPException as error:         # 本文の途中で切れた（IncompleteRead）など。OSError ではない
        raise ConnectionError(f"{type(error).__name__}: {error}") from error
    if 300 <= status < 400:
        raise ValueError(f"リダイレクト応答（HTTP {status}）は追いません")
    return status, {str(k).lower(): str(v) for k, v in dict(got).items()}, raw


def http(method: str, url: str, api_key: str, *, paid: bool = False, retries: int = 0, sleep_fn=time.sleep,
         give_up=lambda status, body: False, **options) -> tuple[int, dict[str, str], bytes]:
    """http_once に再試行を付ける。paid の要求は、送信後に通信が切れたら UncertainSend で止める。"""
    for attempt in range(1, max(0, int(retries)) + 2):
        last = attempt == max(0, int(retries)) + 1
        delay: float | None = ext.retry_delay(attempt)
        try:
            status, headers, body = http_once(method, url, api_key, **options)
        except OSError as error:
            if paid and not ext.never_sent(error):
                raise ext.UncertainSend(f"{type(error).__name__}: {error}（受け付けられたか不明なので、自動では送り直しません）") from error
            if last:
                raise
        else:
            if last or not ext.may_resend(status, paid=paid) or give_up(status, body):
                return status, headers, body
            delay = ext.retry_delay(attempt, headers, body)
            if delay is None:
                return status, headers, body
        sleep_fn(delay or 0.0)
    raise AssertionError("unreachable")


def is_fatal_quota_or_billing_error(status_code: int | None, body: str) -> bool:
    """待っても回復しない課金残高切れ・日次レート上限エラーか。"""
    if status_code == 402:
        return True
    low = (body or "").lower()
    if status_code == 429 and ("requestsperday" in "".join(low.split()) or "rpd" in low or "daily" in low):
        return True
    return "payment required" in low or ("insufficient" in low and "credit" in low)


def give_up(status: int, body: bytes) -> bool:
    return is_fatal_quota_or_billing_error(status, body.decode("utf-8", errors="replace"))


# ---- 伏せ字と誤りの文 ----------------------------------------------------------------------------

def sanitize_secret(text: str, api_key: str) -> str:
    return text.replace(api_key, "***") if api_key else text


def redact_large_fields(obj):
    """巨大な base64 data / 思考 signature の文字列を、字数だけの控えに置き換えた写し。"""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "data" and isinstance(v, str) and len(v) > 64:
                out[k] = f"<base64 {len(v)} chars>"
            elif k in ("signature", "thoughtSignature", "thought_signature") and isinstance(v, str) and len(v) > 64:
                out[k] = f"<signature {len(v)} chars>"
            else:
                out[k] = redact_large_fields(v)
        return out
    if isinstance(obj, list):
        return [redact_large_fields(x) for x in obj]
    return obj


def api_error_message(status: int, body: bytes, api_key: str) -> str:
    raw_text = sanitize_secret(body.decode("utf-8", errors="replace"), api_key)[:1500]
    try:
        parsed = json.loads(raw_text)
        msg = (parsed.get("error") or {}).get("message") or raw_text
    except (ValueError, AttributeError):
        msg = raw_text
    return sanitize_secret(f"HTTP {status}: {msg}", api_key)


def require_api_key() -> str | None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("環境変数 GEMINI_API_KEY が設定されていません（鍵は環境変数からのみ読み込みます）", file=sys.stderr)
    return api_key or None


# ---- 画像 ------------------------------------------------------------------------------------

def closest_aspect_ratio(width: int, height: int) -> str:
    """入力の縦横比に最も近い公式 14 種の縦横比文字列を返す。"""
    ratio = width / max(1, height)
    return min(_ASPECT_VALUES, key=lambda pair: abs(pair[1] - ratio))[0]


def png_size(raw: bytes) -> tuple[int, int] | None:
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        w, h = struct.unpack(">II", raw[16:24])
        return int(w), int(h)
    return None


def jpeg_size(raw: bytes) -> tuple[int, int] | None:
    if len(raw) < 4 or raw[:2] != b"\xff\xd8":
        return None
    pos = 2
    while pos + 4 < len(raw):
        if raw[pos] != 0xFF:
            break
        while pos < len(raw) and raw[pos] == 0xFF:
            pos += 1
        if pos >= len(raw):
            break
        marker = raw[pos]
        pos += 1
        if marker in (0xD8, 0xD9):
            continue
        if pos + 2 > len(raw):
            break
        seg_len = struct.unpack(">H", raw[pos:pos + 2])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3) and pos + 7 <= len(raw):
            h, w = struct.unpack(">HH", raw[pos + 3:pos + 7])
            return int(w), int(h)
        pos += seg_len
    return None


def webp_size(raw: bytes) -> tuple[int, int] | None:
    if raw[:4] != b"RIFF" or raw[8:12] != b"WEBP":
        return None
    chunk = raw[12:16]
    if chunk == b"VP8X" and len(raw) >= 30:
        return 1 + int.from_bytes(raw[24:27], "little"), 1 + int.from_bytes(raw[27:30], "little")
    if chunk == b"VP8L" and len(raw) >= 25 and raw[20] == 0x2f:
        packed = int.from_bytes(raw[21:25], "little")
        return 1 + (packed & 0x3fff), 1 + ((packed >> 14) & 0x3fff)
    if chunk == b"VP8 " and len(raw) >= 30 and raw[23:26] == b"\x9d\x01\x2a":
        width, height = struct.unpack_from("<HH", raw, 26)
        return width & 0x3fff, height & 0x3fff
    return None


def image_dimensions(raw: bytes, fallback: list[int] | None = None) -> list[int]:
    size = png_size(raw) or jpeg_size(raw) or webp_size(raw)
    if size is not None:
        return [size[0], size[1]]
    if fallback and len(fallback) == 2:
        return [int(fallback[0]), int(fallback[1])]
    return [1, 1]


def png_has_white_pixel(raw: bytes) -> bool:
    """PNG マスクに 127 より大きい画素が 1 つ以上含まれるかを標準ライブラリだけで確かめる。"""
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        return False
    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat = bytearray()
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos:pos + 4])[0]
        ctype = raw[pos + 4:pos + 8]
        chunk = raw[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _c, _f, interlace = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or interlace != 0:
        return True
    bpp = {0: 1, 2: 3, 4: 2, 6: 4}.get(color_type)
    if bpp is None:
        return True
    data = zlib.decompress(bytes(idat))
    stride = width * bpp
    prev = bytearray(stride)
    src = 0
    for _ in range(height):
        ftype = data[src]
        src += 1
        row = bytearray(data[src:src + stride])
        src += stride
        if ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                ul = prev[i - bpp] if i >= bpp else 0
                p = left + up - ul
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - ul)
                pred = left if (pa <= pb and pa <= pc) else (up if pb <= pc else ul)
                row[i] = (row[i] + pred) & 0xFF
        for x in range(0, stride, bpp):
            if row[x] > 127:
                return True
        prev = row
    return False


def check_input_digest(name: str, digest: str, recorded: str | None) -> None:
    """これから送る入力画像が、束を作ったときの記録と同じかを確かめる。違う絵の結果が、この依頼の結果として残らないように。

    recorded が None（手で書いた束で、記録が無い）なら照合できないので通す。"""
    if recorded is not None and digest != recorded:
        raise ValueError(f"依頼と入力画像の sha256 が一致しません: {name}（送っていません。mv handoff request で束を作り直してください）")


def check_mask_edit(base_size, mask_size, mask_raw: bytes | None) -> None:
    """マスク編集の公式の条件を、送る前に確かめる。"""
    if base_size is None or mask_size is None or mask_raw is None:
        raise ValueError("kind=edit の依頼には base 画像と mask 画像の両方が必要です")
    w, h = base_size
    patches = -(-w // PATCH_SIDE) * -(-h // PATCH_SIDE)
    if min(w, h) < MASK_EDIT_MIN_SIDE or patches > MASK_EDIT_MAX_PATCHES:
        raise ValueError(f"マスク編集の元絵は {MASK_EDIT_MIN_SIDE}×{MASK_EDIT_MIN_SIDE} 以上・2K の枠"
                         f"（{PATCH_SIDE} px 角 {MASK_EDIT_MAX_PATCHES:,} 枚。2048×2048 相当）以下にしてください（現在 {w}×{h}）")
    if max(w / h, h / w) > MASK_EDIT_MAX_ASPECT:
        raise ValueError(f"マスク編集の元絵の縦横比は {MASK_EDIT_MAX_ASPECT:g}:1 以下にしてください（現在 {w}×{h}）")
    if png_size(mask_raw) is None:
        raise ValueError("マスク編集のマスク画像は PNG にしてください")
    if list(mask_size) != list(base_size):
        raise ValueError(f"マスクの大きさ（{mask_size[0]}×{mask_size[1]}）が元絵（{w}×{h}）と一致しません")
    if not png_has_white_pixel(mask_raw):
        raise ValueError("マスク編集のマスクに白い画素（>127）が 1 つもありません")


def check_upscale(prompt: str, settings: dict, sizes: list[list[int]]) -> None:
    """超解像の公式の条件（指示文と縦横比は付けない・1〜14 枚・寸法）を、送る前に確かめる。"""
    if prompt:
        raise ValueError("kind=upscale ではテキスト指示文（prompt）を付けられません（API が 400 で拒否します）")
    if settings.get("aspect_ratio"):
        raise ValueError("kind=upscale では aspect_ratio を指定できません（API が 400 で拒否します）")
    if not 1 <= len(sizes) <= 14:
        raise ValueError(f"kind=upscale の入力画像は 1〜14 枚にしてください（現在 {len(sizes)} 枚）")
    low, high = UPSCALE_SIDES
    for w, h in sizes:
        if min(w, h) < low or max(w, h) > high or w * h > UPSCALE_MAX_PIXELS or max(w / h, h / w) > 8:
            raise ValueError(f"kind=upscale の入力は 1 辺 {low}〜{high} px・合計 8192×8192 画素・8:1 以下にしてください（現在 {w}×{h}）")


def default_prompt(kind: str, settings: dict) -> str:
    """依頼に指示文が無いときの既定。depth は settings.depth_colormap があれば、その色の付け方を頼む。"""
    prompt = DEFAULT_PROMPTS.get(kind, "")
    if kind == "depth" and settings.get("depth_colormap") in DEPTH_PROMPTS:
        return DEPTH_PROMPTS[settings["depth_colormap"]]
    if kind == "layers" and settings.get("layer_names"):
        prompt = f"{prompt} Requested layers: {', '.join(settings['layer_names'])}."
    return prompt


def edit_image_size(width: int, height: int) -> str:
    return "1K" if max(width, height) <= 1024 else "2K"
