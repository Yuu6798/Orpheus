"""動画の依頼の束（`video-job/0.1`）。画像と同じ `mv handoff request / run / take` で、生成動画の依頼と結果を受け渡す。

- 束は `request.json`（`video-job-request/0.1`。手元のパスは書かない）と、画素だけを書き直した入力 PNG。送信はアダプタだけが行う。
- 結果（`video-job-result/0.2`）には、動画の sha256 とバイト数に加えて、FFmpeg で読んだ幅・高さ・コマ数・尺・音の有無を記録する。
  依頼との食い違いは事実として並べるだけで、採否は決めない。
- 尺・解像度・縦横比の選べる範囲は送信先ごとに違うので、アダプタが送る前に確かめる。
"""
from __future__ import annotations

import hashlib
import shutil
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from . import handoff_packet
from .handoff_job import DEFAULT_ALPHA_FILL, _inspect_image, _save_clean_png, flatten_alpha, pixel_sha256
from .handoff_packet import REQUEST_NAME, RESULT_NAME, safe_packet_file
from .io import PipelineError, atomic_json, read_json, sha256

JOB_SCHEMA = "video-job/0.1"
REQUEST_SCHEMA = "video-job-request/0.1"
RESULT_SCHEMA = "video-job-result/0.2"
ROLES = ("start_frame", "end_frame", "reference")
RESOLUTIONS = {"360p": 360, "480p": 480, "720p": 720, "1080p": 1080, "4k": 2160}
TAKE_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv"}

_NULLABLE_TEXT = {"type": ["string", "null"]}
_SETTINGS = {
    "type": "object",
    "properties": {
        "duration_s": {"type": "number", "exclusiveMinimum": 0},
        "resolution": {"enum": list(RESOLUTIONS)},
        "aspect_ratio": {"type": "string", "pattern": "^[1-9][0-9]*:[1-9][0-9]*$"},
    },
    "patternProperties": {"^x_": {}},
    "additionalProperties": False,
}
JOB_JSON_SCHEMA = {
    "type": "object",
    "required": ["schema_version", "prompt"],
    "properties": {
        "schema_version": {"const": JOB_SCHEMA},
        "prompt": {"type": "string", "pattern": r"\S"},
        "inputs": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["role", "path"],
                "properties": {
                    "role": {"enum": list(ROLES)},
                    "path": {"type": "string", "minLength": 1},
                    "sha256": {"type": "string", "minLength": 1},
                    "label": {"type": "string"},
                },
                "patternProperties": {"^x_": {}},
                "additionalProperties": False,
            },
        },
        "settings": _SETTINGS,
    },
    "patternProperties": {"^x_": {}},
    "additionalProperties": False,
}
RESULT_JSON_SCHEMA = {
    "type": "object",
    "required": ["schema_version", "request_sha256", "status", "tool", "outputs"],
    "properties": {
        "schema_version": {"const": RESULT_SCHEMA},
        "request_sha256": {"type": "string", "minLength": 1},
        "status": {"enum": ["ok", "blocked", "failed"]},
        "reason": _NULLABLE_TEXT,
        "tool": {
            "type": "object",
            "required": ["name"],
            "properties": {"name": {"type": "string", "minLength": 1}, "version": _NULLABLE_TEXT, "model": _NULLABLE_TEXT},
            "patternProperties": {"^x_": {}},
            "additionalProperties": False,
        },
        "outputs": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["file", "sha256", "bytes"],
                "properties": {
                    "file": {"type": "string", "minLength": 1},
                    "sha256": {"type": "string", "minLength": 1},
                    "bytes": {"type": "integer", "minimum": 1},
                    "media": {"type": ["object", "null"]},
                },
                "patternProperties": {"^x_": {}},
                "additionalProperties": False,
            },
        },
        "usage": {"type": ["object", "null"]},
        "elapsed_s": {"type": ["number", "null"], "minimum": 0},
        "interaction_id": _NULLABLE_TEXT,
    },
    "patternProperties": {"^x_": {}},
    "additionalProperties": False,
}


def is_video_job(path) -> bool:
    path = Path(path)
    data = read_json(path) if path.is_file() else None
    return isinstance(data, dict) and str(data.get("schema_version", "")).startswith("video-job/")


def load_job(path):
    path = Path(path).resolve()
    job = handoff_packet.validate(read_json(path), JOB_JSON_SCHEMA, f"依頼（{JOB_SCHEMA}）")
    roles = [item["role"] for item in job.get("inputs", [])]
    for role in ("start_frame", "end_frame"):
        if roles.count(role) > 1:
            raise PipelineError(f"動画の依頼に指定できる role='{role}' の入力は 1 つまでです")
    return job, path


def _build(job, job_path, staging: Path, packet_dir: Path):
    (staging / "inputs").mkdir()
    inputs = []
    for index, item in enumerate(job.get("inputs", [])):
        source = handoff_packet.resolve_input(job_path.parent, item["path"])
        if not source.is_file():
            raise PipelineError(f"入力画像が見つかりません: {source}")
        raw = source.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if item.get("sha256") not in (None, digest):
            raise PipelineError(f"入力画像の sha256 が依頼と一致しません: {source.name}")
        *_, has_alpha = _inspect_image(source)
        rel = f"inputs/{item['role']}_{index:02d}.png"
        with Image.open(BytesIO(raw)) as image:
            upright = ImageOps.exif_transpose(image)
            upright = flatten_alpha(upright, DEFAULT_ALPHA_FILL) if has_alpha else upright
            _save_clean_png(upright, staging / rel, mode="RGB")
        inputs.append({"role": item["role"], "file": rel, "label": item.get("label"), "source_name": source.name,
                       "source_sha256": digest, "sha256": sha256(staging / rel), "pixel_sha256": pixel_sha256(staging / rel),
                       "size": list(upright.size), "format": "PNG", "flattened_alpha": has_alpha})
    settings = dict(job.get("settings") or {})
    seconds = settings.get("duration_s")
    if isinstance(seconds, float) and seconds.is_integer():      # 5 と 5.0 は同じ依頼。指紋が変わって、課金済みの結果を捨てないように
        settings["duration_s"] = int(seconds)
    request = {"schema_version": REQUEST_SCHEMA, "job_name": job_path.name, "prompt": job["prompt"].strip(), "inputs": inputs,
               "settings": settings, "output_format": "MP4"}
    atomic_json(staging / REQUEST_NAME, request)
    handoff_packet.write_local_meta(staging, packet_dir, job_path, None)
    return staging / REQUEST_NAME, request, sha256(staging / REQUEST_NAME)


def _prepared(job_path, out):
    job, path = load_job(job_path)
    inputs = [handoff_packet.resolve_input(path.parent, item["path"]) for item in job.get("inputs", [])]
    return handoff_packet.prepared(path, out, inputs, lambda staging, packet: _build(job, path, staging, packet), REQUEST_SCHEMA)


def write_packet(job_path, out=None):
    with _prepared(job_path, out) as packet:
        return packet


def read_result(result_path, expected_request_sha, packet_dir):
    result_path = Path(result_path)
    if not result_path.is_file():
        raise PipelineError(f"結果ファイルが見つかりません: {result_path}")
    result = handoff_packet.validate(read_json(result_path), RESULT_JSON_SCHEMA, f"結果（{RESULT_SCHEMA}）")
    if result["request_sha256"] != expected_request_sha:
        raise PipelineError("結果の request_sha256 が今回の依頼（request.json）と一致しません。古い依頼の結果の可能性があります")
    for item in result["outputs"]:
        path = safe_packet_file(Path(packet_dir), item["file"])
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise PipelineError(f"出力動画が無いか、結果の記録と一致しません: {item['file']}")
    return result


def media_facts(path) -> dict:
    """FFmpeg で読んだ動画の事実。"""
    from .media import probe

    info = probe(path)
    video = next((s for s in info["streams"] if s.get("codec_type") == "video"), None)
    if video is None:
        raise PipelineError(f"映像のストリームがありません: {Path(path).name}")
    audio = next((s for s in info["streams"] if s.get("codec_type") == "audio"), None)
    rate = Fraction(video.get("avg_frame_rate") or "0") if not str(video.get("avg_frame_rate", "")).endswith("/0") else Fraction(0)
    length = video.get("duration") or info.get("format", {}).get("duration")
    return {
        "size": [int(video["width"]), int(video["height"])], "fps": round(float(rate), 6) or None,
        "frames": int(video["nb_frames"]) if str(video.get("nb_frames", "")).isdigit() else None,
        "duration_s": round(float(length), 6) if length else None, "codec": video.get("codec_name"),
        "pix_fmt": video.get("pix_fmt"), "color_space": video.get("color_space"),
        "audio": {"codec": audio.get("codec_name"), "channels": audio.get("channels"),
                  "sample_rate": int(audio["sample_rate"])} if audio else None,
    }


def _complete(result, packet_dir) -> bool:
    """動画の事実を結果に足す。読めなくても、受け取った動画と結果は失わない。"""
    changed = False
    for item in result["outputs"]:
        if item.get("media") is None:
            try:
                item["media"] = media_facts(safe_packet_file(packet_dir, item["file"]))
                item.pop("x_media_error", None)
            except (PipelineError, OSError, ValueError, KeyError) as error:
                item["media"], item["x_media_error"] = None, str(error)[:300]
            changed = True
    return changed


def differences(settings: dict, media: dict | None) -> list[str]:
    """依頼の設定と、届いた動画の事実の食い違い。"""
    if not media:
        return ["動画の情報を読めませんでした"]
    notes = []
    width, height = media["size"]
    wanted, actual = settings.get("duration_s"), media["duration_s"]
    if wanted and actual and abs(actual - wanted) > max(0.1, 1.5 / (media["fps"] or 24)):
        notes.append(f"尺: 依頼 {wanted:g} 秒、届いた動画 {actual:g} 秒")
    if settings.get("aspect_ratio"):
        a, b = map(int, settings["aspect_ratio"].split(":"))
        if abs(width * b - height * a) > 0.01 * height * a:
            notes.append(f"縦横比: 依頼 {a}:{b}、届いた動画 {width}×{height}")
    lines = RESOLUTIONS.get(settings.get("resolution", ""))
    if lines and min(width, height) != lines:
        notes.append(f"解像度: 依頼 {settings['resolution']}、届いた動画 {width}×{height}")
    return notes


def run_job(job_path, adapter_path, out=None, allow_send=False, force=False):
    with _prepared(job_path, out) as packet:
        return handoff_packet.run_adapter(packet, adapter_path, allow_send, force, read_result, _complete)


def take_result(job_path, from_path, out=None, tool_name="manual", model=None):
    """よそで作った動画を束に取り込む（送信なし）。前の結果は history/run_NNN/ へ退避する。"""
    source = Path(from_path).resolve()
    if source.is_dir():
        sources = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in TAKE_EXTENSIONS)
    else:
        sources = [source] if source.is_file() and source.suffix.lower() in TAKE_EXTENSIONS else []
    if not sources:
        raise PipelineError(f"取り込む動画（{' / '.join(sorted(TAKE_EXTENSIONS))}）が見つかりません: {source}")
    with _prepared(job_path, out) as (request_path, _, request_sha):
        packet_dir = request_path.parent
        with TemporaryDirectory(dir=packet_dir) as temp:
            staged = []
            for index, path in enumerate(sources):
                copy = Path(temp) / f"out_{index:02d}{path.suffix.lower()}"
                shutil.copyfile(path, copy)
                if not copy.stat().st_size:
                    raise PipelineError(f"動画が空です: {path.name}")
                staged.append(copy)
            handoff_packet.archive_existing_result(packet_dir)
            (packet_dir / "outputs").mkdir(exist_ok=True)
            outputs = []
            for copy in staged:
                target = packet_dir / "outputs" / copy.name
                copy.replace(target)
                outputs.append({"file": f"outputs/{target.name}", "sha256": sha256(target), "bytes": target.stat().st_size})
        result = {"schema_version": RESULT_SCHEMA, "request_sha256": request_sha, "status": "ok", "reason": None,
                  "tool": {"name": tool_name, "version": None, "model": model}, "outputs": outputs, "usage": None,
                  "elapsed_s": None, "interaction_id": None}
        _complete(result, packet_dir)
        atomic_json(packet_dir / RESULT_NAME, result)
        return read_result(packet_dir / RESULT_NAME, request_sha, packet_dir), packet_dir


def request_summary(request_path, request, request_sha):
    keep = ("role", "label", "file", "size", "sha256", "flattened_alpha")
    return {
        "schema_version": request["schema_version"], "request": str(request_path), "packet": str(Path(request_path).parent),
        "request_sha256": request_sha, "inputs": [{key: item[key] for key in keep} for item in request["inputs"]],
        "settings": request["settings"], "sends_count": 1,
    }


def result_summary(result, packet_dir, cached=False):
    settings = read_json(Path(packet_dir) / REQUEST_NAME)["settings"]
    return {
        "schema_version": result["schema_version"], "status": result["status"], "reason": result.get("reason"), "cached": cached,
        "request_sha256": result["request_sha256"], "tool": result["tool"],
        "outputs": [{**item, "differences": differences(settings, item.get("media"))} for item in result["outputs"]],
        "usage": result.get("usage"), "elapsed_s": result.get("elapsed_s"), "result": str(Path(packet_dir) / RESULT_NAME),
    }
