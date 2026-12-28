"""Extract sparse cues, never decodable source imagery. JSON is the last file sealed."""

import math
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .. import media
from ..fx import probe
from ..inspection import video
from ..io import atomic_json, read_json, run_captured, sha256
from ..validate import require
from . import marks, segment, stage_recipe

SCHEMA = "orpheus-video-ledger/0.1"
CATEGORIES = ("self_rendered", "self_ai_storyboard", "licensed_reference")


def provenance(category, signature):
    require(category in CATEGORIES, "権利区分が不明です。自作または利用許諾のある動画に限ります")
    require(
        isinstance(signature, str) and 0 < len(signature.strip()) <= 160 and signature.isprintable(),
        "作成者の署名を指定してください",
    )
    return {"category": category, "creator_signature": signature.strip()}


@contextmanager
def vision():
    threads = cv2.getNumThreads()
    opencl = cv2.ocl.useOpenCL()
    try:
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)
        yield
    finally:
        cv2.ocl.setUseOpenCL(opencl)
        cv2.setNumThreads(threads)


@contextmanager
def new_folder(path):
    path = Path(path)
    require(not path.exists() and not path.is_symlink(), f"出力先は新しいフォルダーにしてください: {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent, prefix=".ledger-") as temp:
        root = Path(temp) / "output"
        root.mkdir()
        yield root
        require(not path.exists() and not path.is_symlink(), f"出力先が既にあります: {path}")
        root.rename(path)


def _pulse_times(path, duration):
    # The local mono scratch signal never leaves this function. No extracted audio is saved.
    audio = run_captured(
        [
            media.ffmpeg(),
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-t",
            str(duration),
            "-f",
            "s16le",
            "-",
        ],
        binary=True,
    )
    require(audio.returncode == 0, "音声を復号できません")
    pcm = np.frombuffer(audio.stdout, dtype="<i2").astype(np.float64)
    rms = np.sqrt(np.mean(pcm[: len(pcm) // 160 * 160].reshape(-1, 160) ** 2, axis=1))
    strength = np.maximum(0.0, np.diff(rms, prepend=0.0))
    if not len(strength) or not strength.max():
        return []
    order = np.argsort(-strength, kind="stable")
    taken = np.zeros(len(strength), bool)
    times = []
    for i in order:
        if strength[i] < 0.18 * strength.max():
            break
        if not taken[i]:
            times.append(round(int(i) / 50, 3))
            taken[max(0, i - 7) : i + 8] = True
    return sorted(times)


def _beats(path, beats, audio, duration):
    if beats is None:
        return ("audio_onsets", _pulse_times(path, duration)) if audio else ("silent", [])
    times = read_json(beats, finite_floats=True)
    if isinstance(times, dict):
        times = times.get("times_s")
    require(
        isinstance(times, list)
        and all(type(t) in (int, float) and 0 <= t < duration and math.isfinite(t) for t in times)
        and times == sorted(set(times)),
        "拍表は動画内の昇順の秒数の配列にしてください",
    )
    return "supplied", times


def _anchor(frame, index, k, motion, fps, beats, size, first):
    # These are local image displacements. No claim of a measured skeleton or a 3D camera.
    energy, translation = motion
    dx, dy = translation[frame] if frame != first else (0.0, 0.0)
    return {
        "frame": frame,
        "pose_id": f"anchor_s{index:02d}_k{k}",
        "flow_xy": [round(float(v), 8) for v in (dx / size[0], dy / size[1])],
        "flow_speed": round(float(energy[frame]), 6) if frame != first else 0.0,
        "beat_distance_s": round(min(abs(t - frame / fps) for t in beats), 6) if beats else None,
    }


def directions(images, fps, source, starts, beats, *, landmarks=None):
    scores, motion, translations = segment.metrics(images)
    auto, events = segment.cuts(images, fps, scores)
    spans = segment.ranges(auto if starts is None else starts, len(images))
    fitted = marks.load(landmarks, source, spans)
    shots = []
    size = images[0].shape[:2][::-1]
    for index, (first, last) in enumerate(spans, 1):
        indices = (
            [m["frame"] for m in fitted[1][index - 1]]
            if fitted is not None
            else segment.keys(first, last, motion, beats, fps, events)
        )
        selected = [images[k] for k in indices]
        stage = stage_recipe.estimate(selected, source["resolution"][0])
        light = stage_recipe.lighting(selected)
        anchors = [
            _anchor(t, index, k, (motion, translations), fps, beats, size, first) for k, t in enumerate(indices)
        ]
        shots.append(
            {
                "shot_id": index,
                "frame_range": [first, last],
                "render_mode": "full_3d",
                "mode_basis": "unmeasured",
                "stage_recipe": stage,
                **({"look_override": light} if light else {}),
                "key_anchors": anchors,
            }
        )
    record = {
        "schema_version": SCHEMA,
        "source_provenance": source,
        "segmentation": {
            "origin": "detected" if starts is None else "supplied",
            "detected_starts": auto,
            "size": list(size),
            "cut_scores": [round(float(s), 7) for s in scores],
        },
        "events": events,
        "shots": shots,
        "accepted": False,
    }
    return record, fitted


def save(root, record, pending=None):
    extra = marks.fit(root, record, pending) if pending is not None else {}
    rows = [(s["shot_id"], key) for s in record["shots"] for key in s["key_anchors"]]
    anchors = root / "key_anchors.npz"
    np.savez(
        anchors,
        shot_id=np.array([s for s, _ in rows], dtype="<i4"),
        frame=np.array([k["frame"] for _, k in rows], dtype="<i8"),
        pose_id=np.array([k["pose_id"] for _, k in rows]),
        flow_xy=np.array([k["flow_xy"] for _, k in rows], dtype="<f8"),
        **extra,
    )
    record["anchors_sha256"] = sha256(anchors)
    atomic_json(root / "video_ledger.json", record)


def extract(source, out, *, category, signature, starts=None, beats=None, landmarks=None):
    path = Path(source)
    rights = provenance(category, signature)
    require(path.is_file() and not video.is_image(path), "一定 fps の動画を指定してください")
    with new_folder(out) as root, vision():
        digest = sha256(path)
        info = probe.inspect(path, decoded_size=True)
        view = info["video"]
        width, height = view["width"], view["height"]
        count, fps = media.constant_frame_rate(path)
        if starts is not None:
            segment.ranges(starts, count)
        size = video.even_size(width, height, min(192, round(192 * width / max(height, width))))
        require(
            count > 0 and count * size[0] * size[1] * 3 <= 768 * 1024 * 1024,
            "カット抽出の縮小コマが大きすぎます。短い区間に分けてください",
        )
        beat_origin, times = _beats(path, beats, info["audio"], count / fps)
        images = [rgb for _, rgb in video.frames(path, size, view, strict=True)]
        require(len(images) == count, "復号コマ数と時刻表が一致しません")
        require(sha256(path) == digest, "処理中に入力動画が変わりました")
        rights.update(source_sha256=digest, fps=fps, total_frames=count, resolution=[width, height])
        record, fitted = directions(images, fps, rights, starts, times, landmarks=landmarks)
        record["beat_origin"] = beat_origin
        record["beats_s"] = times
        save(root, record, fitted)
    return {
        "ledger": str(Path(out) / "video_ledger.json"),
        "source_sha256": digest,
        "shots": len(record["shots"]),
        "starts": [s["frame_range"][0] for s in record["shots"]],
        "origin": record["segmentation"]["origin"],
        "accepted": False,
    }
