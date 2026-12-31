"""Stage a portable, local Terpsichore target without importing its optional runner."""

import math
import shutil
import sys
import zipfile
import zlib
from pathlib import Path

import numpy as np

from ..io import PipelineError, safe_path, sha256
from ..validate import require
from . import terpsichore_contract as contract
from .common import fields, load, strings


def _copy(source, dest, expected):
    require(source.is_file(), f"--dance-target の入力がありません: {source.name}")
    before = sha256(source)
    require(expected is None or expected == before, f"{source.name} の SHA-256 が異なります")
    shutil.copyfile(source, dest)
    require(before == sha256(dest) == sha256(source), f"コピー中に変更されました: {source.name}")
    return before


def _arrays(path):
    """Match the runner's archive limits. Reject bad headers before NumPy allocates an array."""
    with zipfile.ZipFile(path) as archive:
        rows = archive.infolist()
        keys = {r.filename for r in rows}
        require(
            len(keys) == len(rows) <= contract.MAX_ARRAYS
            and sum(r.file_size for r in rows) <= contract.MAX_BYTES
            and all(contract.ARRAY_FILE.fullmatch(k) for k in keys),
            "bind.npz の配列名・重複・容量を確認してください",
        )
        for row in rows:
            with archive.open(row) as stream:
                fmt = np.lib.format
                version = fmt.read_magic(stream)
                require(version in ((1, 0), (2, 0)), "bind.npz は NumPy の .npy v1/v2 を使用してください")
                header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
                shape, _, dtype = header(stream)
                require(
                    dtype.kind in "biufU" and dtype.itemsize and all(n >= 0 for n in shape)
                    and math.prod(shape) * dtype.itemsize == row.file_size - stream.tell(),
                    "bind.npz の配列型または要素数が不正です",
                )
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def _bind(path, profile, frames):
    try:
        arrays = _arrays(path)
    except (ValueError, TypeError, OSError, EOFError, zipfile.BadZipFile, RuntimeError, OverflowError, zlib.error) as error:
        raise PipelineError(f"bind.npz を確認してください: {error}") from error
    require({"names", "rest", "R", "L"} <= arrays.keys(), "bind.npz には names / rest / R / L が必要です")
    names, rest = arrays["names"], arrays["rest"]
    require(names.ndim == 1 and names.dtype.kind == "U", _MESSAGES["names"])
    joints = names.tolist()
    _agreed(contract.check_joints, joints, profile)
    require(
        rest.shape == (len(names), 3) and rest.dtype.kind in "fiu" and np.isfinite(rest).all(),
        "bind.npz の rest は各骨の有限の3次元座標です",
    )
    for side in ("L", "R"):
        sole = arrays[side]
        require(
            sole.ndim == 2 and sole.shape[1] == 3 and len(sole) > 0
            and sole.dtype.kind in "fiu" and np.isfinite(sole).all()
            and np.all((sole[:, 2] >= 0) & (sole[:, 2] <= 1)),
            f"bind.npz の足裏 {side} を確認してください",
        )
        arm = contract.LIMB[:4] if profile.get("clavicle_limit_deg") else contract.LIMB[1:4]
        for chain in (arm, contract.LIMB[4:7]):
            points = rest[[joints.index(f"{k}.{side}") for k in chain]].astype(float)
            lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
            require(np.all(np.isfinite(lengths) & (lengths >= 1e-8)), f"bind.npz の腕・脚 {side} の長さを確認してください")
    if "pelvis_edits" in arrays:
        edits = arrays["pelvis_edits"]
        require(edits.ndim == 2 and edits.shape[1] == 4 and edits.dtype.kind in "fiu" and np.isfinite(edits).all(),
                "pelvis_edits は [frame,x,y,z] の配列です")
        ids = edits[:, 0]
        require(np.all((ids >= 0) & (ids < frames) & (ids == np.floor(ids))) and len(np.unique(ids)) == len(ids),
                "pelvis_edits のフレーム番号が不正です")
    return len(names)


_LABELS = {"profile": "profile.json"}
_MESSAGES = {
    "names": "bind.npz の骨名が不正です",
    "joints": "bind.npz の骨は基本42本と profile の followers・panels に一致させてください",
    "followers": "followers の遅延は尺内の整数コマ数で指定してください",
    "offsets": "pelvis_lift_m または clearance_m の指定を確認してください",
    "pivot_values": "pivot の frames または y_m を確認してください",
    "arm_edits": "arm_edits は配列です",
    "arm_edits_values": "arm_edits の対象・軸・角度・区間を確認してください",
    "wrist_alignment": "wrist_alignment は none / world / camera です",
    "clavicle_limit_deg": "clavicle_limit_deg は手首補正を有効にして0.01〜15度で指定してください（0は無効）",
    "clearance_limit": "arm_clearance には clavicle_limit_deg が必要です",
    "motion_limits": "motion_limits の max_deg_s・max_energy は正の有限値、safety は0.1〜1で指定してください",
    "arm_clearance": "arm_clearance は胸の球を最大16個、または手の半径を最大0.2mで指定してください",
    "upper_start": "upper_start は胸の球と一緒に0〜1で指定してください",
    "chest_spheres": "chest_spheres は胸基準の [x,y,z,半径]（m）の配列です",
}


def _agreed(check, *args):
    """Run a check shared with Terpsichore and report it in this application's words."""
    try:
        return check(*args)
    except contract.ContractError as error:
        label = _LABELS.get(error.code, error.code)
        message = f"{label}: 未知のフィールド {list(error.unknown)}" if error.unknown else _MESSAGES.get(error.code)
        raise PipelineError(message or f"{label}: 指定を確認してください（{error}）") from error


def _number(value, low, high):
    return type(value) in (float, int) and low <= value <= high


def _profile(profile, frames):
    result = _agreed(contract.check_profile, profile, frames)
    strings(profile.get("panels", []), "panels")
    return result


def _framing(options, size, shots, take_frames):
    fields(options, "margin_px threshold_px", "framing")
    margin = options.get("margin_px")
    threshold = options.get("threshold_px", 0)
    require(_number(margin, 0, (min(size) - 1) / 2), "framing.margin_px は短辺の半分未満で指定してください")
    require(_number(threshold, 0, 65536), "framing.threshold_px は0〜65536で指定してください")
    # The standalone runner needs only lengths (no second copy of absolute cut times).
    offset, stop = take_frames
    require(shots and shots[0]["start"] == 0 and shots[-1]["end"] == stop - offset
            and all(a["end"] == b["start"] for a, b in zip(shots, shots[1:])), "振付とカットの尺が異なります")
    return {
        "margin_px": margin, "threshold_px": threshold, "offset_frames": offset,
        "shots": [{"id": s["id"], "frames": s["end"] - s["start"]} for s in shots],
    }


def attach(job, path, size, destination, frames, *, shots=(), take_frames=None):
    path = Path(path)
    require(path.is_file(), "--dance-target の設定ファイルがありません")
    before = sha256(path)
    spec = load(path)
    fields(spec, "bind profile bind_sha256 profile_sha256 camera pixels framing", "--dance-target")
    target = destination / "target"
    target.mkdir()
    hashes = {}
    inputs = {}
    for key, name in (("profile", "profile.json"), ("bind", "bind.npz")):
        source = safe_path(path.parent, spec.get(key))
        require(source.suffix.lower() == Path(name).suffix, f"--dance-target の {key} の拡張子を確認してください")
        checksum = f"{key}_sha256"
        require(checksum not in spec or isinstance(spec[checksum], str), f"{checksum} には SHA-256 が必要です")
        hashes[key] = _copy(source, target / name, spec.get(checksum))
        inputs[key] = f"target/{name}"
    profile = load(target / "profile.json")
    alignment, limit = _profile(profile, frames)
    if alignment == "camera" or "camera" in spec or "pixels" in spec:
        camera = spec.get("camera")
        pixels = spec.get("pixels")
        require(isinstance(camera, list) and len(camera) == 5
                and all(_number(v, -sys.float_info.max, sys.float_info.max) for v in camera)
                and camera[0] > 0 and camera[4] > 0,
                "校正済みの camera を [焦点距離px, 高さm, 地平線y, 中心x, 距離m] で指定してください")
        require(pixels == size and all(type(v) is int and 1 < v <= 65536 for v in pixels),
                "pixels と絵コンテの画面サイズが異なります")
        job.update(camera=camera, pixels=pixels)
    if "framing" in spec:
        require(limit and "camera" in job and take_frames, "framing にはカメラと鎖骨補正、振付の切出し区間が必要です")
        job["framing"] = _framing(spec["framing"], size, shots, take_frames)
    joints = _bind(target / "bind.npz", profile, frames)
    require(before == sha256(path), "--dance-target が読み取り中に変わりました")
    job["inputs"] = inputs
    return {
        "settings_sha256": before,
        "inputs_sha256": hashes,
        "joints": joints,
        "wrist_alignment": alignment,
        "clavicle_limit_deg": limit,
        "executed": False,
    }
