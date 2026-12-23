"""Registered video clips as shots: measured media, source ranges, and draft copies.

A shot never stores a resolved position. plan() derives it from the brief, the shot order and
the per-shot override, so a revised board cannot disagree with its own clip ranges.
"""

import math
from fractions import Fraction
from pathlib import Path

from ..io import PipelineError, sha256
from ..validate import require
from .common import fields, integer

FIT = ("strict", "hold", "loop")
PLAY = ("restart", "continue")
OPTIONS = "start end speed play fit crossfade_frames"
MEDIA = "fps frames size matrix seconds constant_rate"


def is_video(path):
    from ..fx.draft_media import is_video as known

    return known(str(path))


def usable(asset):
    """画像と、propose で測った動画だけをショットに使える。"""
    return asset["kind"] == "image" or (asset["kind"] == "clip" and "media" in asset)


def require_visual(key, assets):
    require(key in assets and assets[key]["kind"] in ("image", "clip"), f"台帳の画像IDか動画IDを指定してください: {key}")
    require(usable(assets[key]), f"{key}: 動画の尺と fps が未計測です。story propose --measure-clips で登録し直してください")


def _constant_rate(path):
    """映像パケットの表示時刻の間隔が揃っているか。時刻の無い形式では None（未計測）。"""
    from .. import media
    from ..io import run_captured

    argv = [media.ffmpeg(), "-hide_banner", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0"]
    result = run_captured([*argv, "-c", "copy", "-f", "framecrc", "-"])
    try:
        rows = [line.split(",") for line in result.stdout.splitlines() if line and not line.startswith("#")]
        times = sorted(int(row[2]) for row in rows)
    except (ValueError, IndexError):
        return None
    if result.returncode or len(times) < 2:
        return None if result.returncode or not times else True
    step = (times[-1] - times[0]) / (len(times) - 1)
    # A millisecond clock (Matroska) alternates 33 and 34. One tick is rounding, not a variable rate.
    return all(abs(b - a - step) <= max(1.0, step * 0.02) for a, b in zip(times, times[1:]))


def measure(path, key):
    """全コマを復号して、寸法・fps・コマ数を測る。内容の良し悪しは判定しない。"""
    from ..fx import probe

    try:
        info = probe.inspect(path, decoded_size=True)["video"]
        decoded = probe.decode(path, "v")
    except PipelineError as exc:
        raise PipelineError(f"{key}: 動画を読めません: {exc}") from exc
    require(decoded["ok"] and decoded["frames"] > 0, f"{key}: 動画を全編復号できません: {decoded['error'] or '0 コマ'}")
    require(info["fps"], f"{key}: 動画から fps を読めません")
    fps, frames, seconds = float(info["fps"]), int(decoded["frames"]), float(decoded["seconds"])
    return {
        "fps": fps,
        "frames": frames,
        "size": [int(info["width"]), int(info["height"])],
        "matrix": info.get("matrix"),
        "seconds": round(seconds, 6),
        "constant_rate": _constant_rate(path),
    }


def validate_media(asset, key):
    media = asset["media"]
    require(asset["kind"] == "clip", f"{key}: media は動画クリップ専用です")
    fields(media, MEDIA, key + ".media")
    require(
        type(media.get("fps")) in (int, float)
        and 0 < media["fps"] <= 1000
        and type(media.get("frames")) is int
        and media["frames"] > 0
        and isinstance(media.get("size"), list)
        and len(media["size"]) == 2
        and all(type(v) is int and v > 0 for v in media["size"])
        and media.get("constant_rate") in (True, False, None)
        and "constant_rate" in media,
        f"{key}: 動画の計測値が不正です。media を外して登録し直してください",
    )


def _loop_end(row, media):
    # fx-timeline の loop は終わりのコマも素材に要る。動画の末尾まで使う指定では、最後の 1 コマを使わない。
    return min(row["end"], media["frames"] - 1)


def _range(row, media, key):
    """Validate a complete setting against the measured source."""
    start, end = integer(row["start"], key + ".start"), integer(row["end"], key + ".end", 1)
    require(start < end <= media["frames"], f"{key}: 使う範囲は 0 <= start < end <= {media['frames']}（元動画のコマ）です")
    speed = row["speed"]
    require(type(speed) in (int, float) and 0.05 <= speed <= 20, f"{key}.speed は 0.05〜20 です")
    require(row["fit"] in FIT and row["play"] in PLAY, f"{key}: fit は {' / '.join(FIT)}、play は {' / '.join(PLAY)} です")
    cross = integer(row["crossfade_frames"], key + ".crossfade_frames")
    if row["fit"] == "loop":
        require(row["play"] == "restart", f"{key}: loop と continue は併用できません")
        span = _loop_end(row, media) - start
        require(span >= 1 and 2 * cross <= span, f"{key}: loop のつなぎは使う範囲の半分以下、範囲は 2 コマ以上にしてください")
    return row


def settings(asset, *layers):
    """既定値に、演出表とショットの指定をこの順で重ねる。"""
    row = {
        "start": 0,
        "end": asset["media"]["frames"],
        "speed": 1.0,
        "play": "restart",
        "fit": "strict",
        "crossfade_frames": 0,
    }
    for layer in layers:
        row.update(layer or {})
    return row


def validate(config, assets):
    require(isinstance(config, dict), "clips は動画 ID ごとに指定してください")
    for key, row in config.items():
        require(key in assets and assets[key]["kind"] == "clip", f"clips: 動画 ID を確認してください {key}")
        require_visual(key, assets)
        fields(row, OPTIONS, f"clips.{key}")
        _range(settings(assets[key], row), assets[key]["media"], f"clips.{key}")


def validate_shot(row, asset, key, brief):
    fields(row, OPTIONS, key + ".clip")
    require(row and asset is not None and asset["kind"] == "clip" and usable(asset), f"{key}: clip は動画のカット専用です")
    _range(settings(asset, brief.get("clips", {}).get(asset["id"]), row), asset["media"], key + ".clip")


def frozen(brief, shot):
    """静止区間のカットは、動画の 1 コマを止めて使う。"""
    stills = {r["id"] for r in brief.get("ranges", []) if r["kind"] == "still"}
    return bool(stills.intersection(shot.get("ranges") or ()))


def plan(board, assets, tails=None):
    """{shot id: 使う範囲}。画像だけの絵コンテでは空。tails はつなぎで次のカットの下に描き続けるコマ数。"""
    brief, fps = board["brief"], board["music"]["fps"]
    tails = tails or {}
    cursor, result = {}, {}
    for shot in board["shots"]:
        asset = assets.get(shot.get("asset")) if isinstance(shot.get("asset"), str) else None
        if asset is None or asset["kind"] != "clip" or not usable(asset):
            continue
        key, media = asset["id"], asset["media"]
        override = shot.get("clip")
        row = _range(settings(asset, brief.get("clips", {}).get(key), override), media, f"{shot['id']}（{key}）")
        if row["play"] == "continue" and "start" not in (override or {}):
            row["start"] = cursor.get(key, row["start"])
            if row["fit"] == "hold":  # 前のカットで使い切った動画は、最後のコマを見せ続ける
                row["start"] = min(row["start"], row["end"] - 1)
        length = shot["end"] - shot["start"]
        step = Fraction(str(row["speed"])) * Fraction(str(media["fps"])) / fps
        still = frozen(brief, shot)
        drawn = 1 if still else length + tails.get(shot["id"], 0)
        # The last sampled position, not the exclusive end of the interval.
        last = row["start"] + (drawn - 1) * step
        cursor[key] = row["start"] if still else round(row["start"] + length * step)
        short = 0
        if row["start"] >= row["end"] or (row["fit"] == "strict" or still) and last > row["end"] - 1:
            short = max(1, math.ceil(last - (row["end"] - 1)))
        elif row["fit"] == "hold" and last > row["end"] - 1:
            row["held_frames"] = drawn - 1 - math.floor((row["end"] - 1 - row["start"]) / step)
        result[shot["id"]] = {
            "asset": key,
            "mode": "still" if still else "video",
            **{k: row[k] for k in ("start", "end", "speed", "fit")},
            **({"crossfade_frames": row["crossfade_frames"]} if row["fit"] == "loop" else {}),
            "source_fps": media["fps"],
            "step": round(float(step), 6),
            "last": round(float(last), 4),
            "drawn_frames": drawn,
            **({"held_frames": row["held_frames"]} if row.get("held_frames") else {}),
            **({"missing_frames": short} if short else {}),
        }
    return result


def complete(board, assets, tails):
    """plan と同じ範囲。描くコマが足りないカットがあれば、書き出す前に断る。"""
    rows = plan(board, assets, tails)
    for key, row in rows.items():
        require(not row.get("missing_frames"),
                f"{key}: 動画 {row['asset']} が {row.get('missing_frames')} コマ足りません（つなぎの尾を含む）。範囲・速さ・fit を確認してください")
    return rows


def inspect(note, row, asset):
    """Report range and rate problems in the shot's own findings."""
    if not asset["media"]["constant_rate"]:
        # Frame numbers cannot be converted to seconds when the interval changes inside the file.
        known = asset["media"]["constant_rate"] is False
        note("error" if known else "unknown", "clip_variable_rate" if known else "clip_rate_unmeasured",
             asset=asset["id"], actual=asset["media"]["fps"], source=asset["source"])
    if row.get("missing_frames"):
        note("error", "clip_too_short", asset=asset["id"], expected=row["last"], actual=row["end"] - 1, source=asset["source"])
    else:
        note("match", "clip_range", asset=asset["id"], expected=row["last"], actual=row["end"] - 1,
             step=row["step"], source=asset["source"])


def moved(before, after, assets, keys):
    """前後の変更（続きから再生など）で、使う動画のコマが変わったカット。"""
    old, new = plan(before, assets), plan(after, assets)
    return [key for key in keys if old.get(key) != new.get(key)]


def require_kept(before, after, assets, kept):
    keys = moved(before, after, assets, kept)
    require(not keys, f"採用済みのカットが使う動画の範囲を変更できません: {', '.join(keys)}")


def timeline_video(row, media, path):
    """fx-timeline の video の項目。コマ番号と秒は、測った fps だけで換算する。"""
    video = {"path": path, "fps": media["fps"], "speed": row["speed"]}
    if row["fit"] == "loop":
        video["loop"] = {
            "frames": [row["start"], _loop_end(row, media)],
            "crossfade_frames": row["crossfade_frames"],
        }
    elif row["start"]:
        video["offset_s"] = row["start"] / media["fps"]
    return video


def direct(row, media, fps, *, draft):
    """元の動画をそのまま渡せるか。渡せない指定だけ、使うコマを並べ直した動画を作る。"""
    if row.get("held_frames") and row["end"] < media["frames"]:
        return False
    if not draft:
        return True
    # mv fx draft は 0 コマ目から等倍で読み、末尾で止める。
    return row["start"] == 0 and row["speed"] == 1 and row["fit"] != "loop" and media["fps"] == fps


def _sources(path):
    try:
        from ..fx.sequence_render import VideoFrames

        return VideoFrames(path)
    except ImportError as exc:
        raise PipelineError("動画の範囲・速さ・ループを試写へ渡すには fx extra が必要です（uv sync --extra fx）") from exc


def conform(path, row, media, fps, out):
    """カットで使うコマだけを、絵コンテの fps で並べ直す。混ぜ方は fx timeline と同じ式。音は入れない。"""
    import numpy as np

    from ..encode import write_video
    from ..fx.sequence_plan import video_positions

    width, height = media["size"]
    require(width % 2 == 0 and height % 2 == 0, f"{row['asset']}: 幅と高さが偶数の動画にしてください")
    video: dict = {"offset_s": 0.0, **timeline_video(row, media, "")}
    video.setdefault("loop", None)
    loop: dict | None = video["loop"]
    if loop is not None:
        loop.update(start_s=0.0, mix=0.0)
    limit = row["end"] - 1
    source = _sources(path)
    try:
        require([source.width, source.height] == media["size"], f"{row['asset']}: 動画の寸法が登録時と異なります")

        def frames():
            for i in range(row["drawn_frames"]):
                parts = video_positions(video, i / fps, media["fps"])
                if len(parts) == 1:
                    position = parts[0][0] if loop is not None else min(parts[0][0], limit)
                    # at() stops just short of the last frame. Ask for whole frames directly.
                    whole = round(position)
                    yield source.get(whole) if abs(position - whole) < 1e-3 else source.at(position)
                    continue
                total = sum(source.at(at).astype(np.float32) * weight for at, weight in parts)
                yield np.clip(total, 0, 255).astype(np.uint8)

        write_video(out, frames(), (width, height), fps, 12, row["drawn_frames"])
    finally:
        source.close()


def still_frame(path, media, index, out):
    """動画の 1 コマを PNG にする。"""
    from PIL import Image

    Image.fromarray(read_frame(path, media, index)).save(out, format="PNG")


def read_frame(path, media, index):
    from ..fx.overlay import _VideoReader

    reader = _VideoReader(Path(path), tuple(media["size"]), "rgb24", media["matrix"], start=index, first_video=True)
    try:
        return reader.read()
    finally:
        reader.close()


def stage(ledger_file, row, media, fps, folder, name, *, draft):
    """使う動画を folder に置き、相対名を返す。元の動画をそのまま使えるときは None。

    作ったファイルには範囲・速さ・繰り返しが入っている。row の prepared がある動画に、読む側は同じ指定を重ねない。
    """
    made = _make(ledger_file, row, media, fps, folder, name, draft)
    if made:
        row["prepared"] = {"sha256": sha256(folder / made), "fps": fps, "frames": row["drawn_frames"], "size": media["size"]}
    return made


def _make(ledger_file, row, media, fps, folder, name, draft):
    if row["mode"] == "still":
        still_frame(ledger_file, media, row["start"], folder / f"{name}.png")
        return f"{name}.png"
    if direct(row, media, fps, draft=draft):
        return None
    conform(ledger_file, row, media, fps, folder / f"{name}.mp4")
    return f"{name}.mp4"
