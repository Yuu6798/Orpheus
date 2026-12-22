"""Project registered source-image boxes and mouth anchors, without inferring faces."""

from ..fx import draft_input
from ..fx.coordinates import pixel
from ..io import atomic_json
from ..validate import require
from .clips import usable
from .common import fields


def validate(cache, assets):
    require(isinstance(cache, dict), "geometry は登録画像 ID ごとに指定してください")
    for key, entry in cache.items():
        require(key in assets and usable(assets[key]), f"geometry: 画像 ID を確認してください {key}")
        fields(entry, "sha256 faces source_avoid mouth", key)
        if "sha256" in entry:
            require(entry["sha256"] == assets[key]["sha256"], f"{key}: 座標を測った画像とSHA-256が異なります")
        require(entry.get("source_avoid") or entry.get("faces") or "mouth" in entry, f"{key}: 枠か口の座標を指定してください")
        for field in ("source_avoid", "faces"):
            if field in entry:
                list(draft_input._boxes(entry[field], key, field))
        if "mouth" in entry:
            # One anchor describes one drawing. A moving clip has no single mouth position.
            require(assets[key]["kind"] == "image", f"{key}: mouth は画像専用です")
            anchor = entry["mouth"]
            require(
                isinstance(anchor, list)
                and len(anchor) == 4
                and all(type(v) in (float, int) for v in anchor)
                and all(0 <= coord <= 1 for coord in anchor[:2])
                and 0 < anchor[2] <= 1
                and -180 <= anchor[3] <= 180,
                f"{key}: mouth は [中心 x, 中心 y, 口幅, 角度]。比率 0〜1、角度 ±180°",
            )


def _mouth(board, tmp, assets, fades, cache):
    from ..mouth_track import MouthTrack

    music = board["music"]
    size = board["brief"].get("size", [1280, 720])
    keys, missing, gaps, sizes = [], [], [], {}
    for shot in board["shots"]:
        key = shot["asset"]
        anchor = cache.get(key, {}).get("mouth")
        if anchor is None or shot["id"] in fades:
            missing.append({"shot": shot["id"], "reason": "missing" if anchor is None else "overlap"})
            gaps.append([shot["start"], shot["end"] - 1])
            continue
        if key not in sizes:
            sizes[key] = draft_input._image_size(tmp / assets[key]["path"], key)
        sw, sh = sizes[key]
        x, y, width, angle = anchor
        ends = []
        for p in (0,) if shot["end"] == shot["start"] + 1 else (0, 1):
            s, dx, dy = draft_input.camera_matrix((sw, sh), tuple(size), shot["move"], p)
            px, py, span = s * pixel(x, sw) + dx, s * pixel(y, sh) + dy, s * width * sw
            if not (0 <= px < size[0] and 0 <= py < size[1] and 4 <= span <= max(size)):
                missing.append({"shot": shot["id"], "reason": "outside_or_width"})
                gaps.append([shot["start"], shot["end"] - 1])
                break
            ends.append([shot["end"] - 1 if p else shot["start"], px, py, span, angle])
        else:
            keys += ends
    # Never interpolate through a cut where the performer is unknown or blended.
    if missing:
        if not keys:
            return {"track": None, "review": missing}
        # 使えるカットだけの台本。残りの区間には口を描かない（mv lipsync --mouth-track にそのまま渡せる）。
        track = {"size": size, "fps": music["fps"], "keys": keys, "gaps": gaps}
        MouthTrack(track, fps=music["fps"], frames=music["frames"])
        atomic_json(tmp / "mouth-track.partial.json", track)
        return {"track": None, "partial": "mouth-track.partial.json", "review": missing}
    track = {"size": size, "fps": music["fps"], "keys": keys}
    MouthTrack(track, fps=music["fps"], frames=music["frames"])
    atomic_json(tmp / "mouth-track.json", track)
    return {"track": "mouth-track.json", "review": []}


def write_bindings(board, report, assets, tmp, fades):
    cache = board["brief"].get("geometry", {})
    if not cache and not report.get("directions"):
        return {}
    ids = {k for refs in report["dependencies"].values() for k in refs}
    bindings = {
        "board": board["digest"],
        "world": board["world"],
        "assets": {k: assets[k]["sha256"] for k in sorted(ids)},
        "shots": {
            s["id"]: {
                "asset": s["asset"],
                "dependencies": report["dependencies"][s["id"]],
                **report.get("directions", {}).get(s["id"], {}),
            }
            for s in board["shots"]
        },
    }
    if any("mouth" in c for c in cache.values()):
        bindings["mouth"] = _mouth(board, tmp, assets, fades, cache)
    atomic_json(tmp / "bindings.json", bindings)
    return {"bindings": "bindings.json", **({"mouth": bindings["mouth"]} if "mouth" in bindings else {})}
