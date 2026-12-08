"""The supplied schemas remain the canonical contract; checks here add semantics."""
import math
import wave
from functools import lru_cache
from pathlib import Path

from .io import REPO, PipelineError, RecoveryError, input_error, read_json, safe_path, sha256


@lru_cache(maxsize=8)
def _schema_validator(kind):
    from jsonschema import Draft202012Validator
    contract = read_json(REPO / "contracts" / f"{kind}.schema.json")
    Draft202012Validator.check_schema(contract)
    return Draft202012Validator(contract)


def schema(kind, data, path=None):
    errors = sorted(_schema_validator(kind).iter_errors(data), key=lambda e: str(e.path))
    if errors:
        from .recovery import schema_requirements
        raise RecoveryError("; ".join(f"{kind}:{'/'.join(map(str, e.path))}: {e.message}" for e in errors),
                            inputs=schema_requirements(errors, path=path, kind="json"), code="SCHEMA_ERROR")


def require(condition, message):
    if not condition:
        raise PipelineError(message)


def unique(items, key):
    ids = [item[key] for item in items]
    require(len(ids) == len(set(ids)), f"Duplicate {key}")
    return set(ids)


def analysis(data, root=None):
    schema("analysis", data, Path(root) / "analysis.json" if root else None)
    a = data["audio"]
    duration = a["sample_count"] / a["sample_rate"]
    require(math.isclose(a["duration_s"], duration, abs_tol=1e-9), "Audio duration/sample count mismatch")
    safe_path(root or Path.cwd(), a["path"])
    beats = data["beats_s"]
    require(all(0 <= b < duration for b in beats), "Beat outside audio")
    require(all(x < y for x, y in zip(beats, beats[1:])), "Beats must be strictly increasing")
    unique(data["lyrics"], "id")
    unique(data["sections"], "id")
    for item in data["lyrics"] + data["sections"]:
        if item["start_s"] is not None:
            require(0 <= item["start_s"] < item["end_s"] <= duration, f"Invalid time range: {item['id']}")
    if root:
        path = safe_path(root, a["path"])
        _file_binding(path, a["sha256"], "audio", "Audio hash mismatch")
        with wave.open(str(path)) as stream:
            require(stream.getframerate() == a["sample_rate"] and stream.getnframes() == a["sample_count"], "WAV metadata mismatch")
            require(stream.getnchannels() == 2, "Normalized audio must be stereo")
        config_path = Path(root) / "project.json"
        if config_path.exists():
            config = read_json(config_path)
            source = safe_path(root, config["source_audio"])
            _file_binding(source, config["source_sha256"], "source_audio", "Source audio changed: initialize a new project")
            require(a["source_sha256"] == config["source_sha256"], "Source audio changed: initialize a new project")
            _file_binding(safe_path(root, config["lyrics_path"]), config["lyrics_sha256"], "lyrics", "Input lyrics changed: use update-lyrics")
            require(a["source_start_s"] == config["start_s"], "Source origin mismatch")
    return duration


def _file_binding(path, expected, id, message, *, missing_message=None):
    if not path.is_file():
        raise input_error(missing_message or f"Missing {id}: {path}", id=id, path=path,
                          status="missing", code="FILE_NOT_FOUND")
    actual = sha256(path)
    if actual != expected:
        raise input_error(message, id=id, path=path, status="stale", code="STALE_INPUT",
                          evidence={"expected_sha256": expected, "actual_sha256": actual})


def assets(data, root=None):
    schema("assets", data, Path(root) / "assets.json" if root else None)
    ids = unique(data["assets"], "asset_id")
    graph = {}
    for a in data["assets"]:
        path = safe_path(root or Path.cwd(), a["path"])
        require(set(a["reference_asset_ids"]) <= ids, "Unknown reference asset")
        require(a["asset_id"] not in a["reference_asset_ids"], "Asset references itself")
        graph[a["asset_id"]] = a["reference_asset_ids"]
        if root:
            from PIL import Image
            _file_binding(path, a["sha256"], a["asset_id"], f"Image hash mismatch: {a['asset_id']}",
                          missing_message=f"Missing image: {a['path']}")
            with Image.open(path) as image:
                require(image.size == (a["width"], a["height"]), f"Image size mismatch: {a['asset_id']}")
                image.verify()
    visiting, visited = set(), set()

    def visit(key):
        if key in visited:
            return
        require(key not in visiting, "Cyclic image references")
        visiting.add(key)
        for ref in graph[key]:
            visit(ref)
        visiting.remove(key)
        visited.add(key)

    for key in graph:
        visit(key)
    return ids


FRAME_EPS = 1e-9   # 7.1 × 30 = 213.00000000000003 のような浮動小数の誤差で、境目ちょうどの時刻が 1 コマ余計に数えられないため


def frame_span(start_s, end_s, fps, total=None):
    """行の表示コマ [start, end)。開始は floor、終了は ceil（表示を欠かさない方に丸める）。total があればその中に収める。
    `mv render` の字幕と `mv export remotion-props` が同じ関数を呼ぶ（丸めを 2 か所に書かない）。"""
    start = max(0, math.floor(start_s * fps + FRAME_EPS))
    end = math.ceil(end_s * fps - FRAME_EPS)
    return start, end if total is None else min(total, end)


def frame_at(seconds, fps):
    """一瞬の出来事（拍など）のコマ番号。いちばん近いコマ（.5 は切り上げ）。"""
    return int(math.floor(seconds * fps + 0.5))


def captions(data, fps, total):
    rows = sorted((x for x in data["lyrics"] if x["start_s"] is not None), key=lambda x: x["start_s"])
    result = []
    for row in rows:
        start, end = frame_span(row["start_s"], row["end_s"], fps, total)
        if result and result[-1]["endFrame"] > start:
            require(result[-1]["endMs"] <= row["start_s"] * 1000 + 1e-7,
                    "Overlapping singing: select one display line manually")
            result[-1]["endFrame"] = start
        result.append({"id": row["id"], "text": row["text"], "startMs": row["start_s"] * 1000,
                       "endMs": row["end_s"] * 1000, "timestampMs": None,
                       "confidence": row["confidence"], "startFrame": start, "endFrame": end})
    return result


def storyboard(data, a, analysis_hash, asset_ids=None):
    schema("storyboard", data)
    require(data["analysis_id"] == a["analysis_id"], "Analysis ID mismatch")
    require(data["analysis_sha256"] == analysis_hash, "Analysis hash mismatch: reimport reviewed storyboard")
    require(data["audio_sha256"] == a["audio"]["sha256"], "Storyboard audio hash mismatch")
    r = data["render"]
    require(r["duration_frames"] == math.ceil(a["audio"]["sample_count"] * r["fps"] / a["audio"]["sample_rate"]), "Frame count mismatch")
    require(r["width"] % 2 == r["height"] % 2 == 0, "H.264 dimensions must be even")
    unique(data["scenes"], "id")
    lyric_ids = {x["id"] for x in a["lyrics"]}
    cursor = 0
    for i, scene in enumerate(data["scenes"]):
        require(scene["start_frame"] == cursor and scene["end_frame"] > cursor, "Scene gap, overlap or empty range")
        cursor = scene["end_frame"]
        require(set(scene["lyric_ids"]) <= lyric_ids, "Unknown lyric reference")
        if asset_ids is not None:
            require(scene["asset_id"] in asset_ids, "Unknown scene asset")
        t = scene["transition_in"]
        require(t["duration_frames"] <= cursor - scene["start_frame"], "Transition exceeds scene")
        require(i > 0 or t["type"] == "cut", "First scene must use cut")
    require(cursor == r["duration_frames"], "Scenes do not cover duration")
    if asset_ids is not None and data["world"]["reference_asset_id"]:
        require(data["world"]["reference_asset_id"] in asset_ids, "Unknown world reference")


def bundle(root, profile="final"):
    root = Path(root)
    a = read_json(root / "analysis.json")
    s = read_json(root / "storyboard.json")
    images = read_json(root / "assets.json")
    analysis(a, root)
    ids = assets(images, root)
    storyboard(s, a, sha256(root / "analysis.json"), ids)
    warnings = [f"{x['id']}: {x['timing_source']}/{x['review_status']}" for x in a["lyrics"]
                if x["timing_source"] == "unknown" or x["review_status"] != "confirmed"]
    warnings += [x["message"] for x in a["issues"]]
    if profile == "final" and s["render"]["show_lyrics"]:
        require(not warnings, "Unresolved lyric timing/issues: " + "; ".join(warnings))
    rows = captions(a, s["render"]["fps"], s["render"]["duration_frames"]) if s["render"]["show_lyrics"] else []
    return a, s, images, rows, warnings
