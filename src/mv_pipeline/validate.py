"""The supplied schemas remain the canonical contract; checks here add semantics."""
import math
import stat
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


def input_file(path, option, label, *, missing_code="FILE_NOT_FOUND"):
    """Report the original argument even if an OS copy error omits its filename."""
    try:
        mode = Path(path).stat().st_mode
    except (FileNotFoundError, NotADirectoryError) as error:
        raise input_error(f"{label}が見つかりません。--{option} の場所を確認してください（{path}）。",
                          id=option, path=path, status="missing", code=missing_code) from error
    if not stat.S_ISREG(mode):
        kind = "フォルダー" if stat.S_ISDIR(mode) else "特殊ファイル"
        raise input_error(f"--{option} に{kind}が指定されています。{label}を選び直してください（{path}）。",
                          id=option, path=path)


def unique(items, key):
    ids = [item[key] for item in items]
    require(len(ids) == len(set(ids)), f"{key} が重複しています。別々の値を指定してください。")
    return set(ids)


def analysis(data, root=None):
    schema("analysis", data, Path(root) / "analysis.json" if root else None)
    a = data["audio"]
    duration = a["sample_count"] / a["sample_rate"]
    require(math.isclose(a["duration_s"], duration, abs_tol=1e-9), "音声の長さとサンプル数が一致しません。analysis.json の音声情報を確認してください。")
    safe_path(root or Path.cwd(), a["path"])
    beats = data["beats_s"]
    require(all(0 <= b < duration for b in beats), "拍の時刻が音源の範囲外です。beats_s を確認してください。")
    require(all(x < y for x, y in zip(beats, beats[1:])), "拍の時刻は重複しないように早い順に並べてください。")
    unique(data["lyrics"], "id")
    unique(data["sections"], "id")
    for item in data["lyrics"] + data["sections"]:
        if item["start_s"] is not None:
            require(0 <= item["start_s"] < item["end_s"] <= duration, f"{item['id']} の開始・終了時刻を確認してください。音源の範囲内で終了を開始より後にします。")
    if root:
        path = safe_path(root, a["path"])
        _file_binding(path, a["sha256"], "audio", "正規化した音声ファイルが解析時から変わっています。元の音声を確認してください。")
        with wave.open(str(path)) as stream:
            require(stream.getframerate() == a["sample_rate"] and stream.getnframes() == a["sample_count"], "WAV のサンプルレートかサンプル数が解析記録と一致しません。")
            require(stream.getnchannels() == 2, "正規化した音源にはステレオの WAV が必要です。")
        config_path = Path(root) / "project.json"
        if config_path.exists():
            config = read_json(config_path)
            source = safe_path(root, config["source_audio"])
            changed = "元の音源が変わっています。変更後の音源を使う場合は新しいプロジェクトを作成してください。"
            _file_binding(source, config["source_sha256"], "source_audio", changed)
            require(a["source_sha256"] == config["source_sha256"], changed)
            _file_binding(safe_path(root, config["lyrics_path"]), config["lyrics_sha256"], "lyrics", "歌詞が変わっています。mv update-lyrics で取り込んでください。")
            require(a["source_start_s"] == config["start_s"], "元の音源を切り出した開始時刻がプロジェクトの設定と一致しません。")
    return duration


def _file_binding(path, expected, id, message, *, missing_message=None):
    if not path.is_file():
        raise input_error(missing_message or f"{id} のファイルが見つかりません（{path}）。", id=id, path=path,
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
        require(set(a["reference_asset_ids"]) <= ids, "参照画像が素材一覧にありません。reference_asset_ids を確認してください。")
        require(a["asset_id"] not in a["reference_asset_ids"], "素材が自分自身を参照しています。reference_asset_ids を確認してください。")
        graph[a["asset_id"]] = a["reference_asset_ids"]
        if root:
            from PIL import Image
            _file_binding(path, a["sha256"], a["asset_id"], f"画像 {a['asset_id']} が登録時から変わっています。内容を確認して素材を再登録してください。",
                          missing_message=f"Missing image: {a['path']}")
            with Image.open(path) as image:
                require(image.size == (a["width"], a["height"]), f"画像 {a['asset_id']} の寸法が素材一覧と一致しません。")
                image.verify()
    visiting, visited = set(), set()

    def visit(key):
        if key in visited:
            return
        require(key not in visiting, "画像の参照関係が循環しています。reference_asset_ids を確認してください。")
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
                    "歌詞の表示時間が重なっています。同時に表示する行を 1 行に絞ってください。")
            result[-1]["endFrame"] = start
        result.append({"id": row["id"], "text": row["text"], "startMs": row["start_s"] * 1000,
                       "endMs": row["end_s"] * 1000, "timestampMs": None,
                       "confidence": row["confidence"], "startFrame": start, "endFrame": end})
    return result


def storyboard(data, a, analysis_hash, asset_ids=None):
    schema("storyboard", data)
    require(data["analysis_id"] == a["analysis_id"], "絵コンテと解析結果の analysis_id が一致しません。")
    require(data["analysis_sha256"] == analysis_hash, "解析結果が絵コンテの作成時から変わっています。絵コンテを見直し、再度取り込んでください。")
    require(data["audio_sha256"] == a["audio"]["sha256"], "絵コンテの音源が解析した音源と一致しません。")
    r = data["render"]
    require(r["duration_frames"] == math.ceil(a["audio"]["sample_count"] * r["fps"] / a["audio"]["sample_rate"]), "絵コンテの総コマ数が音源の長さと fps に合いません。")
    require(r["width"] % 2 == r["height"] % 2 == 0, "H.264 では幅と高さをどちらも偶数にしてください。")
    unique(data["scenes"], "id")
    lyric_ids = {x["id"] for x in a["lyrics"]}
    cursor = 0
    for i, scene in enumerate(data["scenes"]):
        require(scene["start_frame"] == cursor and scene["end_frame"] > cursor, "シーンの範囲に隙間、重複、または長さが 0 以下の区間があります。")
        cursor = scene["end_frame"]
        require(set(scene["lyric_ids"]) <= lyric_ids, "シーンが参照する歌詞の ID が見つかりません。lyric_ids を確認してください。")
        if asset_ids is not None:
            require(scene["asset_id"] in asset_ids, "シーンで使う素材が見つかりません。asset_id を確認してください。")
        t = scene["transition_in"]
        require(t["duration_frames"] <= cursor - scene["start_frame"], "場面転換の長さをシーンのコマ数以内にしてください。")
        require(i > 0 or t["type"] == "cut", "最初のシーンの場面転換には cut を指定してください。")
    require(cursor == r["duration_frames"], "シーンの合計が映像の長さと一致しません。最終コマを確認してください。")
    if asset_ids is not None and data["world"]["reference_asset_id"]:
        require(data["world"]["reference_asset_id"] in asset_ids, "世界観の参照画像が素材一覧にありません。world.reference_asset_id を確認してください。")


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
        require(not warnings, "未確認の歌詞時刻や未解決の項目があります。内容を確認してから最終版を書き出してください。" + "; ".join(warnings))
    rows = captions(a, s["render"]["fps"], s["render"]["duration_frames"]) if s["render"]["show_lyrics"] else []
    return a, s, images, rows, warnings
