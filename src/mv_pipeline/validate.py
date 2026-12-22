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


def require(condition, message, *, id=None, path=None, field=None, kind="json", status="invalid", evidence=None):
    """条件を満たさなければ止める。直す入力が分かる所では id（と path・field）を渡し、--response-json の復旧案内に載せる。
    渡さない呼び出しは、文言から推測せず「復旧方法は不明」のままにする。"""
    if condition:
        return
    if id is None:
        raise PipelineError(message)
    raise input_error(message, id=id, kind=kind, status=status, path=path, field=field, evidence=evidence, code="PIPELINE_ERROR")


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


def unique(items, key, *, id=None, path=None, field=None):
    ids = [item[key] for item in items]
    repeated = sorted({value for value in ids if ids.count(value) > 1}) if len(ids) != len(set(ids)) else []
    require(not repeated, f"{key} が重複しています。別々の値を指定してください。", id=id, path=path, field=field,
            evidence={key: repeated})
    return set(ids)


UPDATING = "work/analysis.updating.json"


def analysis(data, root=None, *, rewriting=False, check_lyrics=True):
    """rewriting は解析結果を書き直す命令（途中で止まった更新の後でも動く）、check_lyrics=False は歌詞ごと取り込み直す命令。"""
    target = Path(root) / "analysis.json" if root else None
    schema("analysis", data, target)

    def check(condition, message, field, **evidence):
        require(condition, message, id="analysis", path=target, field=field, evidence=evidence or None)

    a = data["audio"]
    duration = a["sample_count"] / a["sample_rate"]
    check(math.isclose(a["duration_s"], duration, abs_tol=1e-9), "音声の長さとサンプル数が一致しません。analysis.json の音声情報を確認してください。",
          "/audio/duration_s", expected=duration, actual=a["duration_s"])
    safe_path(root or Path.cwd(), a["path"])
    beats = data["beats_s"]
    check(all(0 <= b < duration for b in beats), "拍の時刻が音源の範囲外です。beats_s を確認してください。", "/beats_s", duration_s=duration)
    check(all(x < y for x, y in zip(beats, beats[1:])), "拍の時刻は重複しないように早い順に並べてください。", "/beats_s")
    unique(data["lyrics"], "id", id="analysis", path=target, field="/lyrics")
    unique(data["sections"], "id", id="analysis", path=target, field="/sections")
    for group in ("lyrics", "sections"):
        for i, item in enumerate(data[group]):
            if item["start_s"] is not None:
                check(0 <= item["start_s"] < item["end_s"] <= duration, f"{item['id']} の開始・終了時刻を確認してください。音源の範囲内で終了を開始より後にします。",
                      f"/{group}/{i}", id=item["id"], start_s=item["start_s"], end_s=item["end_s"], duration_s=duration)
    if root:
        marker = Path(root) / UPDATING
        if marker.exists() and not rewriting:
            # 新旧の記録が混ざっているかもしれない。古い時刻や歌詞のまま描いて成功と言わないように止める
            command = read_json(marker).get("command")
            raise input_error(f"解析結果の更新（{command}）が途中で止まっています。同じコマンドをもう一度実行してください。",
                              id="analysis", kind="json", path=target, status="stale", evidence={"command": command}, code="PIPELINE_ERROR")
        path = safe_path(root, a["path"])
        _file_binding(path, a["sha256"], "audio", "正規化した音声ファイルが解析時から変わっています。元の音声を確認してください。")
        with wave.open(str(path)) as stream:
            require(stream.getframerate() == a["sample_rate"] and stream.getnframes() == a["sample_count"], "WAV のサンプルレートかサンプル数が解析記録と一致しません。",
                    id="audio", kind="file", path=path)
            require(stream.getnchannels() == 2, "正規化した音源にはステレオの WAV が必要です。", id="audio", kind="file", path=path)
        config_path = Path(root) / "project.json"
        if config_path.exists():
            config = read_json(config_path)
            source = safe_path(root, config["source_audio"])
            changed = "元の音源が変わっています。変更後の音源を使う場合は新しいプロジェクトを作成してください。"
            _file_binding(source, config["source_sha256"], "source_audio", changed)
            check(a["source_sha256"] == config["source_sha256"], changed, "/audio/source_sha256")
            if check_lyrics:
                _file_binding(safe_path(root, config["lyrics_path"]), config["lyrics_sha256"], "lyrics", "歌詞が変わっています。mv update-lyrics で取り込んでください。")
            check(a["source_start_s"] == config["start_s"], "元の音源を切り出した開始時刻がプロジェクトの設定と一致しません。", "/audio/source_start_s",
                  expected=config["start_s"], actual=a["source_start_s"])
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
    target = Path(root) / "assets.json" if root else None
    schema("assets", data, target)

    def check(condition, message, field=None, **evidence):
        require(condition, message, id="assets", path=target, field=field, evidence=evidence or None)

    ids = unique(data["assets"], "asset_id", id="assets", path=target, field="/assets")
    graph = {}
    for i, a in enumerate(data["assets"]):
        path = safe_path(root or Path.cwd(), a["path"])
        check(set(a["reference_asset_ids"]) <= ids, "参照画像が素材一覧にありません。reference_asset_ids を確認してください。",
              f"/assets/{i}/reference_asset_ids", missing=sorted(set(a["reference_asset_ids"]) - ids))
        check(a["asset_id"] not in a["reference_asset_ids"], "素材が自分自身を参照しています。reference_asset_ids を確認してください。",
              f"/assets/{i}/reference_asset_ids")
        graph[a["asset_id"]] = a["reference_asset_ids"]
        if root:
            from PIL import Image
            _file_binding(path, a["sha256"], a["asset_id"], f"画像 {a['asset_id']} が登録時から変わっています。内容を確認して素材を再登録してください。",
                          missing_message=f"Missing image: {a['path']}")
            with Image.open(path) as image:
                check(image.size == (a["width"], a["height"]), f"画像 {a['asset_id']} の寸法が素材一覧と一致しません。", f"/assets/{i}",
                      expected=[a["width"], a["height"]], actual=list(image.size))
                image.verify()
    visiting, visited = set(), set()

    def visit(key):
        if key in visited:
            return
        check(key not in visiting, "画像の参照関係が循環しています。reference_asset_ids を確認してください。", "/assets", asset_ids=sorted(visiting))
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
                    "歌詞の表示時間が重なっています。同時に表示する行を 1 行に絞ってください。", id="lyrics", field="/lyrics",
                    evidence={"ids": [result[-1]["id"], row["id"]]})
            result[-1]["endFrame"] = start
        result.append({"id": row["id"], "text": row["text"], "startMs": row["start_s"] * 1000,
                       "endMs": row["end_s"] * 1000, "timestampMs": None,
                       "confidence": row["confidence"], "startFrame": start, "endFrame": end})
    return result


def storyboard(data, a, analysis_hash, asset_ids=None, *, path=None):
    schema("storyboard", data, path)

    def check(condition, message, field, *, status="invalid", **evidence):
        require(condition, message, id="storyboard", path=path, field=field, status=status, evidence=evidence or None)

    check(data["analysis_id"] == a["analysis_id"], "絵コンテと解析結果の analysis_id が一致しません。", "/analysis_id",
          expected=a["analysis_id"], actual=data["analysis_id"])
    check(data["analysis_sha256"] == analysis_hash, "解析結果が絵コンテの作成時から変わっています。絵コンテを見直し、再度取り込んでください。"
          "歌詞や拍だけが変わったときは mv rebase-storyboard で付け替えられます。", "/analysis_sha256",
          status="stale", expected=analysis_hash, actual=data["analysis_sha256"])
    check(data["audio_sha256"] == a["audio"]["sha256"], "絵コンテの音源が解析した音源と一致しません。", "/audio_sha256", status="stale")
    r = data["render"]
    frames = math.ceil(a["audio"]["sample_count"] * r["fps"] / a["audio"]["sample_rate"])
    check(r["duration_frames"] == frames, "絵コンテの総コマ数が音源の長さと fps に合いません。", "/render/duration_frames",
          expected=frames, actual=r["duration_frames"])
    check(r["width"] % 2 == r["height"] % 2 == 0, "H.264 では幅と高さをどちらも偶数にしてください。", "/render", width=r["width"], height=r["height"])
    unique(data["scenes"], "id", id="storyboard", path=path, field="/scenes")
    lyric_ids = {x["id"] for x in a["lyrics"]}
    cursor = 0
    for i, scene in enumerate(data["scenes"]):
        where = f"/scenes/{i}"
        check(scene["start_frame"] == cursor and scene["end_frame"] > cursor, "シーンの範囲に隙間、重複、または長さが 0 以下の区間があります。",
              where + "/start_frame", expected_start=cursor, start_frame=scene["start_frame"], end_frame=scene["end_frame"])
        cursor = scene["end_frame"]
        check(set(scene["lyric_ids"]) <= lyric_ids, "シーンが参照する歌詞の ID が見つかりません。lyric_ids を確認してください。",
              where + "/lyric_ids", missing=sorted(set(scene["lyric_ids"]) - lyric_ids))
        if asset_ids is not None:
            check(scene["asset_id"] in asset_ids, "シーンで使う素材が見つかりません。asset_id を確認してください。", where + "/asset_id", missing=scene["asset_id"])
        t = scene["transition_in"]
        check(t["duration_frames"] <= cursor - scene["start_frame"], "場面転換の長さをシーンのコマ数以内にしてください。",
              where + "/transition_in/duration_frames", limit=cursor - scene["start_frame"], actual=t["duration_frames"])
        check(i > 0 or t["type"] == "cut", "最初のシーンの場面転換には cut を指定してください。", where + "/transition_in/type")
    check(cursor == r["duration_frames"], "シーンの合計が映像の長さと一致しません。最終コマを確認してください。", "/scenes",
          expected=r["duration_frames"], actual=cursor)
    if asset_ids is not None and data["world"]["reference_asset_id"]:
        check(data["world"]["reference_asset_id"] in asset_ids, "世界観の参照画像が素材一覧にありません。world.reference_asset_id を確認してください。",
              "/world/reference_asset_id")


def bundle(root, profile="final"):
    root = Path(root)
    a = read_json(root / "analysis.json")
    s = read_json(root / "storyboard.json")
    images = read_json(root / "assets.json")
    analysis(a, root)
    ids = assets(images, root)
    storyboard(s, a, sha256(root / "analysis.json"), ids, path=root / "storyboard.json")
    warnings = [f"{x['id']}: {x['timing_source']}/{x['review_status']}" for x in a["lyrics"]
                if x["timing_source"] == "unknown" or x["review_status"] != "confirmed"]
    warnings += [x["message"] for x in a["issues"]]
    if profile == "final" and s["render"]["show_lyrics"]:
        require(not warnings, "未確認の歌詞時刻や未解決の項目があります。内容を確認してから最終版を書き出してください。" + "; ".join(warnings),
                id="review", path=root / "analysis.json", field="/lyrics", status="unconfirmed", evidence={"items": warnings})
    rows = captions(a, s["render"]["fps"], s["render"]["duration_frames"]) if s["render"]["show_lyrics"] else []
    return a, s, images, rows, warnings
