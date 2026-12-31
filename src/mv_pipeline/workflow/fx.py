"""Evidence checks for the fx timeline -> overlay -> deliver production route.

Runs and current inputs are joined by SHA-256, never by filenames alone. Gate
checks are rerun on the selected master; unmeasured singing remains unmeasured.
This is a completion check, not approval of the work or its artistic quality.
"""
import math
import tempfile
from pathlib import Path

from ..io import PipelineError, read_json, safe_path, sha256
from ..validate import require

SCHEMA = "orpheus-fx-evidence/0.1"


def _mapping(value, label):
    require(isinstance(value, dict), f"{label} は JSON オブジェクトで指定してください。")
    return value


def _layer_hashes(layers):
    return {digest for layer in layers
            for digest in ([layer["sha256"]] if "sha256" in layer else [item["sha256"] for item in layer.get("files", [])])}


def _path(base, value, label):
    require(isinstance(value, str) and bool(value.strip()), f"工程を確認するために {label} のパスを指定してください。")
    return (base / value).resolve()


def _run(folder, kind, size, interval):
    from . import _file_hash, _object
    manifest = _object(folder / "manifest.json")
    require(manifest.get("schema_version") == "fx-run/0.1" and manifest.get("kind") == kind,
            f"{kind} の実行記録があるフォルダーを指定してください（{folder}）。")
    require(manifest.get("status") == "succeeded" and manifest.get("technical_pass") is True,
            f"{kind} の技術検査を通過していません。実行記録を確認してください。")
    actual = _mapping(manifest.get("interval", {}), "run.interval")
    if kind == "overlay":
        # overlay reads FFmpeg's human-readable (rounded) FPS from the base.
        # Keep the exact frame span while using the producer's probe tolerance.
        same = (actual.get("start") == interval["start"] and actual.get("frames") == interval["frames"]
                and math.isclose(actual.get("fps", 0), interval["fps"], rel_tol=2e-3)
                and math.isclose(actual.get("duration", 0), interval["frames"] / actual["fps"], abs_tol=1e-9))
    else:
        same = actual == interval
    require(same, f"{kind} が部分描画か、時刻が異なります。台本どおりの全尺で書き出してください。")
    output = _mapping(manifest.get("output", {}), "run.output")
    require(output.get("scale") == 1.0 and output.get("size") == size,
            f"{kind} の試写は縮尺が異なります。工程の確認には原寸の動画を指定してください。")
    variants = _mapping(manifest.get("variants", {}), "run.variants")
    variant = _mapping(variants.get(kind, {}), f"run.variants.{kind}")
    require(variant.get("technical_pass") is True and variant.get("frames") == interval["frames"],
            f"{kind} の出力が全尺の検証を通過していません。")
    _mapping(manifest.get("timeline" if kind == "timeline" else "overlay", {}), f"run.{kind}")
    video = safe_path(folder, variant.get("path"))
    _file_hash(video, variant.get("sha256"))
    return manifest, video


def _overlay_inputs(manifest, base, background, size):
    from ..fx import overlay
    from . import _file_hash
    record = _mapping(manifest["overlay"], "overlay")
    source = _mapping(record["base"], "overlay.base")
    _file_hash(background, source.get("sha256"))
    _file_hash(_path(base, source.get("path"), "overlay.base"), source.get("sha256"))
    require(source.get("kind") == "video" and source.get("size") == size,
            "合成の背景には、選んだタイムラインを原寸で書き出した動画を指定してください。")
    layers = record.get("layers", [])
    require(isinstance(layers, list) and bool(layers), "合成の記録にレイヤーの一覧がありません。")
    for layer in layers:
        _mapping(layer, "overlay.layer")
        _mapping(layer.get("options", {}), "overlay.layer.options")
        path = _path(base, layer.get("path"), "overlay.layer")
        options = {**layer.get("options", {}), "image": layer.get("kind") == "image"}
        current = overlay.select_frames(overlay.describe_layer(path, options),
                                        manifest["interval"]["frames"])
        # Absolute/relative path spelling does not change content identity.
        require({**current, "path": str(path)} == {**layer, "path": str(path)},
                f"合成レイヤーの内容か設定が変わっています（{path}）。")
    audio = record.get("audio")
    if audio:
        _mapping(audio, "overlay.audio")
        _file_hash(_path(base, audio.get("path"), "overlay.audio"), audio.get("sha256"))
    return layers


def _uncovered_lyrics(layers, measured_indices, base, timeline, fps):
    """Reject later pixels/effects that overlap measured lyric alpha.

    Source-alpha timing cannot establish visibility through an overlapping layer.
    Disjoint layers and inactive title cards are supported; partial overlap must
    be baked into and measured as one caption sequence instead.
    """
    import numpy as np

    from ..fx import overlay
    first = min(measured_indices)
    if first == len(layers) - 1:
        return
    size, count = timeline["size"], timeline["interval"]["frames"]
    selected = [dict(layer, path=str(_path(base, layer["path"], "overlay.layer"))) for layer in layers[first:]]
    scale = min(size) / 1080.0

    def coverage(rgba, options):
        if options["style"] is None:
            return 0, size[1], 0, size[0], rgba[..., 3] > 0
        prepared = overlay.prepare_layer(rgba, options, scale)
        if prepared is None:
            return None
        active = prepared.alpha[..., 0] > 0
        for effect in (prepared.backdrop, prepared.shadow, prepared.glow):
            if effect is not None:
                active |= (effect != 0).any(axis=-1)
        return prepared.y0, prepared.y1, prepared.x0, prepared.x1, active

    readers = []
    static_masks = {}
    try:
        for offset, layer in enumerate(selected):
            if layer["kind"] == "image":
                rgba = overlay._rgba(layer["path"], size, layer["options"])
                mask = coverage(rgba, layer["options"])
                static_masks[offset] = mask if mask is not None and mask[-1].any() else None
                readers.append(None)
            else:
                readers.append(overlay._layer_frames(layer, count, size, skip_clear=True))
        for index in range(count):
            occupied = np.zeros((size[1], size[0]), dtype=bool)
            has_occupied = False
            for offset, (layer, reader) in enumerate(zip(selected, readers)):
                measured = first + offset in measured_indices
                # Advance every sequence even if this frame is transparent or has no earlier lyrics.
                rgba = None if reader is None else next(reader)
                if (not has_occupied and not measured) or overlay.opacity_at(layer, index, fps) <= 0:
                    continue
                if reader is None:
                    mask = static_masks[offset]
                elif rgba is not None:
                    mask = coverage(rgba, layer["options"])
                else:
                    continue
                if mask is None:
                    continue
                y0, y1, x0, x1, active = mask
                area = occupied[y0:y1, x0:x1]
                if has_occupied:
                    require(not np.any(area & active),
                            "後から重ねた素材が測定済みの歌詞に重なっています。重なる素材を一つの透過連番に合成して測定し直してください。")
                if measured and active.any():
                    area |= active
                    has_occupied = True
    finally:
        for reader in readers:
            if reader is not None:
                reader.close()


def _lyrics(timeline, overlay_layers, base, config, config_base, project=None, audio=None, audio_start=0.0, overlay_fps=None, *, check_visibility=True, check_confirmation=True):
    """Rebuild the alpha-derived timing and bind those exact frames to the overlay."""
    from ..fx import overlay
    from ..gate import frames_timeline
    from . import _file_hash
    measured = _mapping(timeline.get("measured") or {}, "lyrics.measured")
    require(measured.get("tool") == "mv gate timeline", "歌詞の確認には mv gate timeline で透過連番から測定した記録が必要です。")
    require(not measured.get("unseen_lines"), "測定したコマに表示されていない歌詞の行があります。")
    sources = _mapping(measured.get("sources", {}), "lyrics.sources")
    props_record = _mapping(sources.get("props", {}), "lyrics.props")
    props = _path(base, props_record.get("path"), "lyrics.props")
    _file_hash(props, props_record.get("sha256"))
    if project is not None:
        from .. import validate
        from . import _object
        analysis_path = project / "analysis.json"
        analysis = _object(analysis_path)
        validate.analysis(analysis, project)
        if check_confirmation:
            unresolved = [line.get("id") for line in analysis["lyrics"] if line["start_s"] is None or line["end_s"] is None
                          or line["timing_source"] == "unknown" or line["review_status"] != "confirmed"]
            if not analysis["lyrics"] or unresolved or analysis["issues"]:
                from ..io import input_error
                raise input_error("歌詞のプロジェクトに未確認の行か未解決の項目が残っています。", id="lyrics_confirmation",
                    kind="confirmation", status="unconfirmed", path=analysis_path,
                    evidence={"line_ids": unresolved, "issues": analysis["issues"]})
        sources = _object(props).get("sources", {})
        _file_hash(analysis_path, sources.get("analysis_sha256"))
        require(sources.get("audio_sha256") == analysis["audio"]["sha256"], "描画設定の音源が歌詞プロジェクトの音源と一致しません。")
        digest, sound = sha256(audio), analysis["audio"]
        require((digest == sound["source_sha256"] and audio_start == sound["source_start_s"])
                or (digest == sound["sha256"] and audio_start == 0.0),
                "歌詞プロジェクトと納品動画で、元の音源か切り出しの開始時刻が異なります。")
    sources = _mapping(measured.get("sources", {}), "lyrics.sources")
    hints_record = sources.get("hints")
    if hints_record is not None:
        _mapping(hints_record, "lyrics.hints")
    hints = _path(base, hints_record.get("path"), "lyrics.hints") if hints_record else None
    if hints is not None:
        _file_hash(hints, hints_record.get("sha256"))
    sequence_args, measured_indices = [], set()
    require(isinstance(sources.get("frames", []), list), "lyrics.sources.frames は配列で指定してください。")
    split_on_gaps = measured.get("split_on_gaps", False)
    require(isinstance(split_on_gaps, bool), "lyrics.measured.split_on_gaps には true または false を指定してください。")
    for source in sources.get("frames", []):
        _mapping(source, "lyrics.frame_sequence")
        if split_on_gaps:
            require(len(sources["frames"]) == 1 and source.get("line") is None and hints_record is None,
                    "空白区間で歌詞を分ける場合は、領域の指定を外し、行に紐付けていない連番を一つだけ使ってください。")
        folder = _path(base, source.get("frames"), "lyrics.frames")
        candidates = [layer for layer in overlay_layers if layer.get("kind") == "frames"
                      and _path(base, layer.get("path"), "overlay.layer") == folder]
        require(len(candidates) == 1, f"測定した歌詞の連番が合成レイヤーにないか、複数回使われています（{folder}）。")
        layer = candidates[0]
        measured_indices.add(overlay_layers.index(layer))
        # 色・影・光彩・後光と一定の不透明度は、字の出る時刻と位置を変えない。拡縮・欠けの補いは変えるので測り直しが要る
        options = {**layer.get("options", {}), "first_frame": None, "style": None, "opacity": 1.0, "alpha": "straight"}
        require(options == overlay._record_options(overlay.PLAIN) and layer["options"].get("opacity", 1.0) > 0,
                "歌詞の測定には、拡縮も時刻の変更もしていない、見える透過連番を使ってください。変形は事前に PNG に反映します"
                "（色・影・光彩・後光・一定の不透明度は、そのまま使えます）。")
        require(layer.get("size") == timeline.get("size"), "歌詞レイヤーの寸法が測定したタイムラインと異なります。")
        hashes = [item["sha256"] for item in layer.get("files", [])]
        require(hashes == source.get("sha256") and len(hashes) == source.get("count"),
                "測定した歌詞のコマが合成に使用したコマと一致しません。")
        line = source.get("line")
        sequence_args.append(str(folder) + (f":{line}" if line is not None else ""))
    require(bool(sequence_args), "測定済みの歌詞の連番がありません。mv gate timeline の入力を確認してください。")
    rebuilt, report = frames_timeline.build(sequence_args, props, measured.get("layer"), hints,
                                           measured.get("alpha_threshold"), split_on_gaps=split_on_gaps)
    for current, source in zip(rebuilt["measured"]["sources"]["frames"], sources["frames"]):
        require(current["line"] == source.get("line") and current["sha256"] == source["sha256"],
                "読み直した歌詞のコマが測定時の連番と一致しません。")
    if split_on_gaps:
        shifted = [row["id"] for row in report["lines"] if row["declared"] != row["measured"]]
        require(not shifted, f"空白区間で分けた歌詞のコマが描画設定とずれています（{shifted}）。")
    require(not rebuilt["measured"]["unseen_lines"] and all(row.get("measured") is True for row in rebuilt["lyrics"]),
            "実際に合成したコマに表示されていない歌詞の行があります。")
    for key in ("lyrics", "lyric_fade", "ui_regions"):
        require(timeline.get(key) == rebuilt.get(key), f"歌詞の時刻か表示領域が現在のコマと一致しません。{key} を確認してください。")
    require(rebuilt["size"] == timeline["size"] and rebuilt["fps"] == timeline["fps"]
            and rebuilt["interval"]["start"] == timeline["interval"]["start"]
            and rebuilt["interval"]["frames"] == timeline["interval"]["frames"], "歌詞の連番が対象とする区間が異なります。開始と終了を確認してください。")
    if check_visibility:
        _uncovered_lyrics(overlay_layers, measured_indices, base, timeline, overlay_fps or timeline["fps"])
    if not check_confirmation:
        return [props]
    return [props, *_confirmed_lines(timeline, config, config_base)]


def _confirmed_lines(timeline, config, config_base):
    confirmed_path = _path(config_base, config.get("confirmed"), "gate.confirmed")
    confirmed = read_json(confirmed_path)
    measured_path = _path(config_base, config.get("measured_lines"), "gate.measured_lines")
    measured_lines = read_json(measured_path)
    lines = timeline.get("lyrics", [])
    require(bool(lines) and isinstance(confirmed, list) and bool(confirmed), "確認済みの歌詞の行を指定してください。")
    selected = config.get("lyric_layers") or config.get("lyric_layer", "band")
    selected = [selected] if isinstance(selected, str) else selected
    require({row["layer"] for row in lines if row.get("sung", True)} <= set(selected),
            "表示した歌唱行の一部が gate の検査対象に含まれていません。レイヤーの指定を確認してください。")
    singing = [row for row in lines if row.get("sung", True) and row["layer"] in selected]
    require(isinstance(measured_lines, list) and [row["text"] for row in measured_lines] == [row["text"] for row in singing],
            "gate の歌詞の本文か順序が表示した歌唱行と異なります。")
    # One confirmation for every displayed occurrence, including repeated text.
    wanted = sorted((row["text"], round(float(row["start"]), 6)) for row in lines)
    found = sorted((row["text"], round(float(row["start"]), 6)) for row in confirmed)
    from ..gate import checks
    epsilon = checks.thresholds(config)["confirmed_eps_s"]
    require(len(found) == len(wanted) and all(a[0] == b[0] and abs(a[1] - b[1]) <= epsilon for a, b in zip(found, wanted)),
            "現在の表示時刻に対応する確認済みの歌詞がない行があります。")
    return [confirmed_path, measured_path]


def _face_inputs(config, config_base, layers, record_base, timeline):
    """Bind opt-in face checks to visible boxes and the actual composite."""
    from ..fx import overlay
    from ..gate import overlay_text

    require(config.get("faces") != "auto", "mv gate faces で画面上の顔の範囲を求め、その記録を指定してください。")
    path = _path(config_base, config.get("faces"), "gate.faces（--faces と --overlay-layers を併用）")
    faces = read_json(path)
    require(isinstance(faces, list) and faces, "顔の検査には、画面上の顔の範囲が少なくとも一つ必要です。")
    roles = ["main"]
    bound = {"faces": sha256(path)}
    if config.get("overlay") is not None:
        settings = overlay_text.settings(config["overlay"], "gate.overlay")
        roles = settings["roles"]
        declaration = _path(config_base, settings["layers"], "gate.overlay.layers")
        entries = overlay.load_layers(declaration)
        require(layers and len(entries) == len(layers), "顔の検査には、選んだ合成で実際に使ったレイヤーを指定してください。")
        for (source, options), layer in zip(entries, layers):
            require(source.resolve() == _path(record_base, layer.get("path"), "overlay.layer")
                    and bool(options.get("image")) == (layer["kind"] == "image")
                    and overlay._record_options(options) == layer["options"],
                    "顔の検査では、選んだ合成と同じレイヤー、順序、設定を使ってください。")
        bound["layers"] = sha256(declaration)
        bound["roles"] = roles
        bound["alpha"] = settings["alpha"]
    visible = []
    for face in faces:
        _mapping(face, "face")
        box = face.get("box")
        require(isinstance(box, list) and len(box) == 4
                and all(type(x) in (int, float) and math.isfinite(x) for x in [*box, face.get("start"), face.get("end")])
                and 0 <= box[0] <= box[2] <= 1 and 0 <= box[1] <= box[3] <= 1 and face["start"] < face["end"]
                and face.get("role", "main") in overlay_text.ROLES and isinstance(face.get("estimated", False), bool),
                "顔の範囲、時刻、役割、または推定かどうかの指定が不正です。")
        if box[0] < box[2] and box[1] < box[3]:
            visible.append(face)
    interval = timeline["interval"]
    require(overlay_text.frame_boxes(visible, interval["start"], interval["frames"], timeline["fps"], roles),
            "この区間には、選んだ役割に該当する顔の範囲がありません。役割と検査区間を確認してください。")
    return bound


def match_gate_timeline(record, gate_timeline, config, config_base):
    """gate の timeline と拍が、この描画の記録と同じか（歌詞の欄は別に照合する）。"""
    from . import _object
    for key, value in record.items():
        if key not in {"lyrics", "lyric_fade", "ui_regions"}:
            require(gate_timeline.get(key) == value, f"gate のタイムラインが選んだ fx の実行記録と異なります。{key} を確認してください。")
    if config.get("beats"):
        grid = _object(_path(config_base, config["beats"], "gate.beats"))
        require(record["beats"] is not None and
                {"beats": grid.get("beats", grid.get("beats_s", [])), "downbeats": grid.get("downbeats", [])} == record["beats"],
                "gate の拍データが現在のタイムラインと異なります。")


def _inspect_fx_rendered(target, timeline, data, size, fps, interval, background_record, current_shots, evidence, base, record_base, run_dir, audio, plan, rows, media):
    from .. import fx
    from ..deliver import SCHEMA as DELIVER_SCHEMA
    from . import _file_hash, _object, _set
    from . import binding as binding
    run = Path(run_dir).resolve() if run_dir is not None else _path(base, evidence.get("timeline_run"), "timeline_run")
    manifest, background = _run(run, "timeline", size, interval)
    _file_hash(run / "fx_timeline.json", timeline.sha256)
    require(manifest.get("timeline", {}).get("sha256") == timeline.sha256, "選んだ描画は別のタイムライン設定を使っています。")
    require(_object(run / "timeline.json") == background_record, "実行記録のタイムラインが現在の設定と異なります。")
    if manifest.get("shots") != current_shots:
        _set(rows, "assets", "fail", "現在のショット・画像・マスク・動画・連番とrunのsha256が違います", [run / "manifest.json"])
        return None
    if hooks := manifest.get("hooks"):
        _mapping(hooks, "run.hooks")
        _file_hash(_path(record_base, hooks.get("path"), "hooks"), hooks.get("sha256"))
    try:
        found = binding.measured(manifest.get("features"), timeline) if timeline.features is not None else []
        if binding.uses_lut(data["look"], *(shot.get("look") for shot in data["shots"])):
            found += binding.referenced(manifest["timeline"], manifest.get("engine"), fx, timeline)
        found += binding.mixed(manifest.get("mix"), timeline) if data.get("mix") else []
    except PipelineError as error:
        _set(rows, "assets", "fail", str(error), [run / "manifest.json"])
        return None
    _set(rows, "assets", "pass", "現在のショットと全参照素材をrunのsha256へ照合", [target, run / "manifest.json"])
    binding.report_unbound(rows, media, found)
    media["assets"] = {item["sha256"] for item in current_shots if "video" in item}
    for item in current_shots:
        media["assets"].update(item.get("assets", {}).values())
        media["assets"].update(_layer_hashes(item.get("overlays", [])))
    media["spec_sha256"] = timeline.sha256
    layers, last_video, overlay_fps = [], background, fps
    if evidence.get("overlay_run"):
        overlay_run = _path(base, evidence["overlay_run"], "overlay_run")
        overlay_manifest, last_video = _run(overlay_run, "overlay", size, {**interval, "duration": interval["frames"] / fps})
        overlay_fps = overlay_manifest["interval"]["fps"]
        layers = _overlay_inputs(overlay_manifest, record_base, background, size)
        media["assets"].update(_layer_hashes(layers))
    elif plan["lyrics"]:
        _set(rows, "render", "pending", "歌詞ありの制作には overlay_run が必要です")
        return None
    if not evidence.get("deliver"):
        _set(rows, "render", "pending", "deliver join の記録が必要です")
        return None
    deliver_path = _path(base, evidence["deliver"], "deliver")
    delivered = _object(deliver_path)
    require(delivered.get("schema_version") == DELIVER_SCHEMA and delivered.get("technical_pass") is True,
            "納品動画の技術検査を通過していません。")
    require(delivered.get("frames") == interval["frames"] and math.isclose(delivered.get("fps", 0), fps, rel_tol=2e-3),
            "納品動画のコマ数か fps がタイムラインと異なります。")
    segments = delivered.get("segments", [])
    require(isinstance(segments, list) and len(segments) == 1, "納品用の結合には、選んだタイムラインまたは合成結果の全尺の動画を指定してください。")
    _mapping(segments[0], "deliver.segment")
    _file_hash(last_video, segments[0].get("sha256"))
    _file_hash(_path(record_base, segments[0].get("path"), "deliver.segment"), segments[0].get("sha256"))
    sound = _mapping(delivered.get("audio") or {}, "deliver.audio")
    _file_hash(audio, sound.get("sha256"))
    _file_hash(_path(record_base, sound.get("path"), "deliver.audio"), sound.get("sha256"))
    start = evidence.get("audio_start_s", 0.0)
    require(sound.get("start_s") == start, "納品動画で音声が始まる時刻が指定と異なります。")
    if data.get("audio"):
        _file_hash(timeline.resolve(data["audio"]["path"]), sound.get("sha256"))
        require(data["audio"]["offset_s"] == start, "タイムラインと納品動画で音声の開始時刻が異なります。")
    if data.get("mix") and (manifest.get("mix") or {}).get("sha256"):
        require(sound.get("sha256") == manifest["mix"]["sha256"] and start == 0.0,
                "納品動画の音が、タイムラインの mix から作った音ではありません。描画の結果にある mix.wav を、0 秒から付けてください。")
    master_record = _mapping(delivered.get("master", {}), "deliver.master")
    master = _path(record_base, master_record.get("path"), "deliver.master")
    _file_hash(master, master_record.get("sha256"))
    _set(rows, "render", "pass", "全尺・原寸の背景→合成→音付け→元データをsha256で照合", [run / "manifest.json", deliver_path, master])
    media["final_video"] = master
    return master, layers, overlay_fps


def _inspect_fx_verified(gate_config, config_value, base, master, background_record, evidence, evidence_path, layers, record_base, plan, audio, overlay_fps, out, rows):
    from ..gate import checks, tail
    from . import _attempt, _file_hash, _object, _set
    config_path = Path(gate_config).resolve() if gate_config is not None else _path(base, config_value, "gate_config")
    config = _object(config_path)
    config_base = config_path.parent
    require(_path(config_base, config.get("video"), "gate.video") == master,
            "gate の検査対象に、選んだ納品用の最終動画を指定してください。")
    if config.get("master"):
        require(_path(config_base, config["master"], "gate.master") == master, "gate で検査した最終動画は別の実行結果です。")
    gate_timeline_path = _path(config_base, config.get("timeline"), "gate.timeline")
    gate_timeline = _object(gate_timeline_path)
    if "face_inputs" in evidence:
        require(_face_inputs(config, config_base, layers, record_base, gate_timeline) == evidence["face_inputs"],
                "準備後に顔の範囲か合成の設定が変わっています。現在の入力から設定を準備し直してください。")
    match_gate_timeline(background_record, gate_timeline, config, config_base)
    if plan["lyrics"]:
        project = _path(base, evidence["lyrics_project"], "lyrics_project") if evidence.get("lyrics_project") else None
        lyric_evidence = _attempt(rows, "lyrics", lambda: _lyrics(gate_timeline, layers, record_base, config, config_base,
                                                                 project, audio, evidence.get("audio_start_s", 0.0), overlay_fps))
        if lyric_evidence is not None:
            decorated = any(layer["options"].get("style") or layer["options"].get("opacity", 1.0) != 1.0 for layer in layers)
            _set(rows, "lyrics", "pass", "確認済み全行を、重ねた連番の実表示時刻と照合。歌唱の推定は実測に格上げしません"
                 + ("。字の枠は飾りを付ける前の連番の実測で、影や光彩の広がりは含みません" if decorated else ""), lyric_evidence)
    else:
        require(not gate_timeline.get("lyrics"), "--no-lyrics を指定した計画に歌詞があります。指定と実際の表示内容を確認してください。")
        _set(rows, "lyrics", "pass", "歌詞なしを明示", [evidence_path])
    require("tail" in config and config["tail"] is not None, "同じ最終動画を検査するため、gate の設定に終端検査 tail を追加してください。")

    def run_gate(folder):
        report, folder = checks.run(config_path, folder)
        tail_report = _object(folder / tail.REPORT_NAME)
        _file_hash(master, tail_report.get("video", {}).get("sha256"))
        return report

    if out is None:
        with tempfile.TemporaryDirectory(prefix="orpheus-workflow-fx-") as temporary:
            report = run_gate(Path(temporary))
    else:
        report = run_gate(Path(out) / "gate_report")
    beat = {row["check"]: row for row in report["checks"]}["拍"]
    _set(rows, "beats", "pass" if beat["status"] == "pass" else "fail" if beat["status"] == "fail" else "pending",
         beat["summary"], [config_path, gate_timeline_path])
    rows["beats"]["gate_status"] = beat["status"]
    _set(rows, "verification", "fail" if report["overall"] == "fail" else "pass",
         f"同じ元データでgateとtailを再実行: {report['overall']}。要確認・未検査はgate報告に保持", [config_path, master])
    rows["verification"]["gate_status"] = report["overall"]
    return report


def inspect(target, plan, rows, evidence_path, run_dir, gate_config, out, media):
    from ..fx import sequence_render, sequence_spec
    from ..fx import timeline as timing
    from . import _attempt, _object, _set

    if not target.exists():
        return None

    def direction():
        timeline = sequence_spec.load_timeline(target)
        sequence_render.plan_text(target)
        _set(rows, "direction", "pass", "現在のtimelineからショット・つなぎ・秒の表を再計算", [target])
        return timeline

    timeline = _attempt(rows, "direction", direction)
    if timeline is None:
        return None
    evidence_path = Path(evidence_path).resolve()
    if not evidence_path.is_file():
        _set(rows, "inputs", "pending", f"fx-evidence.json が必要です: {evidence_path}")
        return None
    base = evidence_path.parent

    def inputs():
        evidence = _object(evidence_path)
        require(evidence.get("schema_version") == SCHEMA, f"工程記録の schema_version は {SCHEMA} にしてください。")
        if plan.get("lyrics") is None:
            _set(rows, "inputs", "pending", "歌詞の有無を --lyrics / --no-lyrics で明示してください", [evidence_path])
            return None
        audio = _path(base, evidence.get("audio"), "audio")
        require(audio.is_file() and audio.stat().st_size > 0, f"音源が見つからないか、ファイルが空です（{audio}）。")
        sha256(audio)  # Also proves the current file is readable.
        _set(rows, "inputs", "pass", "音源・timeline・歌詞の有無が明示されています", [target, audio, evidence_path])
        return evidence, audio

    loaded = _attempt(rows, "inputs", inputs)
    if loaded is None:
        return None
    evidence, audio = loaded
    record_base = _path(base, evidence["record_base"], "record_base") if evidence.get("record_base") else Path.cwd()
    data = timeline.data
    size = [data["output"]["width"], data["output"]["height"]]
    fps, duration = data["output"]["fps"], data["duration_s"]
    interval = {"start": 0.0, "duration": duration, "fps": fps, "frames": timing.frame_count(duration, fps)}
    background_record = sequence_render.timeline_record(timeline, size)
    current_shots = _attempt(rows, "assets", lambda: sequence_render._shot_records(timeline))
    if current_shots is None:
        return None
    if not evidence.get("timeline_run") and run_dir is None:
        _set(rows, "render", "pending", "timeline_run の成功記録が必要です")
        return None
    result = _attempt(rows, "render", lambda: _inspect_fx_rendered(
        target, timeline, data, size, fps, interval, background_record, current_shots, evidence, base, record_base, run_dir, audio, plan, rows, media
    ))
    if result is None:
        return None
    master, layers, overlay_fps = result
    config_value = gate_config if gate_config is not None else evidence.get("gate_config")
    if config_value is None:
        _set(rows, "verification", "pending", "同じ元データを見た gate_config が必要です")
        return None
    return _attempt(rows, "verification", lambda: _inspect_fx_verified(
        gate_config, config_value, base, master, background_record, evidence, evidence_path, layers, record_base, plan, audio, overlay_fps, out, rows
    ))
