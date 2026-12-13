"""Evidence checks for the fx timeline -> overlay -> deliver production route.

Runs and current inputs are joined by SHA-256, never by filenames alone. Gate
checks are rerun on the selected master; unmeasured singing remains unmeasured.
This is a completion check, not approval of the work or its artistic quality.
"""
import math
import tempfile
from pathlib import Path

from .io import read_json, safe_path, sha256
from .validate import require

SCHEMA = "orpheus-fx-evidence/0.1"


def _mapping(value, label):
    require(isinstance(value, dict), f"{label} must be a JSON object")
    return value


def _layer_hashes(layers):
    return {digest for layer in layers
            for digest in ([layer["sha256"]] if "sha256" in layer else [item["sha256"] for item in layer.get("files", [])])}


def _path(base, value, label):
    require(isinstance(value, str) and bool(value.strip()), f"Missing evidence path: {label}")
    return (base / value).resolve()


def _run(folder, kind, size, interval):
    from .workflow import _file_hash, _object
    manifest = _object(folder / "manifest.json")
    require(manifest.get("schema_version") == "fx-run/0.1" and manifest.get("kind") == kind,
            f"Not a {kind} run: {folder}")
    require(manifest.get("status") == "succeeded" and manifest.get("technical_pass") is True,
            f"The {kind} run did not pass technical verification")
    actual = _mapping(manifest.get("interval", {}), "run.interval")
    if kind == "overlay":
        # overlay reads FFmpeg's human-readable (rounded) FPS from the base.
        # Keep the exact frame span while using the producer's probe tolerance.
        same = (actual.get("start") == interval["start"] and actual.get("frames") == interval["frames"]
                and math.isclose(actual.get("fps", 0), interval["fps"], rel_tol=2e-3)
                and math.isclose(actual.get("duration", 0), interval["frames"] / actual["fps"], abs_tol=1e-9))
    else:
        same = actual == interval
    require(same, f"The {kind} run is partial or has different timing")
    output = _mapping(manifest.get("output", {}), "run.output")
    require(output.get("scale") == 1.0 and output.get("size") == size,
            f"A scaled {kind} preview cannot complete the workflow")
    variants = _mapping(manifest.get("variants", {}), "run.variants")
    variant = _mapping(variants.get(kind, {}), f"run.variants.{kind}")
    require(variant.get("technical_pass") is True and variant.get("frames") == interval["frames"],
            f"The {kind} output did not pass full-length verification")
    _mapping(manifest.get("timeline" if kind == "timeline" else "overlay", {}), f"run.{kind}")
    video = safe_path(folder, variant.get("path"))
    _file_hash(video, variant.get("sha256"))
    return manifest, video


def _overlay_inputs(manifest, base, background, size):
    from .fx import overlay
    from .workflow import _file_hash
    record = _mapping(manifest["overlay"], "overlay")
    source = _mapping(record["base"], "overlay.base")
    _file_hash(background, source.get("sha256"))
    _file_hash(_path(base, source.get("path"), "overlay.base"), source.get("sha256"))
    require(source.get("kind") == "video" and source.get("size") == size,
            "Overlay base is not the selected full-size timeline video")
    layers = record.get("layers", [])
    require(isinstance(layers, list) and bool(layers), "Overlay has no layer list")
    for layer in layers:
        _mapping(layer, "overlay.layer")
        _mapping(layer.get("options", {}), "overlay.layer.options")
        path = _path(base, layer.get("path"), "overlay.layer")
        options = {**layer.get("options", {}), "image": layer.get("kind") == "image"}
        current = overlay.select_frames(overlay.describe_layer(path, options),
                                        manifest["interval"]["frames"])
        # Absolute/relative path spelling does not change content identity.
        require({**current, "path": str(path)} == {**layer, "path": str(path)},
                f"Overlay layer content or settings changed: {path}")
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

    from .fx import overlay
    first = min(measured_indices)
    if first == len(layers) - 1:
        return
    size, count = timeline["size"], timeline["interval"]["frames"]
    selected = [{**layer, "path": str(_path(base, layer["path"], "overlay.layer"))} for layer in layers[first:]]
    scale = min(size) / 1080.0
    readers = []
    static_masks = [None] * len(selected)
    for offset, layer in enumerate(selected):
        if layer["kind"] == "image":
            rgba = overlay._rgba(layer["path"], size, layer["options"])
            if layer["options"]["style"] is None:
                mask = rgba[..., 3] > 0
                static_masks[offset] = (0, size[1], 0, size[0], mask) if mask.any() else False
            else:
                prepared = overlay.prepare_layer(rgba, layer["options"], scale)
                if prepared is None:
                    static_masks[offset] = False
                else:
                    active = prepared.alpha[..., 0] > 0
                    for effect in (prepared.backdrop, prepared.shadow, prepared.glow):
                        if effect is not None:
                            active |= (effect != 0).any(axis=-1)
                    static_masks[offset] = (prepared.y0, prepared.y1, prepared.x0, prepared.x1, active)
            readers.append(None)
        else:
            readers.append(overlay._layer_frames(layer, count, size))
    try:
        for index in range(count):
            occupied = np.zeros((size[1], size[0]), dtype=bool)
            has_occupied = False
            for offset, (layer, reader) in enumerate(zip(selected, readers)):
                rgba = None if reader is None else next(reader)
                if (reader is not None and rgba is None) or overlay.opacity_at(layer, index, fps) <= 0:
                    continue
                if has_occupied:
                    if reader is None:
                        cached = static_masks[offset]
                        if cached is False:
                            overlaps = False
                        else:
                            y0, y1, x0, x1, active = cached
                            overlaps = bool(np.any(occupied[y0:y1, x0:x1] & active))
                    elif layer["options"]["style"] is None:
                        overlaps = bool(np.any(occupied & (rgba[..., 3] > 0)))
                    else:
                        prepared = overlay.prepare_layer(rgba, layer["options"], scale)
                        overlaps = False
                        if prepared is not None:
                            active = prepared.alpha[..., 0] > 0
                            for effect in (prepared.backdrop, prepared.shadow, prepared.glow):
                                if effect is not None:
                                    active |= (effect != 0).any(axis=-1)
                            overlaps = bool(np.any(occupied[prepared.y0:prepared.y1, prepared.x0:prepared.x1] & active))
                    require(not overlaps, "A later overlay layer overlaps measured lyrics; bake overlapping layers into one measured sequence")
                if first + offset in measured_indices:
                    if reader is None:
                        cached = static_masks[offset]
                        if cached is not False:
                            y0, y1, x0, x1, active = cached
                            occupied[y0:y1, x0:x1] |= active
                            has_occupied = True
                    else:
                        m = rgba[..., 3] > 0
                        if m.any():
                            occupied |= m
                            has_occupied = True
    finally:
        for reader in readers:
            if reader is not None:
                reader.close()


def _lyrics(timeline, overlay_layers, base, config, config_base, project=None, audio=None, audio_start=0.0, overlay_fps=None, *, check_visibility=True, check_confirmation=True):
    """Rebuild the alpha-derived timing and bind those exact frames to the overlay."""
    from .fx import overlay
    from .gate import frames_timeline
    from .workflow import _file_hash
    measured = _mapping(timeline.get("measured") or {}, "lyrics.measured")
    require(measured.get("tool") == "mv gate timeline", "Lyrics need mv gate timeline's measured alpha evidence")
    require(not measured.get("unseen_lines"), "Some lyric lines were not visible in the measured frames")
    sources = _mapping(measured.get("sources", {}), "lyrics.sources")
    props_record = _mapping(sources.get("props", {}), "lyrics.props")
    props = _path(base, props_record.get("path"), "lyrics.props")
    _file_hash(props, props_record.get("sha256"))
    if project is not None:
        from . import validate
        from .workflow import _object
        analysis_path = project / "analysis.json"
        analysis = _object(analysis_path)
        validate.analysis(analysis, project)
        if check_confirmation:
            unresolved = [line.get("id") for line in analysis["lyrics"] if line["start_s"] is None or line["end_s"] is None
                          or line["timing_source"] == "unknown" or line["review_status"] != "confirmed"]
            if not analysis["lyrics"] or unresolved or analysis["issues"]:
                from .io import input_error
                raise input_error("The lyric project still has unconfirmed lines or unresolved issues", id="lyrics_confirmation",
                    kind="confirmation", status="unconfirmed", path=analysis_path,
                    evidence={"line_ids": unresolved, "issues": analysis["issues"]})
        sources = _object(props).get("sources", {})
        _file_hash(analysis_path, sources.get("analysis_sha256"))
        require(sources.get("audio_sha256") == analysis["audio"]["sha256"], "Props use a different lyric-project audio")
        digest, sound = sha256(audio), analysis["audio"]
        require((digest == sound["source_sha256"] and audio_start == sound["source_start_s"])
                or (digest == sound["sha256"] and audio_start == 0.0),
                "Lyric project and delivered audio use a different source or origin")
    sources = _mapping(measured.get("sources", {}), "lyrics.sources")
    hints_record = sources.get("hints")
    if hints_record is not None:
        _mapping(hints_record, "lyrics.hints")
    hints = _path(base, hints_record.get("path"), "lyrics.hints") if hints_record else None
    if hints is not None:
        _file_hash(hints, hints_record.get("sha256"))
    sequence_args, measured_indices = [], set()
    require(isinstance(sources.get("frames", []), list), "lyrics.sources.frames must be a list")
    split_on_gaps = measured.get("split_on_gaps", False)
    require(isinstance(split_on_gaps, bool), "lyrics.measured.split_on_gaps must be a boolean")
    for source in sources.get("frames", []):
        _mapping(source, "lyrics.frame_sequence")
        if split_on_gaps:
            require(len(sources["frames"]) == 1 and source.get("line") is None and hints_record is None,
                    "Gap-separated lyrics require one unbound sequence and no region hints")
        folder = _path(base, source.get("frames"), "lyrics.frames")
        candidates = [layer for layer in overlay_layers if layer.get("kind") == "frames"
                      and _path(base, layer.get("path"), "overlay.layer") == folder]
        require(len(candidates) == 1, f"Measured lyric sequence is not uniquely present in the overlay: {folder}")
        layer = candidates[0]
        measured_indices.add(overlay_layers.index(layer))
        options = {**layer.get("options", {}), "first_frame": None}
        require(options == overlay._record_options(overlay.PLAIN),
                "Lyric timing currently requires full-size, unshifted, plain alpha layers; bake transforms into the PNGs")
        require(layer.get("size") == timeline.get("size"), "Lyric layer size differs from the measured timeline")
        hashes = [item["sha256"] for item in layer.get("files", [])]
        require(hashes == source.get("sha256") and len(hashes) == source.get("count"),
                "Measured lyric frames differ from the overlay's frames")
        line = source.get("line")
        sequence_args.append(str(folder) + (f":{line}" if line is not None else ""))
    require(bool(sequence_args), "No measured lyric sequences")
    rebuilt, report = frames_timeline.build(sequence_args, props, measured.get("layer"), hints,
                                           measured.get("alpha_threshold"), split_on_gaps=split_on_gaps)
    for current, source in zip(rebuilt["measured"]["sources"]["frames"], sources["frames"]):
        require(current["line"] == source.get("line") and current["sha256"] == source["sha256"],
                "Replayed lyric frames differ from the measured source")
    if split_on_gaps:
        shifted = [row["id"] for row in report["lines"] if row["declared"] != row["measured"]]
        require(not shifted, f"Gap-separated lyric frames differ from props: {shifted}")
    require(not rebuilt["measured"]["unseen_lines"] and all(row.get("measured") is True for row in rebuilt["lyrics"]),
            "Some lyric lines are not visible in the actual overlay frames")
    for key in ("lyrics", "lyric_fade", "ui_regions"):
        require(timeline.get(key) == rebuilt.get(key), f"Lyric timing/geometry no longer matches its frames: {key}")
    require(rebuilt["size"] == timeline["size"] and rebuilt["fps"] == timeline["fps"]
            and rebuilt["interval"]["start"] == timeline["interval"]["start"]
            and rebuilt["interval"]["frames"] == timeline["interval"]["frames"], "Lyric frames cover a different interval")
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
    require(bool(lines) and isinstance(confirmed, list) and bool(confirmed), "Confirmed lyric lines are required")
    selected = config.get("lyric_layers") or config.get("lyric_layer", "band")
    selected = [selected] if isinstance(selected, str) else selected
    require({row["layer"] for row in lines if row.get("sung", True)} <= set(selected),
            "Gate lyric layers do not cover every displayed sung line")
    singing = [row for row in lines if row.get("sung", True) and row["layer"] in selected]
    require(isinstance(measured_lines, list) and [row["text"] for row in measured_lines] == [row["text"] for row in singing],
            "gate lines text/order differs from the displayed sung lyrics")
    # One confirmation for every displayed occurrence, including repeated text.
    wanted = sorted((row["text"], round(float(row["start"]), 6)) for row in lines)
    found = sorted((row["text"], round(float(row["start"]), 6)) for row in confirmed)
    from .gate import checks
    epsilon = {**checks.THRESHOLDS, **config.get("thresholds", {})}["confirmed_eps_s"]
    require(len(found) == len(wanted) and all(a[0] == b[0] and abs(a[1] - b[1]) <= epsilon for a, b in zip(found, wanted)),
            "Confirmed lyric lines do not cover every displayed line at its current time")
    return [confirmed_path, measured_path]


def _face_inputs(config, config_base, layers, record_base, timeline):
    """Bind opt-in face checks to visible boxes and the actual composite."""
    from .fx import overlay
    from .gate import overlay_text

    require(config.get("faces") != "auto", "Supply projected boxes from mv gate faces")
    path = _path(config_base, config.get("faces"), "gate.faces (use --faces with --overlay-layers)")
    faces = read_json(path)
    require(isinstance(faces, list) and faces, "Face checks need a nonempty list of projected boxes")
    roles = ["main"]
    bound = {"faces": sha256(path)}
    if config.get("overlay") is not None:
        settings = overlay_text.settings(config["overlay"], "gate.overlay")
        roles = settings["roles"]
        declaration = _path(config_base, settings["layers"], "gate.overlay.layers")
        entries = overlay.load_layers(declaration)
        require(layers and len(entries) == len(layers), "Face check needs the layers of the selected overlay run")
        for (source, options), layer in zip(entries, layers):
            require(source.resolve() == _path(record_base, layer.get("path"), "overlay.layer")
                    and bool(options.get("image")) == (layer["kind"] == "image")
                    and overlay._record_options(options) == layer["options"],
                    "Face check must use the same layers, order and settings as the selected overlay run")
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
                "Invalid projected face box, time, role or estimated flag")
        if box[0] < box[2] and box[1] < box[3]:
            visible.append(face)
    interval = timeline["interval"]
    require(overlay_text.frame_boxes(visible, interval["start"], interval["frames"], timeline["fps"], roles),
            "No visible face boxes for the selected roles in this interval")
    return bound


def inspect(target, plan, rows, evidence_path, run_dir, gate_config, out, media):
    from .fx import sequence_render, sequence_spec
    from .fx import timeline as timing
    from .workflow import _attempt, _file_hash, _object, _set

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
        require(evidence.get("schema_version") == SCHEMA, f"Expected {SCHEMA}")
        if plan.get("lyrics") is None:
            _set(rows, "inputs", "pending", "歌詞の有無を --lyrics / --no-lyrics で明示してください", [evidence_path])
            return None
        audio = _path(base, evidence.get("audio"), "audio")
        require(audio.is_file() and audio.stat().st_size > 0, f"Missing or empty audio: {audio}")
        sha256(audio)  # Also proves the current file is readable.
        _set(rows, "inputs", "pass", "音源・timeline・歌詞の有無が明示されています", [target, audio, evidence_path])
        return evidence, audio
    loaded = _attempt(rows, "inputs", inputs)
    if loaded is None:
        return None
    evidence, audio = loaded
    # Older render/measurement records preserve the invoking process's relative
    # paths. Evidence's own references are relative to its file, not that process.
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

    def rendered():
        from .deliver import SCHEMA as DELIVER_SCHEMA
        run = Path(run_dir).resolve() if run_dir is not None else _path(base, evidence.get("timeline_run"), "timeline_run")
        manifest, background = _run(run, "timeline", size, interval)
        _file_hash(run / "fx_timeline.json", timeline.sha256)
        require(manifest.get("timeline", {}).get("sha256") == timeline.sha256, "The run uses a different timeline spec")
        require(_object(run / "timeline.json") == background_record, "The run timeline record differs from its current spec")
        if manifest.get("shots") != current_shots:
            _set(rows, "assets", "fail", "現在のショット・画像・マスク・動画・連番とrunのsha256が違います", [run / "manifest.json"])
            return None
        hooks = manifest.get("hooks")
        if hooks:
            _mapping(hooks, "run.hooks")
            _file_hash(_path(record_base, hooks.get("path"), "hooks"), hooks.get("sha256"))
        _set(rows, "assets", "pass", "現在のショットと全参照素材をrunのsha256へ照合", [target, run / "manifest.json"])
        media["assets"] = {item["sha256"] for item in current_shots if "video" in item}
        for item in current_shots:
            media["assets"].update(item.get("assets", {}).values())
            media["assets"].update(_layer_hashes(item.get("overlays", [])))
        media["spec_sha256"] = timeline.sha256
        layers, last_video, overlay_fps = [], background, fps
        if evidence.get("overlay_run"):
            overlay_run = _path(base, evidence["overlay_run"], "overlay_run")
            overlay_interval = {**interval, "duration": interval["frames"] / fps}
            overlay_manifest, last_video = _run(overlay_run, "overlay", size, overlay_interval)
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
                "Deliver technical verification has not passed")
        require(delivered.get("frames") == interval["frames"] and math.isclose(delivered.get("fps", 0), fps, rel_tol=2e-3),
                "Deliver has a different frame count or fps")
        segments = delivered.get("segments", [])
        require(isinstance(segments, list) and len(segments) == 1, "Deliver must join the selected complete timeline/overlay video")
        _mapping(segments[0], "deliver.segment")
        _file_hash(last_video, segments[0].get("sha256"))
        _file_hash(_path(record_base, segments[0].get("path"), "deliver.segment"), segments[0].get("sha256"))
        sound = _mapping(delivered.get("audio") or {}, "deliver.audio")
        _file_hash(audio, sound.get("sha256"))
        _file_hash(_path(record_base, sound.get("path"), "deliver.audio"), sound.get("sha256"))
        start = evidence.get("audio_start_s", 0.0)
        require(sound.get("start_s") == start, "Deliver audio origin differs from the declared origin")
        if data.get("audio"):
            _file_hash(timeline.resolve(data["audio"]["path"]), sound.get("sha256"))
            require(data["audio"]["offset_s"] == start, "Timeline and deliver use different audio origins")
        master_record = _mapping(delivered.get("master", {}), "deliver.master")
        master = _path(record_base, master_record.get("path"), "deliver.master")
        _file_hash(master, master_record.get("sha256"))
        _set(rows, "render", "pass", "全尺・原寸の背景→合成→音付け→元データをsha256で照合", [run / "manifest.json", deliver_path, master])
        media["final_video"] = master
        return master, layers, overlay_fps
    result = _attempt(rows, "render", rendered)
    if result is None:
        return None
    master, layers, overlay_fps = result
    config_value = gate_config if gate_config is not None else evidence.get("gate_config")
    if config_value is None:
        _set(rows, "verification", "pending", "同じ元データを見た gate_config が必要です")
        return None

    def verified():
        from .gate import checks, tail
        config_path = Path(gate_config).resolve() if gate_config is not None else _path(base, config_value, "gate_config")
        config = _object(config_path)
        config_base = config_path.parent
        require(_path(config_base, config.get("video"), "gate.video") == master,
                "Gate must inspect the selected deliver master")
        if config.get("master"):
            require(_path(config_base, config["master"], "gate.master") == master, "Gate master belongs to a different run")
        gate_timeline_path = _path(config_base, config.get("timeline"), "gate.timeline")
        gate_timeline = _object(gate_timeline_path)
        if "face_inputs" in evidence:
            require(_face_inputs(config, config_base, layers, record_base, gate_timeline) == evidence["face_inputs"],
                    "Face boxes or overlay declaration changed after preparation")
        for key, value in background_record.items():
            if key not in {"lyrics", "lyric_fade", "ui_regions"}:
                require(gate_timeline.get(key) == value, f"Gate timeline differs from the selected fx run: {key}")
        if config.get("beats"):
            grid = _object(_path(config_base, config["beats"], "gate.beats"))
            require(background_record["beats"] is not None and
                    {"beats": grid.get("beats", grid.get("beats_s", [])), "downbeats": grid.get("downbeats", [])} == background_record["beats"],
                    "Gate beats differ from the current timeline")
        if plan["lyrics"]:
            project = _path(base, evidence["lyrics_project"], "lyrics_project") if evidence.get("lyrics_project") else None
            lyric_evidence = _attempt(rows, "lyrics", lambda: _lyrics(gate_timeline, layers, record_base, config, config_base,
                                                                     project, audio, evidence.get("audio_start_s", 0.0), overlay_fps))
            if lyric_evidence is not None:
                _set(rows, "lyrics", "pass", "確認済み全行を、重ねた連番の実表示時刻と照合。歌唱の推定は実測に格上げしません", lyric_evidence)
        else:
            require(not gate_timeline.get("lyrics"), "Lyrics are present despite --no-lyrics")
            _set(rows, "lyrics", "pass", "歌詞なしを明示", [evidence_path])
        require("tail" in config and config["tail"] is not None, "Gate config must include tail to inspect the same master")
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
        lookup = {row["check"]: row for row in report["checks"]}
        beat = lookup["拍"]
        _set(rows, "beats", "pass" if beat["status"] == "pass" else "fail" if beat["status"] == "fail" else "pending",
             beat["summary"], [config_path, gate_timeline_path])
        rows["beats"]["gate_status"] = beat["status"]
        _set(rows, "verification", "fail" if report["overall"] == "fail" else "pass",
             f"同じ元データでgateとtailを再実行: {report['overall']}。要確認・未検査はgate報告に保持", [config_path, master])
        return report
    return _attempt(rows, "verification", verified)
