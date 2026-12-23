"""Compile verified shots without moving cuts, modifying the board, or rendering."""

import math
import shutil

from PIL import Image

from ..fx import draft_input
from ..fx.coordinates import ratio
from ..fx.sequence_spec import load_timeline
from ..io import PipelineError, atomic_json, sha256
from ..validate import require
from . import clips, delivery, score, staging
from .common import digest, indexed, integer, load, new_directory
from .world import blob_path


def _keys(source, size, move, length, fps):
    """Represent the same linear camera path as fx draft, in fx-shot source coordinates."""
    sw, sh = source
    width, height = size
    keys = []
    require(length > 1 or move == "hold", "1コマのカットでは hold を指定してください")
    for p in (0,) if move == "hold" else (0, 1):
        scale, tx, ty = draft_input.camera_matrix(source, size, move, p)
        center = [ratio(((width - 1) / 2 - tx) / scale, sw), ratio(((height - 1) / 2 - ty) / scale, sh)]
        keys.append({"t": p * (length - 1) / fps, "center": center, "zoom": scale / max(width / sw, height / sh)})
    return keys


def _cover_keys(keys, source, size, move):
    """光や層のある画は、出力の縦横比で中央を切った範囲の中で同じ向きに動かす。"""
    if not move.startswith("pan_"):
        return keys
    sw, sh = source
    axis = 0 if move in ("pan_left", "pan_right") else 1
    scale = max(size[0] / sw, size[1] / sh)
    crop = size[axis] / scale / source[axis]
    zoom = 1 / (1 - draft_input.PAN_TRAVEL)
    result = []
    for key in keys:
        center = [0.5, 0.5]
        # Keep the path inside the crop. The travel is the same fraction of the visible width or height.
        center[axis] = 0.5 + math.copysign(crop * draft_input.PAN_TRAVEL / 2, key["center"][axis] - 0.5)
        result.append({**key, "center": center, "zoom": max(key["zoom"], zoom)})
    return result


def _direct(board, assets, fades):
    """ショットごとに、演出名の中身を画・カメラ・つなぎへ分ける。適用しない分は理由を残す。"""
    brief, fps = board["brief"], board["music"]["fps"]
    panels = {p["id"]: p for p in brief["panels"]}
    kinds = {r["id"]: r["kind"] for r in brief.get("ranges", [])}
    stages, transitions, tails, rows = {}, {}, {}, []
    previous: dict | None = None
    for shot in board["shots"]:
        key, held = shot["id"], {kinds[r] for r in shot["ranges"]}
        clip = assets[shot["asset"]]["kind"] == "clip"
        stage = staging.effective(brief, panels[shot["panel"]], shot["asset"])
        effect = brief.get("effects", {}).get(shot["fx"], {})
        skipped = {}
        if clip:
            # fx-timeline/0.2 draws a video shot with a camera only.
            skipped.update({f"stage.{k}": "video" for k in stage if stage[k]})
            skipped.update({k: "video" for k in ("lights", "effects", "look") if k in effect})
            stage = {}
        if not clip and "mouth" in brief.get("geometry", {}).get(shot["asset"], {}):
            # 口の座標（mouth-track.json）はカットのカメラだけを写す。ほかの動きで絵がずれると、口だけが置いていかれる。
            stage, moves = staging.steady(stage)
            skipped.update({f"stage.{name}": "mouth_track" for name in moves})
            if "punch" in effect:
                skipped["punch"] = "mouth_track"
        value = effect.get("transition")
        if value:
            kind = value["type"]
            length = shot["end"] - shot["start"]
            tail = math.ceil(value.get("duration_s", 0) * fps) if kind == "burn" else 0
            around = held | ({kinds[r] for r in previous["ranges"]} if previous else set())
            if key in fades:
                skipped["transition"] = "xfade"
            elif kind == "burn" and previous is None:
                skipped["transition"] = "first_shot"
            elif kind == "burn" and around & {"still", "lock"}:
                skipped["transition"] = "protected"
            else:
                require(value.get("duration_s", 0) * fps < length,
                        f"{key}: 演出 {shot['fx']} のつなぎはカット尺未満にしてください")
                transitions[key] = value
                if tail and previous is not None:
                    tails[previous["id"]] = tail
        active = {k: v for k, v in effect.items() if k not in skipped and k != "transition"}
        if active:
            stage = staging.add_effect(stage, active)
        if "still" in held:
            stage = staging.still(stage)
            moves = staging.look_moves(brief["look"], shot["start"], shot["end"], fps) if brief.get("look") else []
            require(not moves, f"{key}: 静止区間なのに、全体の look の {'・'.join(moves)} が動きます。"
                               "grain は frames を 1 に、grade は区間の中で変わらないようにするか、画像ごとの stage.look に書いてください（静止区間では自動で止まります）")
        stages[key] = stage
        if effect or skipped:
            applied = sorted(k for k in effect if k not in skipped)
            rows.append({"shot": key, "fx": shot["fx"], "applied": applied, **({"skipped": skipped} if skipped else {})})
        previous = shot
    return stages, transitions, tails, rows


def _clip_sources(ledger, board, assets, tmp, tails):
    """fx timeline が読む動画。歌詞下書き用に並べ直した動画とは別に、元の動画を優先する。"""
    ready = tmp / "material" / "clips.json"
    rows = load(ready)["shots"] if ready.is_file() else {}
    if all("file" in row for row in rows.values()):
        return {key: {**row, "file": "material/" + row["file"]} for key, row in rows.items()}
    folder = tmp / "stage"
    folder.mkdir()
    result = clips.complete(board, assets, tails)
    for key, row in result.items():
        asset = assets[row["asset"]]
        source = blob_path(ledger.root, asset)
        name = clips.stage(source, row, asset["media"], board["music"]["fps"], folder, f"clip-{key}", draft=False)
        if name is None:
            name = asset["path"].partition("/")[2]
            if not (folder / name).exists():
                shutil.copyfile(source, folder / name)
                require(sha256(folder / name) == asset["sha256"], "動画のコピーに失敗しました")
        row["file"] = "stage/" + name
    return result


def _transitions(board, frames):
    if not integer(frames, "--xfade-frames"):
        return {}
    locks = {r["id"] for r in board["brief"].get("ranges", []) if r["kind"] in ("still", "lock")}
    fades = {}
    for prev, shot in zip(board["shots"], board["shots"][1:]):
        if locks.intersection(prev["ranges"] + shot["ranges"]):
            continue
        require(frames < shot["end"] - shot["start"], f"{shot['id']}: --xfade-frames はカット尺未満にしてください")
        fades[shot["id"]] = frames
    return fades


def _plate(tmp, path, index):
    """FX reads raw RGB. Stage only sources whose orientation or alpha needs conversion."""
    try:
        with Image.open(tmp / path) as image:
            if (
                image.getexif().get(0x0112, 1) == 1
                and "A" not in image.getbands()
                and "transparency" not in image.info
            ):
                return path, image.size
            rgb = draft_input.draft_plate(image)
            target = f"plate-{index:04d}.png"
            rgb.save(tmp / target)
            return target, rgb.size
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise PipelineError(f"FX 用の画像を準備できません: {path}") from exc


def _timeline(ledger, tmp, board, grid, cuts, fades, render_seed, pulses, amount, direction, fx_version, crf):
    music = board["music"]
    size = tuple(cuts["size"])
    fps = music["fps"]
    output = {"width": size[0], "height": size[1], "fps": fps, "crf": crf}
    assets = indexed(ledger.snapshot(board["world"])["assets"], "assets")
    stages, transitions, tails, _ = direction
    files = staging.Files(ledger, tmp, assets)
    videos = _clip_sources(ledger, board, assets, tmp, tails)
    notes = []
    timeline = {
        "schema_version": "fx-timeline/0.2",
        "output": output,
        "duration_s": music["frames"] / fps,
        "audio": {"path": "material/audio.wav"},
        "shots": [],
    }
    if grid:
        # The FX reader also understands a different 'beats' field. Write only the verified times.
        atomic_json(tmp / "beats.json", {k: grid[k] for k in ("beats_s", "downbeats")})
        timeline["beats"] = {"path": "beats.json"}
    if "look" in board["brief"]:
        timeline["look"] = board["brief"]["look"]
    if pulses:
        timeline["pulse"] = {
            "amount": amount,
            "sections": [[{"frame": r["start"]}, {"frame": r["end"]}] for r in pulses],
        }
    plates, manifest = {}, []
    shots = board["shots"]
    for i, (shot, row) in enumerate(zip(shots, cuts["cuts"], strict=True)):
        clip = videos.get(shot["id"])
        moving = clip is not None and clip["mode"] == "video"
        source = clip["file"] if clip else "material/" + row["image"]
        if source not in plates and not moving:
            plates[source] = _plate(tmp, source, i + 1)
        path, shape = (source, tuple(assets[shot["asset"]]["media"]["size"])) if moving else plates[source]
        length = shot["end"] - shot["start"]
        keys = _keys(shape, size, shot["move"], length, fps)
        # A crossfade uses the prior shot beyond its last key, holding its final pose.
        tail = tails.get(shot["id"], 0)
        faces = board["brief"].get("geometry", {}).get(shot["asset"], {}).get("faces", [])
        faces = [{"box": box, "estimated": True} for box in faces]
        transition = {"type": row["in"]}
        if "in_dur_s" in row:
            transition["duration_s"] = row["in_dur_s"]
        transition = transitions.get(shot["id"], transition)
        record = {k: shot[k] for k in ("id", "start", "end", "asset", "move")}
        stage = stages[shot["id"]]
        if moving:
            camera = {"frame": "source", "clamp": True, "keys": keys}
            if "punch" in stage.get("camera", {}):
                camera["punch"] = stage["camera"]["punch"]
            media = assets[shot["asset"]]["media"]
            prepared = clip.get("prepared")
            video = {"path": path} if prepared else clips.timeline_video(clip, media, path)
            timeline["shots"].append({"start": {"frame": shot["start"]}, "video": video, "camera": camera,
                                      **({"faces": faces} if faces else {}), "transition_in": transition})
            manifest.append(record | {"video": path, "source": {k: clip[k] for k in ("start", "last", "speed", "fit")},
                                      "fx_suggestion": shot["fx"], "xfade_frames": fades.get(shot["id"], 0)})
            continue
        spec = {
            "schema_version": "fx-shot/0.3",
            "output": output,
            "duration_s": (length + tail) / fps,
            "seed": int(digest([render_seed, shot["id"]])[:8], 16),
            "assets": {"base": path},
            "camera": {"frame": "source", "clamp": True, "plate": "full", "curve": "ease", "keys": keys},
        }
        if faces:
            spec["faces"] = faces
        cover = staging.needs_cover(stage)
        if stage:
            require(not (cover and shot["move"].startswith("pan_") and "mouth" in board["brief"].get("geometry", {}).get(shot["asset"], {})),
                    f"{shot['id']}: 口の軌跡を使う画像では、パンと光・層を併用できません")
            if cover:
                # fx draws lights and layers inside the centred crop only.
                keys = _cover_keys(keys, shape, size, shot["move"])
                spec["camera"] = {"clamp": True, "curve": "ease", "keys": keys}
            spec["camera"]["last"] = (length - 1) / fps
            spec = staging.fragment(spec, stage, assets, shot["id"], files.place(shape, shot["id"]))
        if stage or fx_version != staging.OLDEST:
            spec, warnings = staging.settle(spec, fx_version, tmp, shot["id"])
            notes.extend(f"{shot['id']}: {w}" for w in warnings)
        filename = f"shot-{i + 1:04d}.json"
        atomic_json(tmp / filename, spec)
        timeline["shots"].append({"start": {"frame": shot["start"]}, "spec": filename, "transition_in": transition})
        manifest.append(
            record
            | {"spec": filename, "fx_suggestion": shot["fx"], "xfade_frames": fades.get(shot["id"], 0)}
            | ({"stage": sorted(k for k in stage if stage[k]), "frame": "cover" if cover else "source"} if stage else {})
        )
    atomic_json(tmp / "timeline.json", timeline)
    parsed = load_timeline(tmp / "timeline.json")
    require(
        [(round(s["start"] * fps), round(s["end"] * fps)) for s in parsed.data["shots"]]
        == [(s["start"], s["end"]) for s in shots]
        and parsed.data["output"]["fps"] == fps
        and (not grid or parsed.data["beats"]["beats"] == grid["beats_s"]),
        "fx timeline の再読込でカット・拍が一致しません",
    )
    return manifest, list(dict.fromkeys([*parsed.warnings, *notes]))


def _effects(board, rows, pulses):
    """演出の名前ごとに、実際に描かれるものと描かれないものを分ける。定義の無い版では何も足さない。"""
    if not any(k in board["brief"] for k in ("effects", "stage", "look")) and not rows:
        return None
    defined = {row["shot"] for row in rows}
    pulsed = {s["id"] for s in board["shots"] for p in pulses if p["start"] < s["end"] and p["end"] > s["start"]}
    result: dict[str, list] = {"applied": [], "not_applied": []}
    for row in rows:
        if row["applied"]:
            result["applied"].append({k: row[k] for k in ("shot", "fx", "applied")})
        if row.get("skipped"):
            result["not_applied"].append({"shot": row["shot"], "fx": row["fx"], "reason": row["skipped"]})
    for shot in board["shots"]:
        if shot["fx"] == "none" or shot["id"] in defined:
            continue
        if shot["id"] in pulsed:
            result["applied"].append({"shot": shot["id"], "fx": shot["fx"], "applied": ["pulse"]})
        else:
            result["not_applied"].append({"shot": shot["id"], "fx": shot["fx"], "reason": "undefined"})
    return result


def compile_board(
    ledger,
    board,
    audio,
    out,
    *,
    font=None,
    provisional=False,
    grid_path=None,
    hits_path=None,
    dance=False,
    dance_target=None,
    dance_tempo="constant",
    render_seed=0,
    xfade_frames=0,
    accent_pulse=None,
    auto_place=False,
    min_contrast=None,
    caption_rescue=None,
    panel_section=False,
    panel_gap_s=None,
    fx_version=staging.OLDEST,
    crf=18,
):
    draft_input.check_placement(auto_place, min_contrast, caption_rescue, panel_section, panel_gap_s)
    require(font or not auto_place, "--auto-place には --font が必要です")
    require(integer(render_seed, "--render-seed") < 2**32, "--render-seed は32ビットの符号なし整数です")
    require(fx_version == "auto" or fx_version in staging.versions(),
            f"--fx-version は auto / {' / '.join(staging.versions())} です")
    require(type(crf) is int and 0 <= crf <= 51, "--crf は 0〜51 の整数です")
    require(dance_tempo in ("constant", "measured"), "--dance-tempo は constant か measured です")
    require(dance_tempo == "constant" or dance or dance_target is not None, "--dance-tempo measured は --dance か --dance-target と一緒に使います")
    with new_directory(out) as tmp:
        material = tmp / "material"
        fades = _transitions(board, xfade_frames)
        report = delivery.preflight(ledger, board, audio, provisional)
        pending = not report["ready"]
        grid, sync = score.bind(board, grid_path, hits_path)
        music = board["music"]
        direction = _direct(board, indexed(ledger.snapshot(board["world"])["assets"], "assets"), fades)
        tails = {**delivery._tails(board, fades), **direction[2]}
        direction = (*direction[:2], tails, direction[3])
        overlaps = {**fades}
        for before, after in zip(board["shots"], board["shots"][1:]):
            if before["id"] in direction[2]:
                overlaps[after["id"]] = tails[before["id"]]
        dance_notes = []
        job = None
        if dance or dance_target is not None:
            # Fail before staging images or measuring captions on an unusable clock.
            make = score.dance_job if dance_tempo == "constant" else score.measured_dance_job
            job, sync["dance"] = make(music, grid, sync["events"], dance_notes)
        if font:
            delivery.write_draft(ledger, board, audio, material, font, report, fades=fades, overlaps=overlaps)
        else:
            material.mkdir()
            delivery.write_cuts(ledger, board, audio, material, report, fades=fades, tails=tails, overlaps=overlaps, draft=False)
        pulses = []
        if accent_pulse is not None:
            pulses = score.pulse_sections(board, sync["events"], overlaps, accent_pulse)
            sync["pulses"] = pulses
        shots, warnings = _timeline(
            ledger, tmp, board, grid, load(material / "cuts.json"), fades, render_seed, pulses, accent_pulse,
            direction, fx_version, crf,
        )
        if accent_pulse is not None and not pulses:
            warnings.append("条件を満たす強調箇所がないため拍の脈を追加しませんでした")
        placement = None
        if auto_place:
            from ..fx.draft_placement import apply

            _, placement = apply(
                draft_input.prepare(material), tmp, threshold=4.5 if min_contrast is None else min_contrast,
                rescue=caption_rescue, panel_section=panel_section, panel_gap_s=panel_gap_s,
            )
        if job is not None:
            warnings.extend(dance_notes)
            if dance_target is not None:
                from .dance_target import attach

                sync["dance"]["target"] = attach(
                    job, dance_target, board["brief"].get("size", [1280, 720]), tmp, sync["dance"]["frames"],
                    shots=shots, take_frames=sync["dance"]["take_frames"],
                )
            atomic_json(tmp / "job.json", job)
        atomic_json(tmp / "sync.json", {"fps": music["fps"], "frames": music["frames"], "shots": shots, **sync})
        effects = _effects(board, direction[3], pulses)
        applied = bool(pulses) or bool(effects and effects["applied"])
        receipt = {
            "schema": "story-compile/0.1",
            "board": board["digest"],
            "world": board["world"],
            "audio_sha256": music["audio_sha256"],
            "render_seed": render_seed,
            "provisional": pending,
            "warnings": warnings,
            "suggested_fx_applied": applied,
            "pulse_beats": len(pulses),
            **({"effects": effects} if effects else {}),
            "files": {p.relative_to(tmp).as_posix(): sha256(p) for p in sorted(tmp.rglob("*")) if p.is_file()},
        }
        atomic_json(tmp / "compile.json", receipt)
    return {
        "directory": str(out),
        "timeline": "timeline.json",
        **({"auto_placement": placement} if placement else {}),
        "sync": "sync.json",
        "receipt": "compile.json",
        "draft": "material" if font else None,
        "dance": "job.json" if dance or dance_target is not None else None,
        "bindings": "material/bindings.json" if "material/bindings.json" in receipt["files"] else None,
        "mouth_track": "material/mouth-track.json" if "material/mouth-track.json" in receipt["files"] else None,
        "shots": len(shots),
        "frames": music["frames"],
        "xfades": len(fades),
        "provisional": pending,
        "warnings": len(warnings),
        **({"dance_notes": dance_notes} if dance_notes else {}),
        "excluded_hits": len(sync["excluded"]),
        "round_trip": True,
        "suggested_fx_applied": applied,
        "pulse_beats": len(pulses),
        **({"effects": {k: len(v) for k, v in effects.items()}} if effects else {}),
    }
