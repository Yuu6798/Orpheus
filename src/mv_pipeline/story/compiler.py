"""Compile verified shots without moving cuts, modifying the board, or rendering."""

from PIL import Image

from ..fx import draft_input
from ..fx.coordinates import ratio
from ..fx.sequence_spec import load_timeline
from ..io import PipelineError, atomic_json, sha256
from ..validate import require
from . import delivery, score
from .common import digest, integer, load, new_directory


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


def _timeline(tmp, board, grid, cuts, fades, render_seed, pulses, amount):
    music = board["music"]
    size = tuple(cuts["size"])
    fps = music["fps"]
    output = {"width": size[0], "height": size[1], "fps": fps, "crf": 18}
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
    if pulses:
        timeline["pulse"] = {
            "amount": amount,
            "sections": [[{"frame": r["start"]}, {"frame": r["end"]}] for r in pulses],
        }
    plates, manifest = {}, []
    shots = board["shots"]
    for i, (shot, row) in enumerate(zip(shots, cuts["cuts"], strict=True)):
        source = "material/" + row["image"]
        if source not in plates:
            plates[source] = _plate(tmp, source, i + 1)
        path, shape = plates[source]
        length = shot["end"] - shot["start"]
        keys = _keys(shape, size, shot["move"], length, fps)
        # A crossfade uses the prior shot beyond its last key, holding its final pose.
        tail = fades.get(shots[i + 1]["id"], 0) if i + 1 < len(shots) else 0
        spec = {
            "schema_version": "fx-shot/0.3",
            "output": output,
            "duration_s": (length + tail) / fps,
            "seed": int(digest([render_seed, shot["id"]])[:8], 16),
            "assets": {"base": path},
            "camera": {"frame": "source", "clamp": True, "plate": "full", "curve": "ease", "keys": keys},
        }
        faces = board["brief"].get("geometry", {}).get(shot["asset"], {}).get("faces", [])
        if faces:
            spec["faces"] = [{"box": box, "estimated": True} for box in faces]
        filename = f"shot-{i + 1:04d}.json"
        atomic_json(tmp / filename, spec)
        transition = {"type": row["in"]}
        if "in_dur_s" in row:
            transition["duration_s"] = row["in_dur_s"]
        timeline["shots"].append({"start": {"frame": shot["start"]}, "spec": filename, "transition_in": transition})
        manifest.append(
            {k: shot[k] for k in ("id", "start", "end", "asset", "move")}
            | {"spec": filename, "fx_suggestion": shot["fx"], "xfade_frames": fades.get(shot["id"], 0)}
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
    return manifest, list(parsed.warnings)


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
    render_seed=0,
    xfade_frames=0,
    accent_pulse=None,
    auto_place=False,
    min_contrast=None,
    caption_rescue=None,
    panel_section=False,
    panel_gap_s=None,
):
    draft_input.check_placement(auto_place, min_contrast, caption_rescue, panel_section, panel_gap_s)
    require(font or not auto_place, "--auto-place には --font が必要です")
    require(integer(render_seed, "--render-seed") < 2**32, "--render-seed は32ビットの符号なし整数です")
    with new_directory(out) as tmp:
        material = tmp / "material"
        fades = _transitions(board, xfade_frames)
        report = delivery.preflight(ledger, board, audio, provisional)
        pending = not report["ready"]
        grid, sync = score.bind(board, grid_path, hits_path)
        music = board["music"]
        dance_notes = []
        job = None
        if dance or dance_target is not None:
            # Fail before staging images or measuring captions on an unusable clock.
            job, sync["dance"] = score.dance_job(music, grid, sync["events"], dance_notes)
        if font:
            delivery.write_draft(ledger, board, audio, material, font, report, fades=fades)
        else:
            material.mkdir()
            delivery.write_cuts(ledger, board, audio, material, report, fades=fades)
        pulses = []
        if accent_pulse is not None:
            pulses = score.pulse_sections(board, sync["events"], fades, accent_pulse)
            sync["pulses"] = pulses
        shots, warnings = _timeline(
            tmp, board, grid, load(material / "cuts.json"), fades, render_seed, pulses, accent_pulse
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
        receipt = {
            "schema": "story-compile/0.1",
            "board": board["digest"],
            "world": board["world"],
            "audio_sha256": music["audio_sha256"],
            "render_seed": render_seed,
            "provisional": pending,
            "warnings": warnings,
            "suggested_fx_applied": bool(pulses),
            "pulse_beats": len(pulses),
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
        "suggested_fx_applied": bool(pulses),
        "pulse_beats": len(pulses),
    }
