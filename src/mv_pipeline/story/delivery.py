"""Bridge to the existing mv fx draft reader, without invoking a renderer."""

import shutil
from pathlib import Path

from PIL import ImageFont

from ..fx import draft_input
from ..io import atomic_json, safe_path, sha256
from ..validate import require
from . import clips, geometry, spelling, stills
from .audit import check
from .common import indexed, map_assets, new_directory
from .world import blob_path


def preflight(ledger, board, audio, provisional):
    report = check(ledger, board)
    require(not report["errors"], "矛盾が残っています。check の結果を確認してください")
    require(not report["statuses"].get("unselected"), "全ショットに画像を選んでください")
    require(report["ready"] or provisional, "未確認・仮割りを含む試写には --provisional が必要です")
    music = board["music"]
    require(sha256(audio) == music["audio_sha256"], "解析した原音のSHA-256が異なります")
    return report


def _clip_files(ledger, board, assets, tmp, tails, *, draft):
    """動画のカットごとに、そのまま使えるファイルか、使うコマだけのファイルを用意する。"""
    fps = board["music"]["fps"]
    rows = clips.plan(board, assets, tails)
    for key, row in rows.items():
        media = assets[row["asset"]]["media"]
        require(not row.get("missing_frames"),
                f"{key}: 動画 {row['asset']} が {row.get('missing_frames')} コマ足りません（つなぎの尾を含む）。範囲・速さ・fit を確認してください")
        source = blob_path(ledger.root, assets[row["asset"]])
        name = clips.stage(source, row, media, fps, tmp, f"clip-{key}", draft=draft)
        row["draft" if draft else "file"] = name or assets[row["asset"]]["path"]
        if name:
            row["prepared"] = {"sha256": sha256(tmp / name), "fps": fps, "frames": row["drawn_frames"], "size": media["size"]}
    return rows


def write_cuts(ledger, board, audio, tmp, report, *, frozen=(), fades=None, tails=None, overlaps=None, draft=True):
    """Share pinned, hash-checked inputs between instrumental timelines and lyric drafts."""
    music = board["music"]
    brief = board["brief"]
    fades = fades or {}
    assets = indexed(ledger.snapshot(board["world"])["assets"], "assets")
    shutil.copyfile(audio, tmp / "audio.wav")
    require(sha256(tmp / "audio.wav") == music["audio_sha256"], "原音のコピーに失敗しました")

    def copy_image(item):
        dest, asset = item
        shutil.copyfile(blob_path(ledger.root, asset), dest)
        require(sha256(dest) == asset["sha256"], "画像のコピーに失敗しました")

    # Resolve paths before starting the copies. Creating a directory during
    # a concurrent realpath lookup can give inconsistent results on Windows.
    selected = [assets[s["asset"]] for s in board["shots"]]
    copies = {}
    for asset in selected:
        dest = safe_path(tmp, asset["path"])
        dest.parent.mkdir(exist_ok=True)
        previous = copies.setdefault(dest, asset)
        require(not dest.exists() and previous["sha256"] == asset["sha256"], "画像の保存先が競合しています")
    map_assets(copy_image, copies.items())
    tails = _tails(board, fades) if tails is None else tails
    staged = _clip_files(ledger, board, assets, tmp, tails, draft=draft)
    if staged:
        used = {asset["path"] for shot, asset in zip(board["shots"], selected) if shot["id"] not in staged}
        used.update(row["draft" if draft else "file"] for row in staged.values())
        for dest, asset in copies.items():
            if draft and asset["kind"] == "clip" and asset["path"] not in used:
                # mv fx draft reads every cut from the prepared file. Do not deliver an unused original.
                dest.unlink()
        atomic_json(tmp / "clips.json", {"fps": music["fps"], "shots": staged})
    rows = []
    for shot, asset in zip(board["shots"], selected, strict=True):
        fade = fades.get(shot["id"], 0)
        source = brief.get("geometry", {}).get(shot["asset"], {})
        boxes = [*source.get("source_avoid", []), *source.get("faces", [])]
        rows.append(
            {
                "id": shot["id"],
                "image": staged[shot["id"]]["draft" if draft else "file"] if shot["id"] in staged else asset["path"],
                "start_s": shot["start"] / music["fps"],
                "move": shot["move"],
                **({"source_avoid": boxes} if boxes else {}),
                "in": "xfade" if fade else "cut",
                **({"in_dur_s": fade / music["fps"]} if fade else {}),
                **({"freeze_frame": True} if shot["id"] in frozen else {}),
            }
        )
    atomic_json(
        tmp / "cuts.json",
        {"size": brief.get("size", [1280, 720]), "fps": music["fps"], "frames": music["frames"], "cuts": rows},
    )
    return geometry.write_bindings(board, report, assets, tmp, overlaps or fades)


def _tails(board, fades):
    """つなぎの間、前のカットを描き続けるコマ数。"""
    pairs = zip(board["shots"], board["shots"][1:])
    return {shot["id"]: fades[after["id"]] for shot, after in pairs if after["id"] in fades}


def draft(ledger, board, audio, out, font, provisional=False, *, freeze_frame=(), fades=None):
    report = preflight(ledger, board, audio, provisional)
    return write_draft(ledger, board, audio, out, font, report, freeze_frame=freeze_frame, fades=fades)


def write_draft(ledger, board, audio, out, font, report, *, freeze_frame=(), fades=None, overlaps=None):
    """Like write_cuts, consume the check performed on the same inputs by preflight."""
    brief = board["brief"]
    music = board["music"]
    require(brief.get("lyrics"), "歌詞付き下書きには時刻付きの歌詞が必要です")
    display, frozen, timing_notes = stills.prepare(board, freeze_frame)
    font = Path(font)
    require(font.suffix.lower() in (".ttf", ".ttc", ".otf"), "フォントファイルを指定してください")
    ImageFont.truetype(str(font), 24)
    proposals = spelling.suggest(brief["lyrics"], {})
    receipt = {
        "schema": "story-draft/0.1",
        "board": board["digest"],
        "world": board["world"],
        "provisional": not report["ready"],
        "unconfirmed": report["unknown"],
        "frames": music["frames"],
        "shots": len(board["shots"]),
        "lines": len(brief["lyrics"]),
        # mv fx draft draws cuts, moves and captions only. mv story compile applies declared effects.
        "effects_applied": False,
        "effect_suggestions": [
            {"shot": s["id"], "fx": s["fx"]} for s in board["shots"] if s["fx"] != "none"
        ],
        "spelling_review": {"suggestions": len(proposals), "applied": 0},
        **timing_notes,
    }
    with new_directory(out) as tmp:
        binding = write_cuts(ledger, board, audio, tmp, report, frozen=frozen, fades=fades, overlaps=overlaps)
        receipt.update(binding)
        (tmp / "fonts").mkdir()
        shutil.copyfile(font, tmp / "fonts" / ("draft" + font.suffix.lower()))

        atomic_json(tmp / "lyrics.json", {"lines": display})
        parsed = draft_input.prepare(tmp)
        require(
            parsed.frames == music["frames"]
            and parsed.samples == music["samples"]
            and parsed.rate == music["rate"]
            and [(r.id, r.start, r.end, r.move) for r in parsed.cuts]
            == [(s["id"], s["start"], s["end"], s["move"]) for s in board["shots"]],
            "fx draft で再読込したカットの境界・尺が一致しません",
        )
        receipt["font_review"] = draft_input.review_font(parsed.font, parsed.lines)
        receipt["files"] = {p.relative_to(tmp.resolve()).as_posix(): h for p, h in parsed.inputs.items()}
        atomic_json(tmp / "story-receipt.json", receipt)
    return {
        "directory": str(out),
        "receipt": "story-receipt.json",
        "shots": receipt["shots"],
        **({"bindings": binding["bindings"]} if binding else {}),
        "lines": receipt["lines"],
        "provisional": receipt["provisional"],
        "effects_applied": False,
        "round_trip": True,
        "spelling_review": {**receipt["spelling_review"], "review_with": "mv story kanji <lyrics.json> <out>"},
        "stills": timing_notes["stills"],
        "rounding_differences": len(timing_notes["rounding_offsets"]),
        "transparent_spaces": len(receipt["font_review"]["transparent_em"]),
    }
