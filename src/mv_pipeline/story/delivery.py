"""Bridge to the existing mv fx draft reader, without invoking a renderer."""

import shutil
from pathlib import Path

from PIL import ImageFont

from ..fx import draft_input
from ..io import atomic_json, safe_path, sha256
from ..validate import require
from . import spelling, stills
from .audit import check
from .common import indexed, map_assets, new_directory
from .world import blob_path


def draft(ledger, board, audio, out, font, provisional=False, *, freeze_frame=()):
    report = check(ledger, board)
    require(not report["errors"], "矛盾が残っています。check の結果を確認してください")
    require(not report["statuses"].get("unselected"), "全ショットに画像を選んでください")
    require(report["ready"] or provisional, "未確認・仮割りを含む試写には --provisional が必要です")
    brief = board["brief"]
    require(brief.get("lyrics"), "歌詞付き下書きには時刻付きの歌詞が必要です")
    music = board["music"]
    require(sha256(audio) == music["audio_sha256"], "解析した原音のSHA-256が異なります")
    display, frozen, timing_notes = stills.prepare(board, freeze_frame)
    font = Path(font)
    require(font.suffix.lower() in (".ttf", ".ttc", ".otf"), "フォントファイルを指定してください")
    ImageFont.truetype(str(font), 24)
    assets = indexed(ledger.snapshot(board["world"])["assets"], "assets")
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
        "effects_applied": False,
        "effect_suggestions": [],
        "spelling_review": {"suggestions": len(proposals), "applied": 0},
        **timing_notes,
    }
    with new_directory(out) as tmp:
        shutil.copyfile(audio, tmp / "audio.wav")
        require(sha256(tmp / "audio.wav") == music["audio_sha256"], "原音のコピーに失敗しました")
        (tmp / "fonts").mkdir()
        shutil.copyfile(font, tmp / "fonts" / ("draft" + font.suffix.lower()))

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
        rows = []
        for shot, asset in zip(board["shots"], selected, strict=True):
            rows.append(
                {
                    "id": shot["id"],
                    "image": asset["path"],
                    "start_s": shot["start"] / music["fps"],
                    "move": shot["move"],
                    "in": "cut",
                    **({"freeze_frame": True} if shot["id"] in frozen else {}),
                }
            )
            if shot["fx"] != "none":
                receipt["effect_suggestions"].append({"shot": shot["id"], "fx": shot["fx"]})
        atomic_json(
            tmp / "cuts.json",
            {"size": brief.get("size", [1280, 720]), "fps": music["fps"], "frames": music["frames"], "cuts": rows},
        )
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
        "shots": len(rows),
        "lines": receipt["lines"],
        "provisional": receipt["provisional"],
        "effects_applied": False,
        "round_trip": True,
        "spelling_review": {**receipt["spelling_review"], "review_with": "mv story kanji <lyrics.json> <out>"},
        "stills": timing_notes["stills"],
        "rounding_differences": len(timing_notes["rounding_offsets"]),
        "transparent_spaces": len(receipt["font_review"]["transparent_em"]),
    }
