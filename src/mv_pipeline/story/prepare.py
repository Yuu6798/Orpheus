"""One local, staged story rehearsal. Keep independently usable artifacts at each step."""

from pathlib import Path

from ..fx import draft as fx
from ..fx.draft_input import _place_lines
from ..fx.draft_summary import preview
from ..io import PipelineError, atomic_json, sha256
from ..validate import require
from . import boards, delivery, music
from .common import load, new_directory, write_new


def _analysis(options, path, script):
    if options.analysis is None:
        fps = 30 if options.fps is None else options.fps
        panels = script.get("panels")
        section_cast = isinstance(panels, list) and any(
            isinstance(p, dict) and isinstance(p.get("cast"), dict) and p["cast"].get("mode") == "section"
            for p in panels
        )
        music.analyze(options.audio, path, fps, options.grid, structure=bool(options.profile or section_cast))
        return load(path)
    require(options.fps is None, "--analysis と --fps は併用できません。記録の fps が使われます")
    data = load(options.analysis)
    music.validate(data)
    require(sha256(options.audio) == data["audio_sha256"], "解析した原音のSHA-256が異なります")
    write_new(path, data, compact="structure" in data)
    return data


def prepare(ledger, options, advice=None):
    """Prepare an editable draft and sheets, without accepting shots or encoding a video."""
    require(options.provisional or options.keep, "初稿の試写には --provisional が必要です")
    require(not options.hints or options.refine, "--hints には --refine が必要です")
    layout = {"line_placements": _place_lines(options.place_lines)}
    script = load(options.brief)
    require(script.get("lyrics"), "歌詞付き下書きには時刻付きの歌詞が必要です")
    with new_directory(options.out) as tmp:
        track = _analysis(options, tmp / "music.json", script)
        board = tmp / "board"
        plan = boards.plan(
            ledger, script, track, board, options.revision, options.keep, advice=advice,
            profile=options.profile, refine=options.refine, hints=load(options.hints) if options.hints else None,
        )
        if plan["errors"]:
            issues = [r["code"] for r in load(board / "check.json")["findings"] if r["status"] == "error"]
            raise PipelineError(f"絵コンテの矛盾 {len(issues)} 件。mv story plan で確認してください {issues[:4]}")
        material = tmp / "material"
        # Read back the sealed board and run the same checks as standalone draft.
        data = boards.read_board(board)
        require(data["digest"] == plan["board"], "絵コンテが変更されています")
        draft = delivery.draft(ledger, data, options.audio, material, options.font, options.provisional,
                               freeze_frame=options.freeze_frame)
        positions = tmp / "layout.json"
        atomic_json(positions, layout)
        sheet = fx.render(material, tmp / "sheet", sheet_only=True, placement_pages=True, layout=positions,
                          auto_place=options.auto_place, min_contrast=options.min_contrast,
                          caption_rescue=options.caption_rescue, panel_section=options.panel_section,
                          panel_gap_s=options.panel_gap_s)
        if "auto_placement" in sheet:
            choice = sheet["auto_placement"]
            # A rehearsal has one editable layout. Keep only the measurement report under sheet/.
            (tmp / "sheet" / choice["layout"]).replace(positions)
            choice.update(layout="layout.json", report="sheet/" + choice["report"])
        sheet["sheet"] = "sheet/" + Path(sheet["sheet"]).name
        # Keep per-line geometry, warnings and placement samples available off the console.
        atomic_json(tmp / "sheet.json", sheet)
        (tmp / "sheet.txt").write_text(preview(sheet) + "\n", encoding="utf-8", newline="\n")
        result = {
            "directory": str(options.out),
            "fps": track["fps"],
            "frames": plan["frames"],
            "shots": plan["shots"],
            "lines": draft["lines"],
            "ready": plan["ready"],
            "provisional": draft["provisional"],
            "round_trip": draft["round_trip"],
            "effects_applied": draft["effects_applied"],
            "errors": plan["errors"],
            "unknown": plan["unknown"],
            "changed": plan.get("changed", 0),
            "deferred": plan.get("deferred", 0),
            "spelling_suggestions": draft["spelling_review"]["suggestions"],
            "transparent_spaces": draft["transparent_spaces"],
            "rounding_differences": draft["rounding_differences"],
            "unsampled_lines": sheet["unsampled_lines"][:12],
            "unsampled_count": len(sheet["unsampled_lines"]),
            "overlaps": sum(bool(r["overlaps_avoid"]) for r in sheet["line_layouts"]),
            "warnings": sheet["warnings"],
            "warning_count": sheet["warning_count"],
            "position_changes": sheet["review_point_count"],
            "review": ["board/index.html", "board/check.json", "material/story-receipt.json",
                       sheet["sheet"], "sheet.txt", "sheet.json"],
            "layout": "layout.json",
            **({"auto_placement": sheet["auto_placement"]} if "auto_placement" in sheet else {}),
            "encoded": False,
        }
    return result
