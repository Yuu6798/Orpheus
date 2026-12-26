"""Story inputs. Time constraints use integer frames and exclusive end points."""

import math
from fractions import Fraction

from ..fx.draft_input import MOVES
from ..validate import require
from . import clips, geometry, staging
from . import direction as policy
from .common import attributes, fields, ident, indexed, integer, strings, text
from .pacing import ROLES

TAGS = {
    "静止": "hold",
    "寄り": "push_in",
    "引き": "pull_out",
    "左へ": "pan_left",
    "右へ": "pan_right",
    "上へ": "pan_up",
    "下へ": "pan_down",
}
EFFECTS = {"発光": "glow", "余韻": "fade", "無発光": "none", "静止": "none"}


def tags(panel):
    hints = list(panel.get("tags", []))
    raw = panel["intent"].strip()
    if raw in TAGS or raw in EFFECTS:
        hints.append(raw)
    return list(dict.fromkeys(hints))


def direction(panel):
    hints = tags(panel)
    moves = {TAGS[h] for h in hints if h in TAGS}
    if "move" in panel:
        moves.add(panel["move"])
    fx = {EFFECTS[h] for h in hints if h in EFFECTS}
    if "fx" in panel:
        fx.add(panel["fx"])
    require(len(moves) <= 1 and len(fx) <= 1, f"{panel['id']}: 演出指定が競合しています")
    return next(iter(moves), None), next(iter(fx), None)


def _image(key, assets):
    clips.require_visual(ident(key), assets)


def _effect(row, brief, key):
    if "fx" in row:
        known = (*policy.FX, *staging.names(brief))
        require(isinstance(row["fx"], str) and row["fx"] in known, f"{key}: fx は {' / '.join(dict.fromkeys(known))} です")


def _validate_header(brief, world, timing):
    mode = brief.get("pacing")
    require(
        "pacing" not in brief or mode in ("scenes", "cuts", "adaptive"), "pacing は scenes / cuts / adaptive です"
    )
    if "section_cues" in brief:
        require(
            mode in ("scenes", "adaptive") and type(brief["section_cues"]) is bool and brief.get("lyrics"),
            "section_cues は時刻付き歌詞と scenes または adaptive が必要な真偽値です",
        )
    if "lyric_cuts" in brief:
        require(
            mode in ("cuts", "adaptive") and type(brief["lyric_cuts"]) is bool and brief.get("lyrics"),
            "lyric_cuts は時刻付き歌詞と cuts または adaptive が必要な真偽値です",
        )
    if "shot_count" in brief:
        require(mode in ("cuts", "adaptive"), "shot_count には pacing の cuts か adaptive が必要です")
        require(integer(brief["shot_count"], "shot_count", 1) <= timing["frames"], "カット数が尺を超えています")
    require(
        brief.get("importance_mode", "ratio") in ("ratio", "soft", "accent"),
        "importance_mode は ratio / soft / accent です",
    )
    if brief.get("importance_mode") == "accent":
        require(mode == "adaptive", "重要度を切替の密度に使うには pacing の adaptive が必要です")
    require(
        type(brief.get("link_lyrics", False)) is bool and (not brief.get("link_lyrics") or brief.get("lyrics")),
        "link_lyrics は真偽値です。有効にする場合は時刻付き歌詞が必要です",
    )
    ident(brief.get("id"))
    text(brief.get("title"), "title")
    require(brief.get("world_id") == world["id"], "別の世界設定です")
    size = brief.get("size", [1280, 720])
    require(
        isinstance(size, list)
        and len(size) == 2
        and all(type(x) is int and 16 <= x <= 4096 and x % 2 == 0 for x in size),
        "size は16〜4096の偶数2つです",
    )
    cadence = brief.get("cadence_s", 4)
    require(type(cadence) in (int, float) and 0.25 <= cadence <= 120, "cadence_sは0.25〜120秒")


def _validate_panels(brief, panels, entities, assets, timing):
    frames = timing["frames"]
    characters = {k for k, e in entities.items() if e["kind"] == "character"}
    require(0 < len(panels) <= frames, "パネル数は1以上、原音のコマ数以下です")
    for i, (key, panel) in enumerate(panels.items()):
        fields(
            panel, "id intent era start weight importance role subjects required assets refs expect tags move cast hooks fx stage", key
        )
        require(integer(panel.get("importance", 1), key + ".importance", 1) <= 5, f"{key}: 重要度は 1〜5 です")
        if "role" in panel:
            require(text(panel["role"], key + ".role") in ROLES, f"{key}: 場面の役割を確認してください")
        text(panel.get("intent"), key + ".intent")
        text(panel.get("era"), key + ".era")
        require(panel["era"] != "*", f"{key}: 場面の時期を指定してください")
        if "start" in panel:
            start = integer(panel["start"], key + ".start")
            require(start < frames and (i != 0 or start == 0), f"{key}: 開始コマが不正です")
        require(integer(panel.get("weight", 1), key + ".weight", 1) <= 100000, f"{key}: 重みが過大です")
        subjects = strings(panel.get("subjects"), key + ".subjects")
        require(set(subjects) <= entities.keys(), f"{key}: 未登録の対象があります")
        require(
            set(strings(panel.get("required", []), key + ".required")) <= set(subjects),
            f"{key}: 必須の対象を subjects にも指定してください",
        )
        for asset in strings(panel.get("assets", []), key + ".assets"):
            _image(asset, assets)
        refs = strings(panel.get("refs", []), key + ".refs")
        require(set(refs) <= assets.keys(), f"{key}: 未登録の参照素材があります")
        attributes(panel.get("expect", {}), subjects, key)
        strings(panel.get("tags", []), key + ".tags")
        require(panel.get("move", "hold") in MOVES, f"{key}: カメラ指定が不正です")
        _effect(panel, brief, key)
        direction(panel)
        policy.validate_panel(panel, brief, assets, timing, characters)


def _validate_annotations(brief, panels, entities, assets, timing):
    frames, fps = timing["frames"], timing["fps"]
    for key, row in indexed(brief.get("anchors", []), "anchors").items():
        fields(row, "id frame intent panel asset move expect fx", key)
        require(integer(row.get("frame"), key + ".frame") < frames, f"{key}: 固定時刻が範囲外")
        text(row.get("intent"), key + ".intent")
        if "panel" in row:
            require(ident(row["panel"]) in panels, f"{key}: パネルが未登録です")
        if "asset" in row:
            _image(row["asset"], assets)
        _effect(row, brief, key)
        attributes(row.get("expect", {}), entities, key)
        require(row.get("move", "hold") in MOVES, f"{key}: カメラ指定が不正です")
    for key, row in indexed(brief.get("ranges", []), "ranges").items():
        fields(row, "id kind start end intent panel asset move expect", key)
        if "panel" in row:
            require(ident(row["panel"]) in panels, f"{key}: パネルが未登録です")
        require(row.get("kind") in ("still", "lock", "state"), f"{key}: still / lock / state が必要です")
        text(row.get("intent"), key + ".intent")
        lo, hi = integer(row.get("start"), key + ".start"), integer(row.get("end"), key + ".end")
        require(lo < hi <= frames, f"{key}: 範囲は 0 <= start < end <= {frames} で指定してください")
        if "asset" in row:
            _image(row["asset"], assets)
        move = row.get("move", "hold")
        require(
            move in MOVES and (move == "hold" or (row["kind"] != "still" and hi - lo >= 2)),
            f"{key}: 静止と動きの競合",
        )
        attributes(row.get("expect", {}), entities, key)
    for key, row in indexed(brief.get("notes", []), "notes").items():
        fields(row, "id start end text source", key)
        lo = integer(row.get("start"), key + ".start")
        hi = integer(row.get("end", lo + 1), key + ".end")
        require(lo < hi <= frames, f"{key}: メモのコマ範囲を確認してください")
        text(row.get("text"), key + ".text")
        text(row.get("source"), key + ".source")
    last = 0
    for key, line in indexed(brief.get("lyrics", []), "lyrics").items():
        fields(line, "id start_s end_s text section", key)
        if brief.get("section_cues") and "section" in line:
            require(len(text(line["section"], key + ".section")) <= 80, f"{key}: 楽節名は80文字まで")
        require(len(text(line.get("text"), key + ".text")) <= 180, f"{key}: 歌詞は180文字まで")
        require(all(type(line.get(k)) in (int, float) for k in ("start_s", "end_s")), f"{key}: 歌詞時刻が不正です")
        start, end = (Fraction(str(line[k])) for k in ("start_s", "end_s"))
        require(
            0 <= start < end <= Fraction(timing["samples"], timing["rate"]) + Fraction(1, 1000000)
            and last <= math.ceil(start * fps) < min(frames, math.ceil(end * fps)),
            f"{key}: 歌詞の重複・尺・表示コマを確認",
        )
        last = math.ceil(end * fps)


def validate(brief, world, timing):
    fields(
        brief,
        "id title world_id panels anchors ranges lyrics size cadence_s notes link_lyrics importance_mode pacing shot_count lyric_cuts section_cues director geometry clips stage effects look auto_moves",
        "brief",
    )
    _validate_header(brief, world, timing)
    entities = indexed(world["entities"], "entities")
    assets = indexed(world["assets"], "assets")
    if "geometry" in brief:
        geometry.validate(brief["geometry"], assets)
    if "clips" in brief:
        clips.validate(brief["clips"], assets)
    panels = indexed(brief.get("panels"), "panels")
    _validate_panels(brief, panels, entities, assets, timing)
    policy.validate(brief, panels)
    if any(k in brief for k in ("stage", "effects", "look")) or any("stage" in p for p in panels.values()):
        staging.validate(brief, assets)
    if "auto_moves" in brief:
        moves = strings(brief["auto_moves"], "auto_moves")
        require(set(moves) <= set(MOVES) and "hold" in moves, "auto_moves には hold を含むカメラの名前を指定してください")
    _validate_annotations(brief, panels, entities, assets, timing)


def notes_in(brief, lo, hi):
    return [r for r in brief.get("notes", []) if r["start"] < hi and r.get("end", r["start"] + 1) > lo]


def lyrics_in(brief, lo, hi, fps):
    return [
        line
        for line in brief.get("lyrics", [])
        if math.ceil(Fraction(str(line["start_s"])) * fps) < hi
        and math.ceil(Fraction(str(line["end_s"])) * fps) > lo
    ]


def active(brief, lo, hi):
    return [r for r in brief.get("ranges", []) if r["start"] < hi and r["end"] > lo]


def constraints(panel, ranges):
    """Only absolute constraints override panel-wide camera suggestions."""
    assets = {r["asset"] for r in ranges if "asset" in r}
    moves = {r["move"] for r in ranges if "move" in r}
    still = any(r.get("kind") == "still" for r in ranges)
    if still:
        moves.add("hold")
    require(len(assets) <= 1 and len(moves) <= 1, f"{panel['id']}: 同時刻の素材・カメラ指定が競合しています")
    for r in ranges:
        require(
            set(r.get("expect", {})) <= set(panel["subjects"]), f"{panel['id']}: {r['id']} の対象が場面にありません"
        )
    marked = {r["fx"] for r in ranges if "fx" in r}
    require(len(marked) <= 1 and not (still and marked - {"none"}), f"{panel['id']}: 同時刻の演出指定が競合しています")
    move, effect = direction(panel)
    effect = next(iter(marked), effect)
    return next(iter(assets), None), next(iter(moves), move), "none" if still else effect
