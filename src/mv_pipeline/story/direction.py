"""Opt-in static direction and cast rules. Never import or run a hook."""

from bisect import bisect_right
from statistics import fmean

from ..fx.draft_input import MOVES
from ..validate import require
from .common import digest, fields, integer, strings

FX = ("none", "glow", "fade", "accent")
HOOKS = ("sky", "accent", "particles", "fire")
BANDS = ("low", "mid", "high", "peak")
LIMITS = {
    "low": {"moves": ("hold",), "fx": ("none",), "hooks": ()},
    "mid": {"moves": MOVES[:3], "fx": ("none", "fade"), "hooks": ("sky",)},
    "high": {"moves": MOVES, "fx": FX, "hooks": HOOKS[:3]},
    "peak": {"moves": MOVES, "fx": FX, "hooks": HOOKS},
}


def validate(data, panels):
    if "director" not in data:
        return
    config = data["director"]
    fields(config, "bands eras", "director")
    eras = {p["era"] for p in panels.values()}
    for field, allowed in (("bands", set(BANDS)), ("eras", eras)):
        entries = config.get(field, {})
        require(isinstance(entries, dict) and set(entries) <= allowed, f"director.{field} の名前を確認してください")
        for name, values in entries.items():
            label = f"director.{field}.{name}"
            fields(values, "moves fx hooks", label)
            for key, items in values.items():
                vocab = LIMITS[name if field == "bands" else "peak"][key]
                if key == "fx" and (field == "eras" or name in ("high", "peak")):
                    vocab = (*vocab, *data.get("effects", {}))
                require(set(strings(items, label)) <= set(vocab), f"{label}.{key}: 許可範囲を超えています")
                if key != "hooks":
                    fallback = "hold" if key == "moves" else "none"
                    require(fallback in items, f"{label}.{key}: {fallback} が必要です")


def validate_panel(panel, data, assets, music, characters):
    label = panel["id"]
    if "hooks" in panel:
        require(
            "director" in data and set(strings(panel["hooks"], label)) <= set(HOOKS),
            f"{label}: hooks の指定には director と登録済みの種類が必要です",
        )
    if "cast" not in panel:
        return
    cast = panel["cast"]
    fields(cast, "mode seed references refs", label + ".cast")
    pool = panel.get("assets")
    mode = cast.get("mode")
    require(
        pool and mode in ("fixed", "rotate", "section", "seeded"),
        f"{label}: cast の mode と画像候補を確認してください",
    )
    if mode == "seeded":
        require(integer(cast.get("seed"), label + ".cast.seed") < 2**32, "cast.seed は32ビットの符号なし整数です")
    else:
        require("seed" not in cast, "cast.seed は seeded 専用です")
    if mode == "section":
        require(music.get("structure", {}).get("sections"), "section には --structure 付きの解析が必要です")
    require(cast.get("references", "selected") in ("selected", "all"), "cast.references は selected / all です")
    mapping = cast.get("refs", {})
    require(
        isinstance(mapping, dict) and set(mapping) <= set(pool), f"{label}: cast.refs は候補画像ごとに指定します"
    )
    for key, refs in mapping.items():
        require(set(strings(refs, key)) <= assets.keys() and key not in refs, f"{label}: 参照先を確認してください")
    from .world import closure

    for key in pool:
        people = set(assets[key]["subjects"])
        require(
            set(panel.get("required", [])) | set(panel.get("expect", {})) <= people <= set(panel["subjects"]),
            f"{label}: {key} の対象が配役と一致しません",
        )
        if cast.get("references") == "all":
            refs = closure(assets, [key, *references(panel, key)])
            images = [
                assets[ref]
                for ref in refs
                if ref != key and assets[ref]["kind"] in ("image", "sheet", "reference", "costume", "expression")
            ]
            covered = {s for image in images for s in image["subjects"]}
            require(
                images and (not people or people & covered) and (people & characters) <= covered,
                f"{label}: {key} に対応する参照画像が必要です",
            )


def references(panel, asset):
    return [*panel.get("refs", []), *panel.get("cast", {}).get("refs", {}).get(asset, [])]


def limits(config, era, rms, start, end, effects=()):
    # Recompute from the immutable analysis; a cached level on a shot is not evidence.
    strength = fmean(rms[start:end])
    band = BANDS[bisect_right((0.20, 0.55, 0.85), strength)]
    ranges: dict[str, tuple[str, ...]] = dict(LIMITS[band])
    if band in ("high", "peak"):
        ranges["fx"] = (*FX, *(name for name in effects if name not in FX))
    constraints = (config.get("bands", {}).get(band, {}), config.get("eras", {}).get(era, {}))
    allowed = {
        k: [v for v in values if all(v in c.get(k, values) for c in constraints)]
        for k, values in ranges.items()
    }
    if end - start == 1:
        allowed["moves"] = ["hold"]
    return {"band": band, "rms": round(strength, 6), "allowed": allowed}


def bind(panel, music, start, ordinal):
    cast = panel["cast"]
    mode = cast["mode"]
    slot = 0
    if mode == "rotate":
        slot = ordinal
    elif mode == "section":
        starts = [row["start"] for row in music["structure"]["sections"]]
        slot = bisect_right(starts, start) - 1
    elif mode == "seeded":
        slot = int(digest([cast["seed"], panel["id"], start]), 16)
    pool = panel["assets"]
    return pool[slot % len(pool)]


def propose(data, music, shots, keep, pinned):
    """Only change a free proposal. Explicit conflicting instructions remain visible to check."""
    panels = {p["id"]: p for p in data["panels"]}
    if "director" not in data and not any("cast" in p for p in panels.values()):
        return
    indices = {}
    for shot in shots:
        start = shot["start"]
        pid = shot["panel"]
        panel = panels[pid]
        ordinal = indices.get(pid, 0)
        indices[pid] = ordinal + 1
        if start in keep:
            continue
        if "cast" in panel and start not in pinned:
            shot["asset"] = bind(panel, music, start, ordinal)
        if "director" in data:
            effects = data.get("effects", ())
            rules = limits(data["director"], panel["era"], music["rms"], start, shot["end"], effects)["allowed"]
            if shot["move"] not in rules["moves"] and shot["direction_basis"] == "music":
                shot.update(move="hold", camera_reason="director")
            if shot["fx"] not in rules["fx"] and shot["effect_reason"] != "instruction":
                shot.update(fx="none", effect_reason="director")


def inspect(note, data, music, panel, shot, ordinal, fixed):
    result: dict = {}
    if "director" in data and 0 <= shot["start"] < shot["end"] <= music["frames"]:
        effects = data.get("effects", ())
        result.update(limits(data["director"], panel["era"], music["rms"], shot["start"], shot["end"], effects))
        result["hooks"] = panel.get("hooks", [])
        for key, values in (("moves", [shot.get("move")]), ("fx", [shot.get("fx")]), ("hooks", result["hooks"])):
            allowed = result["allowed"][key]
            for value in values:
                if value not in allowed:
                    note("error", "director_limit", field=key, actual=value, allowed=allowed, band=result["band"])
    if "cast" in panel:
        mode = panel["cast"]["mode"]
        actual = shot.get("asset")
        expected = fixed or bind(panel, music, shot["start"], ordinal)
        result["cast"] = {"mode": mode, "expected": expected, "actual": actual, "fixed": fixed is not None}
        if actual not in panel["assets"] or (mode in ("fixed", "section") and actual != expected):
            note("error", "cast_binding", expected=expected, actual=actual)
    return result
