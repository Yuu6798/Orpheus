"""One set of lighting and outline decisions for the viewer and the model3d look operations."""

import math

import numpy as np

from .finish import finish
from .paint import GROUPS, KINDS, colour

DIRECTIONS = {"face": [-12, 38], "hair": [-20, 48], "body": [-28, 42], "legs": [-20, 39]}
SKIN = ("depth", "red", "sheen", "edge")


def rim_settings(row, parts=None):
    allowed = {"kind", "shadow_fill_threshold", "rim_intensity", "iris_emission_gain", "iris_parts"}
    if not isinstance(row, dict) or set(row) - allowed or row.get("kind", "chiaroscuro_rim") != "chiaroscuro_rim":
        raise ValueError("invalid chiaroscuro_rim settings")
    iris = row.get("iris_parts", [])
    if (
        not isinstance(iris, list)
        or len(iris) > 2
        or not all(isinstance(n, str) and n for n in iris)
        or len(set(iris)) != len(iris)
        or (parts is not None and not set(iris) <= set(parts))
    ):
        raise ValueError("expected at most two named iris parts")
    out = dict(iris_parts=iris)
    for key, default, high in (
        ("shadow_fill_threshold", 0.82, 1),
        ("rim_intensity", 2.4, 12),
        ("iris_emission_gain", 3.5, 12),
    ):
        value = row.get(key, default)
        if type(value) not in (int, float) or not 0 <= value <= high:
            raise ValueError(f"invalid chiaroscuro_rim {key}")
        out[key] = value
    return out


def chiaroscuro_rim(pigment, lit, facing, iris, settings):
    """Linear RGB reference for the beauty pass. Only visible iris coverage emits."""
    cfg = rim_settings(settings)
    x = np.clip((np.asarray(lit) - cfg["shadow_fill_threshold"] + 0.04) / 0.08, 0, 1)
    level = 0.012 + 0.988 * x * x * (3 - 2 * x)
    edge = (1 - np.clip(np.abs(facing), 0, 1)) ** 3 * cfg["rim_intensity"]
    coverage = np.clip(np.asarray(iris, float), 0, 1)
    rgb = np.asarray(pigment, float)
    shaded = rgb * level[..., None] + edge[..., None] * np.array([1.0, 0.42, 0.15])
    return shaded * (1 - coverage[..., None]) + rgb * cfg["iris_emission_gain"] * coverage[..., None]


def linear_rgb(color):
    rgb = np.array(colour(color)) / 255
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).tolist()


def light_direction(angles):
    yaw, pitch = map(math.radians, angles)
    if abs(pitch) > math.pi / 2:
        raise ValueError("light elevation outside [-90, 90]")
    return [math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch), math.sin(pitch)]


def styles(names, own, materials, look, size):
    """Light and outline in numbers, a row for every part: own are the materials of the parts called names.

    style  its group, its kind, onto which groups it casts (a bit for each), and how wide its line is in metres
    ink    the colour of the line in linear light, and how much deeper than the surface it lies in metres
    ramp   the band between light and shade, and whether only shadows count, and whether no light counts at all
    skin   the options of skin, 1 where none is given
    shade  what the shade leaves of a colour
    rect   where its paint begins and how far it goes, across and up, in a picture of size (width, height) or its own
    """
    lit, line = look["lit"], look["toon"]["outline"]
    rows: dict = dict(style=[], ink=[], ramp=[], skin=[], shade=[], rect=[])
    w, h = size
    for name, material, mask in zip(names, own, look["shadow_masks"], strict=True):
        info, dry = materials[material], lit.get("painted", {}).get(material, {})
        wet = lit.get("skin", {}).get(material, {})
        width, sink = (line.get(k, {}).get(name, 0) * 0.001 for k in ("widths", "sinks"))
        rows["style"].append([GROUPS.index(info["group"]), KINDS.index(info["kind"]), mask, width])
        rows["ink"].append([*line["colors"].get(name, [0, 0, 0]), sink])
        bare = int(material in lit.get("unlit", {}))
        rows["ramp"].append([*dry.get("band", [0.30, 0.42]), int("shadow_only" in dry), bare])
        rows["skin"].append([wet.get(k, 1) for k in SKIN])
        rows["shade"].append(info.get("shade", [0.68, 0.68, 0.79]))
        x, y, r, b = info["rect"]
        strip = [(x + 0.5) / w, (h - b + 0.5) / h, (r - x - 1) / w, (b - y - 1) / h]
        rows["rect"].append([0, 0, 1, 1] if "image" in info else strip)
    return {key: np.array(row, float) for key, row in rows.items()}


def lighting(parts, materials, spec):
    look = spec.get("look", {})
    allowed = {
        "directions",
        "lights",
        "outlines",
        "ink",
        "face_blockers",
        "brow_alpha",
        "brow_distance_m",
        "turn_deg",
        "finish",
        "chiaroscuro_rim",
    }
    if bad := sorted(set(look) - allowed):
        raise ValueError(f"unknown look settings: {bad}")
    for key in ("directions", "lights", "outlines"):
        if not isinstance(look.get(key, {}), dict):
            raise ValueError(f"look.{key} must be an object")
    directions = DIRECTIONS | look.get("directions", {})
    if set(directions) != set(GROUPS):
        raise ValueError("unknown light group")
    settings = look.get("lights", {})
    if set(settings) - set(GROUPS):
        raise ValueError("unknown light settings")
    overrides = look.get("outlines", {})
    ink = look.get("ink", "#161d29")
    available = {p.part_id for p in parts}
    if set(overrides) - available:
        raise ValueError("missing outline mesh")
    casters = {"face": look.get("face_blockers", [])}
    for group, item in settings.items():
        if not isinstance(item, dict) or set(item) - {"angle_deg", "resolution_m", "filter_px", "blockers"}:
            raise ValueError("unsupported shadow light option")
        if item.get("angle_deg", 0) < 0 or item.get("resolution_m", 1) <= 0 or item.get("filter_px", 0) < 0:
            raise ValueError("invalid shadow light size")
        if "blockers" in item:
            if group == "face" and "face_blockers" in look:
                raise ValueError("set face blockers only once")
            if not item["blockers"]:
                raise ValueError("use an explicit nonempty list of blockers")
            casters[group] = item["blockers"]
    if any(not isinstance(names, list) or set(names) - available for names in casters.values()):
        raise ValueError("missing shadow caster")
    blockers = casters["face"]
    receivers = {k: [] for k in GROUPS}
    widths, sinks, over, painted, skin, unlit, cap = {}, {}, {}, {}, {}, {}, []
    masks = []
    colors = {}
    for p in parts:
        material = p.material
        entry = materials[material]
        group, kind = entry["group"], entry["kind"]
        name = p.part_id
        if name in blockers and group != "hair":
            raise ValueError("only marked fringe and hair accessories may cast onto face")
        line = overrides.get(name, {})
        if not isinstance(line, dict) or set(line) - {"width_mm", "ink", "sink_mm"}:
            raise ValueError("outline overrides accept width_mm, ink and sink_mm")
        width = line.get("width_mm", entry.get("width_mm", 1.5))
        if not 0 <= width <= 100:
            raise ValueError("outline width outside range")
        if p.line_width.any() and width:
            widths[name] = width
            colors[name] = linear_rgb(line.get("ink", entry.get("ink", ink)))
            # A line that lies deeper than its surface only shows where nothing is close behind: around the whole thing
            sink = line.get("sink_mm", entry.get("sink_mm", 0))
            if isinstance(sink, bool) or not isinstance(sink, (int, float)) or not 0 <= sink <= 100:
                raise ValueError("outline sink_mm outside [0, 100]")
            if sink:
                sinks[name] = sink
        mask = sum(1 << i for i, g in enumerate(GROUPS) if g not in casters or name in casters[g])
        masks.append(0 if kind == "over" else mask)
        if kind == "over":
            over[name] = dict(
                alpha=look.get("brow_alpha", 0.72),
                distance_m=look.get("brow_distance_m", 0.14),
                bone="Head",
                turn_deg=look.get("turn_deg", [35, 70]),
            )
            unlit[material] = 1
        elif entry.get("unlit", False) or (group == "face" and not blockers and kind != "matcap"):
            unlit[material] = 1
        else:
            receivers[group].append(name)
            if kind == "matcap":
                cap.append(material)
            elif kind == "skin":
                amounts = entry.get("skin", {})
                if (
                    not isinstance(amounts, dict)
                    or set(amounts) - set(SKIN)
                    or any(v < 0 for v in amounts.values())
                ):
                    raise ValueError("skin accepts nonnegative depth, red, sheen and edge")
                skin[material] = {"light": group + "_sun", **amounts}
            else:
                band = entry.get("band", [0.30, 0.42])
                if len(band) != 2 or not band[0] < band[1]:
                    raise ValueError("painted band needs increasing thresholds")
                settings_for_material = dict(shade=entry.get("shade", [0.68, 0.68, 0.79]), band=band)
                if entry.get("shadow_only", True):
                    settings_for_material["shadow_only"] = group + "_sun"
                painted[material] = settings_for_material
    links = {}
    for group, items in receivers.items():
        if not items:
            continue
        light = dict(receivers=items, **{"from": directions[group]}, **settings.get(group, {}))
        if group == "face" and blockers:
            light["blockers"] = blockers
        links[group + "_sun"] = light
    lit: dict = dict(meshes=[p.part_id for p in parts], texture="DaedalusBaseColor")
    if links:
        lit["shadow_lights"] = links
    for name, values in (
        ("over", over),
        ("painted", painted),
        ("matcap", sorted(set(cap))),
        ("skin", skin),
        ("unlit", unlit),
    ):
        if values:
            lit[name] = values
    angle = look.get("turn_deg", [35, 70])
    if not (0 <= look.get("brow_alpha", 0.72) <= 1 and look.get("brow_distance_m", 0.14) > 0):
        raise ValueError("invalid brow overlay")
    if len(angle) != 2 or not 0 <= angle[0] < angle[1] <= 90:
        raise ValueError("invalid eyebrow fade")
    finished = finish(look.get("finish"))
    drama = rim_settings(look["chiaroscuro_rim"], available) if "chiaroscuro_rim" in look else None
    return dict(
        lights=[light_direction(directions[k]) for k in GROUPS],
        shadow_masks=masks,
        ink=(np.array(colour(ink)) / 255).tolist(),
        brow=dict(
            alpha=look.get("brow_alpha", 0.72),
            distance_m=look.get("brow_distance_m", 0.14),
            cosines=[math.cos(math.radians(t)) for t in angle],
        ),
        toon=dict(
            meshes=[],
            outline=dict(
                meshes=list(widths),
                widths=widths,
                width_attribute="line",
                colors=colors,
                **({"sinks": sinks} if sinks else {}),
            ),
        ),
        lit=lit,
        **({} if drama is None else dict(chiaroscuro_rim=drama)),
        **({} if finished is None else dict(finish=finished)),
    )
