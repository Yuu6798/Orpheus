"""Draw a ledger's graphic stage and test every foreground sample against projected irises."""

from dataclasses import replace

import numpy as np

from .contract import keys, number
from .raster import BATCH, SUPPORT, TILE, _alpha, _tiles, options


def validate(row):
    keys(row, ("irises", "occluders", "stage_recipe", "face"), "recast")
    for key in ("irises", "occluders"):
        names = row[key]
        if (
            not isinstance(names, list)
            or not all(isinstance(name, str) and name for name in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("expected distinct part names")
    if not row["irises"] or set(row["occluders"]) & set(row["irises"]):
        raise ValueError("iris and foreground parts must be disjoint")
    if not isinstance(row["face"], str) or row["face"] in row["occluders"] + row["irises"]:
        raise ValueError("the face surface must be independent of iris and foreground parts")
    stage = row["stage_recipe"]
    if stage["kind"] not in {"graphic_split", "volumetric_bokeh", "chiaroscuro_rim"}:
        raise ValueError("unknown stage recipe")
    palette = stage["palette_hex"]
    if not isinstance(palette, list) or not 1 <= len(palette) <= 32:
        raise ValueError("expected a graphic palette")
    for color in palette:
        if (
            not isinstance(color, str)
            or len(color) != 7
            or not color.startswith("#")
            or len(bytes.fromhex(color[1:])) != 3
        ):
            raise ValueError("invalid stage colour")
    for name in ("angle_deg", "halftone_pitch_px", "shadow_fill_threshold", "rim_intensity", "iris_emission_gain"):
        if stage.get(name) is not None:
            number(stage[name], name, lower=-180 if name == "angle_deg" else 0, upper=360)


def backdrop(stage, size):
    w, h = size
    palette = np.asarray([list(bytes.fromhex(c[1:])) for c in stage["palette_hex"]], float) / 255
    if stage["kind"] == "volumetric_bokeh":
        return palette[0]
    y, x = np.ogrid[:h, :w]
    if stage["kind"] == "chiaroscuro_rim":
        distance = np.hypot(x + 0.5 - w * 0.5, y + 0.5 - h * 0.48)
        halo = np.clip((0.56 * h - distance) / (0.24 * h), 0, 1)
        return palette[1 % len(palette)] + halo[:, :, None] * (palette[0] - palette[1 % len(palette)])
    a = np.deg2rad(stage.get("angle_deg") or 0)
    d = (y + 0.5 - h / 2) * np.cos(a) - (x + 0.5 - w / 2) * np.sin(a)
    f = np.clip(0.5 + d, 0, 1)
    col = palette[0] + f[:, :, None] * (palette[1 % len(palette)] - palette[0])
    if pitch := stage.get("halftone_pitch_px"):
        t = max(2.0, float(pitch))
        dot = (np.remainder(x, t) - 0.5 * t) ** 2 + (np.remainder(y, t) - 0.5 * t) ** 2
        col[dot < (0.2 * t) ** 2] *= 0.8
    return np.clip(col, 0, 1)


def rim(config, static, char, normals, camera, weights):
    recipe = config["stage_recipe"]
    retro = recipe["kind"] == "chiaroscuro_rim"
    blink = 0.0
    if "relief_axes" in static and "blink" in static["move_names"]:
        blink = float(weights[static["move_names"].tolist().index("blink")])
    if not retro and not blink:
        return char
    iris = np.isin(static["part"], [static["part_names"].tolist().index(n) for n in config["irises"]])
    rgb = ink(recipe, char, normals, camera, iris) if retro else char.rgb.copy()
    if blink:
        closed = np.clip((blink - 0.58) / 0.4, 0, 1)
        rgb[iris] = rgb[iris] * (1 - closed) + np.asarray([0.068, 0.031, 0.096]) * closed
    return replace(char, rgb=rgb)


def ink(recipe, char, normals, camera, iris):
    threshold = number(recipe["shadow_fill_threshold"], "shadow", lower=0, upper=1)
    gain = number(recipe["rim_intensity"], "rim", lower=0, upper=12)
    eye = number(recipe["iris_emission_gain"], "iris emission", lower=0, upper=12)
    light = np.clip(normals @ camera.basis[:, 0] * 0.88 - normals @ camera.basis[:, 1] * 0.36, 0, 1)
    edge = np.clip((light - threshold) / max(0.01, 1 - threshold), 0, 1)
    rgb = 0.017 * char.rgb + gain * (edge**2)[:, None] * [1, 0.28, 0.17]
    rgb[iris] = eye * char.rgb[iris]
    return rgb


def rays(size, ids, uv, cov):
    if not len(ids):
        return
    w, h = size
    grid = np.indices((TILE, TILE)).transpose(1, 2, 0)[:, :, ::-1] + 0.5
    for x, y, index in _tiles(uv[ids], cov[ids], size):
        yield (x, y), grid[: h - y, : w - x].reshape(-1, 2) + [x, y], ids[index]


def face_test(size, tiles, face, uv, cov, inverse, alpha, z):
    """Keep a rear view intact even if the iris splats themselves are in the frustum."""
    if not tiles or not len(face):
        return
    xy = np.asarray(list(tiles))
    extent = SUPPORT * np.sqrt(cov[face].diagonal(axis1=1, axis2=2))
    hit = np.all((uv[face] + extent >= xy.min(axis=0)) & (uv[face] - extent <= xy.max(axis=0) + TILE), axis=1)
    for key, points, rows in rays(size, face[hit], uv, cov):
        if key not in tiles:
            continue
        near, far = tiles[key]
        rows = rows[z[rows] < far.max()]
        trans = np.ones(len(points))
        for first in range(0, len(rows), BATCH):
            group = rows[first : first + BATCH]
            a = _alpha(points, uv[group], inverse[group], alpha[group])
            trans *= np.prod(1 - np.where(z[group, None] < near, a, 0), axis=0)
        far[trans <= 0.5] = 0


class Iris:
    """Build a depth bound only on tiles touched by an iris after exposure, focus and clipping."""

    def __init__(self, config, static):
        names = static["part_names"].tolist()
        self.eyes = np.isin(static["part"], [names.index(n) for n in config["irises"]])
        self.face = static["part"] == names.index(config["face"])
        self.occluders = np.isin(static["part"], [names.index(n) for n in config["occluders"]])
        if not self.eyes.any() or not self.face.any():
            raise ValueError("no face or iris samples in the model")
        self.tiles = {}
        self.blocked = 0
        self.remaining = 0

    def project(self, size, order, uv, cov, inverse, alpha, z):
        self.tiles.clear()
        self.blocked = self.remaining = 0
        # All fields and the room follow the actor in Gaussians.join.
        char = order < len(self.eyes)
        selected = np.flatnonzero(char)
        ids = selected[self.eyes[order[char]]]
        self.candidates = ~char
        self.candidates[char] = self.occluders[order[char]]
        self.count = len(ids)
        self.hidden = 0
        w, h = size
        self.defer = np.zeros(((h + TILE - 1) // TILE, (w + TILE - 1) // TILE), bool)
        bounds = {}
        for key, points, index in rays(size, ids, uv, cov):
            limit = np.zeros(len(points))
            near = np.full(len(points), np.inf)
            for first in range(0, len(index), BATCH):
                rows = index[first : first + BATCH]
                a = _alpha(points, uv[rows], inverse[rows], alpha[rows])
                limit = np.maximum(limit, np.max(np.where(a > 0, z[rows, None], 0), axis=0))
                near = np.minimum(near, np.min(np.where(a > 0, z[rows, None], np.inf), axis=0))
            if limit.any():
                bounds[key] = (near, limit)
        before = sum(np.count_nonzero(b[1]) for b in bounds.values())
        face_test(size, bounds, selected[self.face[order[char]]], uv, cov, inverse, alpha, z)
        for (x, y), (_, limit) in bounds.items():
            if limit.any():
                self.tiles[x, y] = limit
                self.defer[y // TILE, x // TILE] = True
        self.hidden = int(before - sum(np.count_nonzero(v) for v in self.tiles.values()))

    def protect(self, limit, alpha, batch, z, active):
        # Front-to-back order is unchanged. Reject only covered rays ahead of
        # the eye. The test includes equal-depth ties and all CoC/blur wings.
        rows = self.candidates[batch]
        if not rows.any():
            return
        overlap = rows[:, None] & (z[batch, None] <= limit[active][None, :])
        self.blocked += int(np.count_nonzero(alpha[overlap]))
        alpha[overlap] = 0

    def audit(self, limit, alpha, batch, z, active):
        # Check surviving positive opacity independently of the rejection mask.
        i, j = np.nonzero(alpha > 0)
        ids = batch[i]
        self.remaining += int(np.count_nonzero(self.candidates[ids] & (z[ids] <= limit[active][j])))

    def report(self):
        return dict(
            iris_splats=self.count,
            iris_pixels=sum(int(np.count_nonzero(p)) for p in self.tiles.values()),
            hidden_by_face_pixels=self.hidden,
            suppressed_samples=self.blocked,
            remaining_samples=self.remaining,
        )


def film_options(data, static, camera):
    opts = options(data)
    if "recast" in data:
        config = data["recast"]
        opts.update(iris=Iris(config, static), background_rgb=backdrop(config["stage_recipe"], camera.size))
    return opts
