"""One source clock, explicit landmark correspondence and visibility for short shots."""

import csv
from dataclasses import astuple, dataclass
from fractions import Fraction

import numpy as np

from .motion import mv, number, numeric, rate, require
from .priors import manual_visibility
from .validation import LANDMARKS

# Point 0 in the fused marks is the eye centre, not the COCO nose.
COCO = {"eye": 0}
for i, part in enumerate(("shoulder", "elbow", "wrist", "hip", "knee", "ankle")):
    COCO.update({f"{part}.L": 5 + 2 * i, f"{part}.R": 6 + 2 * i})
EXTRA = {"neck", *(f"{p}.{s}" for p in ("sole", "toe", "thigh") for s in ("L", "R"))}
COUNTED = {"visible", "proxy", "tracked", "projected"}
EXCLUDED = {"occluded", "missing", "inferred", "weak", "outside"}
HEADER = ["frame", "landmark", "method", "x_px", "y_px", "reason"]


def fields(obj, required, optional=()):
    require(obj, *required)
    if extra := obj.keys() - set(required) - set(optional):
        raise ValueError(f"unknown fields: {sorted(extra)}")


def index(value, name, high=1_000_000):
    if type(value) is not int or not 0 <= value <= high:
        raise ValueError(f"{name} must be a nonnegative integer up to {high}")
    return value


def dimensions(values):
    if (
        not isinstance(values, list)
        or len(values) != 2
        or not all(8 <= index(x, "pixel size", 16384) for x in values)
    ):
        raise ValueError("expected [width, height] in pixels")
    return tuple(values)


def interval(pair, bounds, minimum=1):
    if not isinstance(pair, list) or len(pair) != 2:
        raise ValueError("expected [first, stop) frames")
    a, b = (index(x, "frame") for x in pair)
    if a < bounds[0] or b > bounds[1] or b - a < minimum:
        raise ValueError(f"invalid frame range {pair} within {bounds}, minimum {minimum} samples")
    return a, b


@dataclass(frozen=True)
class Sync:
    frames: range
    fps: Fraction
    pixels: tuple
    model_frames: range
    model_pixels: tuple

    @classmethod
    def parse(cls, source, model):
        fields(source, ["fps", "pixels"], ["window", "beats", "url"])
        if not isinstance(source.get("url", ""), str):
            raise ValueError("source url must be a string, used only for provenance")
        fps, pixels = rate(source["fps"]), dimensions(source["pixels"])
        if ("beats" in source) == ("window" in source):
            raise ValueError("choose either a frame window or a beat window")
        if "beats" in source:
            beat = source["beats"]
            fields(beat, ["first", "count", "bpm", "start_s"])
            if not index(beat["first"], "first beat") or not index(beat["count"], "beats"):
                raise ValueError("first beat and count must be positive")
            t = Fraction(str(number(beat["start_s"], "start_s", 0, 1e6)))
            period = 60 / Fraction(str(number(beat["bpm"], "bpm", 1, 1000)))
            # Round both boundaries independently, ties forward. Never accumulate rounded beat lengths.
            pair = [int((t + k * period) * fps + Fraction(1, 2)) for k in (0, beat["count"])]
        else:
            pair = source["window"]
        a, b = interval(pair, (0, 1_000_000), 3)
        if b - a > 6000:
            raise ValueError("select a continuous shot of at most 6000 frames")
        fields(model, [], ["first_frame", "fps", "pixels"])
        start = index(model.get("first_frame", 0), "model first frame")
        step = rate(model.get("fps", source["fps"])) / fps
        if step.denominator != 1:
            raise ValueError("model fps must be an exact integer multiple of source fps; no frame interpolation")
        stop = start + (b - a) * int(step)
        index(stop, "model stop")
        return cls(
            range(a, b),
            fps,
            pixels,
            range(start, stop, int(step)),
            dimensions(model.get("pixels", source["pixels"])),
        )

    @property
    def bounds(self):
        return self.frames.start, self.frames.stop

    def window(self, pair, minimum=1):
        a, b = interval(pair, self.bounds, minimum)
        return slice(a - self.frames.start, b - self.frames.start)

    def model(self):
        fps = self.fps * self.model_frames.step
        return {
            "first_frame": self.model_frames.start,
            "fps": [fps.numerator, fps.denominator],
            "pixels": list(self.model_pixels),
        }


@dataclass(frozen=True, slots=True)
class Sample:
    method: str = "missing"
    x: float | None = None
    y: float | None = None
    reason: str = ""
    quality: float | None = None
    confidence: float | None = None

    @property
    def counted(self):
        return self.method in COUNTED


EMPTY = Sample()


def inside(x, y, size):
    return y is not None and 0 <= y < size[1] and (x is None or 0 <= x < size[0])


def read_points(path, frames, pixels, *, edits=False):
    tracks = {}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames not in (HEADER, HEADER + ["quality", "confidence"]):
            raise ValueError(f"expected columns {HEADER}, optionally quality,confidence")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"invalid point row {reader.line_num}")
            frame, key, method = int(row["frame"]), row["landmark"], row["method"]
            if frame not in frames or (frame, key) in seen:
                raise ValueError(f"off-clock or duplicate landmark at row {reader.line_num}")
            seen.add((frame, key))
            if key not in COCO and (edits or key not in EXTRA):
                raise ValueError(f"unsupported landmark {key}")
            if method not in COUNTED | EXCLUDED or (
                edits and method not in {"visible", "missing", "inferred", "occluded"}
            ):
                raise ValueError(f"unsupported point method {method}")
            x, y, quality, confidence = (
                float(row[c]) if row.get(c) else None for c in ("x_px", "y_px", "quality", "confidence")
            )
            for v in (quality, confidence):
                if v is not None:
                    number(v, "point reliability", 0, 1)
            if (x is None) != (y is None) and not (x is None and key.startswith("sole.")):
                raise ValueError(f"partial coordinate at row {reader.line_num}")
            if any(v is not None and not np.isfinite(v) for v in (x, y)):
                raise ValueError("nonfinite coordinate")
            if method in COUNTED and not inside(x, y, pixels):
                raise ValueError(f"missing or out-of-frame point at row {reader.line_num}")
            reason = row["reason"]
            if reason.lstrip().startswith(("=", "+", "-", "@")) or any(ord(ch) < 32 for ch in reason):
                raise ValueError("use a plain text reason")
            if edits and method != "visible" and (x is not None or y is not None):
                raise ValueError("excluded edits are masks, leave their coordinates blank")
            samples = tracks.setdefault(key, [EMPTY] * len(frames))
            samples[frames.index(frame)] = Sample(method, x, y, reason, quality, confidence)
    if not tracks:
        raise ValueError("empty landmark file")
    return tracks


def save_points(path, frames, tracks):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER + ["quality", "confidence"])
        for i, frame in enumerate(frames):
            for key in sorted(tracks):
                writer.writerow([frame, key, *astuple(tracks[key][i])])


def _classify_observation(i, j, x, y, xy, quality, conf, visibility, override, pixels, min_quality, min_confidence):
    q = float(quality[i, j])
    c = float(conf[i, j]) if conf is not None else None
    if override is not EMPTY:
        if override.counted:
            if override.x is None or override.y is None:
                raise ValueError("a visible edit needs both image coordinates")
            x, y = override.x, override.y
            xy[i, j] = x, y
        quality[i, j] = float(override.counted)
        visibility[i, j] = 1 if override.counted else -1
        return Sample(override.method, float(x), float(y), override.reason, q, c)
    if visibility is not None and visibility[i, j]:
        method = "visible" if visibility[i, j] == 1 else "inferred"
        if method == "visible" and not inside(x, y, pixels):
            raise ValueError("saved manual position is outside the analysis frame")
        return Sample(method, float(x), float(y), "saved_edit", q, c)
    if not inside(x, y, pixels):
        return Sample("outside", float(x), float(y), "outside_frame", q, c)
    if q < min_quality or (c is not None and c < min_confidence):
        return Sample("weak", float(x), float(y), "low_reliability", q, c)
    return Sample("tracked", float(x), float(y), "", q, c)


def observations(marks, sync, edits, min_quality, min_confidence):
    """Keep measured reliability next to overrides. Missing estimates are still weak priors in the solver."""
    n = len(sync.frames)
    xy = marks["xy"] = numeric(marks, "xy", (n, 17, 2)).astype(float)
    quality = marks["quality"] = numeric(marks, "quality", (n, 17)).astype(float)
    conf = numeric(marks, "net_conf", (n, 17)).astype(float) if "net_conf" in marks else None
    if conf is not None:
        conf[:, 0] = conf[:, 1:3].mean(1)
    for arr in (quality, conf):
        if arr is not None and (arr.min() < 0 or arr.max() > 1):
            raise ValueError("reliability must be in [0, 1]")
    visibility = manual_visibility(marks, quality)
    if edits:
        visibility = marks["manual_visibility"] = (
            np.zeros(quality.shape, np.int8) if visibility is None else visibility.astype(np.int8)
        )
    tracks = {}
    for key, j in COCO.items():
        key_edits = edits.get(key)
        tracks[key] = [
            _classify_observation(
                i, j, x, y, xy, quality, conf, visibility,
                key_edits[i] if key_edits is not None else EMPTY,
                sync.pixels, min_quality, min_confidence,
            )
            for i, (x, y) in enumerate(xy[:, j])
        ]
    return tracks


def projection(data, camera, eye_offset):
    """Project stored actor or retargeted world-space joints. No body-by-body re-alignment."""
    names, positions = data["names"].tolist(), data["points"].astype(float)
    head = names.index("Head")
    rotation = data["rotations"][:, head] if "rotations" in data else data["mat"][:, head, :3, :3].astype(float)
    points = {"eye": positions[:, head] + mv(rotation, eye_offset)}
    for key in COCO:
        if key != "eye":
            part, side = key.split(".")
            points[key] = positions[:, names.index(LANDMARKS[part] + "." + side)]
    return {
        name: [
            Sample("projected" if inside(x, y, camera.pixels) else "outside", float(x), float(y))
            for x, y in camera.project(track)
        ]
        for name, track in points.items()
    }
