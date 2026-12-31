"""Translate sparse points from one provenance-bound shot into a 240 Hz score plan."""

from fractions import Fraction

import numpy as np

from .jobs import check_digest, new_output, read, write
from .motion import MAX_FRAMES, arrays, number, sha256
from .recast import NAMES, read_cues

TRACK = "terpsichore-sway-track/1.0"
FIELDS = {
    "schema_version",
    "source_sha256",
    "shot_id",
    "observations",
    "pins",
    "check",
    "projection",
    "joint",
    "observed_until",
    "limit_m",
    "frequencies_hz",
    "wall",
    "pin_tolerance_mm",
}


def _sealed(ledger, track):
    data = read(ledger / "video_ledger.json")
    src = data["source_provenance"]
    sign = src["creator_signature"]
    if (
        data["schema_version"] != "orpheus-video-ledger/0.1"
        or data["accepted"] is not False
        or src["category"] not in ("self_rendered", "self_ai_storyboard", "licensed_reference")
        or not isinstance(sign, str)
        or not sign.strip()
        or not sign.isprintable()
        or len(sign) > 160
        or check_digest(src["source_sha256"]) != track["source_sha256"]
    ):
        raise ValueError("expected a signed ledger for the same source")
    total = src["total_frames"]
    if type(total) is not int or not 1 <= total <= MAX_FRAMES:
        raise ValueError("invalid frame count")
    fps = Fraction(str(number(src["fps"], "fps", 1, 240))).limit_denominator(100_000)
    anchors = ledger / "key_anchors.npz"
    if sha256(anchors) != data["anchors_sha256"]:
        raise ValueError("anchor hash mismatch")
    if "cameras_sha256" in data and sha256(ledger / "cameras.json") != data["cameras_sha256"]:
        raise ValueError("camera hash mismatch")
    return data, fps, total, arrays(anchors)


def _shot(shots, total, anchors, shot_id):
    if type(shot_id) is not int or not 1 <= shot_id <= len(shots):
        raise ValueError("invalid shot_id")
    cursor = 0
    rows = []
    for i, shot in enumerate(shots, 1):
        first, last = shot["frame_range"]
        if type(first) is not int or type(last) is not int or first != cursor or not first <= last < total:
            raise ValueError("expected contiguous shot ranges")
        if type(shot["shot_id"]) is not int or shot["shot_id"] != i or not 1 <= len(shot["key_anchors"]) <= 3:
            raise ValueError("invalid shot or anchor count")
        previous = first - 1
        for anchor in shot["key_anchors"]:
            k = anchor["frame"]
            if type(k) is not int or not previous < k <= last:
                raise ValueError("anchor out of order or outside shot")
            rows.append((i, k, anchor["pose_id"]))
            previous = k
        cursor = last + 1
    if not all(anchors[name].dtype.kind in "iu" for name in ("frame", "shot_id")):
        raise ValueError("expected integer frame and shot identifiers")
    if cursor != total or any(
        anchors[name].tolist() != [r[i] for r in rows] for i, name in enumerate(("shot_id", "frame", "pose_id"))
    ):
        raise ValueError("shot and anchor tables disagree")
    return shots[shot_id - 1]["frame_range"]


def _unit(values, dim):
    if not isinstance(values, list) or len(values) != dim:
        raise ValueError("expected an axis direction")
    vector = np.array([number(v, "axis", -1, 1) for v in values], dtype=float)
    if abs(np.linalg.norm(vector) - 1) > 1e-6:
        raise ValueError("expected a unit axis")
    return vector


def _projector(spec):
    if spec is None:
        return lambda row: number(row[2], "displacement_m", -100, 100)
    if not isinstance(spec, dict) or set(spec) != {"axis_xy", "metres_per_pixel"}:
        raise ValueError("expected a calibrated pixel projection")
    direction = _unit(spec["axis_xy"], 2)
    scale = number(spec["metres_per_pixel"], "metres_per_pixel", 1e-12, 1.0)

    def relative(row):
        # Both the tracked point and its origin must refer to this frame.
        x, y, ox, oy = (number(v, "pixel", -1e7, 1e7) for v in row[2:])
        return float(np.array([x - ox, y - oy]) @ direction * scale)

    return relative


def _joint_pins(ledger, anchors, shot, joint):
    if not isinstance(joint, dict) or set(joint) != {"name", "axis_xyz"}:
        raise ValueError("joint needs name and axis_xyz")
    direction = _unit(joint["axis_xyz"], 3)
    _, _, rest, poses, confidence = read_cues(ledger)
    j = NAMES.index(joint["name"])
    rows = []
    for i in np.flatnonzero(anchors["shot_id"] == shot):
        if confidence[i, j] <= 0:
            raise ValueError("requested drive joint was not observed on a key")
        rows.append([int(anchors["frame"][i]), -1, float((poses[i, j] - rest[j]) @ direction)])
    return rows


def _points(track, rows, first, last, tick):
    project = _projector(track.get("projection"))
    width = 3 if track.get("projection") is None else 6
    if not isinstance(rows, list) or len(rows) > 14400:
        raise ValueError("expected a list of up to 14400 points")
    converted = []
    for row in rows:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError("expected [frame, link, metres] or [frame, link, x, y, origin_x, origin_y]")
        k, link = row[:2]
        if type(k) is not int or not first <= k <= last or type(link) is not int or not -1 <= link <= 7:
            raise ValueError("point outside the chosen shot or link range")
        converted.append([tick(k), link, float(project(row))])
    return converted


def _options(track, frames):
    """Reject a malformed optional wall or dictionary before publishing a plan."""
    if "pin_tolerance_mm" in track:
        number(track["pin_tolerance_mm"], "pin_tolerance_mm", 0, np.finfo(float).max)
    if "frequencies_hz" in track:
        freqs = track["frequencies_hz"]
        if not isinstance(freqs, list) or not 1 <= len(freqs) <= 40:
            raise ValueError("expected one to forty frequencies")
        for f in freqs:
            if number(f, "frequency", 0.01, 119.99) != round(f, 2):
                raise ValueError("frequencies must be multiples of 0.01 Hz")
        if len(set(freqs)) != len(freqs):
            raise ValueError("duplicate frequencies")
    wall = track.get("wall")
    if wall is not None:
        if not isinstance(wall, dict) or wall.keys() - {"lower_m", "links", "margin_mm"}:
            raise ValueError("invalid wall configuration")
        links = wall["links"]
        if (
            not isinstance(links, list)
            or not links
            or any(type(i) is not int or not 0 <= i < 8 for i in links)
            or len(links) != len(set(links))
        ):
            raise ValueError("expected distinct wall links from 0 to 7")
        if number(wall.get("margin_mm", 2), "margin_mm", 0, np.finfo(float).max) == 0:
            raise ValueError("expected a positive margin")
        lower = wall["lower_m"]
        if isinstance(lower, list):
            previous = -1
            for pair in lower:
                if (
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or type(pair[0]) is not int
                    or not previous < pair[0] <= frames
                ):
                    raise ValueError("expected ordered [tick, metres] knots")
                previous = pair[0]
                number(pair[1], "wall position", -np.finfo(float).max, np.finfo(float).max)
            if previous != frames or lower[0][0] != 0:
                raise ValueError("wall knots must cover tick 0 through the terminal tick")
        else:
            number(lower, "wall position", -np.finfo(float).max, np.finfo(float).max)
    return {k: track[k] for k in ("frequencies_hz", "wall", "pin_tolerance_mm") if k in track}


def _plan(folder, track, anchors, fps, first, last):
    def tick(k):
        return round((k - first) * 240 / fps)

    observed = track.get("observed_until", last)
    if type(observed) is not int or not first <= observed <= last or not 2 <= tick(last + 1) <= 14400:
        raise ValueError("invalid observation cut or shot duration outside 2..14400 ticks")
    if "projection" in track and track["projection"] is None:
        raise ValueError("omit projection when using metres")
    rows = {key: _points(track, track.get(key, []), first, last, tick) for key in ("observations", "pins", "check")}
    if "joint" in track:
        for frame, link, value in _joint_pins(folder, anchors, track["shot_id"], track["joint"]):
            rows["pins"].append([tick(frame), link, value])
    train = rows["observations"] + rows["pins"]
    if any(k >= tick(observed + 1) for k, _, _ in rows["observations"]):
        raise ValueError("future frames may only contain authored pins or withheld checks")
    if len(set(k for k, _, _ in train)) < 2 or len(train) > 14400:
        raise ValueError("need at least two sampled times and at most 14400 training points")
    all_rows = train + rows["check"]
    if len({(k, link) for k, link, _ in all_rows}) != len(all_rows):
        raise ValueError("duplicate time and link")
    if {r[0] for r in train}.intersection(r[0] for r in rows["check"]):
        raise ValueError("withhold all links at check frames")
    spans = {}
    for k, link, _ in train:
        lo, hi = spans.get(link, (k, k))
        spans[link] = min(lo, k), max(hi, k)
    for k, link, _ in rows["check"]:
        lo, hi = spans.get(link, (k, k))
        if k < tick(observed + 1) and not lo < k < hi:
            raise ValueError("withheld interpolation needs a sample on each side on the same link")
    extra = _options(track, tick(last + 1))
    return dict(
        schema_version="daedalus-sway-score/1.0",
        rate=240,
        units="m",
        limit_m=number(track["limit_m"], "limit_m", 1e-12, 100),
        frames=tick(last + 1),
        observed_frames=tick(observed + 1),
        **rows,
        **extra,
    )


def sway(ledger, track, directory):
    with new_output(directory) as folder:
        return _convert(ledger, track, folder)


def _convert(ledger, track, folder):
    hashes = [sha256(ledger / "video_ledger.json"), sha256(track)]
    points = read(track)
    if points["schema_version"] != TRACK or points.keys() - FIELDS:
        raise ValueError(f"expected {TRACK} with known options")
    data, fps, total, anchors = _sealed(ledger, points)
    first, last = _shot(data["shots"], total, anchors, points["shot_id"])
    plan = _plan(ledger, points, anchors, fps, first, last)
    write(folder / "plan.json", plan)
    checksum = sha256(folder / "plan.json")
    if (
        hashes != [sha256(ledger / "video_ledger.json"), sha256(track)]
        or sha256(ledger / "key_anchors.npz") != data["anchors_sha256"]
        or ("cameras_sha256" in data and sha256(ledger / "cameras.json") != data["cameras_sha256"])
    ):
        raise ValueError("ledger or tracking points changed during conversion")
    return dict(
        accepted=False,
        shot_id=points["shot_id"],
        frame_range=[first, last],
        source_sha256=points["source_sha256"],
        ledger_sha256=hashes[0],
        track_sha256=hashes[1],
        anchors_sha256=data["anchors_sha256"],
        plan_sha256=checksum,
        frames=plan["frames"],
        fps=[fps.numerator, fps.denominator],
    )
