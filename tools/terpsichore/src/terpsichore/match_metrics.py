"""Image-plane comparisons. No dynamic alignment, inferred ground contact or artistic score."""

import csv
import re

import numpy as np

from .match_points import COCO, EXTRA, fields, index
from .motion import number


def coordinates(tracks):
    points = {}
    for key, samples in tracks.items():
        points[key] = np.array([(s.x, s.y) if s.counted else (None, None) for s in samples], dtype=float)
    for key in ("eye", "ankle.L", "ankle.R"):
        if key not in points:
            raise ValueError(f"missing calibration landmark: {key}")
    return points


def calibrate(pair, sync, window):
    """Use exactly the same visible reference instants for two fixed origins and lengths."""
    select = np.zeros(len(sync.frames), bool)
    select[sync.window(window, 2)] = True
    candidates = []
    for p in pair:
        mid = (p["ankle.L"] + p["ankle.R"]) / 2
        height = mid[:, 1] - p["eye"][:, 1]
        select &= np.isfinite(height) & np.isfinite(mid).all(axis=1)
        candidates.append((mid, height))
    if select.sum() < 2:
        raise ValueError("calibration needs at least two common frames with eyes and both ankles")
    info = {"window": window, "used": np.array(sync.frames)[select].tolist()}
    normalized = []
    for name, (mid, height), tracks in zip(("reference", "model"), candidates, pair, strict=True):
        origin = mid[select].mean(axis=0)
        span = float(np.median(height[select]))
        if span <= 1:
            raise ValueError("calibrate on an upright pose with the eyes above the ankles")
        info[name] = {"origin_px": origin.tolist(), "body_px": span}
        normalized.append({k: (v - origin) * (100 / span) for k, v in tracks.items()})
    return info, normalized


def angles(p, leg_root):
    def direction(d, vertical):
        value = np.rad2deg(np.arctan2(d[..., 0], vertical * d[..., 1]))
        return np.where(np.linalg.norm(d, axis=-1) > 1e-8, value, np.nan)

    def joint(u, v):
        cross = u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
        angle = np.rad2deg(np.arctan2(abs(cross), (u * v).sum(axis=-1)))
        valid = (np.linalg.norm(u, axis=-1) > 1e-8) & (np.linalg.norm(v, axis=-1) > 1e-8)
        return np.where(valid, angle, np.nan)

    result = {}
    for s in (".L", ".R"):
        for a, b, c in ((leg_root, "knee", "ankle"), ("shoulder", "elbow", "wrist")):
            if {a + s, b + s, c + s} <= p.keys():
                result[b + s] = joint(p[a + s] - p[b + s], p[c + s] - p[b + s])
        if "knee" + s in p:
            result["shin" + s] = direction(p["ankle" + s] - p["knee" + s], 1)
    if {leg_root + ".L", leg_root + ".R"} <= p.keys():
        result["torso"] = direction(p["eye"] - (p[leg_root + ".L"] + p[leg_root + ".R"]) / 2, -1)
    return result


def angle_delta(key, source, model):
    delta = model - source
    if key.startswith("shin.") or key == "torso":
        delta = (delta + 180) % 360 - 180
    return delta


def sensitivity(settings, ref, normalized, angular, root, calibration_ids):
    """Stress-test the annotation coordinates only. Keep visibility, clock and model fixed."""
    fields(settings, ["jitter_px", "trials", "seed"], ["landmarks"])
    width = number(settings["jitter_px"], "jitter_px", 0, 16384)
    trials = index(settings["trials"], "trials", 10000)
    rng = np.random.default_rng(index(settings["seed"], "seed", 2**53 - 1))
    keys = settings.get("landmarks", sorted(ref))
    if (
        not trials
        or not isinstance(keys, list)
        or not keys
        or len(set(keys)) != len(keys)
        or not set(keys) <= ref.keys()
    ):
        raise ValueError("sensitivity needs positive trials and unique reference landmarks")
    n = len(ref["eye"])
    block = max(1, 50000 // n)
    samples = {"positions_pct": {}, "angles_deg": {}}

    def collect(group, key, delta, valid):
        if np.any(valid):
            batches = samples[group].setdefault(key, [])
            batches.append(np.median(delta[:, valid], axis=1))

    for start in range(0, trials, block):
        shape = (min(trials - start, block), n, 2)
        points = {k: np.broadcast_to(v, shape) for k, v in ref.items()}
        for k in keys:
            points[k] = points[k] + rng.uniform(-width, width, shape)
        mid = (points["ankle.L"] + points["ankle.R"]) * 0.5
        origin = mid[:, calibration_ids].mean(axis=1, keepdims=True)
        scale = np.median((mid - points["eye"])[:, calibration_ids, 1], axis=1)
        if np.any(scale <= 1):
            raise ValueError("jitter exceeds upright calibration")
        for key in sorted(ref.keys() & normalized[1].keys()):
            if key.startswith("sole."):
                continue
            error = (points[key] - origin) * (100 / scale[:, None, None]) - normalized[1][key]
            valid = np.isfinite(normalized[0][key] - normalized[1][key]).all(axis=1)
            collect("positions_pct", key, np.linalg.norm(error, axis=-1), valid)
        projected = angles(points, root)
        for key in sorted(angular[0].keys() & angular[1].keys()):
            delta = angle_delta(key, projected[key], angular[1][key])
            valid = np.isfinite(angular[0][key] - angular[1][key])
            collect("angles_deg", key, abs(delta), valid)
    ranges = {
        group: {k: np.percentile(np.concatenate(v), [5, 50, 95]).tolist() for k, v in series.items()}
        for group, series in samples.items()
    }
    return {**settings, "landmarks": keys, "median_p05_p50_p95": ranges}


def summary(values, frames):
    valid = np.isfinite(values)
    n = int(valid.sum())
    if not n:
        return {"n": 0, "median": None, "p90": None, "maximum": None, "peak_frame": None}
    v = values[valid]
    return {
        "n": n,
        "median": float(np.median(v)),
        "p90": float(np.percentile(v, 90)),
        "maximum": float(v.max()),
        "peak_frame": frames[int(np.nanargmax(values))],
    }


def finite(values):
    return [float(x) if np.isfinite(x) else None for x in values]


def table(path, header, records):
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(records)


def event_time(values, event, start):
    """Resolve a sampled event independently on each side. Reject ambiguous or incomplete windows."""
    kind = event["kind"]
    if not np.isfinite(values).any():
        return {"frame": None, "reason": "no_visible_signal"}
    if not np.isfinite(values).all():
        return {"frame": None, "reason": "incomplete_window"}
    if event.get("signal", "").startswith(("shin.", "torso")) and np.any(abs(np.diff(values)) > 180):
        return {"frame": None, "reason": "angular_wrap"}
    if np.ptp(values) <= 1e-8:
        return {"frame": None, "reason": "flat"}
    if kind in ("min", "max"):
        v = values if kind == "max" else -values
        j = int(np.argmax(v))
        a = b = j
        while a > 0 and v[j] - v[a - 1] <= event["tolerance"]:
            a -= 1
        while b + 1 < len(v) and v[j] - v[b + 1] <= event["tolerance"]:
            b += 1
        return {"frame": start + j, "band": [start + a, start + b], "at_boundary": j in (0, len(v) - 1)}

    # Visible downward return only. The sole or ankle is a proxy, never a force measurement.
    top = int(values.argmin())
    height = float(np.median(values[-3:]) - values[top])
    if height < event["min_excursion_px"]:
        return {"frame": None, "reason": "small_excursion", "excursion_px": height}

    def hit(fraction):
        below = values[top:] >= values[top] + height * fraction
        two = np.flatnonzero(below[:-1] & below[1:])
        return start + top + int(two[0]) if len(two) else None

    frame = hit(0.8)
    return {
        "frame": frame,
        "band": [hit(0.65), hit(0.9)],
        "excursion_px": height,
        "reason": "" if frame is not None else "no_sustained_return",
    }


ANGLE_SIGNALS = {"torso", *(f"{part}.{side}" for part in ("elbow", "knee", "shin") for side in ("L", "R"))}


def events_for(events, pair, angular, sync, out):
    results, rows, waves = [], [], []
    seen = set()
    if not isinstance(events, list):
        raise ValueError("events must be an array")
    for event in events:
        fields(event, ["id", "signal", "kind", "window"], ["min_excursion_px", "tolerance"])
        key, signal, kind = event["id"], event["signal"], event["kind"]
        if not isinstance(signal, str):
            raise ValueError("a timing signal must be a landmark or angle name")
        if not re.fullmatch(r"[\w][\w.-]{0,63}", key) or key in seen:
            raise ValueError("event ids must be unique plain identifiers")
        seen.add(key)
        sl = sync.window(event["window"], 4 if kind == "return" else 2)
        start, stop = event["window"]
        traces = []
        axis_index = 0
        empty = np.full(len(sync.frames), np.nan)
        for p, a in zip(pair, angular, strict=True):
            if signal in ANGLE_SIGNALS:
                trace, unit = a.get(signal, empty), "deg"
            elif signal == "spread":
                trace, unit = p["ankle.L"][:, 0] - p["ankle.R"][:, 0], "px"
            else:
                joint, _, axis = signal.rpartition(".")
                if (joint not in COCO and joint not in EXTRA) or axis not in ("x", "y"):
                    raise ValueError(f"unknown timing signal: {signal}")
                axis_index = int(axis == "y")
                trace, unit = p[joint][:, axis_index] if joint in p else empty, "px"
            traces.append(trace[sl])
        if unit == "px":
            # Pixel thresholds refer to the source grid, including for higher-resolution renders.
            scale = sync.pixels[axis_index] / sync.model_pixels[axis_index]
            if scale != 1:
                traces[1] = (traces[1] + 0.5) * scale - 0.5 if signal != "spread" else traces[1] * scale
        if kind == "return":
            if signal not in {"sole.R.y", "sole.L.y", "ankle.L.y", "ankle.R.y"} or "tolerance" in event:
                raise ValueError("return expects vertical ankle or sole coordinates and min_excursion_px")
            number(event["min_excursion_px"], "min_excursion_px", 1e-8, 16384)
        elif kind in ("min", "max") and "min_excursion_px" not in event:
            number(event["tolerance"], "tolerance", 0, 16384)
        else:
            raise ValueError("expected min, max or return and the corresponding threshold")
        ref, model = [event_time(trace, event, start) for trace in traces]
        r, m = ref["frame"], model["frame"]
        df = m - r if m is not None and r is not None else None
        ms = float(df * 1000 / sync.fps) if df is not None else None
        results.append(
            {**event, "unit": unit, "reference": ref, "model": model, "delta_frames": df, "delta_ms": ms}
        )
        native = sync.model_frames[m - sync.frames.start] if m is not None else None
        rows.append(
            [
                key,
                kind,
                signal,
                unit,
                start,
                stop,
                r,
                m,
                df,
                ms,
                native,
                float(r / sync.fps) if r is not None else None,
                float(native / (sync.fps * sync.model_frames.step)) if native is not None else None,
                ref.get("reason"),
                model.get("reason"),
                *ref.get("band", [None, None]),
                *model.get("band", [None, None]),
            ]
        )
        waves.extend(zip([key] * (stop - start), range(start, stop), *map(finite, traces), strict=True))
    table(
        out / "events.csv",
        "id kind signal unit first stop reference_frame model_on_source_frame delta_frames delta_ms model_frame reference_s model_s "
        "reference_reason model_reason reference_low reference_high model_low model_high",
        rows,
    )
    table(out / "signals.csv", "id source_frame reference model", waves)
    return results


def measure(spec, sync, reference, model, out):
    """Write the complete common-clock tables; the viewer uses the very same arrays."""
    n = len(sync.frames)
    pair = [coordinates(t) for t in (reference, model)]
    calibration, normalized = calibrate(pair, sync, spec["calibration"])
    root = spec.get("leg_root", "hip")
    if root not in ("hip", "thigh"):
        raise ValueError("leg_root must be hip or thigh")
    angular = [angles(p, root) for p in pair]
    charts = {}
    report = {"calibration": calibration, "leg_root": root, "positions_pct": {}, "angles_deg": {}}
    table(
        out / "sync.csv",
        "source_frame source_s local_s model_frame model_s",
        (
            [f, float(f / sync.fps), float(i / sync.fps), m, float(m / (sync.fps * sync.model_frames.step))]
            for i, (f, m) in enumerate(zip(sync.frames, sync.model_frames, strict=True))
        ),
    )

    def distances():
        for key in sorted(reference.keys() | model.keys()):
            if key.startswith("sole."):
                continue  # a sole may have only a y coordinate
            a, b = (t.get(key, np.full((n, 2), np.nan)) for t in normalized)
            error = np.linalg.norm(b - a, axis=1)
            report["positions_pct"][key] = summary(error, sync.frames)
            charts[key + " · %B"] = [finite(error)]
            for i, f in enumerate(sync.frames):
                yield [
                    f,
                    sync.model_frames[i],
                    key,
                    int(np.isfinite(error[i])),
                    *finite([*a[i], *b[i], *(b[i] - a[i]), error[i]]),
                ]

    table(
        out / "positions.csv",
        "source_frame model_frame landmark paired ref_x_pct ref_y_pct model_x_pct "
        "model_y_pct dx_pct dy_pct distance_pct",
        distances(),
    )

    def differences():
        for key in sorted(angular[0].keys() | angular[1].keys()):
            a, b = (t.get(key, np.full(n, np.nan)) for t in angular)
            delta = angle_delta(key, a, b)
            report["angles_deg"][key] = summary(abs(delta), sync.frames)
            charts[key + " · °"] = [finite(a), finite(b)]
            for i, f in enumerate(sync.frames):
                yield [
                    f,
                    sync.model_frames[i],
                    key,
                    int(np.isfinite(delta[i])),
                    *finite([a[i], b[i], delta[i], abs(delta[i])]),
                ]

    table(
        out / "angles.csv",
        "source_frame model_frame angle paired ref_deg model_deg delta_deg abs_delta_deg",
        differences(),
    )
    report["events"] = events_for(spec.get("events", []), pair, angular, sync, out)
    if "sensitivity" in spec:
        used = np.array(calibration["used"]) - sync.frames.start
        report["sensitivity"] = sensitivity(spec["sensitivity"], pair[0], normalized, angular, root, used)
    return report, charts
