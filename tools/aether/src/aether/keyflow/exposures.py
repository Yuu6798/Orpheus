"""Reserve exposures from motion alone in a single uninterrupted perspective shot."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from ..contract import canonical


def _traces(tracks, count):
    result = {}
    for name, raw in tracks.items():
        value = np.asarray(raw, dtype=np.float64)
        if (
            not isinstance(name, str)
            or not name
            or value.ndim != 3
            or value.shape[0] != count
            or value.shape[-1] != 3
            or not value.shape[1]
            or not np.isfinite(value).all()
            or (value[..., 2] <= 0).any()
        ):
            raise ValueError("tracks must contain finite pixel coordinates and positive depths in metres")
        result[name] = value
    return result


def step(points):
    return np.linalg.norm(np.diff(points[:, :, :2], axis=0), axis=2)


def exposures(keys, sensors, *, width, focal, fps, last_turn=None, overlap=None, targets=None):
    """Augment sorted keys. Only projected tracks participate in the decision.

    Sensors drive settling, peak-speed and travel checks. Optional extra tracks
    only contribute to depth crossings. Each target has a track of shape (F,3)
    and two positive radii in metres. Frame indices are zero-based.
    """
    keys = list(keys)
    if (
        not sensors
        or len(keys) < 2
        or any(type(i) is not int for i in keys)
        or keys[0] != 0
        or keys != sorted(set(keys))
    ):
        raise ValueError("supply motion sensors and increasing frame indices from zero")
    if (
        type(width) is not int
        or width <= 0
        or not np.isfinite([focal, fps]).all()
        or focal <= 0
        or not 1 <= fps <= 240
    ):
        raise ValueError("invalid image width, focal length or frame rate")
    if last_turn is None:
        last_turn = keys[-1]
    if type(last_turn) is not int or last_turn not in keys:
        raise ValueError("the end of the turn must be a direct exposure")
    count_frames = keys[-1] + 1
    sensors = _traces(sensors, count_frames)
    extra = _traces(overlap or {}, count_frames)
    if set(extra) & sensors.keys():
        raise ValueError("sensor names must be unique")
    speeds = {k: step(v).max(1) for k, v in sensors.items()}
    omega = np.stack(list(speeds.values())).max(0)
    events = []

    def add(f, kind, **why):
        events.append(
            dict(
                f0=int(f),
                reason=kind,
                **{k: (v.item() if isinstance(v, np.generic) else v) for k, v in why.items()},
            )
        )

    # Stay in 3D until every sentinel has settled for two consecutive exposures.
    thresholds = dict(
        settled=width / 40,
        consecutive=2,
        fast=width / 16,
        very_fast=width / 14,
        wide_gap_intervals=5,
        min_prominence=width / 160,
        wide_gap_min=width / 32,
        depth_motion=width / 80,
        min_depth_delta_m=0.008,
        forecast_steps=max(1, round(fps / 10)),
        reach_px=width / 8,
    )
    count = 0
    for i in range(last_turn, count_frames - 1):
        count = count + 1 if omega[i] <= thresholds["settled"] else 0
        add(i + 1, "settling", speed=omega[i], below_run=count, step_from=i)
        if count >= thresholds["consecutive"]:
            break
    for name, v in speeds.items():
        peaks, _ = find_peaks(v, height=thresholds["fast"], prominence=thresholds["min_prominence"])
        for i in peaks:
            # Both ends of a high-velocity step, not a midpoint chosen from an image.
            for j in [i, i + 1]:
                add(j, "speed_peak", sensor=name, speed=v[i], step_from=i)
        for i in np.flatnonzero(v >= thresholds["very_fast"]):
            for j in [i, i + 1]:
                add(j, "fast_run", sensor=name, speed=v[i], step_from=i)
        # A long interval spanning a local extremum merits an anchor even
        # if the speed is less than that of a full-power wrist strike.
        for a, b in zip(keys[:-1], keys[1:], strict=True):
            if b - a < thresholds["wide_gap_intervals"]:
                continue
            extrema, values = find_peaks(
                v[a:b], height=thresholds["wide_gap_min"], prominence=thresholds["min_prominence"] * 0.35
            )
            if len(extrema):
                i = int(a + extrema[values["prominences"].argmax()])
                add(i, "wide_interval_peak", sensor=name, speed=v[i], step_from=i, gap=[a, b])
    # Distance a point could travel from its closest available anchor at
    # the projected peak velocity within the next 100 ms. A peak near a
    # boundary can otherwise be missed by a local-extremum detector.
    for a, b in zip(keys[:-1], keys[1:], strict=True):
        if b == a + 1:
            continue
        idx = np.arange(a + 1, b)
        forecast = np.array([omega[i : min(b, i + thresholds["forecast_steps"])].max() for i in idx])
        reach = np.minimum(idx - a, b - idx) * forecast
        k = reach.argmax()
        if reach[k] >= thresholds["reach_px"]:
            add(int(idx[k]), "peak_reach", gap=[a, b], forecast_px=reach[k], peak_px=forecast[k])
    # Use metric head/chest extents, projected at the joint depth. Require a
    # genuine sign reversal, spatial overlap, depth motion and screen motion.

    tracks = {**sensors, **extra}
    for front, (target, rx, ry) in (targets or {}).items():
        if not isinstance(front, str) or not front:
            raise ValueError("give each target a unique name")
        base = np.asarray(target, dtype=float)
        if (
            base.shape != (count_frames, 3)
            or not np.isfinite(base).all()
            or (base[:, 2] <= 0).any()
            or not np.isfinite([rx, ry]).all()
            or min(rx, ry) <= 0
        ):
            raise ValueError("invalid target projection or radii")
        for name, q in tracks.items():
            dz = q[:, :, 2] - base[:, None, 2]
            delta = np.diff(dz, axis=0)
            axes = (np.array([rx, ry]) * focal / base[:, 2:3])[:, None, :]
            dist = np.linalg.norm((q[:, :, :2] - base[:, None, :2]) / axes, axis=2)
            m = (
                (dz[:-1] * dz[1:] < 0)
                & (abs(delta) >= thresholds["min_depth_delta_m"])
                & (np.minimum(dist[1:], dist[:-1]) < 1)
                & (step(q) >= thresholds["depth_motion"])
            )
            for i, k in zip(*np.nonzero(m), strict=True):
                j = i + int(abs(dz[i + 1, k]) < abs(dz[i, k]))
                add(
                    j,
                    "depth_inversion",
                    sensor=name,
                    index=int(k),
                    against=front,
                    step_from=i,
                    signed_depth_mm=(dz[i : i + 2, k] * 1000).tolist(),
                )
    # Decisions at the same frame can come from several named tracks.
    # Seal them in a total order, independent of mapping insertion order.
    events.sort(key=lambda event: (event["f0"], event["reason"], canonical(event)))
    return sorted(set(keys) | {r["f0"] for r in events}), dict(
        thresholds=thresholds,
        events=events,
        speeds_px_per_frame={k: v.tolist() for k, v in speeds.items()},
        source_counts={k: v.shape[1] for k, v in sensors.items()},
    )
