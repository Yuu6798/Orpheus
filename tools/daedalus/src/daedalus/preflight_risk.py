"""Choose direct frames from projected 3D landmarks before any drawing exists."""

from bisect import bisect_left

import numpy as np

from .preflight_data import row

FAST = 45.714
PEAK = 40.0
PROMINENCE = 4.0
REACH = 80.0
SLOW = 16.0
REVERSAL_MM = 8.0
REVERSAL_PX = 8.0


def _sensors(track):
    # Metre radii approximate footprints for the overlap test, not collision geometry.
    sizes = {
        "Head": 0.10,
        "Chest": 0.15,
        "UpperChest": 0.14,
        "Hips": 0.14,
        "Hand": 0.04,
        "Wrist": 0.04,
        "Forearm": 0.045,
        "Foot": 0.05,
    }
    sensors = {}
    for i, name in enumerate(track.names):
        part = name.removesuffix(".L").removesuffix(".R")
        if part in sizes:
            sensors[name] = track.points[:, i], sizes[part]
    for kind in ("chains", "sway"):
        for _, bones in sorted(track.skeleton.get(kind, {}).items()):
            if bones:
                tip = bones[-1]
                p = (
                    track.carried(tip, track.links[tip]["tail"])
                    if tip in track.links
                    else track.points[:, track.index[tip]]
                )
                sensors[tip] = p, 0.025
    return sensors


def _crossings(screen, radii, speed):
    """Remember the last nonzero depth order. Test each unordered pair once per step."""
    xy, z = screen[..., :2], screen[..., 2]
    left, right = np.triu_indices(z.shape[1], 1)
    prev = z[0, left] - z[0, right]
    order = np.sign(prev)
    for i, step in enumerate(speed):
        now = z[i + 1, left] - z[i + 1, right]
        flip = (order * now < 0) & (np.round(abs(now) * 1000, 9) >= REVERSAL_MM)
        np.sign(now, out=order, where=now != 0)
        active = flip & ((step[left] >= REVERSAL_PX) | (step[right] >= REVERSAL_PX))
        if active.any():
            # A tie at the previous sample puts the crossing at t=0. Older depths
            # establish only the order, never the position of that crossing.
            a, b = left[active], right[active]
            time = prev[active] / (prev[active] - now[active])
            diff = xy[i : i + 2, a] - xy[i : i + 2, b]
            span = radii[i : i + 2, a] + radii[i : i + 2, b]
            at = diff[0] + time[:, None] * (diff[1] - diff[0])
            overlap = (np.linalg.norm(diff, axis=2) <= span).any(0)
            overlap |= np.linalg.norm(at, axis=1) <= span[0] + time * (span[1] - span[0])
            for x, y in zip(a[overlap], b[overlap], strict=True):
                if step[x] < REVERSAL_PX:
                    x, y = y, x
                yield i + 1, int(x), int(y), float(abs(z[i + 1, x] - z[i + 1, y]) * 1000)
        prev = now


def _events(names, screen, radii, keys):
    speed = np.round(np.linalg.norm(np.diff(screen[..., :2], axis=0), axis=2), 9)
    fastest = speed.max(1)
    events = []

    def event(rule, frame, i, sensor, **extra):
        events.append(
            dict(
                rule=rule,
                frame=int(frame),
                interval=int(i),
                sensor=names[sensor],
                speed_px=float(speed[i, sensor]),
                **extra,
            )
        )

    settling = False
    quiet = 0
    for i, maximum in enumerate(fastest):
        sensor = int(speed[i].argmax())
        if maximum >= FAST:
            event("fast_run", i, i, sensor)
            event("fast_run", i + 1, i, sensor)
            settling, quiet = True, 0
        elif settling:
            quiet = quiet + 1 if maximum < SLOW else 0
            event("settling", i + 1, i, sensor, quiet_intervals=quiet)
            settling = quiet < 2
        if 0 < i < len(speed) - 1:
            rise = np.round(speed[i] - np.maximum(speed[i - 1], speed[i + 1]), 9)
            for j in np.flatnonzero((speed[i] >= PEAK) & (rise >= PROMINENCE)):
                event("speed_peak", i + 1, i, int(j), prominence_px=float(rise[j]))
        if keys:
            # A past-only window; recommendations never change the distance to the supplied keys.
            lo = max(i - 2, 0)
            peak = lo + int(fastest[lo : i + 1].argmax())
            idx = bisect_left(keys, i + 1)
            distance = min(abs(i + 1 - k) for k in keys[max(0, idx - 1) : idx + 1])
            reach = float(fastest[peak]) * distance
            if reach >= REACH:
                event(
                    "predicted_reach", i + 1, peak, int(speed[peak].argmax()), key_distance=distance, reach_px=reach
                )
    for frame, a, b, gap in _crossings(screen, radii, speed):
        event("depth_reversal", frame, frame - 1, a, other=names[b], depth_difference_mm=gap)
    events.sort(key=lambda e: (e["frame"], e["rule"], e["sensor"]))
    return events, float(fastest.max())


def interpolation_risk(track, camera, keys, strict):
    check = "interpolation_risk"
    plan = dict(recommended_direct_frames=[], unkeyed_risk_frames=[], events=[])
    if camera is None or track.frames < 2:
        return row(check, "not_run", "need camera and at least two poses"), plan
    sensors = _sensors(track)
    if not sensors:
        return row(check, "not_run", "no projected landmarks"), plan
    points, radius = zip(*sensors.values(), strict=True)
    screen = camera.project(np.stack(points, axis=1))
    if screen is None:
        return row(check, "not_run", "sensor at or behind camera"), plan
    radii = np.broadcast_to(np.asarray(radius) * camera.scale, screen.shape[:2])
    if camera.perspective:
        radii = radii / screen[:, :, 2]
    events, maximum = _events(list(sensors), screen, radii, keys)
    recommended = sorted({e["frame"] for e in events})
    missed = sorted(set(recommended) - set(keys)) if keys else []
    plan.update(recommended_direct_frames=recommended, unkeyed_risk_frames=missed, events=events)
    metrics = dict(
        sensors=list(sensors),
        max_px_per_frame=maximum,
        planned_keys=keys,
        images_opened=0,
        recommended_count=len(recommended),
        unkeyed_count=len(missed) if keys else None,
        predicted_reach="measured" if keys else "not_run",
    )
    if not keys:
        message = f"{len(recommended)} direct frames, need nonempty --keys to measure predicted reach"
        return row(check, "partial", message, metrics), plan
    status = "pass"
    if missed:
        status = "fail" if strict else "warn"
    message = f"{len(recommended)} direct frames, {len(missed)} not planned"
    return row(check, status, message, metrics, [dict(frame=f) for f in missed]), plan
