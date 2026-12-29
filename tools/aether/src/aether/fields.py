"""Analytic world-space FX. Frame time and point index are the only animation inputs."""

import math
from bisect import bisect_left
from dataclasses import replace

import numpy as np

from .contract import keys, number, vector
from .lighting import unit
from .predict import RATES, Flow, Paths, advance, shoot
from .raster import Gaussians, MoteGuard
from .skin import array, names

GOLDEN_ANGLE = np.pi * (3 - np.sqrt(5))
# Default radius, height, standard deviation, peak opacity and RGB.
DEFAULTS = {
    "aura_shell": (0.56, 1.9, 0.026, 0.24, [0.39, 0.91, 1.0]),
    "ribbon_trail": (0.65, 0.9, 0.023, 0.6, [1.0, 0.65, 0.22]),
    "mist_volume": (2.0, 1.4, 0.16, 0.09, [0.38, 0.48, 0.71]),
    "falling_petals": (3.5, 3.0, 0.014, 0.92, [1.0, 0.53, 0.44]),
    "bokeh_motes": (2.3, 2.2, 0.018, 0.8, [1.0, 0.85, 0.51]),
}


def halton(n, base):
    index = np.arange(1, n + 1)
    out = np.zeros(n)
    ratio = 1.0
    while index.any():
        index, digit = np.divmod(index, base)
        ratio /= base
        out += ratio * digit
    return out


def _outer(axis):
    return axis[:, :, None] * axis[:, None, :]


def _aura(i, phase, radius, height, sigma):
    # Fibonacci sphere with an ellipsoidal tangent footprint.
    z = 1 - 2 * (i + 0.5) / len(i)
    phi = i * GOLDEN_ANGLE + 0.7 * phase
    r = np.sqrt(1 - z * z)
    normal = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])
    size = np.array([radius, radius, height / 2])
    points = normal * size * (1 + 0.045 * np.sin(3 * phi + phase))[:, None]
    cov = sigma**2 * (np.eye(3) - 0.75 * _outer(unit(normal / size)))
    return points, cov, 0.55 + 0.45 * np.cos(2 * phase + phi) ** 2


def trail_history(shots, camera, duration):
    """Keep the interpolating predecessor at the lower bound, without crossing a cut."""
    index = bisect_left(shots, camera.T, key=lambda c: c.T)
    start = index
    while start and shots[start].seconds > camera.seconds - duration and shots[start - 1].shot_id == camera.shot_id:
        start -= 1
    return shots[start : index + 1]


def _trail(i, time, speed, radius, height, sigma, duration, shots, camera):
    u = (i + 0.5) / len(i)
    times = time - u * duration
    phi = 5.0 * times * speed
    points = np.column_stack([radius * np.cos(phi), radius * np.sin(phi), height * 0.5 * np.sin(0.62 * phi)])
    # Interpolate within this run only. Earlier uses of the same ID after
    # another cut are unrelated. np.interp clamps to the first dancer position.
    segment = trail_history(shots, camera, duration)
    history = np.array([c.dancer for c in segment])
    clock = [c.seconds for c in segment]
    points += np.column_stack([np.interp(times, clock, x) for x in history.T]) - camera.dancer
    step = np.gradient(points, axis=0) if len(i) > 1 else np.zeros_like(points)
    cov = (sigma * (1 - 0.6 * u))[:, None, None] ** 2 * np.eye(3) + 0.55 * _outer(step)
    return points, cov, (1 - u) ** 1.5


def _volume(n, phase, radius, height, sigma, mist):
    u, v, w, size = [halton(n, base) for base in (2, 3, 5, 7)]
    angle = 2 * np.pi * u + phase * (0.15 if mist else 0.07)
    r = radius * np.sqrt(v)
    if mist:
        z = w - 0.5 + 0.08 * np.sin(angle * 2 + phase)
        alpha = 0.55 + 0.45 * np.cos(angle + phase) ** 2
        shape = [1.5, 1.0, 0.48]
    else:
        z = (w + 0.13 * phase) % 1 - 0.5
        alpha = np.cos(np.pi * z) ** 2 * (0.45 + 0.55 * np.sin(angle * 3 - phase) ** 2)
        shape = [1.0, 1.0, 1.0]
    points = np.column_stack([r * np.cos(angle), r * np.sin(angle), height * z])
    cov = (sigma * (0.45 + size))[:, None, None] ** 2 * np.diag(np.square(shape))
    return points, cov, alpha


def _blade():
    """A unit petal, with a cleft at the tip. Sample coverage at the curved boundary."""
    x, y = np.mgrid[-10:11, -7:8] * 0.148
    t = (x + 1.52) / 3.04
    width = np.sqrt(t * (1 - t)) * (1.05 + 1.36 * t)
    coverage = np.clip(0.5 + (width - np.abs(y)) / 0.155, 0, 1)
    coverage *= np.clip(0.5 + (0.965 + 1.38 * np.abs(y) - x) / 0.156, 0, 1)
    keep = coverage > 0.05
    # Sample zero always follows the solved anchor, even as the petal turns edge-on.
    center = np.argmin((x * x + y * y)[keep])
    x, y, coverage = (np.roll(values[keep], -center) for values in (x, y, coverage))
    height = 0.115 * x**2 - 0.255 * y**2 + 0.095 * x * y + 0.05 * y
    normal = np.column_stack((-0.23 * x - 0.095 * y, 0.51 * y - 0.095 * x - 0.05, np.ones_like(x)))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    cov = 0.116**2 * np.eye(3) + (0.037**2 - 0.116**2) * _outer(normal)
    shade = 0.55 + 0.23 * x + 0.13 * y + 0.17 * (y / 0.9) ** 2
    vein = 0.21 * np.exp(-((y / 0.125) ** 2) - ((x + 0.49) / 0.95) ** 2)
    tint = np.column_stack((0.72 + 0.29 * shade, 0.21 + 1.38 * shade + vein, 0.26 + 1.36 * shade + vein))
    return np.column_stack((x, y, height)), cov, tint, 0.75 * coverage


def _target_petals(blade, centers, axes, color, opacity):
    local, shape, tint, coverage = blade
    mu = centers[:, None, :] + local @ axes.transpose(0, 2, 1)
    cov = axes[:, None] @ shape @ axes[:, None].transpose(0, 1, 3, 2)
    rgb = np.broadcast_to(tint * color, mu.shape)
    alpha = opacity[:, None] * coverage
    return Gaussians(mu.reshape(-1, 3), cov.reshape(-1, 3, 3), rgb.reshape(-1, 3), alpha.ravel())


class Petals:
    """Targeted flights and a continuously replenished volume in world space."""

    def __init__(self, config, wind, fps):
        goals = config.get("targets", [])
        if not isinstance(goals, list):
            raise ValueError("falling_petals.targets must be a list")
        times, xyz = [], []
        for goal in goals:
            keys(goal, ("T", "position_m"), "petal target")
            if type(goal.get("T")) is not int or not 1 <= goal["T"] <= np.iinfo(np.int64).max:
                raise ValueError("petal target T must be a positive integer")
            times.append(goal["T"])
            xyz.append(vector(goal.get("position_m"), 3, "petal target position_m"))
        if wind is None and "wind_coupling" in config:
            raise ValueError("field.wind_coupling requires wind")
        self.count = config.get("count", len(goals) or 128)
        if type(self.count) is not int or self.count < 1 or self.count < len(goals):
            raise ValueError("falling_petals count must be positive and cover all targets")
        self.fps = fps
        self.frames = np.asarray(times, dtype=np.int64)
        self.flow = Flow(
            wind,
            number(config.get("wind_coupling", 1), "wind_coupling", lower=0),
            number(config.get("fall_mps", 0.42), "fall_mps", lower=0),
        )
        # Only two generations can be alive at once. Index by absolute time so
        # skipping reused frames cannot change the origin or the integration.
        n = self.count - len(goals)
        self.center = np.array(vector(config.get("offset_m", [0, 0, 0]), 3, "offset_m"))
        radius, height, *_ = DEFAULTS["falling_petals"]
        self.radius = number(config.get("radius_m", radius), "radius_m", positive=True)
        self.height = number(config.get("height_m", height), "height_m", positive=True)
        self.targets, self.report = shoot(self.flow, np.asarray(xyz), (self.frames - 1) / fps)
        for row in self.report:
            row["T"] = times[row["particle"]]
        self.seed = halton(n, 2), halton(n, 3), halton(n, 5)
        self.phase = 2 * halton(n, 7)
        self.cycles: dict[int, Paths] = {}
        self.blade = _blade() if goals else None

    def _ambient(self, cycle):
        u, v, w = self.seed
        angle = math.tau * u + GOLDEN_ANGLE * cycle
        r = self.radius * np.sqrt(v)
        top = self.height * ((w + cycle * GOLDEN_ANGLE / math.tau) % 1) + self.flow.fall
        start = self.center + np.column_stack([r * np.cos(angle), r * np.sin(angle), top])
        born = 2 * cycle + self.phase
        grid = advance(self.flow, start, born, RATES[0])
        return Paths(np.arange(len(self.frames), self.count), born, grid)

    def at(self, T, *, reference=None):
        world = np.empty((self.count, 3))
        ages = np.empty(self.count)
        for paths in self.targets:
            # Exactly 1.0 on the target frame even for 30000/1001 fps.
            age = 1 + (T - self.frames[paths.ids]) / self.fps
            paths.sample(self.flow, age, world)
            ages[paths.ids] = age
        if len(self.phase):
            time = (T - 1) / self.fps
            # Match the same petal across an exposure. A recycled index
            # belongs to another flight, potentially metres away.
            clock = time if reference is None else (reference - 1) / self.fps
            current = math.floor(clock / 2)
            self.cycles = {k: p for k, p in self.cycles.items() if k in (current - 1, current)}
            new = clock - self.phase >= 2 * current
            for k, mask in ((current - 1, ~new), (current, new)):
                if not mask.any():
                    continue
                if k not in self.cycles:
                    self.cycles[k] = self._ambient(k)
                paths = self.cycles[k]
                ids = np.flatnonzero(mask)
                age = time - paths.born[ids]
                paths.sample(self.flow, age, world, ids)
                ages[paths.ids[ids]] = age
        visibility = np.clip(np.minimum(ages, 2 - ages) / 0.18, 0, 1)
        return world, visibility**2 * (3 - 2 * visibility)


def _petals(plan, camera, speed, sigma, color, opacity, keepout, reference):
    """Precess each thin petal around its long axis, without displacing its anchor."""
    world, weight = plan.at(camera.T, reference=reference)
    if keepout is not None:
        # Fade the entire blade at once. Moving its surface samples would
        # distort the petal and invalidate the verified target position.
        anchor, keep = keepout
        weight *= np.minimum(1, np.linalg.norm(world - anchor, axis=1) / keep) ** 2
    n = plan.count
    phase = 2 * np.pi * halton(n, 11)
    spin = camera.seconds * speed * (2.4 + 2.8 * halton(n, 13))
    phi = phase + spin
    tilt = 0.64 * np.sin(1.37 * spin + phase)
    roll = 0.9 + 1.2 * np.sin(0.73 * spin - phase)
    c, s = np.cos(phi), np.sin(phi)
    ct, st = np.cos(tilt), np.sin(tilt)
    cr, sr = np.cos(roll), np.sin(roll)
    u = np.column_stack([ct * c, ct * s, st])
    v = np.column_stack([-cr * s - sr * st * c, cr * c - sr * st * s, sr * ct])
    # The freely falling background needs just one thin ellipsoid per petal.
    k = len(plan.frames)
    alpha = opacity * weight
    targets = None
    if k:
        axes = sigma * np.stack((-u[:k], v[:k], -np.cross(u[:k], v[:k])), axis=2)
        targets = _target_petals(plan.blade, world[:k], axes, color, alpha[:k])
        if k == n:
            return targets
    u, v = u[k:], v[k:]
    thickness = 0.11**2
    cov = sigma**2 * (thickness * np.eye(3) + (1 - thickness) * _outer(u) + (0.48**2 - thickness) * _outer(v))
    ambient = Gaussians(world[k:], cov, np.broadcast_to(color, (n - k, 3)), alpha[k:] * (0.76 + 0.24 * cr[k:] ** 2))
    return Gaussians.join(targets, ambient) if targets is not None else ambient


def _face_guard(settings, camera, static, positions, n):
    """Track the deformed part in metres, independent of framing and the camera's focus target."""
    keys(settings, ("part", "radius_m", "fade_m", "offset_m", "strength"), "face_guard")
    part = settings.get("part")
    if static is None or positions is None or not isinstance(part, str) or not part:
        raise ValueError("face_guard needs a character and a part name")
    labels = names(static, "part_names").tolist()
    if part not in labels:
        raise ValueError(f"unknown face_guard part: {part}")
    indices = array(static, "part", (len(positions),), integer=True)
    selected = (indices == labels.index(part)) & (static["feather"] == 0)
    if not selected.any():
        raise ValueError(f"no surface samples for face_guard part: {part}")
    radius = number(settings.get("radius_m"), "face_guard.radius_m", positive=True)
    fade = number(settings.get("fade_m", radius / 2), "face_guard.fade_m", positive=True)
    strength = number(settings.get("strength", 1), "face_guard.strength", lower=0, upper=1)
    offset = vector(settings.get("offset_m", [0, 0, 0]), 3, "face_guard.offset_m")
    anchor = positions[selected].mean(axis=0) + offset
    return _sightline(camera, n, anchor, radius, fade, strength)


def _sightline(camera, n, anchor, radius, fade, strength):
    """Protect the projected disk even when a defocused particle outside it overlaps the sightline."""
    local = (anchor - camera.position) @ camera.basis
    if local[2] <= 0 or strength == 0:
        return ()
    scale = camera.focal / local[2]
    center = camera.principal + local[:2] * scale
    return (MoteGuard(0, n, center, local[2], radius * scale, fade * scale, fade, strength),)


def field(config, camera, shots, *, static=None, positions=None, wind=None, petals=None, reference=None):
    keys(
        config,
        (
            "kind",
            "count",
            "color",
            "radius_m",
            "height_m",
            "sigma_m",
            "opacity",
            "speed",
            "offset_m",
            "trail_s",
            "face_guard",
            "keepout_radius_m",
            "keepout_offset_m",
            "wind_coupling",
            "targets",
            "fall_mps",
        ),
        "field",
    )
    if wind is None and "wind_coupling" in config:
        raise ValueError("field.wind_coupling requires wind")
    coupling = number(config.get("wind_coupling", 1), "wind_coupling", lower=0)
    kind = config.get("kind")
    if kind not in DEFAULTS:
        raise ValueError(f"unknown field: {kind}")
    if "keepout_offset_m" in config and "keepout_radius_m" not in config:
        raise ValueError("keepout_offset_m requires keepout_radius_m")
    keepout = None
    if "keepout_radius_m" in config:
        keep = number(config["keepout_radius_m"], "keepout_radius_m", positive=True)
        anchor = camera.dancer + vector(config.get("keepout_offset_m", [0, 0, 0]), 3, "keepout_offset_m")
        keepout = anchor, keep
    if "trail_s" in config and kind != "ribbon_trail":
        raise ValueError("trail_s is only valid for ribbon_trail")
    if kind == "falling_petals":
        if petals is None:
            petals = Petals(config, wind, camera.fps)
        n = petals.count
    else:
        if "targets" in config or "fall_mps" in config:
            raise ValueError("targets and fall_mps are only valid for falling_petals")
        n = config.get("count", 128)
    if type(n) is not int or n < 1:
        raise ValueError("field.count must be a positive integer")
    if "face_guard" in config and kind not in ("bokeh_motes", "falling_petals"):
        raise ValueError("face_guard is only valid for bokeh_motes and falling_petals")
    r, h, s, a, rgb = DEFAULTS[kind]
    radius = number(config.get("radius_m", r), "radius_m", positive=True)
    height = number(config.get("height_m", h), "height_m", positive=True)
    sigma = number(config.get("sigma_m", s), "sigma_m", positive=True)
    opacity = number(config.get("opacity", a), "opacity", lower=0, upper=1)
    speed = number(config.get("speed", 1), "speed")
    color = vector(config.get("color", rgb), 3, "color", lower=0)
    if kind == "falling_petals":
        group = _petals(petals, camera, speed, sigma, color, opacity, keepout, reference)
    else:
        center = camera.dancer + vector(config.get("offset_m", [0, 0, 0]), 3, "offset_m")
        time = camera.seconds
        if kind == "aura_shell":
            points, cov, alpha = _aura(np.arange(n), time * speed, radius, height, sigma)
        elif kind == "ribbon_trail":
            duration = number(config.get("trail_s", 1.1), "trail_s", positive=True)
            points, cov, alpha = _trail(np.arange(n), time, speed, radius, height, sigma, duration, shots, camera)
        else:
            points, cov, alpha = _volume(n, time * speed, radius, height, sigma, kind == "mist_volume")
        world = points + center
        if wind is not None and coupling:
            world += coupling * wind.displacement(world, time)
        if keepout is not None:
            anchor, keep = keepout
            delta = world - anchor
            distance = np.linalg.norm(delta, axis=1)
            inside = distance < keep
            direction = delta[inside].copy()
            direction[distance[inside] < 1e-15] = [1, 0, 0]
            world[inside] = anchor + unit(direction) * keep
            alpha[inside] *= (distance[inside] / keep) ** 2
        group = Gaussians(world, cov, np.broadcast_to(color, (n, 3)), opacity * alpha)
    if "face_guard" in config:
        guards = _face_guard(config["face_guard"], camera, static, positions, len(group.mu))
        return replace(group, guards=guards)
    if keepout is not None and kind in ("bokeh_motes", "falling_petals"):
        anchor, keep = keepout
        return replace(group, guards=_sightline(camera, len(group.mu), anchor, keep, keep / 2, 1))
    return group
