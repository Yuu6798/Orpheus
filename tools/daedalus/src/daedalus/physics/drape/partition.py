"""Incremental, deterministic, group-local inertial response + contact projection for Sway.

No external motion, keyframe policy or image takes part in the solve. One
camera-only constraint is supplied as a callable on a rig pose, for iris rays.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from ...craft.sway import Solver, body_of
from ...rig import quaternion as Q
from .partition_contacts import field_table


def norm(v):
    return np.linalg.norm(v, axis=-1, keepdims=True)


def unit(v):
    return v / np.maximum(1e-15, norm(v))


def transform(M, v):
    return np.einsum("...ij,...j->...i", M[..., :3, :3], v) + M[..., :3, 3]


class Partition:
    roll: np.ndarray  # Set by solve_surface before the iris search.

    def __init__(self, sk, sw, body, fps, options, rig, model, camera, beats, ops):
        self.records: dict = {}
        from .profile import validate

        validate(rig, sk, sw, model)
        self.options = options
        self.rig = rig
        self.model = model
        self.camera = camera
        self.beats = beats
        self.ops = ops
        self.e = e = Solver(sw, sk, fps)
        if any(np.sign(e.head0[i, 0]) == 0 for i, b in enumerate(sw.bones) if b["chain"] in rig.temples):
            raise ValueError("temple roots must lie to the sides of the head")
        self.sk = sk
        self.sway = sw
        self.body = body
        self.n = T = len(body)
        self.nlink = L = len(sw.bones)
        self.fps = fps[0] / fps[1]
        self.ticks = e.ticks
        self.lead = int(round(options.lead_s * self.fps))
        self.warm = int(round(options.warmup_s * self.fps))
        self.trigger = options.limit_mm * 0.001
        self.lim = np.r_[np.flatnonzero(e.above < 0), L]
        self.chains = chains = [sw.bones[i]["chain"] for i in self.lim[:-1]]
        self.index = np.searchsorted(self.lim, np.arange(L), "right") - 1
        self.groups = {k: [n for n in chains if self.rig.category(n) == k] for k in "ABCDE"}
        self.tags = [b["chain"] for b in sw.bones]
        self.links = {
            k: np.array([i for i, n in enumerate(self.tags) if self.rig.category(n) == k], dtype=np.intp)
            for k in "ABCDE"
        }
        self.names = list(sk.names)
        self.mask = np.ones((T, len(chains)), bool)
        ix = np.isin(model["part_names"], rig.profile)
        envelope = model["vertices"][ix[model["part"]]]
        self.field = field_table(e, body, envelope)
        self.trial_ticks = 0
        self.base_ticks = 0
        self.records["chains"] = self.groups
        self.records["group_links"] = {k: len(v) for k, v in self.links.items()}
        self.records["bars"] = len(e.bars)
        self.records["probes"] = int(self.field[5][-1])
        self.records["rate_hz"] = self.fps * self.ticks
        self.records["lead_frames"] = self.lead
        self.records["warmup_frames"] = self.warm
        if self.n < 2 or self.lead <= 0 or self.warm < 0 or self.fps * self.ticks != 240:
            raise ValueError("at least two frames and a 240 Hz sway solver are required")
        self.guide()

    def guide(self):
        e = self.e
        L = self.nlink
        T = self.n
        turns, places = body_of(self.sk, self.body)
        self.aim, root = map(
            np.stack, zip(*(e.aims(q, p) for q, p in zip(turns, places, strict=True)), strict=True)
        )
        self.root = root
        # Keep twist axes near the actor through a full spin. Sleeve cuffs wrap
        # the elbow using the painted upper/forearm guide in a moving frame.
        aim = self.aim
        norm0 = np.zeros((T, L, 3))
        rest = Q.rotate(aim, e.d0) * e.long[None, :, None]
        for sd, tag in zip(self.rig.sides, ("B", "C"), strict=True):
            ids = self.links[tag]
            upper = self.names.index(sd.arm_guide)
            lower = self.names.index(sd.lower)
            u = self.body[:, upper]
            v = self.body[:, lower]
            ends = None
            for k, blend in enumerate((0.0, 0.23, 0.79, 0.98)):
                sel = ids[e.level[ids] == k]
                a = e.tail0[sel]

                p = transform(u[:, None], a)
                q = transform(v[:, None], a)
                target = (1 - blend) * p + blend * q
                h = root[:, sel] if k == 0 else ends
                rad = target - target.mean(1, keepdims=True)
                norm0[:, sel] = unit(rad)
                ends = h + unit(target - h + norm0[:, sel] * (0.004 + 0.003 * k)) * e.long[sel, None]
                rest[:, sel] = ends - h
                aim[:, sel] = Q.slerp(turns[:, upper], turns[:, lower], np.full(T, blend))[:, None, :]
        self.lag = np.empty(L)
        self.r = np.empty(L)
        self.amplitude = np.empty(L)
        self.pull = e.pull.copy()
        self.damp = e.damp.copy()
        self.rest = rest
        chest = self.names.index(self.rig.chest)
        hips = self.names.index(self.rig.hips)
        for i, n in enumerate(self.tags):
            k = e.level[i]
            g = self.rig.category(n)
            bias = 0.0
            # Soft head/hem response is in a co-moving frame. Stiffer at the roots.
            if g == "A":
                gain, r, drive = 0.24, 0.009, 0.012
                way = np.array([np.sign(e.tail0[i, 0]), -0.2, 0.0])
                norm0[:, i] = Q.rotate(turns[:, e.follow[i]], unit(way))
            elif g in ("B", "C"):
                gain, r, drive = 0.22, 0.022, 0.026
            elif n in self.rig.rear:
                gain, r, drive = 0.46, 0.105, 0.082
                w = unit(np.array([e.tail0[i, 0] * 2.6, 1.0, 0.0]))
                norm0[:, i] = Q.rotate(turns[:, chest], w)
                bias = 0.047
            elif n in self.rig.strands:
                gain, r, drive = 0.32, 0.046, 0.053
                w = unit(np.array([0.32 * np.sign(e.tail0[i, 0]), -1.0, 0.0]))
                norm0[:, i] = Q.rotate(turns[:, chest], w)
                bias = 0.044
            elif n in self.rig.skirt:
                gain, r, drive = 0.25, 0.055, 0.068
                w = unit(np.array([e.tail0[i, 0] * 0.75, e.tail0[i, 1], 0.0]))
                norm0[:, i] = Q.rotate(turns[:, hips], w)
                bias = 0.018
            else:
                gain, r, drive = 0.26, 0.045, 0.040
                w = unit(np.r_[e.tail0[i, :2], 0.0])
                norm0[:, i] = Q.rotate(turns[:, e.follow[i]], w)
            frac = (k + 1) / (self.lim[self.index[i] + 1] - self.lim[self.index[i]])
            self.lag[i] = gain * frac
            self.r[i] = r * frac
            self.amplitude[i] = drive * frac
            if bias > 0.0:
                rest[:, i] = unit(rest[:, i] + norm0[:, i] * (bias * frac / (k + 1))) * e.long[i]
        # Convect the skirt panels with the nearby thigh at knee height. The rig
        # still hangs about the moving hip. Use a smoothly split arclength guide
        # so the panels span between thighs instead of switching sides.
        sel = np.asarray([i for i, n in enumerate(self.tags) if n in self.rig.lower_cloth], dtype=np.intp)
        left, right = [self.names.index(sd.thigh) for sd in self.rig.sides]
        pos = e.tail0[sel]
        side = np.clip(0.5 + pos[:, 0] / 0.22, 0.0, 1.0)
        t0 = self.tail(rest)[:, sel]
        al = transform(self.body[:, left, None], pos)
        ar = transform(self.body[:, right, None], pos)
        slide = ar + (al - ar) * side[None, :, None]
        phase = np.clip((1.015 - pos[:, 2]) / 0.22, 0.0, 1.0)
        force = (slide - t0) * (0.88 * phase[:, None])
        target = t0 + force + norm0[:, sel] * 0.012 * phase[:, None]
        ends = self.tail(rest)
        for k in range(len(e.levels)):
            j = e.level[sel] == k
            ids = sel[j]
            h = root[:, ids] if k == 0 else ends[:, e.above[ids]]
            rest[:, ids] = unit(target[:, j] - h) * e.long[ids, None]
            ends[:, ids] = h + rest[:, ids]
        self.normal = norm0
        self.drive = np.broadcast_to(self.amplitude, (T, L)).copy()
        # C2 body interpolation at a fixed number of ticks per frame. Acceleration has units m/tick^2.
        base = self.tail(rest)
        times = np.arange((T - 1) * self.ticks + 1) / self.ticks
        self.acc = np.ascontiguousarray(CubicSpline(np.arange(T), base)(times, 2) / (self.ticks**2))
        self.acc /= np.sqrt(1.0 + (norm(self.acc) / 0.0017) ** 2)
        self.args = (
            self.acc,
            self.pull,
            self.damp,
            self.lag,
            self.r,
            self.drive,
            self.rest,
            self.normal,
            self.e.long,
        )

    def tail(self, d):
        x = np.empty_like(d)
        for k, sel in enumerate(self.e.levels):
            x[:, sel] = d[:, sel] + (self.root[:, sel] if k == 0 else x[:, self.e.above[sel]])
        return x

    def matrices(self, d):
        e = self.e
        h = self.tail(d) - d
        q = Q.multiply(Q.arc(Q.rotate(self.aim, e.d0), d), self.aim)
        out = self.body.copy()
        if hasattr(self, "roll"):
            from .garment import angles

            r = angles(e, self.aim, d, self.roll)
        else:
            r = Q.matrix(q)
        out[:, len(self.names) - self.nlink :, :3, :3] = r
        out[:, len(self.names) - self.nlink :, :3, 3] = h - np.einsum("tnij,nj->tni", r, e.head0)
        return out

    def project(self, d, n=0, guard=0.0, mask=None):
        return self.ops.project_all(
            d,
            self.root,
            self.e.long,
            self.lim,
            self.field,
            self.mask if mask is None else mask,
            n,
            guard,
        )

    def baseline(self):
        free = np.zeros_like(self.rest)
        for a, b in zip(self.lim[:-1], self.lim[1:], strict=True):
            self.base_ticks += self.ops.trial(
                self.ticks,
                a,
                b,
                0,
                self.n,
                0,
                self.warm * self.ticks,
                *self.args,
                1.0,
                1.0,
                0.0,
                free,
            )
        depth, _ = self.project(free)
        self.records["forecast_unconstrained_mm"] = depth * 1000
        return free, depth

    def diagnostics(self, d):
        h, idx = self.project(d)
        out = {}
        for g in self.groups:
            c = [i for i, n in enumerate(self.chains) if self.rig.category(n) == g]
            t, k = np.unravel_index(h[:, c].argmax(), (self.n, len(c)))
            out[g] = dict(
                mm=h[t, c[k]] * 1000,
                name=self.chains[c[k]],
                f0=t,
                over=int((h[:, c].max(1) > self.trigger).sum()),
            )
        return out

    def solve(self):
        free, h = self.baseline()
        from .partition_gaze import gaze
        from .partition_search import search

        current = free.copy()
        self.project(current, 3)
        self.before = self.matrices(current)
        self.records["before"] = self.diagnostics(current)
        test, affected = search(self, free, h, self.ops.trial)
        free = unit(test) * self.e.long[None, :, None]
        self.project(free, 65, 0.00045)
        self.records["one_sweep"] = self.diagnostics(free)
        # Co-rotating temporal regularization prevents abrupt branch switches
        # at contact. A two-sided stencil is confined to the one-second horizon.
        frame = Q.matrix(self.aim)
        for g, n in [("D", self.rig.chest), ("E", self.rig.hips)]:
            sel = self.links[g]
            if g == "E":
                sel = np.array([i for i in sel if self.tags[i] in self.rig.lower_cloth], dtype=np.intp)
            frame[:, sel] = self.body[:, None, self.names.index(n), :3, :3]
        for s in (1.45, 0.9):
            guide = np.einsum("tlij,tli->tlj", frame, free)
            v = gaussian_filter1d(guide, s, axis=0, mode="nearest", truncate=3.0)
            h = np.where(affected[:, self.index, None], 0.78, 0.0)
            free = unit(free + h * (np.einsum("tlij,tlj->tli", frame, v) - free)) * self.e.long[None, :, None]
            self.project(free, 36, 0.00028, affected)
        # Additional clearance only for the short temple chains. The bias is
        # tied to angular speed in the head frame, never to a frame number.
        from scipy.spatial.transform import Rotation

        from .temple import temple_clear

        head = self.body[:, self.names.index(self.rig.head), :3, :3]
        spin = Rotation.from_matrix(head[:-1].transpose(0, 2, 1) @ head[1:]).magnitude() * self.fps
        rate = gaussian_filter1d(np.interp(np.arange(self.n), np.arange(self.n - 1) + 0.5, spin), 1.25)
        clearance = 0.0045 + 0.0065 * rate**2 / (rate**2 + 8.0**2)
        sel = np.array([i for i, n in enumerate(self.tags) if n in self.rig.temples], dtype=np.intp)
        active = temple_clear(self.e, Rotation.from_matrix(head).as_quat(), free, sel, clearance[:, None])
        self.records["temple"] = dict(
            indices=sel + (len(self.names) - self.nlink), margin_mm=clearance * 1.0e3, constrained=active
        )
        from .clearance import unlock

        free = unlock(self, free)
        self.records["preview_only"] = self.diagnostics(free)
        from .garment import solve_surface

        free = solve_surface(self, free)
        free = gaze(self, free)
        self.records["after"] = self.diagnostics(free)
        self.records["base_link_ticks"] = self.base_ticks
        self.records["trial_link_ticks"] = self.trial_ticks
        return self.matrices(free), self.records
