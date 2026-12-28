"""A cut starts with its own dynamics. Never carry a solver or phase across an editorial cut."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..craft.sway import body_of
from ..physics.lookahead import Rollout, SwayState
from ..physics.pose import contacts
from ..rig.foreshorten import apply, envelope
from ..rig.jacobian import deform
from ..rig.skeleton import Skeleton
from .clearance import SurfaceCheck
from .response import TOL_MM, correct
from .rig import restore


def settings(profile, shot, cameras):
    options = dict(profile.get("lookahead", {}))
    if profile.get("hair_chains"):
        angles = []
        for cam in cameras:
            mat = cam["matrix"]
            angles.append(float(np.rad2deg(np.arctan2(mat[1][0], mat[0][0]))))
        options["hair_wave"] = dict(
            chains=profile["hair_chains"],
            view_yaw_deg=angles,
            spin_ranges=[[0, len(angles) - 1]] if shot["shot_id"] in profile.get("spin_shots", []) else [],
        )
    return options


def retime(state, dt, new_dt):
    """Verlet stores a displacement. Preserve the implied velocity, not the old position."""
    return SwayState(state.x.copy(), state.x - (state.x - state.old) * (new_dt / dt), state.root.copy())


def dynamics(sw, sk, fps, base, rate):
    turn, place = body_of(sk, base)
    air = np.broadcast_to(np.asarray(sw.wind, float), (len(base), 2))
    return Rollout(sw, sk, fps, turn, place, air, rate)


def coarse_tape(sw, sk, fps, base):
    trial = dynamics(sw, sk, fps, base, 120)
    coarse = base.copy()
    trial.chunk((0, 0, len(base)), [], coarse[:, -len(sw.bones) :], {})
    return coarse


def retry(sw, sk, fps, base, risk):
    """Use finer sampling only on unresolved intervals. Re-evaluate each from the same checkpoint."""
    rates = [dynamics(sw, sk, fps, base, hz) for hz in (max(240, sw.rate), 480, 960) if hz >= sw.rate]
    state = rates[0].prepare(0, 0, [])
    dt = rates[0].solver.dt
    output = base.copy()
    steps = []
    for i, active in enumerate(risk):
        prev = None
        for runner in rates:
            solver = runner.solver
            retime(state, dt, solver.dt).restore(solver)
            now = runner.step(i, 0, [])
            if not active or (prev is not None and np.max(np.linalg.norm(prev - solver.x, axis=1)) <= 0.00025):
                break
            prev = solver.x.copy()
        state = SwayState.capture(solver)
        dt = solver.dt
        output[i, -len(sw.bones) :] = solver.matrices(*now)
        steps.append(solver.ticks)
    return output, steps


def inspect(check, poses):
    return np.stack([check.depths(p) for p in poses])


def safeguard(sk, sw, check, fps, base, result, first_frame=0):
    initial = inspect(check, result)
    before = float(initial.max())
    danger = initial.max(axis=1) > TOL_MM
    corrections = []
    adaptive = []
    after = before
    if danger.any():
        coarse = coarse_tape(sw, sk, fps, base)
        result, corrections = correct(sk, sw, check, result, coarse, initial)
        residual = inspect(check, result)
        after = float(residual.max())
        if after > TOL_MM:
            fine, steps = retry(sw, sk, fps, base, residual.max(axis=1) > TOL_MM)
            proposal, extra = correct(sk, sw, check, fine, coarse, inspect(check, fine))
            candidate = float(inspect(check, proposal).max())
            if candidate < after:
                result, after, corrections, adaptive = proposal, candidate, extra, steps
    if after > TOL_MM:
        depths = inspect(check, result)
        frame, column = np.unravel_index(depths.argmax(), depths.shape)
        bar = check.rows[column][2]
        raise ValueError(
            f"garment penetrates its declared collider by {after:.6g} mm "
            f"at frame {first_frame + frame}, bar {bar['name']}, bone {bar['bone']}"
        )
    return result, dict(
        before_mesh_mm=before,
        max_mesh_inside_mm=after,
        affected_frames=int(danger.sum()),
        corrections=corrections,
        adaptive_ticks=adaptive,
    )


def drawing(sk, mesh, physical, shot, cameras, rate):
    if shot["render_mode"] != "foreshortened_3d":
        return physical, 1.0
    result = physical.copy()
    peak = 1.0
    for i, camera in enumerate(cameras):
        scales = envelope(shot["key_anchors"], shot["frame_range"][0] + i, rate)
        if not scales:
            continue
        result[i] = apply(sk, physical[i], scales, camera["matrix"])
        peak = max(peak, max(scales.values()))
        positions, normals = deform(mesh, result[i])
        if (
            not np.isfinite(positions).all()
            or not np.isfinite(normals).all()
            or np.min(np.linalg.norm(normals, axis=1)) < 0.99
        ):
            raise ValueError("degenerate normal after endpoint exaggeration")
    return result, peak


def sole_check(sk, mesh, base, support):
    feet = contacts(sk, mesh, base)
    residual = []
    for j, side in enumerate(("R", "L")):
        use = support[:, j] > 0
        row = feet[side]
        if row is None or row["min_mm"] < -1e-5:
            raise ValueError("missing sole samples or a foot below the floor")
        residual.extend(abs(np.asarray(row["clearance_mm"])[use]).tolist())
    peak = max(residual, default=0.0)
    if peak > 1e-5:
        raise ValueError(f"shoe lost contact by {peak:.8g} mm")
    return dict(samples=len(residual), max_abs_sole_mm=peak)


@dataclass
class Cast:
    folder: Path
    model: dict
    sk: Skeleton
    mesh: dict
    profile: dict
    fps: tuple

    def solve(self, shot, cameras, body):
        options = settings(self.profile, shot, cameras)
        sw = restore(self.folder, self.model, options, self.profile.get("wind_field"))
        if sw.rate > 240:
            raise ValueError("recast requires a rig with a nominal rate at most 240 Hz")
        surface = SurfaceCheck(self.mesh, self.sk, sw, self.profile["collisions"])
        matrices, report = sw.run(self.sk, body, self.fps)
        result = body.copy()
        result[:, -len(sw.bones) :] = matrices
        result, audit = safeguard(self.sk, sw, surface, self.fps, body, result, shot["frame_range"][0])
        drawn, scale = drawing(self.sk, self.mesh, result, shot, cameras, self.fps[0] / self.fps[1])
        return (
            result,
            drawn,
            dict(audit, shot_id=shot["shot_id"], render_mode=shot["render_mode"], peak_scale=scale, sway=report),
        )
