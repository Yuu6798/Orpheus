"""Character rig (`CharacterRig`), view-angle facial offset B-spline field (`KakuField`), and palette parameterization.

Parameterizes facial landmark heights (`FaceLandmarks`) and cel-shading tint/shadow/knee palettes (`CharacterPalette`)
inside character asset metadata instead of hardcoding character-specific coordinates or violet tints in the engine.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.sparse import bmat, coo_matrix, diags, identity
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import KDTree

from ._jit import njit, prange

SKIN_PARTS = ("face_skin", "face_socket", "face_lid_R", "face_lid_L")
OVER_PARTS = ("face_over_lash_R", "face_over_lash_L", "face_over_brow_R", "face_over_brow_L")
EYE_PARTS = ("face_white_R", "face_white_L")


@dataclass(frozen=True)
class FaceLandmarks:
    """Character-specific rest-pose facial heights (`+Z` up, meters) and head bone index."""

    nose_z: float
    mouth_z: float
    chin_z: float
    brow_z: float
    brow_span_z: float = 0.050
    center_xyz: tuple[float, float, float] = (0.0, 0.02, 1.53)
    head_bone: int = 5

    @classmethod
    def from_metadata(
        cls,
        meta: Mapping[str, Any],
        face_skin_v: np.ndarray | None = None,
        bone_names: Sequence[str] = (),
    ) -> FaceLandmarks:
        raw = dict(meta.get("landmarks", {}))
        head_bone = int(raw.get("head_bone", -1))
        if head_bone < 0:
            head_bone = 5
            for idx, b_name in enumerate(bone_names):
                if b_name.lower() in {"head", "j_bip_c_head", "頭"}:
                    head_bone = idx
                    break
        if face_skin_v is not None and len(face_skin_v):
            z_min, z_max = float(face_skin_v[:, 2].min()), float(face_skin_v[:, 2].max())
            span = max(z_max - z_min, 0.08)
            x_mid = float(np.median(face_skin_v[:, 0]))
            y_mid = float(np.median(face_skin_v[:, 1])) + 0.02
            def_chin = z_min + 0.12 * span
            def_mouth = z_min + 0.27 * span
            def_nose = z_min + 0.43 * span
            def_brow = z_min + 0.48 * span
            def_center = (x_mid, y_mid, z_min + 0.65 * span)
        else:
            def_nose, def_mouth, def_chin, def_brow = 1.480, 1.4545, 1.430, 1.487
            def_center = (0.0, 0.02, 1.53)
        c_raw = raw.get("center_m", def_center)
        return cls(
            nose_z=float(raw.get("nose_z", def_nose)),
            mouth_z=float(raw.get("mouth_z", def_mouth)),
            chin_z=float(raw.get("chin_z", def_chin)),
            brow_z=float(raw.get("brow_z", def_brow)),
            brow_span_z=float(raw.get("brow_span_z", 0.050)),
            center_xyz=(float(c_raw[0]), float(c_raw[1]), float(c_raw[2])),
            head_bone=min(max(head_bone, 0), max(len(bone_names) - 1, 0)) if bone_names else max(head_bone, 0),
        )


@dataclass(frozen=True)
class CharacterPalette:
    """Data-driven character cel/bounce shading palette and soft highlight knee (`skin_knee`)."""

    skin_shadow: tuple[float, float, float] = (0.64, 0.58, 0.66)
    skin_ao_tint: tuple[float, float, float] = (0.72, 0.68, 0.76)
    face_lit: tuple[float, float, float] = (1.0, 0.965, 0.995)
    face_dark: tuple[float, float, float] = (0.80, 0.72, 0.80)
    hair_shadow: tuple[float, float, float] = (0.66, 0.66, 0.74)
    hair_lit: tuple[float, float, float] = (0.94, 0.94, 1.00)
    hair_highlight: tuple[float, float, float] = (0.08, 0.08, 0.12)
    cloth_shadow: tuple[float, float, float] = (0.54, 0.54, 0.64)
    ink_tint: tuple[float, float, float] = (0.62, 0.58, 0.64)
    ink_lift: tuple[float, float, float] = (0.018, 0.016, 0.024)
    over_tint: tuple[float, float, float] = (0.34, 0.28, 0.38)
    rim_c: tuple[float, float, float] = (0.92, 0.90, 1.00)
    skin_knee: float = 3.2

    @classmethod
    def from_metadata(cls, meta: Mapping[str, Any]) -> CharacterPalette:
        raw = dict(meta.get("palette", {}))

        def _rgb(key: str, default: tuple[float, float, float]) -> tuple[float, float, float]:
            val = raw.get(key, default)
            return (float(val[0]), float(val[1]), float(val[2]))

        return cls(
            skin_shadow=_rgb("skin_shadow", cls.skin_shadow),
            skin_ao_tint=_rgb("skin_ao_tint", cls.skin_ao_tint),
            face_lit=_rgb("face_lit", cls.face_lit),
            face_dark=_rgb("face_dark", cls.face_dark),
            hair_shadow=_rgb("hair_shadow", cls.hair_shadow),
            hair_lit=_rgb("hair_lit", cls.hair_lit),
            hair_highlight=_rgb("hair_highlight", cls.hair_highlight),
            cloth_shadow=_rgb("cloth_shadow", cls.cloth_shadow),
            ink_tint=_rgb("ink_tint", cls.ink_tint),
            ink_lift=_rgb("ink_lift", cls.ink_lift),
            over_tint=_rgb("over_tint", cls.over_tint),
            rim_c=_rgb("rim_c", cls.rim_c),
            skin_knee=float(raw.get("skin_knee", cls.skin_knee)),
        )

    def shader_uniforms(self) -> dict[str, Any]:
        return {
            "uSkinShadow": self.skin_shadow,
            "uSkinAoTint": self.skin_ao_tint,
            "litc": self.face_lit,
            "shac": self.face_dark,
            "uHairShadow": self.hair_shadow,
            "uHairLit": self.hair_lit,
            "uHairHi": self.hair_highlight,
            "uClothShadow": self.cloth_shadow,
            "uInkTint": self.ink_tint,
            "uInkLift": self.ink_lift,
            "uOverTint": self.over_tint,
            "rimc": self.rim_c,
            "uSkinKnee": self.skin_knee,
        }


def kaku_axes(yaw: float, pitch: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = math.radians(yaw), math.radians(pitch)
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    return np.array([ca, sa, 0.0]), np.array([-sa * sb, ca * sb, cb]), np.array([sa * cb, -ca * cb, sb])


@njit(parallel=True, fastmath=True, cache=True)
def _eval_bspline(grid: np.ndarray, origin: np.ndarray, step_h: float, pts: np.ndarray, out: np.ndarray) -> None:
    channels = grid.shape[0]
    for i in prange(len(pts)):
        q = np.empty((3, 4))
        base = np.empty(3, np.int64)
        ok = True
        for k in range(3):
            x = (pts[i, k] - origin[k]) / step_h
            fl = math.floor(x)
            t = x - fl
            base[k] = int(fl) - 1
            u = 1.0 - t
            q[k, 0] = u * u * u / 6.0
            q[k, 1] = (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0
            q[k, 2] = (3.0 * u * u * u - 6.0 * u * u + 4.0) / 6.0
            q[k, 3] = t * t * t / 6.0
            if base[k] < 0 or base[k] + 3 >= grid.shape[k + 1]:
                ok = False
        for ch in range(channels):
            out[i, ch] = 0.0
        if not ok:
            continue
        for ch in range(channels):
            acc = 0.0
            for ix in range(4):
                for iy in range(4):
                    w_xy = q[0, ix] * q[1, iy]
                    for iz in range(4):
                        acc += w_xy * q[2, iz] * grid[ch, base[0] + ix, base[1] + iy, base[2] + iz]
            out[i, ch] = acc


def _smooth01(x: Any) -> np.ndarray:
    xc = np.clip(x, 0.0, 1.0)
    return xc * xc * (3.0 - 2.0 * xc)


class KakuField:
    """3D cubic B-spline view-angle facial offset field (zero at `yaw=0`, mirrored across `±yaw`)."""

    def __init__(self, npz: str | Path | Mapping[str, Any] | None = None, *, head_bone: int = 5) -> None:
        self.head_bone = int(head_bone)
        self.centre = np.zeros(3)
        self.yaw = np.zeros(0)
        self.pitch = np.zeros(0)
        self.G = np.zeros((0, 2, 4, 4, 4), dtype="f4")
        self.o = np.zeros(3)
        self.h = 1.0
        self.hold = (25.0, 60.0)
        self.back = (100.0, 150.0)
        self.gain = 1.0
        if npz is None:
            return
        if not isinstance(npz, Mapping):
            path = Path(npz)
            if not path.exists():
                return
            with np.load(path) as zf:
                data: dict[str, Any] = {k: zf[k] for k in zf.files}
        else:
            data = dict(npz)
        self.centre = np.asarray(data["centre"], dtype=float)
        self.yaw = np.asarray(data["yaw"], dtype=float)
        self.pitch = np.asarray(data["pitch"], dtype=float)
        self.G = np.asarray(data["G"], dtype="f4")
        self.o = np.asarray(data["o"], dtype=float)
        self.h = float(data["h"])
        self.hold = (float(data["hold"][0]), float(data["hold"][1]))
        self.back = (float(data["back"][0]), float(data["back"][1]))
        if "head_bone" in data:
            self.head_bone = int(data["head_bone"])

    def view(self, mats: np.ndarray, eye: Sequence[float] | np.ndarray) -> tuple[float, float]:
        arr = np.asarray(mats, dtype=float)
        head_m = arr[self.head_bone] if arr.ndim == 3 else arr
        head_m = head_m[:3]
        delta = np.linalg.solve(head_m[:, :3], np.asarray(eye, dtype=float) - head_m[:, 3]) - self.centre
        return (
            float(np.degrees(np.arctan2(delta[0], -delta[1]))),
            float(np.degrees(np.arctan2(delta[2], np.hypot(delta[0], delta[1])))),
        )

    def mix(self, yaw: float, pitch: float) -> np.ndarray:
        weights = np.zeros(len(self.yaw))
        yaw_norm = (yaw + 180.0) % 360.0 - 180.0
        if not len(weights):
            return weights
        for sg in (1.0, -1.0):
            idx = np.array([j for j in np.argsort(sg * self.yaw) if sg * self.yaw[j] > 0.0], dtype=int)
            y_val = sg * yaw_norm
            if y_val <= 0.0 or not len(idx):
                continue
            knots = np.r_[0.0, sg * self.yaw[idx]]
            pos = int(np.searchsorted(knots, y_val, side="right")) - 1
            if pos >= len(knots) - 1:
                weights[idx[-1]] = 1.0 - float(
                    _smooth01((y_val - self.back[0]) / max(self.back[1] - self.back[0], 1e-6))
                )
                continue
            t = float(_smooth01((y_val - knots[pos]) / max(knots[pos + 1] - knots[pos], 1e-6)))
            weights[idx[pos]] += t
            if pos > 0:
                weights[idx[pos - 1]] += 1.0 - t
        pitch_att = 1.0 - float(_smooth01((abs(pitch) - self.hold[0]) / max(self.hold[1] - self.hold[0], 1e-6)))
        return weights * pitch_att * self.gain

    def offset(self, yaw: float, pitch: float) -> Callable[[str, np.ndarray], np.ndarray]:
        weights = self.mix(yaw, pitch)
        if not len(weights) or float(np.abs(weights).max()) < 1e-6:
            return lambda _name, pts: np.zeros((len(pts), 3), dtype=float)
        grid = np.tensordot(weights, self.G, 1).astype("f8")
        u_vec, v_vec, _ = kaku_axes(yaw, pitch)

        def _apply(_name: str, pts: np.ndarray) -> np.ndarray:
            pts_c = np.ascontiguousarray(pts, dtype="f8")
            disp = np.empty((len(pts_c), 2), dtype="f8")
            _eval_bspline(grid, self.o, self.h, pts_c, disp)
            return disp[:, :1] * u_vec + disp[:, 1:] * v_vec

        return _apply


def border_loops(verts: np.ndarray, faces: np.ndarray, tol: int = 6) -> list[np.ndarray]:
    uniq, inv = np.unique(np.round(verts, tol), axis=0, return_inverse=True)
    tri = inv.ravel()[faces]
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1)
    edges_u, counts = np.unique(edges, axis=0, return_counts=True)
    open_e = edges_u[counts == 1]
    if not len(open_e):
        return []
    labels = connected_components(
        coo_matrix((np.ones(len(open_e)), (open_e[:, 0], open_e[:, 1])), shape=(len(uniq), len(uniq))),
        directed=False,
    )[1]
    loops = [uniq[np.unique(open_e[labels[open_e[:, 0]] == comp])] for comp in np.unique(labels[open_e[:, 0]])]
    return sorted(loops, key=len, reverse=True)


def _bspline_rows(
    pts: np.ndarray, origin: np.ndarray, step_h: float, shape: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    x = (pts - origin) / step_h
    fl = np.floor(x).astype(int)
    t = x - fl
    u = 1.0 - t
    weights = np.stack(
        [u**3 / 6.0, (3.0 * t**3 - 6.0 * t**2 + 4.0) / 6.0, (3.0 * u**3 - 6.0 * u**2 + 4.0) / 6.0, t**3 / 6.0], -1
    )
    base = fl - 1
    offs = np.arange(4)
    gx, gy, gz = (base[:, k, None] + offs for k in range(3))
    ok = (base.min(1) >= 0) & ((base + 3) < np.array(shape)).all(1)
    idx = (gx[:, :, None, None] * shape[1] + gy[:, None, :, None]) * shape[2] + gz[:, None, None, :]
    w_prod = weights[:, 0, :, None, None] * weights[:, 1, None, :, None] * weights[:, 2, None, None, :]
    return np.clip(idx.reshape(len(pts), 64), 0, int(np.prod(shape)) - 1), w_prod.reshape(len(pts), 64) * ok[
        :, None
    ]


def fit_kaku(
    views: Sequence[Mapping[str, Any]],
    still: np.ndarray,
    body: np.ndarray,
    out: str | Path | None = None,
    *,
    centre: Sequence[float],
    head_bone: int = 5,
    h: float = 0.007,
    smooth: float = 1.0,
    stretch: float = 0.02,
    limit: float = 0.004,
    rate: float = 0.00022,
    fade: tuple[float, float] = (0.006, 0.022),
    hold: tuple[float, float] = (25.0, 60.0),
    back: tuple[float, float] = (100.0, 150.0),
) -> KakuField:
    """Fit a symmetric view-angle facial offset B-spline field from landmark displacement views."""
    grouped: dict[tuple[float, float], list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for q in views:
        sg = -1.0 if float(q["yaw"]) < 0.0 else 1.0
        pts = np.array(q["P"], dtype=float) * [sg, 1.0, 1.0]
        dirs = np.array(q["e"], dtype=float) * [sg, 1.0]
        grouped.setdefault((abs(float(q["yaw"])), float(q.get("pitch", 0.0))), []).append(
            (pts, dirs, np.asarray(q["d"], dtype=float), np.asarray(q["w"], dtype=float))
        )
    keys = sorted(grouped)
    still_sym = np.concatenate([still, still * [-1.0, 1.0, 1.0]])
    body_sym = np.concatenate([body, body * [-1.0, 1.0, 1.0]])
    tree_still = KDTree(still_sym)

    def _near_mask(pts_q: np.ndarray) -> np.ndarray:
        return _smooth01((tree_still.query(pts_q)[0] - fade[0]) / max(fade[1] - fade[0], 1e-6))

    all_pts = np.concatenate([body_sym, still_sym])
    active_body = body_sym[_near_mask(body_sym) > 0.0]
    lo, hi = active_body.min(0), active_body.max(0)
    max_x = max(abs(float(lo[0])), abs(float(hi[0])))
    lo[0], hi[0] = -max_x, max_x
    n_arr = np.ceil((hi - lo) / h).astype(int) + 11
    n_arr[0] += (n_arr[0] + 1) % 2
    origin = np.array([-(n_arr[0] - 1) / 2.0 * h, lo[1] - 5.0 * h, lo[2] - 5.0 * h])
    shape = (int(n_arr[0]), int(n_arr[1]), int(n_arr[2]))
    total_n = shape[0] * shape[1] * shape[2]
    grid_pts = np.stack(
        np.meshgrid(*[origin[k] + h * np.arange(shape[k]) for k in range(3)], indexing="ij"), -1
    ).reshape(-1, 3)
    mask_m = _near_mask(all_pts[KDTree(all_pts).query(grid_pts)[1]])
    on = (mask_m > 0.0) & (KDTree(active_body).query(grid_pts)[0] < 3.5 * h)
    active_u = np.nonzero(on)[0]
    idx_grid = np.arange(total_n).reshape(shape)
    reg_ops = []

    def _add_diff(ix_tuple: Sequence[np.ndarray], coeffs: Sequence[float], weight: float) -> None:
        arr = np.stack([v.ravel() for v in ix_tuple], 1)
        arr = arr[on[arr].all(1)]
        rows = np.arange(len(arr))
        reg_ops.append(
            weight
            * coo_matrix(
                (np.tile(coeffs, (len(arr), 1)).ravel(), (np.repeat(rows, len(coeffs)), arr.ravel())),
                shape=(len(arr), total_n),
            ).tocsr()
        )

    for axis_k in range(3):
        moved = np.moveaxis(idx_grid, axis_k, 0)
        _add_diff((moved[:-2], moved[1:-1], moved[2:]), (1.0, -2.0, 1.0), smooth)
        _add_diff((moved[:-1], moved[1:]), (-1.0, 1.0), stretch)
        plane = np.moveaxis(idx_grid, (axis_k, (axis_k + 1) % 3), (0, 1))
        _add_diff(
            (plane[:-1, :-1], plane[1:, :-1], plane[:-1, 1:], plane[1:, 1:]),
            (1.0, -1.0, -1.0, 1.0),
            smooth * math.sqrt(2.0),
        )
    reg_mat = (sum(op.T @ op for op in reg_ops) + 1e-5 * identity(total_n)).tocsr()[active_u][:, active_u]
    diag_m = diags(mask_m).tocsr()[:, active_u]
    grids: list[np.ndarray] = []
    for key in keys:
        pts_k, dirs_k, disp_k, w_k = (np.concatenate([item[j] for item in grouped[key]]) for j in range(4))
        w_eff = w_k * _near_mask(pts_k)
        cell_i, cell_b = _bspline_rows(pts_k, origin, h, shape)
        row_ix = np.repeat(np.arange(len(pts_k)), 64)
        basis = coo_matrix((cell_b.ravel(), (row_ix, cell_i.ravel())), shape=(len(pts_k), total_n)).tocsr() @ diag_m
        x_ops = [diags(dirs_k[:, j]) @ basis for j in (0, 1)]
        w_mat = diags(w_eff)
        lhs = bmat(
            [
                [x_ops[0].T @ w_mat @ x_ops[0] + reg_mat, x_ops[0].T @ w_mat @ x_ops[1]],
                [x_ops[1].T @ w_mat @ x_ops[0], x_ops[1].T @ w_mat @ x_ops[1] + reg_mat],
            ]
        ).tocsc()
        sol = splu(lhs).solve(np.r_[x_ops[0].T @ (w_eff * disp_k), x_ops[1].T @ (w_eff * disp_k)]).reshape(2, -1)
        full_c = np.zeros((2, total_n))
        full_c[:, active_u] = sol * mask_m[active_u]
        full_c *= np.minimum(1.0, limit / np.maximum(np.hypot(full_c[0], full_c[1]), 1e-12))
        grids.append(full_c.reshape(2, *shape))
    yaws = [k[0] for k in keys]
    for _ in range(20):
        for j in range(len(grids)):
            if j == 0:
                grids[0] = grids[0] * np.minimum(
                    1.0, rate * yaws[0] / 1.5 / np.maximum(np.hypot(grids[0][0], grids[0][1]), 1e-12)
                )
            else:
                diff_g = grids[j] - grids[j - 1]
                exc = diff_g * np.maximum(
                    0.0,
                    1.0 - rate * (yaws[j] - yaws[j - 1]) / 1.5 / np.maximum(np.hypot(diff_g[0], diff_g[1]), 1e-12),
                )
                grids[j] = grids[j] - exc / 2.0
                grids[j - 1] = grids[j - 1] + exc / 2.0
    pitches = [k[1] for k in keys]
    arr_g = np.array(grids)
    mirrored = arr_g[:, :, ::-1].copy()
    mirrored[:, 0] *= -1.0
    payload = {
        "centre": np.asarray(centre, dtype=float),
        "yaw": np.r_[yaws, -np.array(yaws)],
        "pitch": np.r_[pitches, pitches],
        "G": np.concatenate([arr_g, mirrored]).astype("f4"),
        "o": origin,
        "h": np.array(h, dtype=float),
        "hold": np.array(hold, dtype=float),
        "back": np.array(back, dtype=float),
        "head_bone": np.array(head_bone, dtype=int),
    }
    if out is not None:
        out_p = Path(out)
        tmp = out_p.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            centre=payload["centre"],
            yaw=payload["yaw"],
            pitch=payload["pitch"],
            G=payload["G"],
            o=payload["o"],
            h=payload["h"],
            hold=payload["hold"],
            back=payload["back"],
            head_bone=payload["head_bone"],
        )
        tmp.replace(out_p)
    return KakuField(payload, head_bone=head_bone)


@njit(parallel=True, fastmath=False, cache=True)
def skin_lbs(
    pts: np.ndarray,
    nrms: np.ndarray,
    joints: np.ndarray,
    weights: np.ndarray,
    bones_12: np.ndarray,
    out: np.ndarray,
    i0: int,
    i1: int,
) -> None:
    for i in prange(i0, i1):
        acc = np.zeros(12, np.float32)
        for j in range(4):
            w = weights[i, j]
            if j and w <= 0.0:
                continue
            b = bones_12[joints[i, j]]
            for k in range(12):
                acc[k] += b[k] * w
        x, y, z = pts[i, 0], pts[i, 1], pts[i, 2]
        for k in range(3):
            out[i, k] = acc[4 * k] * x + acc[4 * k + 1] * y + acc[4 * k + 2] * z + acc[4 * k + 3]
            out[i, k + 3] = acc[4 * k] * nrms[i, 0] + acc[4 * k + 1] * nrms[i, 1] + acc[4 * k + 2] * nrms[i, 2]


@njit(fastmath=True, cache=True)
def vertex_normals(pts: np.ndarray, faces: np.ndarray, n_verts: int) -> np.ndarray:
    out = np.zeros((n_verts, 3), np.float64)
    for k in range(len(faces)):
        a, b, c = faces[k, 0], faces[k, 1], faces[k, 2]
        x1, y1, z1 = pts[b, 0] - pts[a, 0], pts[b, 1] - pts[a, 1], pts[b, 2] - pts[a, 2]
        x2, y2, z2 = pts[c, 0] - pts[a, 0], pts[c, 1] - pts[a, 1], pts[c, 2] - pts[a, 2]
        nx = y1 * z2 - z1 * y2
        ny = z1 * x2 - x1 * z2
        nz = x1 * y2 - y1 * x2
        for q in (a, b, c):
            out[q, 0] += nx
            out[q, 1] += ny
            out[q, 2] += nz
    for i in range(n_verts):
        norm_m = math.sqrt(out[i, 0] ** 2 + out[i, 1] ** 2 + out[i, 2] ** 2) + 1e-20
        out[i, 0] /= norm_m
        out[i, 1] /= norm_m
        out[i, 2] /= norm_m
    return out


@njit(parallel=True, cache=True)
def _blend_neighbors(arr: np.ndarray, knn: np.ndarray) -> np.ndarray:
    n, m = knn.shape
    buf_b = np.empty_like(arr)
    buf_c = np.empty_like(arr)
    for src, dst in ((arr, buf_b), (buf_b, buf_c)):
        for i in prange(n):
            for d in range(arr.shape[1]):
                acc = 0.0
                for j in range(m):
                    acc += src[knn[i, j], d]
                dst[i, d] = acc / m
    return buf_c


class FacePart:
    """Blendshape facial submesh in head rest space."""

    def __init__(self, zf: Any, obj_meta: Mapping[str, Any]) -> None:
        name = self.name = str(obj_meta["name"])
        self.tex = str(obj_meta["material"])
        self.v = zf[name + "_v"].astype("f8")
        f_raw = zf[name + "_f"]
        uv_raw = zf[name + "_uv"].astype("f4")
        flat_f = f_raw.reshape(-1)
        flat_uv = uv_raw.reshape(-1, 2)
        ok = flat_f >= 0
        key = np.c_[flat_f[ok].astype("f8"), np.round(flat_uv[ok].astype("f8"), 6)]
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        ix = np.full(len(flat_f), -1)
        ix[ok] = inv.ravel()
        ix = ix.reshape(-1, 4)
        self.src = uniq[:, 0].astype(int)
        self.uv = uniq[:, 1:].astype("f4")
        self.uv[:, 1] = 1.0 - self.uv[:, 1]
        quad = f_raw[:, 3] >= 0
        self.tri = np.concatenate([ix[:, [0, 1, 2]], ix[quad][:, [0, 2, 3]]]).astype("i4")
        self.ftri = np.concatenate([f_raw[:, [0, 1, 2]], f_raw[quad][:, [0, 2, 3]]]).astype("i4")
        self.sh: dict[str, np.ndarray] = {}
        for k in zf.files:
            if k.startswith(name + "_k_"):
                arr = zf[k].astype("f8")
                self.sh[k[len(name) + 3 :]] = arr - self.v if float(np.abs(arr).mean()) > 0.05 else arr
        self.w = zf[name + "_w"].astype("f4") if (name + "_w") in zf.files else np.ones(len(self.v), dtype="f4")

    def shape(self, weights: Mapping[str, float]) -> np.ndarray:
        verts = self.v.copy()
        for key, weight in weights.items():
            shape_name, _, side = key.partition("@")
            if not weight or shape_name not in self.sh:
                continue
            if side:
                mask = np.clip((self.v[:, 0] * (1.0 if side[0] == "L" else -1.0) + 0.011) / 0.022, 0.0, 1.0)
                mask = mask * mask * (3.0 - 2.0 * mask)
                verts += float(weight) * mask[:, None] * self.sh[shape_name]
            else:
                verts += float(weight) * self.sh[shape_name]
        return verts


class CharacterRig:
    """Skinned character and blendshape face rig with parameterized landmarks and shading palette."""

    def __init__(self, folder: str | Path, *, face: bool = True) -> None:
        root = self.folder = Path(folder)
        with np.load(root / "body.npz") as zb:
            self.P0 = np.ascontiguousarray(zb["P"])
            self.N0 = np.ascontiguousarray(zb["N"])
            self.J = np.ascontiguousarray(zb["J"])
            self.W = np.ascontiguousarray(zb["W"])
            tex_uv = zb["T"]
            ink_w = zb["ink"]
            faces_body = zb["F"]
            self.low = zb["L"]
        self.meta = json.loads((root / "body.json").read_text(encoding="utf-8"))
        self.rig = json.loads((root / "rig.json").read_text(encoding="utf-8"))
        self.palette = CharacterPalette.from_metadata(self.meta)
        self.nb = len(self.P0)
        uv_list = [tex_uv]
        attr_list = [np.zeros((self.nb, 4), dtype="f4")]
        attr_list[0][:, 0] = ink_w
        calm_list = [np.zeros((self.nb, 3), dtype="f4")]
        self.runs: list[dict[str, Any]] = [
            dict(p, block="body", tex=("body", p["tex"]), gloss=("body", p["gloss"]) if p["gloss"] >= 0 else None)
            for p in self.meta["parts"]
        ]
        face_tris = [faces_body]
        self.parts: dict[str, FacePart] = {}
        self.faces: list[tuple[str, FacePart, int, int]] = []
        nf, nv = len(faces_body), self.nb
        self.head = np.array(self.rig["skel"]["head"], dtype=float)
        self.names: list[str] = list(self.rig["skel"]["names"])
        self.parent = np.array(self.rig["skel"]["parent"], dtype=int)
        self.scale = float(self.meta["scale"])
        self.landmarks = FaceLandmarks.from_metadata(self.meta, None, self.names)
        self.ex: dict[str, Any] = {}
        if face and (root / "face" / "parts.npz").is_file():
            face_meta = json.loads((root / "face" / "meta.json").read_text(encoding="utf-8"))
            self.ex = json.loads((root / "face" / "ex.json").read_text(encoding="utf-8"))
            with np.load(root / "face" / "parts.npz") as zf:
                self.parts = {str(o["name"]): FacePart(zf, o) for o in face_meta["objects"]}
            skin_v = self.parts["face_skin"].v if "face_skin" in self.parts else None
            self.landmarks = FaceLandmarks.from_metadata({**self.meta, **face_meta}, skin_v, self.names)
            calm_map = self._calm() if "face_skin" in self.parts else {}
            ink_rgb = list(face_meta.get("face_ink_rgb", [152.0 / 255.0, 86.0 / 255.0, 90.0 / 255.0]))
            face_shade = list(face_meta.get("face_shade", [0.53, 0.39, 0.58]))
            for name, part in self.parts.items():
                if name.startswith(("face_blush", "face_frown")):
                    continue
                kind = 1 if name in SKIN_PARTS else 9 if name in EYE_PARTS else 10 if name in OVER_PARTS else 3
                m = len(part.src)
                attr = np.zeros((m, 4), dtype="f4")
                calm_n = np.zeros((m, 3), dtype="f4")
                if kind == 1:
                    attr[:, 1] = np.clip(
                        (part.v[part.src, 2] - self.landmarks.brow_z) / max(self.landmarks.brow_span_z, 1e-4),
                        0.0,
                        1.0,
                    )
                    if name in calm_map:
                        calm_n[:] = calm_map[name][part.src]
                elif kind == 10:
                    attr[:, 1] = part.w[part.src]
                attr[:, 0] = 1.0
                uv_list.append(part.uv)
                attr_list.append(attr)
                calm_list.append(calm_n)
                face_tris.append(part.tri + nv)
                self.faces.append((name, part, nv, m))
                self.runs.append(
                    {
                        "name": name,
                        "kind": kind,
                        "tex": ("face", part.tex),
                        "gloss": None,
                        "v0": nv,
                        "nv": m,
                        "first": nf,
                        "count": len(part.tri),
                        "ink": 0.56 * self.scale if name == "face_skin" else 0.0,
                        "ink_rgb": ink_rgb,
                        "cull": False,
                        "shade": face_shade,
                        "block": "face",
                        "dark": False,
                    }
                )
                nf += len(part.tri)
                nv += m
        self.n = nv
        self.F = np.concatenate(face_tris).astype("i4")
        self.static = np.concatenate(
            [np.concatenate(uv_list), np.concatenate(calm_list), np.concatenate(attr_list)], 1
        ).astype("f4")
        self.out = np.zeros((nv, 6), dtype="f4")
        self.H = np.eye(3, 4, dtype=float)
        self._near_face: dict[str, np.ndarray] | None = None
        self._skin_knn: np.ndarray | None = None
        self.skinr = [(int(r["v0"]), int(r["nv"])) for r in self.runs if r["kind"] == 0 and r["block"] == "body"]

    @property
    def head_bone(self) -> int:
        return self.landmarks.head_bone

    def texture(self, key: tuple[str, Any]) -> np.ndarray:
        domain, ident = key
        if domain == "body":
            return np.asarray(np.load(self.folder / f"tex{ident}.npy", mmap_mode="r"))
        return np.asarray(Image.open(self.folder / "face" / f"{ident}.png").convert("RGB"))

    def _calm(self) -> dict[str, np.ndarray]:
        lm = self.landmarks
        skin_p = self.parts["face_skin"]
        pts = skin_p.v
        raw_n = vertex_normals(pts, skin_p.ftri, len(pts))
        sub = np.arange(0, len(pts), max(1, min(2, len(pts))))
        dist, idx = KDTree(pts[sub]).query(pts, k=min(64, len(sub)))
        ellip = (pts - np.array(lm.center_xyz, dtype=float)) * np.array([0.80, 1.0, 0.45])
        ellip /= np.maximum(np.linalg.norm(ellip, axis=1, keepdims=True), 1e-12)

        def _gauss(ax: float, az: float, zz: float) -> np.ndarray:
            return np.exp(-((pts[:, 0] / ax) ** 2) - (((pts[:, 2] - zz) / az) ** 2))

        nose = _gauss(0.011, 0.017, lm.nose_z)
        mouth = _gauss(0.026, 0.012, lm.mouth_z)
        chin = _gauss(0.030, 0.012, lm.chin_z)
        weights = np.exp(-((dist / (0.0050 - 0.0036 * nose)[:, None]) ** 2)) + 1e-9
        weights /= weights.sum(1, keepdims=True)
        smooth_n = raw_n
        for _ in range(4):
            smooth_n = (smooth_n[sub][idx] * weights[..., None]).sum(1)
            smooth_n /= np.maximum(np.linalg.norm(smooth_n, axis=1, keepdims=True), 1e-12)
        mix_a = np.clip(0.58 + 0.06 * nose - 0.40 * mouth - 0.22 * chin, 0.15, 0.9)[:, None]
        final_n = ellip * (1.0 - mix_a) + smooth_n * mix_a
        final_n /= np.maximum(np.linalg.norm(final_n, axis=1, keepdims=True), 1e-12)
        tree_p = KDTree(pts)
        return {
            name: final_n if name == "face_skin" else final_n[tree_p.query(self.parts[name].v)[1]]
            for name in SKIN_PARTS
            if name in self.parts
        }

    def pose(
        self,
        mats: np.ndarray,
        weights: Mapping[str, float] | None = None,
        offset: Callable[[str, np.ndarray], np.ndarray] | None = None,
        cloth: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        m_f4 = np.ascontiguousarray(mats[:, :3], dtype="f4")
        bones_12 = m_f4.reshape(len(m_f4), 12)
        skin_lbs(self.P0, self.N0, self.J, self.W, bones_12, self.out, 0, self.nb)
        head_m = m_f4[self.head_bone].astype(float)
        rot = head_m[:, :3]
        exp_w = weights or {}
        if cloth is not None:
            c_idx, c_pos, c_nrm = cloth
            self.out[c_idx, :3] = c_pos
            self.out[c_idx, 3:] = c_nrm
        for _name, part, v0, m_cnt in self.faces:
            verts = part.shape(exp_w)
            if offset is not None:
                verts = verts + offset(part.name, verts)
            nrms = vertex_normals(verts, part.ftri, len(verts))
            self.out[v0 : v0 + m_cnt, :3] = (verts @ rot.T + head_m[:, 3])[part.src]
            self.out[v0 : v0 + m_cnt, 3:] = (nrms @ rot.T)[part.src]
        self.H = head_m
        return self.out.copy()

    def smooth_face(self, vals: np.ndarray) -> np.ndarray:
        if not self.faces:
            return vals
        if self._near_face is None:
            self._near_face = {}
            for name, part, _v0, _m in self.faces:
                if name in SKIN_PARTS:
                    v_sub = part.v[part.src]
                    self._near_face[name] = KDTree(v_sub).query(v_sub, k=min(26, len(v_sub)))[1]
        out = vals.copy()
        base_v0 = self.faces[0][2]
        for name, _part, v0, m_cnt in self.faces:
            if name in self._near_face:
                idx = self._near_face[name]
                med = np.median(vals[v0 - base_v0 : v0 - base_v0 + m_cnt][idx], axis=1)
                out[v0 - base_v0 : v0 - base_v0 + m_cnt] = med[idx[:, : min(14, idx.shape[1])]].mean(axis=1)
        return out

    def smooth_skin(self, vals: np.ndarray) -> np.ndarray:
        if not self.skinr:
            return vals
        if self._skin_knn is None:
            pts = np.concatenate([np.c_[self.P0[v : v + n], self.N0[v : v + n] * 0.02] for v, n in self.skinr])
            self._skin_knn = KDTree(pts).query(pts, k=min(32, len(pts)))[1]
        return _blend_neighbors(vals.astype("f4"), self._skin_knn)

    def eye_rows(self, side: str, weights: Mapping[str, float]) -> np.ndarray:
        table = self.ex["lid"][side]
        rest = np.array(table["rest"], dtype=float)
        out = rest.copy()
        prefix = "eye" + side + "."
        for key, weight in weights.items():
            if key.startswith(prefix) and weight and key[len(prefix) :] in table:
                out += float(weight) * (np.array(table[key[len(prefix) :]], dtype=float) - rest)
        return out


Hito = CharacterRig


def head_point(mats: np.ndarray, pt: Sequence[float] = (0.0, -0.02, 1.545), head_bone: int = 5) -> np.ndarray:
    head_m = np.asarray(mats, dtype=float)[head_bone][:3]
    return head_m[:, :3] @ np.asarray(pt, dtype=float) + head_m[:, 3]
