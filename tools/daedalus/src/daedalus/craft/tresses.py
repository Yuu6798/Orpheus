"""From lines read on the sheet to the two edges of a lock.

Read both outlines of every lock on an enlarged front view, root to tip, and let neighbours share a boundary.
Only what leaves the face, beside the ears and below the chin, needs a depth from the side view as well.
"""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, minimum_filter

from ..layers import coverage
from .curves import curve, even, smoothstep, unit
from .locks import Lock
from .pieces import Piece, quad_uv, quads


class Envelope:
    """The front of the face without its hollows, or tips would ripple over the eye sockets and the nose.

    depth(across, row) is the front of the skin. box (left, top, right, bottom) is what to cover and within the part
    of it where the skin is known. Further out the nearest known value holds.
    """

    def __init__(self, depth, box, within=None, *, step=2.0, window=(9, 11), soft=7.0):
        x0, y0, x1, y1 = box
        self.x, self.y = np.arange(x0, x1 + step / 2, step), np.arange(y0, y1 + step / 2, step)
        a, b, c, d = within or box
        t = depth(*np.meshgrid(np.clip(self.x, a, c), np.clip(self.y, b, d)))
        if not np.isfinite(t).all():
            raise ValueError("the skin has no depth somewhere in this box: narrow `within`")
        self.t, self.step = gaussian_filter(minimum_filter(t, window, mode="nearest"), soft, mode="nearest"), step

    def __call__(self, across, row):
        x = (np.asarray(across, float) - self.x[0]) / self.step
        a, b = np.broadcast_arrays((np.asarray(row, float) - self.y[0]) / self.step, x)
        at = [np.clip(a, 0, len(self.y) - 1).ravel(), np.clip(b, 0, len(self.x) - 1).ravel()]
        return map_coordinates(self.t, at, order=1).reshape(a.shape)


class Fringe:
    """The depth of hair that was drawn on the front view.

    It lies on the shell. Past `share` of width(row), the half width of the hair, every further pixel outwards goes
    turn pixels back, so that tips flick out beside the head. face(across, row) is the skin, see `Envelope`. rows
    are where hair starts to draw near the face, above the brows, and where it has arrived, at the eyes.
    ease(across, row) is added everywhere, to bring one temple closer for example.
    """

    def __init__(self, shell, width, rows, *, face=None, ease=None, share=0.93, turn=2.6):
        self.shell, self.width, self.rows, self.face = shell, width, rows, face
        self.ease, self.share, self.turn = ease, share, turn

    def __call__(self, across, row):
        x, y = np.broadcast_arrays(np.asarray(across, float), np.asarray(row, float))
        side = self.share * self.width(y)
        t = self.shell.front(np.clip(np.abs(x), 0, side) * np.sign(x), y)[..., 1]
        t = t + self.turn * np.maximum(np.abs(x) - side, 0)
        return t if self.ease is None else t + self.ease(x, y)

    def toward(self, amount, gap=9.0):
        """The depth for a `FrontLock`: near the eyes it goes amount (0..1) of the way to gap pixels before the face.

        Hair that stays on the shell all the way down hides the far eye as soon as the head turns.
        """
        if not amount:
            return lambda x, y, share: self(x, y)
        if self.face is None:
            raise ValueError("a fringe that draws near the face needs face=")

        def depth(x, y, share, face=self.face):
            t = self(x, y)
            return t + (face(x, y) - gap - t) * amount * smoothstep(*self.rows, y)

        return depth

    def edge(self, points, n, until=None):
        """An outline from root to tip: (across, row), or (across, row, depth) where the side view gave a depth.

        Returns n evenly spaced points and the share of its own depth that each one keeps, for `FrontLock`. Points
        with their own depth still follow `ease` above the rows `until`, or their root cuts through the neighbours.
        """
        p = np.array([[q[0], q[2] if len(q) > 2 else np.nan, q[1]] for q in points], float)
        own = np.isfinite(p[:, 1])
        p[~own, 1] = self(p[~own, 0], p[~own, 2])
        if self.ease is not None:
            p[own, 1] += (self.ease(p[:, 0], p[:, 2]) * (1 - smoothstep(*(until or self.rows), p[:, 2])))[own]
        d = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1)))]
        s = np.linspace(0, d[-1], n * 4)
        q = CubicSpline(d, p[:, [0, 2]], bc_type="natural")(s)
        t, k = PchipInterpolator(d, p[:, 1])(s), PchipInterpolator(d, own.astype(float))(s)
        e = even(np.stack([q[:, 0], t, q[:, 1], k * 1e-3], axis=1), n)  # the share is too small to count as length
        return e[:, :3], np.clip(e[:, 3] * 1e3, 0, 1)

    def solve_eye_clearance(self, locks_edges, eye_points, yaw_deg=42.0, *, min_gap_px=2.0, gap=9.0):
        """Audit oblique far-eye occlusion by front bangs and compute the minimum face pull-in needed.

        Give it the bangs between the far eye and the near side only. A side lock beyond the outer corner of the
        far eye counts as overlap as well, although it hides nothing.

        locks_edges  a `(left, right)` edge pair or sequence of `(left, right)` `(n, 3)` craft arrays
        eye_points   `(m, 3)` craft points `(across, back, row)` of the far eye (all on one side of x=0)
        yaw_deg      oblique viewing yaw in (0, 90) degrees looking across the face toward the far eye
        Returns dict with `occluded`, `max_overlap_px`, `required_pull_back_px`, and `recommended_toward`.
        """
        if not 0 < yaw_deg < 90:
            raise ValueError("solve_eye_clearance requires 0 < yaw_deg < 90")
        eye = np.atleast_2d(np.asarray(eye_points, float))
        if eye.ndim != 2 or eye.shape[1] != 3 or len(eye) == 0:
            raise ValueError("eye_points must be a non-empty (m, 3) array")
        if (
            isinstance(locks_edges, tuple)
            and len(locks_edges) == 2
            and np.asarray(locks_edges[0]).ndim == 2
            and np.asarray(locks_edges[0]).shape[1] == 3
        ):
            pairs = [locks_edges]
        else:
            pairs = list(locks_edges)
        rad = np.deg2rad(yaw_deg)
        cos_y, sin_y = float(np.cos(rad)), float(np.sin(rad))
        # Sign flips so the far eye sits at negative projected screen u regardless of left/right eye
        sign = 1.0 if float(np.mean(eye[:, 0])) <= 0.0 else -1.0
        u_eye_max = float(np.max(sign * eye[:, 0] * cos_y + eye[:, 1] * sin_y))
        row_lo, row_hi = float(eye[:, 2].min()) - 4.0, float(eye[:, 2].max()) + 4.0

        max_overlap = 0.0
        need_pull = 0.0
        max_avail = 0.0
        for left, right in pairs:
            parts = []
            for edge in (np.asarray(left, float), np.asarray(right, float)):
                if len(edge) >= 2 and edge[:, 2].min() <= row_hi and edge[:, 2].max() >= row_lo:
                    t_old = np.linspace(0.0, 1.0, len(edge))
                    t_new = np.linspace(0.0, 1.0, max(64, len(edge)))
                    parts.append(np.column_stack([np.interp(t_new, t_old, edge[:, k]) for k in range(3)]))
                elif len(edge):
                    parts.append(edge)
            if not parts:
                continue
            pts = np.vstack(parts)
            band = (pts[:, 2] >= row_lo) & (pts[:, 2] <= row_hi)
            if not band.any():
                continue
            sub = pts[band]
            # Only hairs between the midline/near side and the far eye that sit in front of the eye can occlude it
            in_front = sub[:, 1] < float(eye[:, 1].max())
            if not in_front.any():
                continue
            sub = sub[in_front]
            u_hair = sign * sub[:, 0] * cos_y + sub[:, 1] * sin_y
            # Overlap > 0 means hair protrudes past the far eye's inner edge across the sightline
            overlap = (u_eye_max + min_gap_px) - u_hair
            over = overlap > 0
            if over.any():
                worst = float(overlap[over].max())
                max_overlap = max(max_overlap, worst)
                need_pull = max(need_pull, worst / sin_y)
                if self.face is not None:
                    i_w = int(np.argmax(overlap))
                    t_shell = float(self(sub[i_w, 0], sub[i_w, 2]))
                    t_face = float(self.face(sub[i_w, 0], sub[i_w, 2])) - gap
                    max_avail = max(max_avail, max(t_face - t_shell, 1e-3))

        rec_toward = None
        if self.face is not None:
            rec_toward = (
                0.0 if need_pull <= 0 else round(float(np.clip(need_pull / max(max_avail, 1e-3), 0.0, 1.0)), 3)
            )
        return {
            "occluded": max_overlap > 0.0,
            "max_overlap_px": round(max_overlap, 3),
            "required_pull_back_px": round(need_pull, 3),
            "recommended_toward": rec_toward,
        }

    def window_locks(
        self,
        window_xy,
        crown_xy,
        *,
        base_locks=5,
        mid_locks=5,
        accent_locks=3,
        overlap=0.32,
        toward=0.65,
    ):
        """Generate 3-tier silky anime bang outlines from a measured front-hair lower edge.

        window_xy  `[[across, row], ...]` lower silhouette of the front hair (e.g. from `reading.mask_contour`)
        crown_xy   `(across, row)` parting origin on the crown
        Combines a forehead-sealing `base` tier, broader silky overlapping `mid` hero clumps (avoiding narrow spiky
        icicle teeth), and central/inner diagonal `accent` wisps. Pair primary locks with `locks.add_split_ends`
        and `Fringe.flank_wings` for full layered anime hair.
        Returns dicts `{name, tier, left, right, lift, toward, lean, part, skin}` ready for `Fringe.edge` -> `FrontLock`.
        """
        if base_locks < 2 or mid_locks < 2 or accent_locks < 0:
            raise ValueError("window_locks requires base_locks >= 2, mid_locks >= 2, accent_locks >= 0")
        w = np.asarray(window_xy, float)
        if w.ndim != 2 or w.shape[1] != 2 or len(w) < 6:
            raise ValueError("window_xy must be an (m>=6, 2) array of [across, row] points")
        order = np.argsort(w[:, 0])
        wx, wy = w[order, 0], w[order, 1]
        cx, cy = float(crown_xy[0]), float(crown_xy[1])
        x0, x1 = float(wx[0]), float(wx[-1])
        span = max(x1 - x0, 1.0)
        xs = np.linspace(x0, x1, 200)
        ys_raw = np.interp(xs, wx, wy)
        ys_sm = gaussian_filter1d(ys_raw, 4.5, mode="nearest")

        def _make_lock(
            name,
            tier,
            x_left,
            x_right,
            tip_x,
            tip_y,
            lift,
            tw,
            lean,
            sharp=0.94,
            hold=0.58,
            part=False,
            skin=0.0,
            fan=0.48,
            root_share=0.40,
        ):
            # Fan smoothly outward from crown (`fan < 0.6`) so upper temples stay 100% covered (no pinched tuft!)
            r_top = cy + 0.02 * (tip_y - cy)
            xm_mid = 0.5 * (x_left + x_right)
            root_c = cx + float(root_share) * (xm_mid - cx)
            hw_max = 0.5 * max(3.5, x_right - x_left)
            root_hw = max(2.8, 0.44 * hw_max)
            fracs = np.array([0.0, 0.14, 0.5 * (0.14 + hold), hold, hold + 0.48 * (1.0 - hold), 1.0])
            ys_l = r_top + (tip_y - r_top) * fracs
            arch = np.sin(np.pi * fracs)
            # Expand rapidly to xm_mid across upper forehead/temples, then sweep cleanly to tip_x
            mid_l = root_c + (xm_mid - root_c) * (fracs**fan) + (tip_x - xm_mid) * (fracs**1.35)
            bow = 0.12 * (xm_mid - cx) * arch
            belly = np.where(
                fracs <= hold,
                root_hw + (hw_max - root_hw) * (fracs / max(hold, 0.1)) ** 0.52,
                hw_max * np.maximum(0.0, (1.0 - fracs) / max(1.0 - hold, 0.1)) ** sharp,
            )
            belly[-1] = 0.0
            left_pts = [
                [round(float(m + b - h), 2), round(float(y), 2)]
                for m, b, h, y in zip(mid_l, bow, belly, ys_l, strict=True)
            ]
            right_pts = [
                [round(float(m + b + h), 2), round(float(y), 2)]
                for m, b, h, y in zip(mid_l, bow, belly, ys_l, strict=True)
            ]
            return {
                "name": name,
                "tier": tier,
                "left": left_pts,
                "right": right_pts,
                "lift": round(float(lift), 2),
                "toward": round(float(tw), 3),
                "lean": round(float(lean), 3),
                "part": bool(part),
                "skin": round(float(skin), 2),
            }

        specs: list[dict] = []
        # Tier 0: full temple-to-temple forehead seal extending +18% past [x0, x1] so temples are NEVER bald!
        y_valley = float(np.percentile(ys_sm, 20))
        y_base_cap = cy + 0.92 * (y_valley - cy)
        bx0, bx1 = x0 - 0.18 * span, x1 + 0.18 * span
        b_edges = np.linspace(bx0, bx1, base_locks + 1)
        b_ov = max(float(overlap), 0.42)
        for i in range(base_locks):
            pad = b_ov * (b_edges[i + 1] - b_edges[i])
            xl, xr = max(bx0, b_edges[i] - pad), min(bx1, b_edges[i + 1] + pad)
            xm = 0.5 * (xl + xr)
            in_band = (xs >= max(x0, xl)) & (xs <= min(x1, xr))
            loc_y = float(np.min(ys_sm[in_band])) if in_band.any() else y_valley
            # Outer temple base locks descend deeper to seal the temple-to-ear transition cleanly
            outer_k = smoothstep(0.32 * span, 0.56 * span, abs(xm - cx))
            y_sub = min(y_base_cap, loc_y - 0.02 * (y_valley - cy)) + outer_k * 0.22 * (y_valley - cy)
            specs.append(
                _make_lock(
                    f"bang.base.{i}",
                    "base",
                    xl,
                    xr,
                    xm,
                    y_sub,
                    0.8 + 0.3 * (i % 2),
                    toward * (0.75 - 0.35 * outer_k),
                    0.0,
                    0.82,
                    0.66,
                    part=True,
                    fan=0.38,
                    root_share=0.52,
                )
            )

        # Tier 1: broader, silkier overlapping hero clumps guided by lower-edge peaks
        peaks = [i for i in range(2, len(xs) - 2) if ys_sm[i] >= ys_sm[i - 1] and ys_sm[i] > ys_sm[i + 1]]
        peak_x = [float(xs[i]) for i in sorted(peaks, key=lambda i: ys_sm[i], reverse=True)]
        chosen: list[float] = []
        min_sep = span / (mid_locks * 1.35)
        for px in peak_x:
            if all(abs(px - q) >= min_sep for q in chosen):
                chosen.append(px)
            if len(chosen) >= mid_locks:
                break
        if len(chosen) < mid_locks:
            for fx in np.linspace(x0 + 0.10 * span, x1 - 0.10 * span, mid_locks):
                if all(abs(float(fx) - q) >= min_sep * 0.72 for q in chosen):
                    chosen.append(float(fx))
                if len(chosen) >= mid_locks:
                    break
        chosen.sort()
        m_bounds = [x0, *(0.5 * (a + b) for a, b in zip(chosen[:-1], chosen[1:], strict=True)), x1]
        for i, tx in enumerate(chosen):
            w_slot = m_bounds[i + 1] - m_bounds[i]
            xl = max(bx0, tx - 0.58 * w_slot)
            xr = min(bx1, tx + 0.58 * w_slot)
            ty = float(np.interp(tx, xs, ys_raw))
            lean_dir = -0.24 if tx < cx else 0.24
            is_central = abs(tx - cx) < 0.42 * span
            tw_loc = toward if is_central else toward * 0.44
            specs.append(
                _make_lock(
                    f"bang.mid.{i}",
                    "mid",
                    xl,
                    xr,
                    tx,
                    ty,
                    2.2 + 0.6 * (i % 3),
                    tw_loc,
                    lean_dir,
                    1.38,
                    0.38,
                    part=True,
                    skin=0.92 if is_central else 0.35,
                    fan=0.44,
                    root_share=0.30,
                )
            )

        # Tier 2: slender curved diagonal hero wisps anchored around the deepest central/inner bang tips
        if accent_locks > 0:
            ctr_mask = (xs >= cx - 0.25 * span) & (xs <= cx + 0.25 * span)
            ctr_xs = xs[ctr_mask]
            hero_x = float(ctr_xs[int(np.argmax(ys_sm[ctr_mask]))]) if len(ctr_xs) else cx
            if accent_locks == 1:
                a_xs = np.array([hero_x])
            else:
                spread = np.linspace(x0 + 0.18 * span, x1 - 0.18 * span, accent_locks)
                spread[int(np.argmin(np.abs(spread - hero_x)))] = hero_x
                a_xs = spread
            for i, ax in enumerate(a_xs):
                is_hero = abs(float(ax) - hero_x) < 1e-3
                hw = (0.068 if is_hero else 0.048) * span
                ty = float(np.interp(ax, xs, ys_raw)) + (2.5 if is_hero else 1.0)
                drift = (0.032 if is_hero else 0.052) * span * (1.0 if i % 2 == 0 else -1.0)
                specs.append(
                    _make_lock(
                        f"bang.accent.{i}",
                        "accent",
                        ax - hw,
                        ax + hw,
                        ax + drift,
                        ty,
                        3.6 + 0.4 * (i % 2),
                        toward * 0.94,
                        0.24 if drift > 0 else -0.24,
                        1.52,
                        0.34,
                        part=True,
                        skin=0.95,
                        fan=0.52,
                        root_share=0.30,
                    )
                )
        return specs

    def flank_wings(
        self,
        face_hw,
        ear_row,
        jaw_row,
        *,
        crown_row=None,
        layers=3,
        flare_px=None,
        side=None,
        toward=0.35,
        frame_cheek=True,
    ):
        """Generate temple-bridging cheek-framing locks and outward-flaring feathered side wings.

        face_hw      half width of the face at eye/cheek level in craft pixels
        ear_row      vertical row near the top of the ear / outer temple
        jaw_row      vertical row near the jaw / chin corner
        frame_cheek  when True (default), also emits soft inner cheek-hugging locks (`frame.L/R`) curving over
                     the temple & front ear edge down along the cheek/jawline so temples and cheeks stay framed.
        The shape of the wings is that of one hairstyle. For another cut, read the edges of its locks from the sheet.
        Returns dicts `{name, tier, side, left, right, lift, toward, lean}` ready for `Fringe.edge` -> `FrontLock`.
        """
        if layers < 1 or face_hw <= 0 or jaw_row <= ear_row:
            raise ValueError("flank_wings requires layers >= 1, face_hw > 0, and jaw_row > ear_row")
        fl = float(0.40 * face_hw if flare_px is None else flare_px)
        r_top = float(ear_row - 0.90 * (jaw_row - ear_row) if crown_row is None else crown_row)
        sides = (1, -1) if side is None else (1 if side > 0 else -1,)
        specs: list[dict] = []
        for s in sides:
            tag = "L" if s > 0 else "R"
            if frame_cheek:
                # Broad temple-sealing + soft cheek-hugging inner framing lock curving gently toward chin/jaw
                fracs_c = np.array([0.0, 0.22, 0.46, 0.70, 0.88, 1.0])
                r1_c = jaw_row + 0.34 * (jaw_row - ear_row)
                ys_c = r_top + (r1_c - r_top) * fracs_c
                cx_c = s * face_hw * np.array([0.48, 0.94, 1.04, 0.98, 0.84, 0.74])
                hw_c = face_hw * np.array([0.09, 0.22, 0.22, 0.16, 0.08, 0.0])
                specs.append(
                    {
                        "name": f"frame.{tag}.0",
                        "tier": "frame",
                        "side": s,
                        "left": [
                            [round(float(x - h), 2), round(float(y), 2)]
                            for x, h, y in zip(cx_c, hw_c, ys_c, strict=True)
                        ],
                        "right": [
                            [round(float(x + h), 2), round(float(y), 2)]
                            for x, h, y in zip(cx_c, hw_c, ys_c, strict=True)
                        ],
                        "lift": 2.4,
                        "toward": round(float(toward * 0.85), 3),
                        "lean": round(float(-0.18 * s), 3),
                    }
                )
            for i in range(layers):
                u = i / max(layers - 1, 1)
                r0 = r_top + 0.10 * u * (jaw_row - r_top)
                r1 = ear_row + (0.58 + 0.56 * u) * (jaw_row - ear_row)
                hw0 = (0.14 + 0.04 * (1.0 - u)) * face_hw
                flare = fl * (0.45 + 0.65 * (1.0 - 0.35 * u))
                fracs = np.array([0.0, 0.26, 0.54, 0.80, 1.0])
                ys = r0 + (r1 - r0) * fracs
                # Taper roots cleanly inside temple (`0.18 * hw0`), sweep around ear, then flare outward to feather tip
                cx_m = s * (face_hw * (0.72 + 0.30 * (fracs**0.55) + 0.06 * u) + flare * (fracs**1.65))
                hw = hw0 * np.where(
                    fracs <= 0.45, 0.18 + 0.82 * (fracs / 0.45) ** 0.7, ((1.0 - fracs) / 0.55) ** 0.92
                )
                hw[-1] = 0.0
                left_pts = [
                    [round(float(x - h), 2), round(float(y), 2)] for x, h, y in zip(cx_m, hw, ys, strict=True)
                ]
                right_pts = [
                    [round(float(x + h), 2), round(float(y), 2)] for x, h, y in zip(cx_m, hw, ys, strict=True)
                ]
                specs.append(
                    {
                        "name": f"flank.{tag}.{i}",
                        "tier": "flank",
                        "side": s,
                        "left": left_pts,
                        "right": right_pts,
                        "lift": round(1.8 + 0.9 * i, 2),
                        "toward": round(float(toward), 3),
                        "lean": round(float(0.22 * s), 3),
                    }
                )
        return specs

    def from_hair_mask(
        self,
        mask,
        to_craft,
        crown_xy,
        face_hw,
        *,
        eye_row,
        jaw_row,
        mid_locks=5,
        flank_layers=4,
        toward=0.68,
        threshold=128,
    ):
        """Extract asymmetric arched bangs, diagonal temple frames, mask-driven scythe cheek wings, and sleek tresses from a 2D front-hair mask.

        mask       2D boolean/uint8 array, or a PIL Image with alpha or in greyscale, of the front hair layer
        to_craft   callable mapping `(N, 2)` mask `[col, row]` pixels -> `(N, 2)` craft `[across, row]` pixels,
                   OR `None` (recommended!) to auto-calibrate scale directly from the mask's inner face cavity and
                   central bang length so outer wolf-cut cheek wings flare at full artist proportion while arches hug the brows.
        crown_xy   `(across, row)` parting origin on the crown
        face_hw    face half-width at eye/cheek level in craft pixels
        The number and the width of the arches, temple locks and wings are the proportions of one hairstyle. For another
        cut, read the left and right edges of its locks from the sheet and give them to `Fringe.edge`.
        Returns dicts `{name, tier, side, left, right, lift, toward, lean, part, skin}` ready for `Fringe.edge` -> `FrontLock`.
        """
        m = coverage(mask, threshold)
        if not m.any():
            raise ValueError("from_hair_mask found no foreground pixels")
        ys_m, xs_m = np.nonzero(m)
        my0, my1 = int(ys_m.min()), int(ys_m.max())
        mx0, mx1 = int(xs_m.min()), int(xs_m.max())
        mh = max(1, my1 - my0)
        mw = max(1, mx1 - mx0)
        m_cx = 0.5 * (mx0 + mx1)
        cx, cy = float(crown_xy[0]), float(crown_xy[1])
        fhw = float(face_hw)
        er, jr = float(eye_row), float(jaw_row)
        face_h = max(jr - er, 8.0)

        # Auto-calibrate mask -> craft transform from the mask's own transparent inner face cavity & central bang reach!
        if to_craft is None:
            cav_hws = []
            for frac in (0.48, 0.52, 0.56, 0.60, 0.64, 0.68):
                ri = int(np.clip(round(my0 + frac * mh), my0, my1))
                fg = np.flatnonzero(m[ri, mx0 : mx1 + 1])
                if len(fg) < 4:
                    continue
                gaps = np.where(np.diff(fg) > max(12, int(0.14 * mw)))[0]
                if len(gaps):
                    best = max(gaps, key=lambda g: fg[g + 1] - fg[g])
                    gl, gr = mx0 + fg[best], mx0 + fg[best + 1]
                    # Keep only central face cavity straddling midline
                    if gl < m_cx + 0.12 * mw and gr > m_cx - 0.12 * mw:
                        cav_hws.append(0.5 * float(gr - gl))
            if cav_hws:
                sx_auto = (0.90 * fhw) / max(float(np.median(cav_hws)), 1.0)
            else:
                sx_auto = (1.36 * fhw) / max(0.5 * mw, 1.0)
            # Clamp outer flare scale cleanly inside [1.18, 2.02] * face_hw
            sx_auto = float(np.clip(sx_auto, (1.18 * fhw) / max(0.5 * mw, 1.0), (2.02 * fhw) / max(0.5 * mw, 1.0)))
            # Measure central bang tip depth to align vertical scale cleanly onto eye/nose-bridge zone
            c_tips = []
            for dx_f in np.linspace(-0.08, 0.08, 9):
                ci = int(np.clip(round(m_cx + dx_f * mw), mx0, mx1))
                col_fg = np.flatnonzero(m[my0 : my0 + int(0.68 * mh), ci])
                if len(col_fg):
                    breaks = np.where(np.diff(col_fg) > max(8, int(0.08 * mh)))[0]
                    c_tips.append(float(col_fg[breaks[0]] if len(breaks) else col_fg[-1]))
            sy_auto = sx_auto
            if c_tips:
                tip_m = float(np.percentile(c_tips, 85))
                if tip_m > 8.0:
                    y_target_lo = (er - 0.05 * face_h) - cy
                    y_target_hi = (er + 0.28 * face_h) - cy
                    if tip_m * sy_auto > y_target_hi:
                        sy_auto = max(0.75 * sx_auto, y_target_hi / tip_m)
                    elif tip_m * sy_auto < y_target_lo:
                        sy_auto = min(1.30 * sx_auto, y_target_lo / tip_m)

            def to_craft(pts):
                p = np.asarray(pts, float)
                return np.column_stack([cx + (p[:, 0] - m_cx) * sx_auto, cy + (p[:, 1] - my0) * sy_auto])

        # 1. Sample inner forehead/eye-arch lower edge directly from the mask (keeps open eye arches & central sweep!)
        cols = np.linspace(mx0, mx1, 180)
        probe = np.asarray(to_craft(np.column_stack([cols, np.full_like(cols, my0)])), float)
        in_x = probe[:, 0]
        top_c = float(to_craft(np.array([[m_cx, float(my0)]]))[0, 1])
        bot_c = float(to_craft(np.array([[m_cx, float(my1)]]))[0, 1])
        m_per_c = mh / max(bot_c - top_c, 1.0)
        y_arch_cut = int(np.clip(round(my0 + (jr + 0.10 * face_h - top_c) * m_per_c), my0 + 4, my1))
        arch_pts = []
        gap_cut = max(8, int(0.08 * mh))
        for col_f, gx in zip(cols, in_x, strict=True):
            if abs(gx - cx) > 1.05 * fhw:
                continue
            ci = int(np.clip(round(col_f), mx0, mx1))
            col_fg = np.flatnonzero(m[my0 : y_arch_cut + 1, ci])
            if not len(col_fg):
                continue
            breaks = np.where(np.diff(col_fg) > gap_cut)[0]
            y_bot_m = my0 + int(col_fg[breaks[0]] if len(breaks) else col_fg[-1])
            pt_c = np.asarray(to_craft(np.array([[float(ci), float(y_bot_m)]])), float)[0]
            arch_pts.append([float(pt_c[0]), float(pt_c[1])])
        if len(arch_pts) < 8:
            arch_pts = np.column_stack(
                [
                    np.linspace(cx - fhw, cx + fhw, 21),
                    np.interp(np.linspace(-1, 1, 21), [-1, 0, 1], [er, er + 0.18 * face_h, er]),
                ]
            ).tolist()

        # Generate full-temple forehead base + arched silky hero bangs via window_locks
        specs = self.window_locks(
            arch_pts,
            crown_xy,
            base_locks=6,
            mid_locks=mid_locks,
            accent_locks=3,
            overlap=0.42,
            toward=toward,
        )
        for sp in specs:
            sp["side"] = (
                0
                if abs(0.5 * (sp["left"][-1][0] + sp["right"][-1][0]) - cx) < 0.18 * fhw
                else (1 if sp["left"][-1][0] > cx else -1)
            )
            if sp["tier"] == "base":
                # Keep crown base roots snugly ON the rounded skull dome (never overhanging narrow crown apex!)
                y0_b = float(sp["left"][0][1])
                w_lim = max(0.32 * fhw, 0.78 * float(self.width(y0_b)))
                xl0 = float(np.clip(sp["left"][0][0], cx - w_lim, cx + w_lim))
                xr0 = float(np.clip(sp["right"][0][0], cx - w_lim, cx + w_lim))
                if xr0 - xl0 < 4.0:
                    mid0 = 0.5 * (xl0 + xr0)
                    xl0, xr0 = mid0 - 2.0, mid0 + 2.0
                sp["left"][0][0] = round(xl0, 2)
                sp["right"][0][0] = round(xr0, 2)

        # Diagonal temple-framing bangs sweeping gracefully from crown parting over the outer brow/eye corners
        for s in (1, -1):
            tag = "L" if s > 0 else "R"
            fracs_d = np.array([0.0, 0.22, 0.46, 0.72, 0.90, 1.0])
            r0_d = cy + 0.08 * (er - cy)
            y_end_d = er + 0.12 * face_h
            ys_d = r0_d + (y_end_d - r0_d) * fracs_d
            x_root_d = min(0.24 * fhw, 0.52 * max(float(self.width(r0_d)), 4.0))
            xm_d = cx + s * np.array([x_root_d, 0.52 * fhw, 0.74 * fhw, 0.90 * fhw, 0.98 * fhw, 1.02 * fhw])
            hw_d = fhw * np.array([0.04, 0.16, 0.16, 0.10, 0.04, 0.0])
            specs.append(
                {
                    "name": f"bang.temple.{tag}",
                    "tier": "mid",
                    "side": s,
                    "left": [
                        [round(float(x - h), 2), round(float(y), 2)]
                        for x, h, y in zip(xm_d, hw_d, ys_d, strict=True)
                    ],
                    "right": [
                        [round(float(x + h), 2), round(float(y), 2)]
                        for x, h, y in zip(xm_d, hw_d, ys_d, strict=True)
                    ],
                    "lift": 1.9,
                    "toward": round(float(toward * 0.52), 3),
                    "lean": round(float(0.24 * s), 3),
                    "part": True,
                    "skin": 0.48,
                }
            )

        # 2. Measure ACTUAL outer left/right mask boundaries for bold scythe-curved outward wolf-cut cheek feathers!
        r_scan_lo = cy + 0.22 * (er - cy)
        r_scan_hi = jr + 0.36 * face_h
        my_lo = int(np.clip(round(my0 + (r_scan_lo - top_c) * m_per_c), my0, my1))
        my_hi = int(np.clip(round(my0 + (r_scan_hi - top_c) * m_per_c), my_lo + 6, my1))
        scan_rows = np.linspace(my_lo, my_hi, 72)
        for s in (1, -1):
            tag = "L" if s > 0 else "R"
            outer_xy = []
            for rf in scan_rows:
                ri = int(np.clip(round(rf), my0, my1))
                r_fg = np.flatnonzero(m[ri, mx0 : mx1 + 1])
                if not len(r_fg):
                    continue
                xm_edge = float(mx0 + (r_fg[-1] if s > 0 else r_fg[0]))
                pt = np.asarray(to_craft(np.array([[xm_edge, float(ri)]])), float)[0]
                if s * (pt[0] - cx) > 0.55 * fhw:
                    outer_xy.append([float(pt[0]), float(pt[1])])
            if len(outer_xy) >= 6:
                o_arr = np.asarray(outer_xy, float)
                ext = gaussian_filter1d(s * (o_arr[:, 0] - cx), 1.4, mode="nearest")
                rows_o = o_arr[:, 1]
                pks = [
                    i
                    for i in range(2, len(ext) - 2)
                    if ext[i] >= ext[i - 1] and ext[i] > ext[i + 1] and ext[i] > 1.08 * fhw
                ]
                pks.sort(key=lambda i: ext[i], reverse=True)
                chosen_i: list[int] = []
                min_dy = 0.22 * face_h
                for i in pks:
                    if all(abs(rows_o[i] - rows_o[j]) >= min_dy for j in chosen_i):
                        chosen_i.append(i)
                    if len(chosen_i) >= flank_layers:
                        break
                if len(chosen_i) < flank_layers:
                    for frac in np.linspace(0.26, 0.86, flank_layers):
                        ci = int(round(frac * (len(rows_o) - 1)))
                        if all(abs(rows_o[ci] - rows_o[j]) >= min_dy * 0.65 for j in chosen_i):
                            chosen_i.append(ci)
                        if len(chosen_i) >= flank_layers:
                            break
                chosen_i.sort()
                for idx_f, ci in enumerate(chosen_i):
                    tip_x = float(o_arr[ci, 0])
                    tip_y = float(rows_o[ci])
                    tip_ext = max(abs(tip_x - cx), 1.24 * fhw)
                    # Seat root cleanly ON the rounded skull dome with razor-thin start width (zero floating crown knobs!)
                    r0 = cy + (0.18 + 0.08 * idx_f) * max(tip_y - cy, 1.0)
                    w_dome = float(self.width(r0))
                    x_root = min(0.48 * fhw, 0.68 * max(w_dome, 4.0))
                    hw0 = (0.19 + 0.03 * (idx_f % 2)) * fhw
                    fracs = np.array([0.0, 0.22, 0.48, 0.76, 1.0])
                    up_flick = (-0.05 * face_h * (fracs**3.0)) if tip_ext > 1.35 * fhw else 0.0
                    ys_w = r0 + (tip_y - r0) * fracs + up_flick
                    x_mid = cx + s * (x_root + (tip_ext - x_root) * (fracs**1.42))
                    hw_w = hw0 * np.where(
                        fracs <= 0.40, 0.03 + 0.97 * (fracs / 0.40) ** 0.85, ((1.0 - fracs) / 0.60) ** 1.18
                    )
                    hw_w[-1] = 0.0
                    specs.append(
                        {
                            "name": f"flank.{tag}.{idx_f}",
                            "tier": "flank",
                            "side": s,
                            "left": [
                                [round(float(x - h), 2), round(float(y), 2)]
                                for x, h, y in zip(x_mid, hw_w, ys_w, strict=True)
                            ],
                            "right": [
                                [round(float(x + h), 2), round(float(y), 2)]
                                for x, h, y in zip(x_mid, hw_w, ys_w, strict=True)
                            ],
                            "lift": round(0.85 + 0.55 * idx_f, 2),
                            "toward": round(float(toward * 0.34), 3),
                            "lean": round(float(0.32 * s), 3),
                            "part": idx_f == 0,
                            "skin": 0.0,
                        }
                    )

            # Soft inward cheek-hugging hook framing the jawline cleanly (dome-seated razor-thin root!)
            fracs_c = np.array([0.0, 0.22, 0.46, 0.70, 0.88, 1.0])
            r0_c = cy + 0.24 * (er - cy)
            r1_c = jr + 0.28 * face_h
            ys_c = r0_c + (r1_c - r0_c) * fracs_c
            x_root_c = min(0.46 * fhw, 0.68 * max(float(self.width(r0_c)), 4.0))
            cx_c = cx + s * np.array([x_root_c, 0.90 * fhw, 1.00 * fhw, 0.93 * fhw, 0.78 * fhw, 0.66 * fhw])
            hw_c = fhw * np.array([0.02, 0.14, 0.16, 0.12, 0.05, 0.0])
            specs.append(
                {
                    "name": f"frame.{tag}.0",
                    "tier": "frame",
                    "side": s,
                    "left": [
                        [round(float(x - h), 2), round(float(y), 2)]
                        for x, h, y in zip(cx_c, hw_c, ys_c, strict=True)
                    ],
                    "right": [
                        [round(float(x + h), 2), round(float(y), 2)]
                        for x, h, y in zip(cx_c, hw_c, ys_c, strict=True)
                    ],
                    "lift": 1.6,
                    "toward": round(float(toward * 0.68), 3),
                    "lean": round(float(-0.22 * s), 3),
                    "part": False,
                    "skin": 0.38,
                }
            )

            # 3. Long hanging front tresses below jaw: anchor root sleekly up inside temple (zero cheek bulbs!)
            if bot_c > jr + 0.65 * face_h:
                my_t0 = int(np.clip(round(my0 + (er - top_c) * m_per_c), my0, my1 - 4))
                t_rows = np.linspace(my_t0, my1, 14)
                t_pts = []
                for rf in t_rows:
                    ri = int(np.clip(round(rf), my0, my1))
                    r_fg = np.flatnonzero(m[ri, mx0 : mx1 + 1])
                    if not len(r_fg):
                        continue
                    xs_c = np.asarray(
                        to_craft(np.column_stack([mx0 + r_fg.astype(float), np.full(len(r_fg), float(ri))])), float
                    )
                    side_xs = xs_c[s * (xs_c[:, 0] - cx) > 0.35 * fhw]
                    if len(side_xs) >= 3:
                        xl_s, xr_s = float(side_xs[:, 0].min()), float(side_xs[:, 0].max())
                        t_pts.append([0.5 * (xl_s + xr_s), float(side_xs[0, 1]), max(2.0, 0.5 * (xr_s - xl_s))])
                if len(t_pts) >= 5:
                    ta = np.asarray(t_pts, float)
                    # Extend root smoothly up into temple (cy + 0.42*(er-cy)) with sleek narrow root taper -> zero cheek bulb!
                    y_root_t = cy + 0.42 * (er - cy)
                    y_grid = np.linspace(y_root_t, float(ta[-1, 1]), 16)
                    tx_raw = np.interp(y_grid, ta[:, 1], gaussian_filter1d(ta[:, 0], 1.2, mode="nearest"))
                    tw_raw = np.minimum(
                        np.interp(y_grid, ta[:, 1], gaussian_filter1d(ta[:, 2], 1.2, mode="nearest")), 0.25 * fhw
                    )
                    u_t = np.linspace(0.0, 1.0, len(y_grid))
                    tw_sm = (
                        tw_raw
                        * np.minimum(1.0, 0.20 + 0.80 * (u_t / 0.26) ** 0.75)
                        * np.minimum(1.0, ((1.0 - u_t) / 0.14) ** 0.85)
                    )
                    tw_sm[-1] = 0.0
                    specs.append(
                        {
                            "name": f"tress.{tag}.0",
                            "tier": "tress",
                            "side": s,
                            "left": [
                                [round(float(x - w), 2), round(float(y), 2)]
                                for x, y, w in zip(tx_raw, y_grid, tw_sm, strict=True)
                            ],
                            "right": [
                                [round(float(x + w), 2), round(float(y), 2)]
                                for x, y, w in zip(tx_raw, y_grid, tw_sm, strict=True)
                            ],
                            "lift": 0.9,
                            "toward": 0.0,
                            "lean": round(float(0.14 * s), 3),
                            "part": False,
                            "skin": 0.0,
                        }
                    )
        return specs


def flow(*pieces, n=90, soft=3.0, first=1.0):
    """One line through points and pieces of lines, its corners rounded over soft pixels and both ends kept."""
    p = np.concatenate([np.atleast_2d(np.asarray(q, float)) for q in pieces])
    p = even(p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 0.4]], 400)
    if soft:
        k = soft * 400 / np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        before, after = 2 * p[:1] - p[1:60][::-1], 2 * p[-1:] - p[-60:-1][::-1]
        p = gaussian_filter1d(np.concatenate([before, p, after]), k, axis=0)[59:-59]
    return even(p, n, first)


def parting(shell, start, goal, leave, fall=0.62, n=60):
    """From a point of the parting to a goal lower on the shell: out along `leave` first, then down into the goal.

    fall is the share of the height that comes straight down at the end. Hair that takes the shortest way instead
    looks combed flat.
    """
    a, d = np.asarray(start, float), np.asarray(goal, float)
    b, c = a + np.asarray(leave, float), d - np.array([0.0, 0.0, fall * (d[2] - a[2])])
    v = np.linspace(0, 1, n)[:, None]
    return shell.snap((1 - v) ** 3 * a + 3 * (1 - v) ** 2 * v * b + 3 * (1 - v) * v**2 * c + v**3 * d)


def sides(centre, width, normal):
    """Both edges of a lock from its centre line, its width and its outward direction at every point.

    Returns the left edge, the right edge and the outward direction made square to the line.
    """
    along = unit(np.gradient(centre, axis=0))
    out = unit(normal - along * (normal * along).sum(axis=1, keepdims=True))
    e = unit(np.cross(along, out)) * (0.5 * np.asarray(width, float))[:, None]
    return centre - e, centre + e, out


def strand(name, path, width, *, shell=None, normal=None, n=70, root=0.12, taper=2.6, **options):
    """One thin hair through a few (across, depth, row) points. It faces away from the shell unless told otherwise.

    Lay it along the flow of the locks below. A hair that crosses them reads as a scratch.
    """
    c, v = curve(path, n), np.linspace(0, 1, n)
    if normal is not None:
        out = np.broadcast_to(np.asarray(normal, float), c.shape)
    elif shell is not None:
        out = shell.normal(c)
    else:
        raise ValueError(f"strand {name} needs a shell or a normal")
    w = width * np.minimum(np.clip(v / root, 0.12, 1) ** 0.7, (1 - v**taper) + 0.03)
    left, right, out = sides(c, w, out)
    thin = dict(snap=0.0, normal=out, bulge=0.40, thick=0.40, root=4.0, fade=6.0, lines=0.0, folds=0.3, edge=0.35)
    return Lock(name, left, right, **{**thin, **options})


def crescent(left, right, start=0.80, power=1.3, lean=0.0):
    """Close a lock: over its last part both edges run together, in a curve that leans to one side (-0.5..0.5)."""
    v = np.linspace(0, 1, len(left))
    c, w = 0.5 * (left + right), 1 - np.clip((v - start) / (1 - start), 0, 1) ** power
    m = c + (left - c) * (lean * smoothstep(start, 1, v))[:, None]
    return m + (left - c) * w[:, None], m + (right - c) * w[:, None]


def falling(depth, lift, bound=None, soft=3.0):
    """Hair that comes over the shoulder: lift in front of the clothes, straight down from its foremost point on.

    depth is the front of the clothes at every point of the line, root to tip. Use a large value where the hair is
    still above them. bound is a depth it may not lie behind, from the side view.
    """
    t = np.minimum.accumulate(np.asarray(depth, float) - lift)
    return gaussian_filter1d(t if bound is None else np.minimum(t, bound), soft, mode="nearest")


def sunk(lift=0.0, length=24.0, deep=12.0):
    """A lift that starts deep pixels lower, so that the cut end of the root vanishes under the lock above."""
    return lambda s, c: lift - deep * (1 - smoothstep(0, length, s))


def climb(low, *steps):
    """A lift in (gain, from, to) steps along the lock.

    Give all locks the same first step. The crown then keeps one height at the parting, and neighbours differ in
    height only further on. Otherwise its outline has teeth.
    """

    def lift(s, c):
        z = low
        for gain, a, b in steps:
            z = z + gain * smoothstep(a, b, s)
        return z

    return lift


def passes(left, right, row):
    """How far from its root a lock reaches a sheet row. Glosses put there line up around the head."""
    c = 0.5 * (left + right)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    return float(np.interp(row, np.maximum.accumulate(c[:, 2]), s))


def cap(shell, crown, hairline, inset=8.0, *, rows=30, columns=144, power=0.85):
    """A plain ground under the locks, so that no skin shows in the gaps. Give it a flat colour and no outline.

    crown is the sheet row it starts at and hairline(angle) the row it ends at, from 0 at the face to 180 at the
    back. inset is how far it stays below the shell, or a function of (points, angle).
    """
    turn = np.linspace(0, 360, columns + 1)[:-1]
    a = np.minimum(turn, 360 - turn)
    y = crown + (hairline(a)[None] - crown) * np.linspace(0, 1, rows)[:, None] ** power
    p = shell.around(np.broadcast_to(turn, y.shape), y)
    deep = inset(p, np.broadcast_to(a, y.shape)) if callable(inset) else inset
    p = p - shell.normal(p) * np.broadcast_to(np.asarray(deep, float), y.shape)[..., None]
    return Piece(p.reshape(-1, 3), quads(rows, columns, ring=True), quad_uv(rows, columns, ring=True), 0.0)
