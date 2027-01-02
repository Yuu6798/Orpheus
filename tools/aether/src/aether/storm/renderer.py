"""Stage V2 Storm Renderer (hardware OpenGL 3.30 + deterministic pure-CPU ray/projection fallback) and CLI/API runner.

Guarantees 1-bit frame-independent determinism (`frame(i)` produces identical pixels regardless of render order
or chunk boundaries) and executes `aether-storm/0.1` specifications end-to-end with `cues_sha256` provenance.
"""

from __future__ import annotations

import hashlib
import json
import math
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ._jit import try_moderngl
from .camera_particles import (
    StormCamera,
    StormParticles,
    column_lights_from_cues,
    columns_from_cues,
    eval_look_curves,
    look_axes,
    waves_from_cues,
)
from .character import CharacterPalette, CharacterRig
from .cues import CueTable, Line
from .lights import eval_bolt_diffuse, pack, set_uniforms
from .shaders import assemble_shader
from .sound import write_sound_bundle
from .stage_v2 import (
    build_stage_v2,
    synthesize_sky_dome_v2,
    write_stage_v2_textures,
)

SPEC_SCHEMA = "aether-storm/0.1"
RUN_SCHEMA = "aether-storm-run/0.1"
NEAR_M, FAR_M = 0.05, 260.0
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
GL_INT_TYPES = frozenset({0x1404, 0x8B53, 0x8B54, 0x8B55, 0x8B56, 0x8B5E, 0x8B62, 0x1405})
TEX_UNITS: dict[str, int] = {
    "tex": 0,
    "gloss": 1,
    "uShMoon": 2,
    "uShBolt": 3,
    "uSkyMap": 4,
    "uMirrorTex": 5,
    "uSceneTex": 6,
    "uSceneDep": 7,
    "uDep": 8,
    "a": 9,
    "b": 10,
    "g": 10,
    "uSkyDome": 11,
    "uSkyNorm": 12,
    "uCanopyTex": 13,
    "uStoneTex": 14,
}


def persp_matrix(fov_deg: float, aspect: float, near: float = NEAR_M, far: float = FAR_M) -> np.ndarray:
    t = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    mat = np.zeros((4, 4), dtype=float)
    mat[0, 0] = t / aspect
    mat[1, 1] = t
    mat[2, 2] = -(far + near) / (far - near)
    mat[2, 3] = -2.0 * far * near / (far - near)
    mat[3, 2] = -1.0
    return mat


def view_matrix(eye: np.ndarray, right: np.ndarray, up: np.ndarray, fwd: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=float)
    mat[0, :3], mat[1, :3], mat[2, :3] = right, up, -np.asarray(fwd, dtype=float)
    mat[:3, 3] = -mat[:3, :3] @ eye
    return mat


def ortho_matrix(
    mid: Sequence[float] | np.ndarray,
    direction: Sequence[float] | np.ndarray,
    radius: float,
    back: float | None = None,
    ahead: float | None = None,
) -> np.ndarray:
    d = np.asarray(direction, dtype=float)
    d /= max(float(np.linalg.norm(d)), 1e-12)
    x = np.cross((0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (0.0, 1.0, 0.0), d)
    x /= max(float(np.linalg.norm(x)), 1e-12)
    y = np.cross(d, x)
    b = back if back is not None else radius
    a = ahead if ahead is not None else radius
    mat = np.eye(4, dtype=float)
    mat[0, :3] = x / radius
    mat[1, :3] = y / radius
    mat[2, :3] = -d * 2.0 / (a + b)
    mat[:3, 3] = -mat[:3, :3] @ np.asarray(mid, dtype=float)
    mat[2, 3] += (b - a) / (a + b)
    return mat


def halton(index: int, base: int) -> float:
    f, res = 1.0, 0.0
    cur = index
    while cur > 0:
        f /= base
        res += f * (cur % base)
        cur //= base
    return res


def refine_polyline(
    pts: np.ndarray,
    eye: np.ndarray,
    px_k: float,
    wide: float = 0.0,
    want: float = 10.0,
    most: int = 3,
    rough: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    ix = np.arange(len(pts), dtype=float)
    r = np.maximum(np.linalg.norm((pts[1:] + pts[:-1]) / 2.0 - eye, axis=1), 0.05) * px_k
    px = np.linalg.norm(np.diff(pts, axis=0), axis=1) / r / np.maximum(want, wide / r)
    steps = int(np.clip(math.ceil(math.log2(max(float(np.quantile(px, 0.8)), 1e-6))), 0, most))
    key = zlib.crc32(np.round(pts, 3).tobytes()) if steps else 0
    cur_p = pts
    for k in range(steps):
        d = cur_p[1:] - cur_p[:-1]
        seg_l = np.linalg.norm(d, axis=1, keepdims=True)
        jit = np.random.default_rng([key, k]).normal(size=d.shape)
        jit -= (jit * d).sum(1, keepdims=True) / np.maximum(seg_l * seg_l, 1e-12) * d
        jit[:, 2] *= 0.5
        mid = (cur_p[1:] + cur_p[:-1]) / 2.0 + jit * seg_l * rough
        mid[:, 2] = np.maximum(mid[:, 2], np.minimum(cur_p[1:, 2], cur_p[:-1, 2]))
        nxt = np.empty((2 * len(cur_p) - 1, 3), dtype=float)
        nxt[0::2], nxt[1::2] = cur_p, mid
        nxt_i = np.empty(len(nxt), dtype=float)
        nxt_i[0::2], nxt_i[1::2] = ix, (ix[1:] + ix[:-1]) / 2.0
        cur_p, ix = nxt, nxt_i
    return cur_p, ix


class _GLProgram:
    def __init__(
        self,
        gl_mod: Any,
        ctx: Any,
        vert: str,
        frag: str | None = None,
        inc: tuple[str, ...] = (),
        varyings: tuple[str, ...] = (),
    ) -> None:
        kwargs: dict[str, Any] = {"vertex_shader": assemble_shader(vert, inc)}
        if frag is not None:
            kwargs["fragment_shader"] = assemble_shader(frag, inc)
        if varyings:
            kwargs["varyings"] = list(varyings)
        self.p = ctx.program(**kwargs)
        self.u = {name: self.p[name] for name in self.p if isinstance(self.p[name], gl_mod.Uniform)}
        for name, unit in TEX_UNITS.items():
            if name in self.u:
                self.u[name].value = unit

    def put(self, **values: Any) -> None:
        for name, val in values.items():
            uniform = self.u.get(name)
            if uniform is None or val is None:
                continue
            if uniform.gl_type in GL_INT_TYPES:
                arr_i = np.asarray(val, dtype="i4").ravel()
                uniform.write(arr_i[: uniform.array_length * uniform.dimension].tobytes())
                continue
            arr = np.asarray(val, dtype="f4")
            dim, length = uniform.dimension, uniform.array_length
            if arr.ndim == 2 and dim in (2, 3, 4) and arr.shape[1] != dim:
                raise ValueError(f"{name}: expected {dim} columns, got {arr.shape[1]}")
            if dim in (9, 16) and arr.ndim >= 2:
                arr = np.swapaxes(arr, -1, -2)
            flat = arr.ravel()
            if len(flat) < length * dim:
                flat = np.r_[flat, np.zeros(length * dim - len(flat), dtype="f4")]
            uniform.write(np.ascontiguousarray(flat[: length * dim]).tobytes())


class StormRenderer:
    """Hardware OpenGL 3.30 Stage V2 renderer with 1-bit frame-independent determinism."""

    def __init__(
        self,
        size: tuple[int, int] = (1920, 1080),
        *,
        samples: int = 4,
        mirror: float = 0.5,
        shadow: int = 2048,
        sky: int = 448,
        air: float = 0.34,
        bolt_limit: int = 48,
    ) -> None:
        gl = try_moderngl()
        if gl is None:
            raise RuntimeError("moderngl is not installed; use backend='cpu' or install moderngl")
        self.gl = gl
        self.ctx = gl.create_standalone_context()
        self.W, self.H = int(size[0]), int(size[1])
        self.asp = self.W / self.H
        self.K = int(samples)
        self.limit = int(bolt_limit)
        self.skyN = int(sky)
        inc_lit = ("common", "bolt", "rest")
        specs: dict[str, tuple[Any, ...]] = {
            "sky": ("sky.vert", "sky.frag", ("common",)),
            "water": ("water.vert", "water.frag"),
            "boltp": ("bolt.vert", "bolt.frag"),
            "sprite": ("sprite.vert", "sprite.frag"),
            "figure": ("figure.vert", "figure.frag", inc_lit),
            "depth": ("depth.vert", "depth.frag"),
            "light": ("faceao.vert", None, (), ("oS",)),
            "air": ("post.vert", "air.frag"),
            "down": ("post.vert", "down.frag"),
            "up": ("post.vert", "up.frag"),
            "dof": ("post.vert", "dof.frag"),
            "dof2": ("post.vert", "dof2.frag"),
            "grade": ("post.vert", "grade.frag"),
            "add": ("post.vert", "add.frag"),
            "airadd": ("post.vert", "airadd.frag"),
        }
        self.p = {k: _GLProgram(gl, self.ctx, *args) for k, args in specs.items()}
        self.stage_ready = False
        self.hito: CharacterRig | None = None
        self.groups: list[dict[str, Any]] = []
        self.lamps: list[dict[str, Any]] = []
        self.still: np.ndarray | None = None
        self.sky_tex: tuple[Any, Any] | None = None
        self.canopy_tex: Any = None
        self.stone_tex: Any = None
        self._alloc_targets(mirror, shadow, air)

    def _alloc_targets(self, mirror: float, shadow: int, air: float) -> None:
        c, gl = self.ctx, self.gl
        w, h = self.W, self.H

        def _tex(tw: int, th: int, mip: bool = False) -> Any:
            t = c.texture((tw, th), 4, dtype="f2")
            t.repeat_x = t.repeat_y = False
            t.filter = (gl.LINEAR_MIPMAP_LINEAR if mip else gl.LINEAR, gl.LINEAR)
            return t

        def _dep(tw: int, th: int) -> Any:
            t = c.depth_texture((tw, th))
            t.compare_func = ""
            t.repeat_x = t.repeat_y = False
            t.filter = (gl.NEAREST, gl.NEAREST)
            return t

        self.c0, self.d0 = _tex(w, h), _dep(w, h)
        self.c1, self.d1 = _tex(w, h), _dep(w, h)
        self.ac = c.texture((w, h), 4, dtype="f4")
        self.ac.filter = (gl.LINEAR, gl.LINEAR)
        self.ac.repeat_x = self.ac.repeat_y = False
        self.ac2 = _tex(w, h)
        self.scene = c.framebuffer([self.c0], self.d0)
        self.copy = c.framebuffer([self.c1], self.d1)
        self.acc = c.framebuffer([self.ac])
        self.fin = c.framebuffer([self.ac2])
        self.keepd = _dep(w, h)
        self.keep = c.framebuffer([_tex(w, h)], self.keepd)
        mw, mh = max(2, int(w * mirror) // 2 * 2), max(2, int(h * mirror) // 2 * 2)
        self.mc = _tex(mw, mh, True)
        self.mir = c.framebuffer([self.mc], _dep(mw, mh))
        self.msize = (mw, mh)
        aw, ah = max(2, int(w * air)), max(2, int(h * air))
        self.at = _tex(aw, ah)
        self.at.filter = (gl.NEAREST, gl.NEAREST)
        self.airf = c.framebuffer([self.at])
        self.asize = (aw, ah)
        self.out = c.framebuffer([c.texture((w, h), 3)])
        gw, gh = max(2, w // 2), max(2, h // 2)
        self.gt = _tex(gw, gh)
        self.gt.filter = (gl.NEAREST, gl.NEAREST)
        self.gf = c.framebuffer([self.gt])
        self.gsize = (gw, gh)
        self.dsrc = _tex(w, h, True)
        self.dsrcf = c.framebuffer([self.dsrc])
        self.moon = _dep(shadow, shadow)
        self.moonf = c.framebuffer(depth_attachment=self.moon)
        self.bsh = _dep(1024, 2048)
        self.bshf = c.framebuffer(depth_attachment=self.bsh)
        self.skyt = {k: _dep(6 * self.skyN, 6 * self.skyN) for k in ("head", "body")}
        self.skyf = {k: c.framebuffer(depth_attachment=v) for k, v in self.skyt.items()}
        self.pyr: list[tuple[Any, Any, Any, Any]] = []
        pw, ph = w // 2, h // 2
        for _ in range(7):
            if min(pw, ph) < 6:
                break
            ta, va = _tex(pw, ph), _tex(pw, ph)
            self.pyr.append((ta, c.framebuffer([ta]), va, c.framebuffer([va])))
            pw, ph = pw // 2, ph // 2
        self.full = {
            k: c.vertex_array(v.p, [])
            for k, v in self.p.items()
            if k in ("sky", "air", "down", "up", "dof", "dof2", "grade", "add", "airadd")
        }
        r_ring = np.r_[np.arange(0.0, 1.2, 0.018), np.arange(1.2, 3.6, 0.030), 3.6 * 1.13 ** np.arange(0, 34)]
        n_ring = 300
        ang = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
        w_pts = (r_ring[:, None, None] * np.stack([np.cos(ang), np.sin(ang)], -1)[None]).reshape(-1, 2).astype("f4")
        ii, jj = np.meshgrid(np.arange(len(r_ring) - 1), np.arange(n_ring), indexing="ij")
        qq = (ii * n_ring + jj).ravel()
        kk = (ii * n_ring + (jj + 1) % n_ring).ravel()
        w_f = np.stack([qq, qq + n_ring, kk + n_ring, qq, kk + n_ring, kk], 1).astype("i4")
        self.wva = c.vertex_array(
            self.p["water"].p, [(c.buffer(w_pts.tobytes()), "2f", "aR")], c.buffer(w_f.tobytes())
        )
        self.imax = 24000
        self.ib = c.buffer(reserve=self.imax * 64, dynamic=True)
        quad = c.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
        self.sva = c.vertex_array(
            self.p["sprite"].p, [(quad, "2f", "aQ"), (self.ib, "4f 4f 4f 4f /i", "iP", "iV", "iC", "iK")]
        )
        self.bv = c.buffer(reserve=12 * 4 * 60000, dynamic=True)
        self.bi = c.buffer(reserve=4 * 180000, dynamic=True)
        self.bva = c.vertex_array(self.p["boltp"].p, [(self.bv, "3f 3f 3f 3f", "aP", "aD", "aW", "aC")], self.bi)

    def release(self) -> None:
        self.ctx.release()

    def set_stage(self, path: str | Path) -> None:
        with np.load(path, allow_pickle=False) as zf:
            pts, nrms, cols, mats, uvs, faces = zf["P"], zf["N"], zf["C"], zf["M"], zf["U"], zf["F"]
            self.groups = json.loads(str(zf["groups"]))
            self.lamps = json.loads(str(zf["lamps"])) if "lamps" in zf.files else []
        c = self.ctx
        self.p["stage"] = _GLProgram(self.gl, c, "stage.vert", "stage.frag", ("common", "bolt", "rest", "surface"))
        verts = np.concatenate([pts, nrms, cols, mats[:, None], uvs], 1).astype("f4")
        vbo = c.buffer(verts.tobytes())
        ibo = c.buffer(faces.astype("i4").tobytes())
        self.stv = c.vertex_array(
            self.p["stage"].p, [(vbo, "3f 3f 3f 1f 4f", "aP", "aN", "aC", "aM", "aU")], ibo, skip_errors=True
        )
        self.std = c.vertex_array(
            self.p["depth"].p, [(vbo, "3f 44x", "P0"), (vbo, "3f 44x", "P1")], ibo, skip_errors=True
        )
        self.stage_ready = True
        near_q = pts[np.abs(pts).max(1) < 14.0]
        self.still = near_q[:: max(1, len(near_q) // 400)].astype(float) if len(near_q) else None

    def _upload_img(self, path: str | Path, *, rgba: bool = False, repeat: bool = True) -> Any:
        im = Image.open(path).convert("RGBA" if rgba else "RGB")
        arr = np.ascontiguousarray(np.asarray(im))
        tex = self.ctx.texture((arr.shape[1], arr.shape[0]), 4 if rgba else 3, arr.tobytes(), alignment=1)
        tex.build_mipmaps()
        tex.filter = (self.gl.LINEAR_MIPMAP_LINEAR, self.gl.LINEAR)
        tex.anisotropy = 8.0
        tex.repeat_x = tex.repeat_y = repeat
        return tex

    def set_sky_textures(self, dome_path: str | Path, norm_path: str | Path) -> None:
        self.sky_tex = (
            self._upload_img(dome_path, rgba=False, repeat=True),
            self._upload_img(norm_path, rgba=True, repeat=True),
        )

    def set_stage_textures(
        self, canopy_path: str | Path | None = None, stone_path: str | Path | None = None
    ) -> None:
        self.canopy_tex = self._upload_img(canopy_path, rgba=True, repeat=False) if canopy_path else None
        self.stone_tex = self._upload_img(stone_path, rgba=False, repeat=True) if stone_path else None

    def frame(
        self,
        t: float,
        cam: tuple[Any, ...],
        look: Mapping[str, Any],
        *,
        lines: Sequence[Line] = (),
        lights: Sequence[Line] = (),
        cam1: tuple[Any, ...] | None = None,
        sprites: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        waves: Sequence[tuple[float, float, float, float, float, float]] = (),
        columns: Sequence[tuple[np.ndarray, float, float, float, float]] = (),
        samples: int | None = None,
        shutter: float = 0.5,
    ) -> np.ndarray:
        def _between(frac: float) -> tuple[Any, ...]:
            if cam1 is None:
                return cam
            return tuple(
                np.asarray(a, dtype=float) * (1.0 - frac) + np.asarray(b, dtype=float) * frac
                if a is not None and b is not None
                else a
                for a, b in zip(cam, cam1, strict=True)
            )

        c, gl = self.ctx, self.gl
        lk = dict(look)
        eye, at, fov, roll, focus, f_num = _between(shutter / 2.0)
        eye_v = np.asarray(eye, dtype=float)
        r_ax, u_ax, f_ax = look_axes(eye_v, at, float(roll))
        tan_half = math.tan(math.radians(float(fov)) / 2.0)
        k_sub = samples if samples is not None else self.K
        pk = pack(
            [q for q in (*lines, *lights) if q.a > 0.01],
            limit=self.limit,
            focus=tuple(lk.get("focus_m", (0.0, 0.0, 1.0))),
        )
        low = np.maximum(pk["A"][:, 2], pk["B"][:, 2]) < 0.2
        pk["A"][:, 3] = np.maximum(
            pk["A"][:, 3], np.where(low, float(lk.get("ground_soft", 0.30)), float(lk.get("bolt_soft", 0.12)))
        )
        pk["C"][low] *= float(lk.get("ground", 0.45))
        bt_cnt = self._upload_ribbons(lines, eye_v, 2.0 * tan_half / self.H)
        moon_m = ortho_matrix(
            lk.get("focus_m", (0.0, 0.0, 1.0)), lk["moon_dir"], float(lk.get("moon_r", 6.0)), 14.0, 14.0
        )
        c.enable_only(gl.DEPTH_TEST)
        c.depth_func = "<="
        self.moonf.use()
        self.moonf.clear(depth=1.0)
        self.p["depth"].put(VP=moon_m, dt=0.0)
        if self.stage_ready:
            for g in self.groups:
                if g.get("cast", True):
                    self.std.render(gl.TRIANGLES, vertices=3 * g["count"], first=3 * g["first"])
        self.bshf.use()
        self.bshf.clear(depth=1.0)
        lam = self.lamps if self.stage_ready else []
        pm = persp_matrix(float(fov), self.asp)
        v0 = view_matrix(eye_v, r_ax, u_ax, f_ax)
        pal_u = CharacterPalette().shader_uniforms()
        com: dict[str, Any] = {
            **pal_u,
            "time": t,
            "uMoonDir": np.asarray(lk["moon_dir"], dtype=float) / np.linalg.norm(lk["moon_dir"]),
            "uMoonCol": lk["moon"],
            "uSkyUp": lk["sky_up"],
            "uSkySide": lk["sky_side"],
            "uBounce": lk["bounce"],
            "uLampN": min(16, len(lam)),
            "uLamp": np.array([[*q["at"], q.get("reach", 7.0)] for q in lam[:16]], dtype=float)
            if lam
            else np.zeros((1, 4)),
            "uLampC": np.array(
                [
                    np.array(q["colour"], dtype=float)
                    * float(q["power"])
                    * float(lk.get("lamps", 1.0))
                    * (1.0 + float(q.get("flicker", 0.1)) * math.sin(t * 9.1 + 3 * idx) * math.sin(t * 5.3 + idx))
                    for idx, q in enumerate(lam[:16])
                ]
            )
            if lam
            else np.zeros((1, 3)),
            "uShMoonM": moon_m,
            "uShBoltM": np.tile(np.eye(4), (2, 1, 1)),
            "uShRange": [0, 0, 0, 0],
            "uShPos": np.zeros((2, 3)),
            "uFog": lk["fog"],
            "uFogK": lk.get("fog_k", (0.012, 0.8, 0.25, 1.0)),
            "uSkyN": 24,
            "uSkyC": (0.0, 0.0, 0.0, 0.0),
            "uNear": NEAR_M,
            "uFar": FAR_M,
            "uBoltGain": float(lk.get("bolt", 1.0)),
            "uBoltFace": float(lk.get("bolt_face", lk.get("bolt", 1.0))),
            "uAir": float(lk.get("air", 1.0)),
            "uAirC": lk.get("air_c", (0.55, 0.40, 1.0)),
        }
        self.moon.use(2)
        self.bsh.use(3)
        self.skyt["body"].use(4)
        if self.sky_tex is not None:
            self.sky_tex[0].use(11)
            self.sky_tex[1].use(12)
        if self.canopy_tex is not None:
            self.canopy_tex.use(13)
        if self.stone_tex is not None:
            self.stone_tex.use(14)
        wv, wk = np.zeros((10, 4)), np.zeros((10, 4))
        for k_w, (wx, wy, age, st, r0, hgt) in enumerate(waves[:10]):
            wv[k_w] = wx, wy, age, st
            wk[k_w] = r0, hgt, 0.0, 0.0
        gl8 = list(lk.get("glows", ()))[:8]
        com.update(
            uWaveN=min(10, len(waves)),
            uWave=wv,
            uWaveK=wk,
            uGlowN=len(gl8),
            uGlow=np.array([[q[0][0], q[0][1], 0.0, q[1]] for q in gl8], dtype=float) if gl8 else np.zeros((1, 4)),
            uGlowC=np.array([q[2] for q in gl8], dtype=float) if gl8 else np.zeros((1, 3)),
            uFlash=float(lk.get("flash", 0.0)),
            uCloudH=float(lk.get("cloud_h", 9.0)),
            uZen=lk["zenith"],
            uHor=lk["horizon"],
            uCloud=lk["cloud"],
            uWind=float(lk.get("wind", 1.0)),
            uCharge=float(lk.get("charge", 0.0)),
            uSkyGain=float(lk.get("sky_gain", 1.0)),
            uHasSkyTex=int(self.sky_tex is not None),
            uHasCanopyTex=int(self.canopy_tex is not None),
            uHasStoneTex=int(self.stone_tex is not None),
        )
        for prog in self.p.values():
            prog.put(**com)
        for k_name in ("figure", "water", "sprite", "air", "stage"):
            if k_name in self.p:
                set_uniforms(self.p[k_name].p, pk)
        sp_cnt: int | None = None
        if sprites is not None and len(sprites[0]):
            n_sp = min(self.imax, len(sprites[0]))
            dists = np.linalg.norm(sprites[0][:, :3] - eye_v, axis=1)
            order = np.argsort(-dists)[-n_sp:]
            self.ib.write(np.concatenate([q[order] for q in sprites], 1).astype("f4").tobytes())
            sp_cnt = n_sp
        flip_m = np.diag([1.0, 1.0, -1.0, 1.0])
        flip_v = np.array([1.0, 1.0, -1.0])
        self.mir.use()
        self.mir.viewport = (0, 0, *self.msize)
        self.mir.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
        self._draw_world(
            1,
            pm @ v0 @ flip_m,
            np.array([eye_v[0], eye_v[1], -eye_v[2]]),
            r_ax * flip_v,
            u_ax * flip_v,
            f_ax * flip_v,
            lk,
            bt_cnt,
            sp_cnt,
            tan_half,
            (r_ax, u_ax, f_ax),
        )
        self.mc.build_mipmaps()
        self.mc.use(5)
        self.acc.use()
        self.acc.clear(0.0, 0.0, 0.0, 0.0)
        k_mid = k_sub // 2
        for k in range(k_sub):
            dt = shutter * ((k + 0.5) / k_sub)
            jx = (halton(k + 1, 2) - 0.5) * 2.0 / self.W
            jy = (halton(k + 1, 3) - 0.5) * 2.0 / self.H
            jit_m = np.eye(4)
            jit_m[0, 3], jit_m[1, 3] = jx, jy
            ce = _between(dt)
            ek = np.asarray(ce[0], dtype=float)
            rk, uk, fk = look_axes(ek, ce[1], float(ce[3]))
            tk = math.tan(math.radians(float(ce[2])) / 2.0)
            vp = jit_m @ persp_matrix(float(ce[2]), self.asp) @ view_matrix(ek, rk, uk, fk)
            self.scene.use()
            self.scene.viewport = (0, 0, self.W, self.H)
            self.scene.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)
            self._draw_world(0, vp, ek, rk, uk, fk, lk, bt_cnt, sp_cnt, tk, (rk, uk, fk), (jit_m @ pm @ v0, eye_v))
            if k == k_mid:
                c.copy_framebuffer(self.keep, self.scene)
            self.acc.use()
            c.enable_only(gl.BLEND)
            c.blend_func = gl.ONE, gl.ONE
            self.c0.use(9)
            self.p["add"].put(k=1.0 / k_sub, cap=float(lk.get("cap", 24.0)))
            self.full["add"].render(gl.TRIANGLES, vertices=3)
        c.enable_only(gl.NOTHING)
        self.keepd.use(8)
        self.airf.use()
        co = np.array([[*q[0], q[1]] for q in columns[:6]], dtype=float) if columns else np.zeros((1, 4))
        ck = np.array([[q[2], q[3], q[4], 0.0] for q in columns[:6]], dtype=float) if columns else np.zeros((1, 4))
        self.p["air"].put(
            eye=eye_v,
            uCam=np.stack([r_ax, u_ax, f_ax], 1),
            uFov=(tan_half * self.asp, tan_half),
            uColN=min(6, len(columns)),
            uCol=co,
            uColK=ck,
        )
        self.full["air"].render(gl.TRIANGLES, vertices=3)
        self.acc.use()
        c.enable_only(gl.BLEND)
        c.blend_func = gl.ONE, gl.ONE
        self.at.use(9)
        self.keepd.use(8)
        self.p["airadd"].put(uLow=self.asize)
        self.full["airadd"].render(gl.TRIANGLES, vertices=3)
        c.enable_only(gl.NOTHING)
        fl = 0.012 / tan_half
        ap = 0.5 * fl * fl / (float(f_num) * max(float(focus) - fl, 0.05)) / 0.024 if f_num else 0.0
        self.dsrcf.use()
        self.dsrcf.viewport = (0, 0, self.W, self.H)
        self.ac.use(9)
        self.p["down"].put(cap=40.0)
        self.full["down"].render(gl.TRIANGLES, vertices=3)
        self.dsrc.build_mipmaps()
        self.fin.use()
        self.ac.use(9)
        self.dsrc.use(10)
        self.p["dof"].put(
            uFocus=float(focus), uApe=ap, uMax=float(lk.get("blur_max", 0.018)), uAsp=(self.H / self.W, 1.0)
        )
        self.full["dof"].render(gl.TRIANGLES, vertices=3)
        self.acc.use()
        self.ac2.use(9)
        self.p["dof2"].put(uFocus=float(focus), uApe=ap, uMax=float(lk.get("blur_max", 0.018)))
        self.full["dof2"].render(gl.TRIANGLES, vertices=3)
        src_tex = self.ac
        for idx_p, (tex_p, fb_p, _, _) in enumerate(self.pyr):
            fb_p.use()
            src_tex.use(9)
            self.p["down"].put(cap=float(lk.get("bloom_cap", 9.0)) if idx_p == 0 else 1e4)
            self.full["down"].render(gl.TRIANGLES, vertices=3)
            src_tex = tex_p
        up_tex = self.pyr[-1][0]
        for tex_p, _, v_tex, fb_v in self.pyr[-2::-1]:
            fb_v.use()
            up_tex.use(9)
            tex_p.use(10)
            self.p["up"].put(k=float(lk.get("bloom_wide", 0.82)))
            self.full["up"].render(gl.TRIANGLES, vertices=3)
            up_tex = v_tex
        self.out.use()
        self.ac.use(9)
        up_tex.use(10)
        self.p["grade"].put(
            uExp=float(lk.get("exposure", 1.0)),
            uBloom=float(lk.get("bloom", 0.06)),
            uFlash=float(lk.get("white", 0.0)),
            uFlashC=lk.get("white_c", (0.9, 0.85, 1.0)),
            uSatu=float(lk.get("satu", 1.06)),
            uTint=lk.get("tint", (1.0, 1.0, 1.0)),
            uTintK=float(lk.get("tint_k", 0.0)),
            uVig=float(lk.get("vignette", 0.28)),
            uGrain=float(lk.get("grain", 0.014)),
            uSeed=round(t * 60.0) % 997,
            uCon=float(lk.get("contrast", 0.22)),
            uLift=lk.get("lift", (0.05, 0.03, 0.12)),
            uGain=lk.get("gain", (1.0, 1.0, 1.0)),
            uAsp=(1.0, self.H / self.W),
            uFade=float(lk.get("fade", 0.0)),
        )
        self.full["grade"].render(gl.TRIANGLES, vertices=3)
        return (
            np.frombuffer(self.out.read(components=3, alignment=1), dtype="u1")
            .reshape(self.H, self.W, 3)[::-1]
            .copy()
        )

    def _draw_world(
        self,
        mir: int,
        vp: np.ndarray,
        eye: np.ndarray,
        r_ax: np.ndarray,
        u_ax: np.ndarray,
        f_ax: np.ndarray,
        lk: Mapping[str, Any],
        bt_cnt: int,
        sp_cnt: int | None,
        tan_half: float,
        real_axes: tuple[np.ndarray, np.ndarray, np.ndarray],
        flash: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        c, gl = self.ctx, self.gl
        vw, vh = self.msize if mir else (self.W, self.H)
        com = dict(VP=vp, eye=eye, uMirror=mir, rt=r_ax, up=u_ax, fwd=f_ax, uPix=(1.0 / vw, 1.0 / vh))
        c.enable_only(gl.DEPTH_TEST)
        c.depth_func = "<="
        c.front_face = "cw" if mir else "ccw"
        if self.stage_ready:
            self.p["stage"].put(**com, uWetZ=float(lk.get("wet_z", 1.2)))
            for g in self.groups:
                if g.get("double"):
                    c.disable(gl.CULL_FACE)
                else:
                    c.enable(gl.CULL_FACE)
                self.stv.render(gl.TRIANGLES, vertices=3 * g["count"], first=3 * g["first"])
            c.disable(gl.CULL_FACE)
        self.p["sky"].put(**com, uCam=np.stack(real_axes, 1), uFov=(tan_half * self.asp, tan_half))
        self.full["sky"].render(gl.TRIANGLES, vertices=3)
        if not mir:
            c.copy_framebuffer(self.copy, self.scene)
            self.scene.use()
            self.c1.use(6)
            self.d1.use(7)
            self.p["water"].put(
                **com,
                uDeep=lk.get("water_deep", (1.9, 2.1, 1.5)),
                uScat=lk.get("water_scatter", (0.018, 0.016, 0.040)),
                uWind=float(lk.get("wind", 1.0)),
            )
            self.wva.render(gl.TRIANGLES)
        c.enable(gl.BLEND)
        c.blend_func = gl.ONE, gl.ONE
        self.scene.depth_mask = self.mir.depth_mask = False
        px_k = 2.0 * tan_half / vh
        if bt_cnt:
            b_prog = self.p["boltp"]
            b_prog.put(
                **{**com, **(dict(VP=flash[0], eye=flash[1]) if flash else {})},
                uManual=0,
                uPxK=px_k,
                uCore=float(lk.get("bolt_core", 9.0)),
            )
            modes = ((1, float(lk.get("bolt_glow", 9.0)), 7.0 * vh / 1080.0), (0, 1.0, 1.5 * vh / 1080.0))[
                0 if mir else 1 :
            ]
            for mode, wide, min_px in modes:
                b_prog.put(uMode=mode, uWide=wide, uMinPx=min_px)
                self.bva.render(gl.TRIANGLES, vertices=bt_cnt)
        if sp_cnt:
            c.blend_func = gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE
            self.d1.use(8)
            self.p["sprite"].put(**com, uPxK=px_k, uSoft=0 if mir else 1)
            self.sva.render(gl.TRIANGLE_STRIP, vertices=4, instances=sp_cnt)
        self.scene.depth_mask = self.mir.depth_mask = True
        c.disable(gl.BLEND)
        c.front_face = "ccw"

    def _upload_ribbons(self, lines: Sequence[Line], eye: np.ndarray, px_k: float) -> int:
        verts, faces = [], []
        offset = 0
        for q in lines:
            pts = np.asarray(q.P, dtype=float)
            if len(pts) < 2 or q.a <= 0.004:
                continue
            pts_f, _ = refine_polyline(pts, eye, px_k, float(q.w))
            n = len(pts_f)
            tang = np.gradient(pts_f, axis=0)
            arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts_f, axis=0), axis=1))]
            arc /= max(float(arc[-1]), 1e-9)
            t0, t1 = q.taper
            taper_k = (
                np.ones(n)
                if not (t0 or t1)
                else np.clip(np.minimum(arc / t0 if t0 else 1e9, (1.0 - arc) / t1 if t1 else 1e9), 0.12, 1.0)
            )
            m = np.zeros((2 * n, 12), dtype=float)
            m[:, :3] = np.repeat(pts_f, 2, axis=0)
            m[:, 3:6] = np.repeat(tang, 2, axis=0)
            m[0::2, 6], m[1::2, 6] = -1.0, 1.0
            m[:, 7] = np.repeat(q.w * taper_k, 2)
            m[:, 8] = q.a
            m[:, 9:] = np.asarray(q.c, dtype=float)
            idx = offset + 2 * np.arange(n - 1)
            verts.append(m)
            faces.append(np.stack([idx, idx + 1, idx + 2, idx + 1, idx + 3, idx + 2], 1).ravel())
            offset += 2 * n
        if not verts:
            return 0
        v_arr = np.concatenate(verts).astype("f4")
        f_arr = np.concatenate(faces).astype("i4")
        if v_arr.nbytes > self.bv.size:
            self.bv.orphan(v_arr.nbytes)
        if f_arr.nbytes > self.bi.size:
            self.bi.orphan(f_arr.nbytes)
        self.bv.write(v_arr.tobytes())
        self.bi.write(f_arr.tobytes())
        return len(f_arr)


def render_cpu_storm_frame(
    size: tuple[int, int],
    t: float,
    cam: tuple[Any, ...],
    look: Mapping[str, Any],
    stage_data: Mapping[str, Any],
    *,
    lines: Sequence[Line] = (),
    lights: Sequence[Line] = (),
    sprites: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    waves: Sequence[tuple[float, float, float, float, float, float]] = (),
    sky_textures: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Deterministic pure-CPU Stage V2 frame renderer (zero OpenGL dependency, identical across platforms)."""
    width, height = int(size[0]), int(size[1])
    asp = width / height
    eye, at, fov, roll, _focus, _fnum = cam
    eye_v = np.asarray(eye, dtype=float)
    r_ax, u_ax, f_ax = look_axes(eye_v, at, float(roll))
    tan_h = math.tan(math.radians(float(fov)) / 2.0)

    xs = (np.arange(width) + 0.5) / width * 2.0 - 1.0
    ys = 1.0 - (np.arange(height) + 0.5) / height * 2.0
    gx, gy = np.meshgrid(xs * tan_h * asp, ys * tan_h)
    dirs = gx[..., None] * r_ax + gy[..., None] * u_ax + f_ax
    dirs /= np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-12)

    zen = np.asarray(look.get("zenith", (0.008, 0.012, 0.035)), dtype=float)
    hor = np.asarray(look.get("horizon", (0.020, 0.024, 0.055)), dtype=float)
    flash = float(look.get("flash", 0.0))
    charge = float(look.get("charge", 0.0))
    dz = dirs[..., 2]
    sky_rgb = hor * (1.0 - np.clip(dz * 1.8, 0.0, 1.0))[..., None] + zen * np.clip(dz * 1.8, 0.0, 1.0)[..., None]

    if sky_textures is not None:
        dome_img, norm_img = sky_textures
        dh, dw = dome_img.shape[:2]
        yaw = np.arctan2(dirs[..., 0], dirs[..., 1])
        elev = np.arcsin(np.clip(np.abs(dz), 0.0, 1.0))
        u_mid = ((0.435 + yaw / 2.55 + t * 0.0044) % 1.0 * (dw - 1)).astype(int)
        v_mid = (np.clip(0.935 - elev / 0.84, 0.012, 0.988) * (dh - 1)).astype(int)
        tex_c = np.power(dome_img[v_mid, u_mid].astype(float) / 255.0, 2.2)
        nd = norm_img[v_mid, u_mid].astype(float) / 255.0
        nc = nd[..., :3] * 2.0 - 1.0
        dens = nd[..., 3:4]
        bolt_bounce = (
            np.clip(nc[..., 2:3], 0.0, 1.0) * dens * (0.25 * charge + 0.85 * flash) * np.array([0.48, 0.36, 1.0])
        )
        sky_rgb = sky_rgb * 0.45 + tex_c * 0.85 + bolt_bounce

    packed = pack(
        [q for q in (*lines, *lights) if q.a > 0.01], limit=32, focus=tuple(look.get("focus_m", (0.0, 0.0, 1.0)))
    )
    img_lin = sky_rgb.copy()

    water_mask = (dz < -1e-4) & (eye_v[2] > 0.0)
    if water_mask.any():
        t_hit = -eye_v[2] / np.minimum(dz, -1e-4)
        wx = eye_v[0] + dirs[..., 0] * t_hit
        wy = eye_v[1] + dirs[..., 1] * t_hit
        rr = np.hypot(wx, wy)
        ripple = np.zeros_like(rr)
        for ox, oy, age, st, r0, _hgt in waves[:6]:
            wr = np.hypot(wx - ox, wy - oy)
            ripple += st * np.exp(-((wr - (r0 + 1.4 * age)) ** 2) / 0.12) * math.exp(-0.5 * age)
        piezo = (np.exp(-24.0 * np.abs(rr - 1.38)) + 0.75 * np.exp(-20.0 * np.abs(rr - 2.45))) * (rr < 3.6) * charge
        fresnel = 0.04 + 0.96 * np.power(1.0 - np.clip(-dz, 0.0, 1.0), 4.5)
        water_lit = eval_bolt_diffuse(packed, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.3) * float(look.get("bolt", 1.0))
        water_col = (
            sky_rgb * fresnel[..., None] * (1.0 + 0.35 * ripple[..., None])
            + water_lit * 0.25
            + np.array([0.28, 0.19, 0.86]) * piezo[..., None] * 0.45
        )
        fog_a = 1.0 - np.exp(-0.014 * np.minimum(t_hit, 120.0))
        fog_c = np.asarray(look.get("fog", (0.018, 0.020, 0.045)), dtype=float)
        water_col = water_col * (1.0 - fog_a[..., None]) + fog_c * fog_a[..., None]
        img_lin = np.where(water_mask[..., None], water_col, img_lin)

    pts_s = stage_data["P"]
    faces_s = stage_data["F"]
    cols_s = stage_data["C"]
    nrms_s = stage_data["N"]
    if len(faces_s):
        step_f = max(1, len(faces_s) // 1800)
        sub_f = faces_s[::step_f]
        cen = pts_s[sub_f].mean(axis=1).astype(float)
        nrm_f = nrms_s[sub_f[:, 0]].astype(float)
        col_f = cols_s[sub_f[:, 0]].astype(float)
        rel = cen - eye_v
        depth = rel @ f_ax
        vis = depth > 0.25
        if vis.any():
            order = np.argsort(-depth[vis])
            nrm_v, col_v, dep_v, rel_v = (
                nrm_f[vis][order],
                col_f[vis][order],
                depth[vis][order],
                rel[vis][order],
            )
            sx = ((rel_v @ r_ax) / (dep_v * tan_h * asp) * 0.5 + 0.5) * width
            sy = (0.5 - (rel_v @ u_ax) / (dep_v * tan_h) * 0.5) * height
            moon_d = np.asarray(look.get("moon_dir", (-0.3, -0.5, 0.8)), dtype=float)
            moon_d /= max(float(np.linalg.norm(moon_d)), 1e-12)
            moon_c = np.asarray(look.get("moon", (0.08, 0.10, 0.18)), dtype=float)
            amb_c = np.asarray(look.get("sky_up", (0.04, 0.05, 0.10)), dtype=float)
            bolt_mid = eval_bolt_diffuse(packed, (0.0, 2.0, 1.5), (0.0, -0.7, 0.7), 0.35) * float(
                look.get("bolt", 1.0)
            )
            for px_i, py_i, n_i, c_i, d_i in zip(sx, sy, nrm_v, col_v, dep_v, strict=True):
                ix, iy = int(px_i), int(py_i)
                if 0 <= ix < width and 0 <= iy < height:
                    lit = (
                        amb_c
                        + moon_c * max(0.0, float(np.dot(n_i, moon_d)))
                        + bolt_mid * (0.35 + 0.65 * max(0.0, float(n_i[2])))
                    )
                    rad_px = max(1, min(6, int(width * 0.018 / max(float(d_i), 0.5))))
                    img_lin[
                        max(0, iy - rad_px) : min(height, iy + rad_px + 1),
                        max(0, ix - rad_px) : min(width, ix + rad_px + 1),
                    ] = c_i * lit * 2.2

    exp_v = float(look.get("exposure", 1.0)) * (1.0 + 1.8 * float(look.get("white", 0.0)))
    toned = 1.0 - np.exp(-np.maximum(img_lin * exp_v, 0.0))
    srgb = np.clip(np.power(toned, 1.0 / 2.2) * 255.0, 0.0, 255.0).astype(np.uint8)
    canvas = Image.fromarray(srgb, mode="RGB")
    draw = ImageDraw.Draw(canvas)

    def _proj(pt3: np.ndarray) -> tuple[float, float, float]:
        rel = pt3 - eye_v
        dz_p = float(np.dot(rel, f_ax))
        if dz_p <= 0.1:
            return -1.0, -1.0, dz_p
        px = (float(np.dot(rel, r_ax)) / (dz_p * tan_h * asp) * 0.5 + 0.5) * width
        py = (0.5 - float(np.dot(rel, u_ax)) / (dz_p * tan_h) * 0.5) * height
        return px, py, dz_p

    for line in lines:
        if line.a <= 0.01 or len(line.P) < 2:
            continue
        proj_pts = [_proj(pt) for pt in line.P]
        valid = [(x, y) for x, y, z in proj_pts if z > 0.1]
        if len(valid) >= 2:
            glow_rgb = tuple(int(min(255, max(0, c_ch * 255 * min(1.4, line.a)))) for c_ch in line.c)
            core_rgb = tuple(int(min(255, c_ch + 130)) for c_ch in glow_rgb)
            w_px = max(1, int(round((3 if line.level == 0 else 1) * width / 320.0)))
            draw.line(valid, fill=glow_rgb, width=w_px * 2 + 1)
            if line.level == 0:
                draw.line(valid, fill=core_rgb, width=max(1, w_px))

    if sprites is not None and len(sprites[0]):
        sp_p, _sp_v, sp_c, _sp_k = sprites
        step_s = max(1, len(sp_p) // 400)
        for p4, c4 in zip(sp_p[::step_s], sp_c[::step_s], strict=True):
            px, py, dz_s = _proj(p4[:3].astype(float))
            if dz_s > 0.2 and 0 <= px < width and 0 <= py < height:
                scol = tuple(int(min(255, max(0, ch * 180))) for ch in c4[:3])
                r_sp = max(1, int(p4[3] * width / max(dz_s, 0.3)))
                draw.ellipse([px - r_sp, py - r_sp, px + r_sp, py + r_sp], fill=scol)

    return np.asarray(canvas, dtype=np.uint8)


DEFAULT_STORM_LOOK: dict[str, Any] = {
    "moon_dir": [-0.32, -0.54, 0.78],
    "moon": [0.09, 0.12, 0.22],
    "sky_up": [0.038, 0.048, 0.105],
    "sky_side": [0.024, 0.030, 0.072],
    "bounce": [0.014, 0.016, 0.035],
    "fog": [0.016, 0.020, 0.046],
    "fog_k": [0.012, 0.85, 0.22, 1.0],
    "zenith": [0.008, 0.012, 0.034],
    "horizon": [0.018, 0.024, 0.056],
    "cloud": [0.045, 0.055, 0.120],
    "exposure": 1.18,
    "sky_gain": 1.35,
    "bolt": 1.0,
    "wind": 1.0,
}


def make_demo_storm_spec(folder: str | Path) -> Path:
    """Write a complete synthetic `aether-storm/0.1` workspace (no external/work-specific assets)."""
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    stage_doc = {
        "schema": "stage/0.1",
        "seed": 17,
        "parts": [
            {"kind": "ground", "name": "ground", "reach": 36.0, "na": 48, "nr": 24},
            {"kind": "ring_stones", "name": "pond_ring", "r0": 2.4, "r1": 3.1, "count": 14},
            {
                "kind": "lantern",
                "name": "lanterns",
                "height": 1.8,
                "places": [{"at": [-2.8, 3.6, 0.0]}, {"at": [2.8, 3.6, 0.0]}],
            },
            {"kind": "torii", "name": "gate", "at": [0.0, 9.5, 0.0], "height": 4.8, "span": 3.8},
            {"kind": "canopy", "name": "canopy_v2", "rows": 8, "cols": 16},
            {"kind": "maple_tree", "name": "maple_left", "at": [-4.5, 5.5, 0.0], "clusters": 10},
        ],
    }
    cues_doc = {
        "schema": "cues/0.1",
        "fps": 24,
        "duration_s": 1.5,
        "beats_s": [0.25, 0.50, 0.75, 1.00, 1.25],
        "cues": [
            {"id": "amb", "kind": "ambience", "time_s": 0.0, "life_s": 1.5, "strength": 0.8},
            {
                "id": "pebbles",
                "kind": "float",
                "time_s": 0.0,
                "life_s": 1.2,
                "radius_m": 2.6,
                "inner_m": 1.2,
                "count": 24,
            },
            {
                "id": "foliage",
                "kind": "leaves",
                "time_s": 0.0,
                "life_s": 1.5,
                "area_m": [-4.0, 4.0, 1.0, 7.0],
                "count": 16,
            },
            {
                "id": "main_strike",
                "kind": "bolt",
                "time_s": 0.48,
                "snap_beat": True,
                "life_s": 0.42,
                "strength": 1.45,
                "seed": 42,
                "from_m": [0.4, 2.2, 11.0],
                "to_m": [0.0, 1.2, 0.0],
                "wave_m": 0.11,
                "shake_deg": 0.45,
                "shake_s": 0.55,
            },
            {
                "id": "impact_ring",
                "kind": "landing",
                "after": "main_strike",
                "dt_s": 0.02,
                "life_s": 1.0,
                "strength": 1.2,
                "origin_m": [0.0, 1.2, 0.0],
                "radius_m": 0.45,
                "body": False,
            },
            {
                "id": "surface_arc",
                "kind": "ring",
                "after": "main_strike",
                "dt_s": 0.06,
                "life_s": 0.45,
                "strength": 0.9,
                "origin_m": [0.0, 1.2, 0.03],
                "radius_m": [0.3, 2.1],
                "wave": 0.8,
            },
        ],
    }
    cam_doc = {
        "schema": "camera/0.1",
        "hand_m": 0.002,
        "kick_m": 0.03,
        "shots": [
            {
                "t0": 0.0,
                "t1": 1.5,
                "rows": [
                    [0.0, 0.0, -5.8, 1.45, 0.0, 2.5, 1.35, 44.0, 0.0, 6.5, 2.8],
                    [1.5, 0.25, -5.4, 1.50, 0.0, 2.5, 1.40, 43.0, 0.0, 6.2, 2.8],
                ],
            }
        ],
    }
    spec_doc = {
        "schema_version": SPEC_SCHEMA,
        "accepted": False,
        "resolution": [160, 90],
        "fps": 24,
        "frames": [0, 12, 24],
        "stage": "stage.json",
        "cues": "cues.json",
        "cameras": "camera.json",
        "look": DEFAULT_STORM_LOOK,
        "look_curves": {
            "charge": [[0.0, 0.35], [0.5, 0.95], [1.5, 0.40]],
            "exposure": [[0.0, 1.12], [0.5, 1.28], [1.5, 1.15]],
        },
    }
    (root / "stage.json").write_text(json.dumps(stage_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "cues.json").write_text(json.dumps(cues_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "camera.json").write_text(json.dumps(cam_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    spec_path = root / "storm.json"
    spec_path.write_text(json.dumps(spec_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return spec_path


def run_storm(
    spec: str | Path,
    target: str | Path,
    *,
    frames: Sequence[int] | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Execute an `aether-storm/0.1` procedural Stage V2 specification end-to-end."""
    spec_path = Path(spec).resolve(strict=True)
    cfg = json.loads(spec_path.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != SPEC_SCHEMA or cfg.get("accepted", False) is not False:
        raise ValueError(f"expected {SPEC_SCHEMA} with accepted=false")
    if backend not in {"auto", "cpu", "opengl"}:
        raise ValueError(f"invalid storm backend: {backend}")

    base = spec_path.parent
    out_dir = Path(target)
    out_dir.mkdir(parents=True, exist_ok=True)
    width, height = int(cfg["resolution"][0]), int(cfg["resolution"][1])
    fps = float(cfg.get("fps", 60))
    table = CueTable(base / cfg["cues"])
    camera = StormCamera(base / cfg["cameras"], table=table)
    particles = StormParticles(table, amount=float(cfg.get("particle_amount", 0.35)))

    total_frames = max(1, int(round(table.duration * fps)))
    selected = [int(f) for f in (frames if frames is not None else cfg.get("frames", list(range(total_frames))))]
    if any(f < 0 or f >= total_frames for f in selected):
        raise ValueError(f"frame index out of range [0, {total_frames - 1}]: {selected}")

    use_gl = False
    gl_renderer: StormRenderer | None = None
    if backend in {"auto", "opengl"} and try_moderngl() is not None:
        try:
            gl_renderer = StormRenderer((width, height), samples=int(cfg.get("samples", 2)))
            use_gl = True
        except Exception:
            if backend == "opengl":
                raise
            gl_renderer = None
            use_gl = False
    elif backend == "opengl":
        raise RuntimeError("backend='opengl' requested, but moderngl / OpenGL context is unavailable")

    stage_npz = out_dir / "stage.npz"
    stage_data = build_stage_v2(base / cfg["stage"], stage_npz, use_gpu_openness=False)
    tex_dir = out_dir / "textures_v2"
    tex_paths = write_stage_v2_textures(tex_dir, seed=int(cfg.get("texture_seed", 2027)))
    sky_pair = synthesize_sky_dome_v2(256, 128, seed=int(cfg.get("texture_seed", 2027)))

    sound_dir = out_dir / "sound"
    sound_meta = write_sound_bundle(
        sound_dir,
        table,
        camera,
        picture_path=sound_dir / "oto.png",
    )

    beauty_dir = out_dir / "frames_beauty"
    beauty_dir.mkdir(parents=True, exist_ok=True)
    base_look = {**DEFAULT_STORM_LOOK, **cfg.get("look", {})}
    curves = cfg.get("look_curves", {})
    frame_records: list[dict[str, Any]] = []

    try:
        if use_gl and gl_renderer is not None:
            gl_renderer.set_stage(stage_npz)
            gl_renderer.set_sky_textures(tex_paths["sky_dome"], tex_paths["sky_norm"])
            gl_renderer.set_stage_textures(tex_paths["canopy"], tex_paths["wet_stone"])
        for frame_i in selected:
            t = frame_i / fps
            t_next = min((frame_i + 1) / fps, table.duration)
            cam0 = camera.at(t)
            cam1 = camera.at(t_next, ts=t)
            lk = {**base_look, **eval_look_curves(t, curves)}
            lk["flash"] = table.flash(t)
            lines = table.lines(t)
            col_lights = column_lights_from_cues(table, t)
            cols = columns_from_cues(table, t)
            waves = waves_from_cues(table, t)
            sprites = particles.at(t)
            glows = [(q.P[0][:2].tolist(), float(q.a), list(q.c)) for q in lines if q.level == 0 and q.a > 0.08][:8]
            lk["glows"] = glows
            if use_gl and gl_renderer is not None:
                rgb = gl_renderer.frame(
                    t,
                    cam0,
                    lk,
                    lines=lines,
                    lights=col_lights,
                    cam1=cam1,
                    sprites=sprites,
                    waves=waves,
                    columns=cols,
                )
            else:
                rgb = render_cpu_storm_frame(
                    (width, height),
                    t,
                    cam0,
                    lk,
                    stage_data,
                    lines=lines,
                    lights=col_lights,
                    sprites=sprites,
                    waves=waves,
                    sky_textures=sky_pair,
                )
            fname = f"frame_{frame_i:04d}.png"
            fpath = beauty_dir / fname
            Image.fromarray(rgb, mode="RGB").save(fpath)
            frame_records.append(
                {
                    "T": frame_i,
                    "time_s": round(t, 6),
                    "file": f"frames_beauty/{fname}",
                    "sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                    "mean_luma": round(float(rgb.mean()), 3),
                }
            )
    finally:
        if gl_renderer is not None:
            gl_renderer.release()

    report = {
        "schema_version": RUN_SCHEMA,
        "accepted": False,
        "technical_pass": True,
        "backend": "opengl" if use_gl else "cpu",
        "cues_sha256": table.sha256,
        "resolution": [width, height],
        "fps": fps,
        "stage_triangles": int(len(stage_data["F"])),
        "stage_groups": len(stage_data["groups"]),
        "textures": {k: p.relative_to(out_dir).as_posix() for k, p in tex_paths.items()},
        "sound": {
            "mix": "sound/mix.wav",
            "report": "sound/oto.json",
            "picture": "sound/oto.png",
            "lufs": sound_meta["lufs"],
            "true_peak_db": sound_meta["true_peak_db"],
            "cues_sha256": sound_meta["cues_sha256"],
        },
        "frames": frame_records,
    }
    (out_dir / "storm_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
