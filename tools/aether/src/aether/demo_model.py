"""An original articulated clockwork dancer. All geometry and paint are generated locally."""

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .contract import write
from .lighting import unit

PALETTE = {
    "brass": (248, 169, 62),
    "porcelain": (245, 222, 182),
    "aqua": (49, 174, 169),
    "velvet": (25, 71, 100),
    "glass": (25, 34, 59),
    "glow": (119, 255, 234),
    "silk": (236, 62, 63),
}


def _paint(path):
    # One tile per material. UV centres sample the painted gradient without leaking across tiles.
    v, u = np.mgrid[1:0:64j, 0:1:64j]
    tiles = []
    for name, color in PALETTE.items():
        diffuse = 0.37 + 0.54 * np.maximum(0, np.cos((u - 0.45) * np.pi * 2)) + 0.23 * v
        specular = 0.33 * np.exp(-(((u - 0.386) / 0.045) ** 2) - ((v - 0.69) / 0.34) ** 2)
        rgb = diffuse[..., None] * color + 255 * specular[..., None]
        if name == "glow":
            rgb[:] = color
        if name == "aqua":
            hem = (v < 0.1) | (np.abs(v - 0.2 - 0.055 * np.cos(u * np.pi * 24)) < 0.017)
            rgb[hem] = PALETTE["brass"]
        tiles.append(np.clip(rgb, 0, 255).astype(np.uint8))
    Image.fromarray(np.vstack(tiles)).save(path / "paint.png")
    write(
        path / "materials.json",
        {
            name: dict(group="thin_cloth" if name == "silk" else "body", rect=[0, i * 64, 64, (i + 1) * 64])
            for i, name in enumerate(PALETTE)
        },
    )


def _shell(center, radii, material, *, bell=False):
    """Rings are duplicated only on the UV seam. The skirt has a flared profile."""
    sides, levels = (24, 10) if max(radii) > 0.15 else (12, 6)
    v, u = np.mgrid[0 : 1 : complex(0, levels + 1), 0 : 1 : complex(0, sides + 1)]
    a = 2 * np.pi * (u - 0.5)
    h = (v - 0.5) * 3.10
    radial = 1.0 - 0.62 * v if bell else np.cos(h)
    z = 2 * v - 1 if bell else np.sin(h)
    p = np.stack([radial * np.sin(a), -radial * np.cos(a), z], axis=-1) * radii + center
    p[:, -1] = p[:, 0]
    t = unit(np.stack([np.cos(a) * radii[0], np.sin(a) * radii[1], np.zeros_like(a)], axis=-1))
    n = unit(np.cross(t, np.gradient(p, axis=0)))
    seam = np.arange(u.size).reshape(u.shape)
    seam[:, -1] = seam[:, 0]
    i = seam[:-1, :-1].ravel()
    a0, b, c, d = i, i + 1, i + sides + 2, i + sides + 1
    faces = np.vstack([np.column_stack([a0, b, c]), np.column_stack([a0, c, d])])
    tile = list(PALETTE).index(material)
    uv = np.column_stack(
        [(u.ravel() * 63 + 0.5) / 64, 1 - (tile * 64 + 0.5 + (1 - v.ravel()) * 63) / (64 * len(PALETTE))]
    )
    return dict(
        vertices=p.reshape(-1, 3),
        normals=n.reshape(-1, 3),
        tangent=t.reshape(-1, 3),
        uv=uv,
        seam=seam.ravel(),
        faces=faces,
    )


def _parts():
    # Rigid bones 0 body, 1 head, 2/3 arms, 4/5 legs. The eyes carry a separate blink shape.
    parts = [
        ("bell", 0, "aqua", (0, 0, 0.708), (0.336, 0.237, 0.168), True),
        ("lining", 0, "velvet", (0, 0, 0.555), (0.33, 0.232, 0.044)),
        ("bodice", 0, "velvet", (0, 0, 0.965), (0.18, 0.129, 0.215)),
        ("waist", 0, "brass", (0, 0, 0.859), (0.172, 0.137, 0.05)),
        ("collar", 0, "silk", (0, 0, 1.152), (0.225, 0.169, 0.072)),
        ("brooch", 0, "brass", (0, -0.155, 1.112), (0.06, 0.034, 0.06)),
        ("gem", 0, "glow", (0, -0.18, 1.112), (0.037, 0.02, 0.037)),
        ("shell", 1, "porcelain", (0, 0, 1.402), (0.295, 0.249, 0.254)),
        ("visor-rim", 1, "brass", (0, -0.15, 1.398), (0.266, 0.151, 0.166)),
        ("visor", 1, "glass", (0, -0.17, 1.401), (0.252, 0.152, 0.148)),
        ("crown", 1, "aqua", (0, 0, 1.63), (0.14, 0.139, 0.064)),
        ("star", 1, "brass", (0, 0, 1.723), (0.046, 0.046, 0.062)),
    ]
    for i, sign in enumerate((-1, 1)):
        arm, leg = 2 + i, 4 + i
        x = 0.114 * sign
        for name, joint, paint, center, radii in [
            ("ear", 1, "brass", (sign * 0.286, 0, 1.402), (0.052, 0.115, 0.115)),
            ("ear-ring", 1, "aqua", (sign * 0.309, -0.006, 1.4), (0.048, 0.083, 0.083)),
            ("eye", 1, "glow", (sign * 0.094, -0.308, 1.418), (0.027, 0.019, 0.049)),
            ("cheek", 1, "silk", (sign * 0.148, -0.288, 1.369), (0.037, 0.014, 0.012)),
            ("shoulder", arm, "brass", (sign * 0.17, 0, 1.079), (0.066, 0.065, 0.067)),
            ("sleeve", arm, "aqua", (sign * 0.197, 0, 0.97), (0.078, 0.081, 0.135)),
            ("wrist", arm, "brass", (sign * 0.205, 0, 0.828), (0.057, 0.055, 0.062)),
            ("hand", arm, "porcelain", (sign * 0.205, -0.007, 0.748), (0.07, 0.075, 0.094)),
            ("leg", leg, "velvet", (x, 0, 0.424), (0.068, 0.073, 0.23)),
            ("boot", leg, "porcelain", (x, -0.008, 0.208), (0.075, 0.085, 0.174)),
            ("band", leg, "brass", (x, -0.008, 0.295), (0.079, 0.084, 0.039)),
            ("shoe", leg, "silk", (x, -0.048, 0.069), (0.09, 0.148, 0.068)),
        ]:
            parts.append((f"{name}.{i}", joint, paint, center, radii))
    return parts


def _model():
    parts = _parts()
    meshes, owners, joints, eye = [], [], [], []
    count = 0
    for i, (name, joint, paint, center, radii, *bell) in enumerate(parts):
        mesh = _shell(center, radii, paint, bell=bool(bell))
        n = len(mesh["vertices"])
        mesh["faces"] += count
        mesh["seam"] += count
        meshes.append(mesh)
        owners.extend([i] * n)
        joints.extend([joint] * n)
        if name.startswith("eye."):
            eye.extend(range(count, count + n))
        count += n
    data = {key: np.concatenate([m[key] for m in meshes]) for key in meshes[0]}
    by = np.zeros((len(eye), 3))
    by[:, 2] = -0.9 * (data["vertices"][eye, 2] - 1.418)
    return dict(
        data,
        part_names=np.array([p[0] for p in parts]),
        materials=np.array([p[2] for p in parts]),
        line_width=np.ones(count),
        part=np.array(owners, np.int32),
        weight_levels=np.uint16(4095),
        joints=np.pad(np.array(joints, np.uint16)[:, None], ((0, 0), (0, 3))),
        weights=np.tile(np.array([4095, 0, 0, 0], np.uint16), (count, 1)),
        aU=np.zeros((count, 4)),
        aV=np.zeros((count, 4)),
        gradient_range=np.zeros((count, 2), np.int32),
        gradient_extra=np.empty((0, 3)),
        move_names=np.array(["blink"]),
        move_index=np.array([0, len(eye)], np.int32),
        move_vertex=np.array(eye, np.int32),
        move_offset=by,
    )


def _pose(phase):
    def around(pivot, angles):
        m = np.eye(4)
        m[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
        m[:3, 3] = pivot - m[:3, :3] @ pivot
        return m

    wave = np.sin(phase)
    base = around([0, 0, 0.7], [0, 0.09 * wave, 0.24 * wave])
    base[:3, 3] += [0.08 * wave, 0, 0.04 * abs(wave)]
    head = around([0, 0, 1.21], [0.05 * np.cos(2 * phase), -0.19 * wave, -0.38 * wave])
    body = [base, base @ head]
    for sign in (-1, 1):
        arm = around([sign * 0.17, 0, 1.079], [-0.32, -sign * 1.35 - 0.85 * wave, 0])
        body.append(base @ arm)
    for sign in (-1, 1):
        step = max(0, sign * wave)
        leg = around([sign * 0.114, 0, 0.63], [-0.64 * step, -sign * 0.38 * step, 0])
        body.append(base @ leg)
    return np.array(body)


def character(folder, phases, fps):
    take = folder / "take"
    take.mkdir()
    _paint(take)
    np.savez(take / "model.npz", **_model())
    np.savez(take / "poses.npz", matrices=np.stack([_pose(p) for p in phases]), fps=[fps, 1])
    blink = np.exp(-(((phases - np.pi) / 0.24) ** 2))
    np.savez(take / "acting.npz", move_names=["blink"], morph_track=blink[:, None], fps=[fps, 1])
