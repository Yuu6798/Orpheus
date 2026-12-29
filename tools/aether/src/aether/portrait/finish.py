"""Skin, hair and trim on top of an illuminated bake."""

import numpy as np

from ..lighting import unit
from ..raster import Gaussians
from .binding import dot, position, smooth


def finish(binding, s, cam, base, flags, edges):
    z = binding.static
    guide = binding.anchors
    rgb = base.rgb.copy()
    opacity = z["opacity"].copy()
    cov = s.cov.copy()

    def thin(indices, thickness):
        n = s.normal[indices]
        cov[indices] += (thickness**2 - float(z["eps_n"]) ** 2) * n[:, :, None] * n[:, None, :]

    pick = binding.pick

    def view(i):
        d = unit(cam.position - s.mu[i])
        n = s.normal[i] * np.where(dot(d, s.normal[i]) >= 0.0, 1.0, -1.0)[:, None]
        return d, n, dot(n, d)

    def spec(i, light, exp):
        d, n, _ = view(i)
        h = unit(d + unit(np.asarray(light)[None, :]))
        return np.clip(dot(n, h), 0.0, 1.0) ** exp

    if "skin" in flags:
        i = pick("face", "ear")
        d, n, f = view(i)
        high = smooth((rgb[i, 1] - 0.54) / 0.24) * smooth(f / 0.56)
        anchor = np.array([0.990, 0.903, 0.887])
        rgb[i] += high[:, None] * (anchor - rgb[i]) * np.array([0.37, 0.435, 0.50])
        # Soft reflected crimson under the eyes and a warmer shadow below the bangs.
        i = pick("face")
        x, y, h = (z["mu"][i] * 1000).T
        x = x - guide.centre_x
        front = smooth((guide.front_y - y) / 20)
        eye = np.exp(-0.5 * ((np.abs(x) - guide.eye_x) / 12) ** 2 - 0.5 * ((h - guide.eye_z) / 4.35) ** 2)
        under = smooth((h - guide.brow_z) / 22) * smooth((guide.fringe_z - h) / 24)
        blush = front * (0.054 * eye + 0.058 * under)
        rgb[i] -= blush[:, None] * np.array([0.128, 1.0, 0.716])
        d, n, f = view(i)
        # Light on the tip of the modelled nose, warm tone in the alar crease.
        nose = front * np.exp(-0.5 * ((x - guide.nose_x) / 2.0) ** 2 - 0.5 * ((h - guide.nose_z) / 4.3) ** 2)
        rgb[i] += nose[:, None] * np.array([0.073, 0.133, 0.14])
        mouth = front * np.exp(-0.5 * ((h - guide.mouth_z) / 4.0) ** 2) * smooth((16.0 - abs(x)) / 4.0)
        rgb[i] = rgb[i] + mouth[:, None] * (rgb[i] - np.array([0.986, 0.90, 0.9])) * 0.45
        neck = pick("neck")
        occlusion = smooth((z["mu"][neck, 2] - guide.neck_z / 1000) / 0.049)
        rgb[neck] *= 1.0 - occlusion[:, None] * np.array([0.117, 0.242, 0.192])
    if "hair" in flags:
        i = pick("bangs", "thin", "temple", "locks")
        d, n, f = view(i)
        ink = smooth((0.64 - f) / 0.52)
        rgb[i] *= 1.0 - 0.58 * ink[:, None]
        thin(pick("thin", "bangs"), 0.00029)
        rgb[i] += np.exp(-(((f - 0.38) / 0.085) ** 2))[:, None] * np.array([0.103, 0.078, 0.137])
    if "gem" in flags:
        i = pick("pearl", "beads", "metal")
        hv = spec(i, [-0.51, -0.86, 0.56], 96) + 0.6 * spec(i, [0.72, -0.6, 0.39], 146)
        _, n, f = view(i)
        base_light = np.clip(0.65 + 0.35 * f + 0.16 * n[:, 2], 0.35, 1.12)
        rgb[i] = rgb[i] * base_light[:, None] + hv[:, None] * np.array([1.12, 0.94, 1.32])
        rgb[i] += (1.0 - f[:, None]) ** 4 * [0.33, 0.16, 0.46]
        # Replace the original broad footprints by finer samples on exactly the same facets.
        opacity[pick("stone")] = 0.0
        j = pick("chain", "pearl")
        thin(j, 0.00021)
        _, n, f = view(j)
        rgb[j] *= 0.34 + 0.46 * f[:, None]
        rgb[j] += (np.clip(n[:, 2], 0.0, 1.0) ** 3)[:, None] * [0.47, 0.40, 0.51]
        rgb[j] += spec(j, [-0.35, -0.98, 0.35], 76)[:, None] * [0.95, 0.78, 0.96]
    if "trim" in flags:
        i = pick("lash", "ink", "brow")
        thin(i, 0.00019)
        _, n, f = view(i)
        rgb[i] = 0.44 * rgb[i] + 0.47 * z["rgb"][i]
        ink = pick("lash", "brow")
        rgb[ink] = rgb[ink] * 0.37 + z["rgb"][ink] * 0.52
        rgb[i] += spec(i, [0.65, -1.0, 0.85], 115)[:, None] * np.array([0.41, 0.29, 0.53])
        j = pick("tassel", "flowers")
        _, n, f = view(j)
        thin(j, 0.00022)
        rgb[j] *= 0.60 + 0.34 * f[:, None]
        rgb[j] += spec(j, [-0.55, -0.97, 0.68], 75)[:, None] * np.array([0.78, 0.68, 0.76])
        i = pick("iris")
        rgb[i] = np.clip((rgb[i] - 0.45) * 1.11 + 0.46, 0, 1)
        rgb[i] += spec(i, [-0.21, -0.96, 0.41], 195)[:, None] * [0.54, 0.47, 0.54]
        i = pick("tassel")
        rgb[i] *= 0.86 + 0.13 * np.abs(s.normal[i, :1])
    for label, (idx, cloud) in edges.items():
        if (label if label != "tassels" else "trim") in flags:
            cov[idx] = cloud
            if label == "trim":
                # A continuous stroke needs support across adjacent triangular ribbon fragments.
                cov[idx] += (0.000053**2) * np.eye(3)[None]
    return Gaussians(s.mu, cov, rgb, opacity)


def strokes_on_mesh(binding, mat):
    """Preserve the area and direction of elongated triangles on the trim and loose ends.
    One anisotropic Gaussian for each existing centroid sample."""
    model, z = binding.model, binding.static
    sources = {}
    for group, families, thick in [
        ("hair", ("bangs", "temple", "thin"), 0.000135),
        ("trim", ("lash", "ink", "brow"), 0.000075),
        ("tassels", ("tassel", "chain", "metal"), 0.000120),
    ]:
        idx = binding.pick(*families)
        idx = idx[z["mu"][idx, 2] > binding.anchors.stroke_z / 1000]
        tri = model["faces"][z["face"][idx]]
        ids, local = np.unique(tri, return_inverse=True)
        xyz, normal = position(model, ids, mat)
        tri3 = xyz[local.reshape(tri.shape)]
        u = tri3 - tri3.mean(1)[:, None, :]
        normal = unit(np.cross(u[:, 0], u[:, 1]))
        metric = u.transpose(0, 2, 1) @ u
        axis_cov = 0.277 * metric + thick**2 * normal[:, :, None] * normal[:, None, :]
        axis_cov += ((0.000065 if group == "trim" else 0.000108) ** 2) * np.eye(3)[None]
        sources[group] = idx, axis_cov
    return sources
