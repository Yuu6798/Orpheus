"""Synthetic full-resolution paint and extra views for the optional detailed example."""

import numpy as np
from PIL import Image


def uv(width, height):
    return (np.arange(width)[None, :] + 0.5) / width, (np.arange(height)[:, None] + 0.5) / height


def pixels(data):
    return Image.fromarray(np.rint(np.clip(data, 0, 255)).astype(np.uint8))


def iris():
    u, v = uv(512, 512)
    x, y = u * 2 - 1, v * 2 - 1
    r, a = np.hypot(x, y), np.arctan2(y, x)
    amber = np.clip(0.42 + 0.54 * y + 0.16 * np.sin(71 * a + 6 * r) * np.exp(-(((r - 0.68) / 0.22) ** 2)), 0, 1)
    rgb = [68, 28, 47] + amber[:, :, None] * [185, 115, -15]
    rgb[r > 0.88] = [72, 34, 43]
    rgb[np.hypot(x * 1.40, y - 0.30) < 0.32] = [255, 194, 84]
    rgb[np.hypot(x * 1.2, y + 0.12) < 0.44] = [45, 25, 43]
    rgb[((x + 0.35) ** 2 + (y + 0.48) ** 2 < 0.225**2) | ((x - 0.36) ** 2 + (y - 0.44) ** 2 < 0.103**2)] = [
        255,
        253,
        240,
    ]
    return pixels(rgb)


def face():
    u, v = uv(1024, 1024)
    x, r = abs(u - 0.5) * 84, v * 96
    warmth = 0.80 * np.exp(-(((x - 21) / 8.5) ** 2) - ((r - 63) / 3.4) ** 2) + 0.48 * np.exp(
        -((x / 2.5) ** 2) - ((r - 63) / 1.6) ** 2
    )
    return pixels([255, 224, 201] - warmth[:, :, None] * [0, 83, 60])


def embroidery():
    u, v = uv(2048, 512)
    x, y = (u * 24) % 1 - 0.5, v - 0.765
    diamond = abs(x) * 0.38 + abs(y)
    field = 0.55 + 0.38 * np.cos(24 * np.pi * u) + 0.13 * np.cos(96 * np.pi * u) - 0.45 * v
    rgb = [19, 54, 89] + field[:, :, None] * [6, 26, 34]
    rgb[(abs(diamond - 0.108) < 0.009) | (abs(v - 0.92) + 0 * u < 0.013)] = [255, 193, 84]
    rgb[diamond < 0.066] = [54, 182, 180]
    rgb[(abs(diamond - 0.055) < 0.009) & (abs(x) < 0.052)] = [255, 236, 188]
    alpha = np.where(diamond < 0.034, 0, 255)
    return pixels(np.dstack((rgb, alpha)))


def enamel():
    u, v = uv(256, 256)
    x, y = u * 2 - 1, v * 2 - 1
    r = np.hypot(x, y)
    value = (
        0.65
        - 0.17 * y
        + 0.46 * np.exp(-((x + 0.30) ** 2 + (y + 0.50) ** 2) * 10)
        - 0.40 * np.exp(-(((y - 0.12) / 0.16) ** 2))
    )
    return pixels([120, 51, 25] + value[:, :, None] * [142, 163, 70] + (r**3)[:, :, None] * [14, 32, 31])


def detail(folder, data):
    mats = data["materials"]
    for key, fn in (("amber", iris), ("complexion", face), ("trim", embroidery), ("metal", enamel)):
        name = key + ".png"
        fn().save(folder / name)
        data["files"][key] = name
    mats.update(
        iris=dict(texture="amber", group="face", unlit=True),
        complexion=dict(
            texture="complexion",
            kind="skin",
            group="face",
            ink="#844243",
            width_mm=0.80,
            skin=dict(depth=0.78, red=1.08, sheen=0.09, edge=0.38),
        ),
        trim=dict(
            texture="trim",
            alpha_cutoff=0.5,
            shade=[0.35, 0.52, 0.64],
            shadow_only=False,
            band=[0.24, 0.46],
            ink="#13293c",
        ),
        gold=dict(texture="metal", kind="matcap", width_mm=0.55),
    )
    for k in ("lash", "lip", "eye"):
        mats[k]["unlit"] = True
    for k in ("hair", "strand"):
        mats[k].update(shade=[0.37, 0.58, 0.69], band=[0.28, 0.40], shadow_only=True, width_mm=0.98, ink="#0c3542")
    rows = data["sections"].pop("head")
    data["sections"]["skull"] = [[r, w, cheek, b] for r, w, _, b, cheek in rows]
    data["sections"]["head"] = dict(
        base="skull",
        sculpt=dict(
            power=2.06,
            jaw=[70, 89, 0.10],
            ridges=[
                dict(profile=[[48, 0], [54, 0], [59, 1], [63, 5.2], [66, 1], [69, 0]], width_px=3.3),
                dict(profile=[[66, 0], [70, 3], [72, 1.5], [74, 3], [80, 3], [84, 3], [89, 0]], width_px=8.2),
            ],
            bumps=[
                dict(at=[16, 54], radii=[10, 6], offset_px=-1.15, mirror=True),
                dict(at=[21, 64], radii=[9, 5], offset_px=0.66, mirror=True),
            ],
        ),
    )
    head = data["parts"][0]
    head.update(material="complexion", front_uv=dict(box=[-42, 0, 42, 96], rear_uv=[0.01, 0.01]))
    head.update(type="loft", section="head", options=dict(rows=72, sides=96, cosine_rows=True))
    skirt = next(p for p in data["parts"] if p["id"] == "skirt")
    skirt.update(material="trim")
    skirt["options"]["uv_layout"] = "shared"
    curves = []
    for x, y, w in ((-25, 46, 7), (-15, 43, 7), (-7, 48, 7), (5, 41, 9), (14, 45, 8), (25, 42, 6)):
        curves.append(
            dict(
                points=[
                    [0.27 * x, 13, 5],
                    [0.65 * x, 37, 12],
                    [x - 4, 45 - abs(x) * 0.19, 29],
                    [x + 2, 40 - abs(x) * 0.27, y],
                ],
                width_px=[1, w, w * 0.92, 0.09],
                depth_px=[0.8, 2.2, 2, 0.12],
                interpolation="bezier",
                section="lens",
                back_scale=0.55,
                line=0.65,
                taper=False,
            )
        )
    for s in (-1, 1):
        curves.append(
            dict(
                points=[
                    [s * 18, 12, 8],
                    [s * 35, 24, 26],
                    [s * 36, 27, 45],
                    [s * 32, 23, 65],
                    [s * 38, 19, 81],
                    [s * 47, 16, 79],
                ],
                width_px=[1, 6, 6, 4, 2, 0.08],
                depth_px=[0.7, 3, 2.5, 2, 1, 0.1],
                normal=[s * 0.5, 1, 0],
                roll_deg=[0, 6, 27, 33, 12, 0],
                section="lens",
                line=0.78,
                taper=False,
            )
        )
    data["parts"].append(dict(type="strands", id="fringe", material="strand", curves=curves))
    data["rig"]["bindings"]["fringe.*"] = "Head"
    look = data["look"]
    look["face_blockers"].extend(f"fringe.{i:03}" for i in range(len(curves)))
    look.update(
        lights=dict(face=dict(angle_deg=4.0), hair=dict(angle_deg=1.6)),
        outlines=dict(coat=dict(ink="#314752", width_mm=1.1), scarf=dict(ink="#862634", width_mm=0.9)),
    )
    data["views"].update(
        portrait=dict(size=[576, 600], origin=[288, 25], scale=5),
        oblique=dict(size=[576, 600], origin=[288, 25], scale=5, follow_head=True),
        oblique_right=dict(size=[576, 600], origin=[288, 25], scale=5, follow_head=True),
        right=dict(size=[360, 552], origin=[180, 18], scale=1.5),
    )
