"""Synthetic paper doll. The example is generated without any external drawing or model."""

import numpy as np
from PIL import Image, ImageDraw

from .build import build
from .contract import SPEC, destination, write
from .tables import Sections
from .verify import verify


def doll():
    tables = {
        "head": [
            [12, 5, 6, -5],
            [24, 30, 29, -28],
            [48, 38, 35, -34],
            [68, 34, 34, -28],
            [82, 22, 28, -12],
            [89, 5, 18, 8],
        ],
        "neck": [[75, 12, 12, -12], [114, 14, 14, -14]],
        "coat": [[97, 18, 15, -15], [106, 36, 22, -21], [137, 31, 23, -18], [169, 26, 18, -18], [204, 42, 27, -26]],
        "skirt": [[162, 29, 21, -19], [176, 37, 25, -23], [218, 59, 39, -37]],
        "belt": [[159, 29, 20, -20], [168, 31, 22, -21]],
        "scarf": [[89, 17, 20, -16], [96, 25, 27, -22], [108, 28, 29, -24]],
    }
    styles = {
        "skin": {"kind": "skin", "group": "face", "color": "#ffd6b5"},
        "petrol": {"color": "#164469", "marks": [{"shape": "band", "at": [0.85, 0.9], "color": "#f5bc4e"}]},
        "ivory": {"color": "#fff5df", "marks": [{"shape": "band", "at": [0.80, 0.94], "color": "#228c98"}]},
        "coral": {"color": "#ef593e"},
        "ink": {"color": "#263554", "group": "legs"},
        "gold": {"color": "#ffc85c"},
    }
    parts = []

    def add(name, material, **kwargs):
        parts.append(dict(type="loft", id=name, section=name, material=material, options=kwargs))

    add("head", "skin")
    add("neck", "skin")
    add("coat", "ivory")
    add("skirt", "petrol", thickness_px=1.2)
    add("belt", "gold")
    add("scarf", "coral")
    for side, sign in (("R", -1), ("L", 1)):
        for key, style, rows in (
            (
                "leg",
                "ink",
                [(190, 15, 14, -14, 17), (240, 12, 14, -10, 21), (277, 13, 12, -14, 22), (332, 9, 9, -9, 23)],
            ),
            (
                "boot",
                "petrol",
                [(301, 14, 14, -14, 23), (324, 13, 15, -13, 23), (337, 16, 34, -13, 23), (346, 16, 36, -13, 23)],
            ),
            (
                "sleeve",
                "ivory",
                [(102, 7, 7, -7, 27), (117, 15, 16, -15, 38), (152, 13, 13, -13, 55), (179, 16, 18, -14, 70)],
            ),
            ("hand", "skin", [(172, 8, 10, -8, 69), (189, 10, 13, -8, 75), (201, 4, 8, 1, 80)]),
        ):
            name = key + "." + side
            tables[name] = [[r, h, f, b, f, s * sign] for r, h, f, b, s in rows]
            add(name, style, rows=12, sides=20)
    return dict(
        schema_version=SPEC,
        coords=dict(px_to_m=0.0045, floor_row=346),
        materials=styles,
        sections=tables,
        parts=parts,
    )


def drawings(folder, data):
    """A separate 2D drafting pass. Draw the intended curves, without rasterising any triangles."""
    files = data["files"]
    for layer, shape in (("oval", "oval"), ("lash", "arc"), ("smile", "smile")):
        art = Image.new("L", (80, 64))
        draw = ImageDraw.Draw(art)
        if shape == "oval":
            draw.ellipse((3, 3, 76, 60), fill=255)
        elif shape == "arc":
            draw.arc((2, 4, 77, 108), 192, 348, fill=255, width=18)
        else:
            draw.arc((1, -52, 78, 50), 25, 155, fill=255, width=13)
        files[layer] = layer + ".png"
        art.save(folder / files[layer])
    profile = dict(eye=[110, 228], box=[0, 235, 183, 393], edge="fill")
    data["views"] = {}
    for name in ("front", "left", "back", "face"):
        face = name == "face"
        # Include the full arm span of the Terpsichore step-touch fixture.
        width = 480 if name in ("front", "back") else 360
        size, origin, s = ([448, 448], [224, 16], 4) if face else ([width, 552], [width // 2, 18], 1.5)
        files[name] = "drawing_" + name + ".png"
        frame: dict = dict(size=size, origin=origin, scale=s, sheet=name)
        if face:
            frame.update(marks={"nose": 63, "lip": 72, "chin": 83}, model3d=dict(sheet=profile, render=profile))
        else:
            frame["model3d"] = {"places": {"scarf": [origin[0] - 12, 158, origin[0] + 10, 169]}}
        data["views"][name] = frame
        drawing = Image.new("RGBA", size)
        draw = ImageDraw.Draw(drawing)
        side = name in ("left", "face")
        # A drafting table is sampled in continuous drawing space before the measured design is perturbed.
        for key in [
            "leg.R",
            "leg.L",
            "boot.R",
            "boot.L",
            "neck",
            "hand.R",
            "hand.L",
            "coat",
            "sleeve.R",
            "sleeve.L",
            "skirt",
            "belt",
            "scarf",
            "head",
            "cap",
        ]:
            tab = Sections(data["sections"][key])
            row = np.linspace(tab.start, tab.end, 160)
            half, front, back, _, cx = tab(row)
            if key == "cap":
                if side:
                    front = np.interp(row, [3, 14, 24, 37, 42, 50, 70, 98], [0, 30, 39, 42, 40, 19, 2, -7])
                elif name == "front":
                    row = row[row < 42]
                    half, front, back, _, cx = tab(row)
            if name == "back":
                cx = -cx
            lo, hi = (-front, -back) if side else (cx - half, cx + half)
            xy = np.column_stack((np.r_[lo, hi[::-1]], np.r_[row, row[::-1]])) * s + origin
            color = data["materials"][next(p["material"] for p in data["parts"] if p["id"] == key)]["color"]
            draw.polygon(list(map(tuple, xy)), fill=color)
        if name == "front":
            for sign in (-1, 1):

                def oval(x, y, w, h, fill, draw=draw, origin=origin, s=s):
                    draw.ellipse(
                        (
                            origin[0] + (x - w) * s,
                            origin[1] + (y - h) * s,
                            origin[0] + (x + w) * s,
                            origin[1] + (y + h) * s,
                        ),
                        fill=fill,
                    )

                oval(sign * 38, 65, 5.5, 31, "#125568")
                oval(sign * 16, 54, 9, 7, "#fffdf0")
                oval(sign * 16, 54, 5, 7, "#b4572b")
                oval(sign * 16 - 2, 51, 1.8, 1.8, "white")
        drawing.save(folder / files[name])


def example(folder):
    data = doll()
    data["vrm"] = dict(
        name="Paper courier", authors=["Daedalus synthetic demo"], licenseUrl="https://vrm.dev/licenses/1.0/"
    )
    data["files"] = {}
    data["sections"]["head"] = [
        [11, 4, 5, -5, 5],
        [22, 28, 28, -27, 28],
        [43, 38, 35, -35, 35],
        [54, 38, 35, -34, 35],
        [59, 37, 35, -33, 34],
        [63, 36, 39, -31, 33.8],
        [66, 35, 34.5, -29, 33.5],
        [70, 33, 35, -26, 32],
        [72, 32, 33, -25, 31.5],
        [74, 30, 34, -23, 31],
        [80, 25, 31, -15, 28],
        [84, 19, 28, -7, 25],
        [89, 6, 18, 7, 18],
    ]
    data["sections"]["cap"] = [
        [2, 2, 2, -4],
        [8, 25, 24, -27],
        [19, 37, 35, -37],
        [36, 43, 41, -42],
        [57, 43.5, 41, -43],
        [83, 43, 39, -41],
        [101, 39, 35, -37],
    ]
    data["materials"].update(
        {
            "hair": {"color": "#125568", "group": "hair"},
            "strand": {
                "color": "#167588",
                "group": "hair",
                "marks": [{"shape": "band", "at": [0.31, 0.38], "color": "#40a6aa", "curve": 0.05}],
            },
            "eye": {"color": "#fffef0", "group": "face"},
            "iris": {
                "color": "#592e32",
                "group": "face",
                "marks": [
                    {"shape": "oval", "at": [0.5, 0.63, 0.43, 0.4], "color": "#e3762e"},
                    {"shape": "oval", "at": [0.5, 0.45, 0.23, 0.32], "color": "#492337"},
                    {"shape": "oval", "at": [0.3, 0.24, 0.15, 0.13], "color": "white"},
                    {"shape": "oval", "at": [0.68, 0.77, 0.12, 0.09], "color": "#fff1a1"},
                ],
            },
            "brow": {"color": "#382538", "kind": "over", "group": "face"},
            "lash": {"color": "#331a31", "group": "face"},
            "lip": {"color": "#9b4341", "group": "face"},
        }
    )
    data["parts"][0] = dict(
        type="solid",
        id="head",
        material="skin",
        options={
            "primitives": [{"shape": "section", "table": "head"}],
            "bounds": [[-42, -39, 8], [42, 44, 94]],
            "step_px": 2.2,
        },
    )
    hem = [
        [-180, 95],
        [-125, 99],
        [-86, 93],
        [-60, 56],
        [-45, 42],
        [-12, 37],
        [18, 40],
        [46, 37],
        [63, 59],
        [88, 88],
        [135, 99],
        [180, 95],
    ]
    strands = []
    for angle in range(-170, 181, 20):
        end = float(np.interp(angle, *np.array(hem).T)) + 3
        strands.append(
            dict(
                start_deg=angle - 14,
                end_deg=angle,
                start_row=8,
                end_row=end,
                width_px=9,
                depth_px=2.2,
                lift_px=1.3,
                bend_deg=5,
            )
        )
    data["parts"].append(
        dict(
            type="hair",
            id="cap",
            section="cap",
            material="hair",
            lock_material="strand",
            hem=hem,
            locks=strands,
            options=dict(thickness_px=1.8),
        )
    )
    for sign in (-1, 1):
        x = sign * 16
        for key, mask, row, w, h, lift in (
            ("eye", "oval", 54, 10.5, 8, 0.45),
            ("iris", "oval", 54, 6, 7.6, 1.1),
            ("lash", "lash", 50, 12, 5, 1.9),
            ("brow", "lash", 43, 9, 3, 1.2),
        ):
            data["parts"].append(
                dict(
                    id=key + (".L" if sign > 0 else ".R"),
                    type="plate",
                    layer=mask,
                    section="head",
                    material=key,
                    options=dict(box=[x - w, row - h, x + w, row + h], lift_px=lift, dome_px=0.38, resolution=24),
                )
            )
    data["parts"].append(
        dict(
            id="mouth",
            type="plate",
            layer="smile",
            section="head",
            material="lip",
            options=dict(box=[-6, 69, 6, 74], lift_px=0.95, resolution=26),
        )
    )
    drawings(folder, data)
    data["sections"]["skirt"][-1][1] -= 2
    data["sections"]["lining"] = [
        [row, half - 1.6, front - 1.6, back + 1.6] for row, half, front, back in data["sections"]["coat"]
    ]
    data["parts"].append(dict(type="loft", id="lining", section="lining", material="ivory"))
    for part in data["parts"]:
        if part["id"].startswith("sleeve."):
            sign = 1 if part["id"].endswith(".L") else -1
            name = part["id"]
            part.update(
                type="solid",
                options=dict(
                    primitives=[dict(shape="section", table=name)],
                    bounds=[[15 * sign, -20, 98], [91 * sign, 22, 183]],
                    step_px=2.8,
                ),
            )
    bindings = {
        "head": "Head",
        "neck": "Neck",
        "cap*": "Head",
        "eye.*": "Head",
        "iris.*": "Head",
        "lash.*": "Head",
        "brow.*": "Head",
        "mouth": "Head",
        "scarf": "UpperChest",
        "skirt": "Hips",
        "coat": "torso",
        "lining": "torso",
        "belt": "torso",
    }
    for side, sign in (("L", 1), ("R", -1)):
        bindings["sleeve." + side] = dict(
            step_px=3.0,
            seeds=[
                dict(bone="UpperArm." + side, a=[33 * sign, 0, 110], b=[48 * sign, 0, 134], radius=6),
                dict(bone="Forearm." + side + ".f50", a=[52 * sign, 0, 145], radius=5),
                dict(bone="Forearm." + side, a=[58 * sign, 0, 155], b=[68 * sign, 0, 177], radius=6),
            ],
        )
        bindings["hand." + side] = "Hand." + side
        bindings["leg." + side] = dict(
            rows=[
                [230, "Thigh." + side],
                [245, "Shin." + side + ".f25"],
                [252, "Shin." + side + ".f50"],
                [259, "Shin." + side + ".f75"],
                [276, "Shin." + side],
                [323, "Foot." + side],
            ]
        )
        bindings["boot." + side] = dict(rows=[[301, "Shin." + side], [322, "Foot." + side]])
    data["look"] = dict(face_blockers=[f"cap.{i:03}" for i in range(6, 12)])
    next(p for p in data["parts"] if p["id"] == "skirt")["rim"] = dict(radius_px=0.52, material="ink")
    chains = {}
    for name, sign, index in (("sideL", 1, 13), ("sideR", -1, 4)):
        chains[name] = dict(parent="Head", points=[[40 * sign, 4, 34], [44 * sign, 0, 64], [43 * sign, -3, 92]])
        bindings[f"cap.{index:03}"] = dict(
            rows=[[33, "Head"], [44, name + ".00"], [71, name + ".01"], [92, name + ".02"]]
        )
    data["rig"] = dict(
        chains=chains,
        capsules=[
            dict(bone="Head", a=[0, 0, 34], b=[0, 0, 61], radius=37),
            dict(bone="Chest", a=[-26, 0, 119], b=[26, 0, 119], radius=17),
        ],
        groups=dict(torso=dict(rows=[[106, "UpperChest"], [136, "Chest"], [157, "Spine"], [178, "Hips"]])),
        bindings=bindings,
        layer_checks=[dict(inner="lining", outer="coat", count=24 * 33)],
    )
    return data


def demo(target, detailed=False):
    with destination(target) as folder:
        spec = folder / "spec.json"
        data = example(folder)
        if detailed:
            from .studio_demo import detail

            detail(folder, data)
        write(spec, data)
        build(spec, folder / "take")
        return verify(folder / "take", spec)
