"""Local joint review. The reference movie is selected by the viewer, never embedded."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .jobs import write
from .motion import Motion, sha256


def tracks(m: Motion, target):
    bones = ["Hips", "Spine", "Chest", "Neck", "Head"] + [
        f"{b}.{s}"
        for s in ("R", "L")
        for b in ("Clavicle", "UpperArm", "Forearm", "Hand", "Index1", "Index2", "Thigh", "Shin", "Foot", "Toe")
    ]
    parent = [-1, 0, 1, 2, 3]
    for offset in (5, 15):
        parent.extend(
            [2, offset, offset + 1, offset + 2, offset + 3, offset + 4, 0, offset + 6, offset + 7, offset + 8]
        )

    def select(points, names):
        return points[:, [names.index(b) for b in bones]].astype(float)

    views = [select(m.points, m.names)]
    if target is not None:
        views.append(select(target["points"], target["names"].tolist()))
    return bones, parent, views


def review(path, m, target, camera, mode, source_sha256=None, clock=None):
    """``clock``: beats per minute and the beat of the first frame, if the motion was counted."""
    names, parent, views = tracks(m, target)
    data = {
        "names": names,
        "parent": parent,
        "fps": [m.fps.numerator, m.fps.denominator],
        "support": m.support.tolist(),
        "mode": mode,
        "points": [np.rint(v * 10000).astype(int).tolist() for v in views],
    }
    if clock:
        data["clock"] = list(clock)
    if camera:
        data.update(pixels=camera.pixels, cam=camera.parameters.tolist(), source_sha256=source_sha256)
    template = Path(__file__).with_name("viewer.html").read_text("utf8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    path.write_text(template.replace("__TAKE__", payload), encoding="utf8", newline="\n")


def frames(folder, m, target, *, published=None):
    """Draw into the staging folder and record the path model3d will read after publication."""
    names, parent, views = tracks(m, target)
    w, h = 540, 720
    directory = folder / "preview"
    visible = directory if published is None else published / directory.name
    directory.mkdir()
    yy, xx = np.ogrid[: 2 * h, : 2 * w]
    glow = np.exp(-(((xx - w) / (1.05 * w)) ** 2) - ((yy - h) / (0.85 * h)) ** 2)
    bg = Image.fromarray((np.array([7, 13, 25]) + glow[..., None] * [21, 33, 50]).astype("uint8"))
    pen = ImageDraw.Draw(bg)
    for i in range(1, 5):
        radius = 80 * i
        pen.ellipse(
            (w - radius, 2 * h - 165 - radius * 0.16, w + radius, 2 * h - 165 + radius * 0.16),
            outline="#2c4659",
            width=2,
        )
    font = ImageFont.load_default(size=26)
    mono = ImageFont.load_default(size=23)
    pen.text((48, 50), "TERPSICHORE   /   MOTION REVIEW", font=font, fill="#b8c9db")
    legend = [("#5ee8d2", "01   ACTOR"), ("#ffbe6b", "02   TARGET")]
    for k, (color, label) in enumerate(legend[: len(views)]):
        pen.text((48 + k * 173, 95), label, font=mono, fill=color)
    all_points = np.concatenate(views, axis=1)
    xmin, xmax = all_points[:, :, 0].min(), all_points[:, :, 0].max()
    bottom = min(0.0, all_points[:, :, 2].min() - 0.05)
    scale = min((2 * w - 142) / (xmax - xmin + 0.03), (2 * h - 370) / (all_points[:, :, 2].max() - bottom + 0.12))

    def project(v):
        return np.stack(
            [w + scale * (v[:, :, 0] - (xmax + xmin) * 0.5), 2 * h - 165 - scale * (v[:, :, 2] - bottom)], axis=-1
        )

    flat = [project(v) for v in views]
    records = []
    for i in range(m.count):
        img = bg.copy()
        pen = ImageDraw.Draw(img, "RGBA")
        pen.text((2 * w - 46, 51), f"{m.times[i]:06.2f} s", anchor="ra", fill="#edf4ff", font=font)
        for k, layer in enumerate(flat):
            color = legend[k][0]
            joints = [tuple(v) for v in layer[i]]
            for hand in (8, 18):
                for t in range(max(1, i - 16), i + 1):
                    pen.line(
                        [tuple(layer[t - 1, hand]), tuple(layer[t, hand])],
                        fill=color + f"{160 - 8 * (i - t):02x}",
                        width=4,
                    )
            for a, p in enumerate(parent):
                if p < 0:
                    continue
                thickness = 5 if a in (9, 10, 19, 20) else 12 if k else 18
                pen.line((joints[p], joints[a]), fill=color + ("b0" if k else "db"), width=thickness)
            for a, (x, y) in enumerate(joints):
                r = 32 if a == 4 else 6 if a in (9, 10, 19, 20) else 11
                pen.ellipse((x - r, y - r, x + r, y + r), fill="#10233698", outline=color, width=4)
        pen.text((48, 2 * h - 82), f"F {i + 1:04d}   /   {m.count:04d}", font=mono, fill="#b8c9db")
        pen.text((2 * w - 46, 2 * h - 82), f"{float(m.fps):.3f} FPS", anchor="ra", font=mono, fill="#b8c9db")
        pen.rectangle((0, 2 * h - 8, round(2 * w * (i + 1) / m.count), 2 * h), fill="#5ee8d2")
        file = directory / f"f{i + 1:04d}.png"
        img.resize((w, h), Image.Resampling.LANCZOS).save(file, compress_level=1)
        records.append(
            {"T": i + 1, "f": i + 1, "file": file.name, "bytes": file.stat().st_size, "sha256": sha256(file)}
        )
    write(
        folder / "frames.json",
        {
            "schema_version": "model3d-frames/0.1",
            "directory": str(visible.resolve()),
            "fps": float(m.fps),
            "resolution": [w, h],
            "frames": records,
            "missing": [],
            "x_fps_rational": [m.fps.numerator, m.fps.denominator],
        },
    )
