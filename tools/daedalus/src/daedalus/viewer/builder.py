"""Pack only data and audited local resources. No runtime dependencies or network requests."""

import base64
from io import BytesIO
from pathlib import Path

import numpy as np

from ..contract import canonical, read
from ..coords import head_displacement
from ..look.npr import SKIN
from ..look.paint import GROUPS, KINDS, batches
from ..measure import reference

ROOT = Path(__file__).parent


def encoded(raw):
    return base64.b64encode(raw).decode("ascii")


def pack(array, dtype="<f4"):
    return encoded(np.ascontiguousarray(array, dtype).tobytes())


def picture(im):
    out = BytesIO()
    im.save(out, format="PNG")
    return encoded(out.getvalue())


def write_viewer(folder, design, mesh, sk, track, fps, views, drivers):
    mats = read(folder / "materials.json")
    look = read(folder / "look.json")
    props = []
    rects = []
    skin, tones, inks = [], [], []
    lit = look["lit"]
    outline = look["toon"]["outline"]
    from PIL import Image

    with Image.open(folder / "paint.png") as im:
        w, h = im.size
    for name, material, mask in zip(mesh["part_names"], mesh["materials"], look["shadow_masks"], strict=True):
        info = mats[material]
        group = GROUPS.index(info["group"])
        kind = KINDS.index(info["kind"])
        props.append([group, kind, mask, outline["widths"].get(name, 0) * 0.001])
        inks.append(outline["colors"].get(name, [0, 0, 0]))
        entry = lit.get("painted", {}).get(material, {})
        tones.append(
            [*entry.get("band", [0.30, 0.42]), int("shadow_only" in entry), int(material in lit.get("unlit", {}))]
        )
        options = lit.get("skin", {}).get(material, {})
        skin.append([options.get(k, 1) for k in SKIN])
        x, y, r, b = info["rect"]
        if "image" in info:
            rects.append([0, 0, 1, 1])
        else:
            rects.append([(x + 0.5) / w, (h - b + 0.5) / h, (r - x - 1) / w, (b - y - 1) / h])
    maps, draws = {}, []
    for first, end, path, cutoff in batches(mesh, mats):
        maps.setdefault(path, len(maps))
        draws.append([3 * first, 3 * (end - first), maps[path], cutoff])
    data = {
        key: pack(mesh[key])
        for key in (
            "vertices",
            "normals",
            "uv",
            "tangent",
            "aU",
            "aV",
            "gradient_range",
            "gradient_extra",
            "line_width",
            "ao",
            "part",
        )
    }
    head = sk.index("Head")
    data.update(
        faces=pack(mesh["faces"], "<u4"),
        joints=pack(mesh["joints"], "<u2"),
        weights=pack(mesh["weights"], "<u2"),
        style=pack(props),
        rects=pack(rects),
        inks=pack(inks),
        profiles=pack(tones),
        skinOptions=pack(skin),
        shades=pack([mats[name].get("shade", [0.68, 0.68, 0.79]) for name in mesh["materials"]]),
        names=mesh["part_names"].tolist(),
        bones=sk.names,
        coords=design.data["coords"],
        track=pack(track.swapaxes(-1, -2)),
        headDelta=pack(head_displacement(sk.rest[head], track[:, head])),
        hips=sk.rest[0].tolist(),
        count=len(track),
        fps=fps,
        ink=look["ink"],
        lights=look["lights"],
        brow=look["brow"],
        views=views,
        drivers=drivers,
        maps=[encoded((folder / path).read_bytes()) for path in maps],
        draws=draws,
        motion="Terpsichore" if "motion" in design.data else "確認ポーズ",
    )
    if (folder / "faces.json").is_file():
        sheet = folder / "faces.png"
        data["expressions"] = dict(
            table=read(folder / "faces.json"),
            tiles=encoded(sheet.read_bytes()) if sheet.is_file() else None,
            names=mesh["move_names"].tolist() if "move_names" in mesh else [],
            index=mesh["move_index"].tolist() if "move_names" in mesh else [0],
            vertex=pack(mesh["move_vertex"], "<u4") if "move_names" in mesh else "",
            offset=pack(mesh["move_offset"]) if "move_names" in mesh else "",
        )
    data["sheets"] = {view: picture(reference(design, frame)) for view, frame in views.items() if "sheet" in frame}
    template = (ROOT / "viewer.html").read_text("utf-8")
    swing = (ROOT / "swing.js").read_text("utf-8")
    template = template.replace("__SWING_TRACK__", f"(() => {{\n{swing}\nreturn swingTrack;\n}})()")
    faces = (ROOT / "faces.js").read_text("utf-8")
    template = template.replace("__FACE_PLAYER__", f"(() => {{\n{faces}\nreturn facePlayer;\n}})()")
    # Never insert project-controlled text in a script or in HTML.
    payload = encoded(canonical(data).encode("utf-8"))
    (folder / "viewer.html").write_bytes(template.replace("__PAYLOAD__", payload).encode("utf-8"))


def compare_viewer(take, output, frame=None):
    """An offline comparison uses the actual WebGL frame on the reviewer's GPU."""
    template = (take / "viewer.html").read_text("utf-8")
    if template.count("/*COMPARE_EEVEE*/") != 1:
        raise ValueError("missing viewer comparison hook")
    script = (ROOT / "comparison.js").read_text("utf-8")
    pictures = {"front": encoded((output / "eevee.png").read_bytes())}
    for path in sorted(output.glob("eevee_*.png")):
        pictures[path.stem[6:]] = encoded(path.read_bytes())
    script = script.replace("__EEVEE__", canonical(pictures)).replace(
        "__FRAME__", str(int(frame) if frame is not None else -1)
    )
    (output / "comparison.html").write_bytes(template.replace("/*COMPARE_EEVEE*/", script).encode())
