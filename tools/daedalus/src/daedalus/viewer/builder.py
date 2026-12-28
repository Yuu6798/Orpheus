"""Pack only data and audited local resources. No runtime dependencies or network requests."""

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..contract import canonical, read
from ..coords import head_displacement
from ..geometry.coarse import lighter
from ..look.finish import gloss_sheet, glosses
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


def sway_track(sk, matrices):
    """Chain bones as turns in 16 bits and places. Four numbers for a turn say the same as nine, in a third of the room."""
    n = matrices.shape[1]
    rest = sk.rest[-n:]
    turns = Rotation.from_matrix(matrices[..., :3, :3].reshape(-1, 3, 3)).as_quat().reshape(-1, n, 4)
    places = np.einsum("tnij,nj->tni", matrices[..., :3, :3], rest) + matrices[..., :3, 3]
    body = len(sk.names) - n
    carrier = sk.parent[-n:].copy()
    for i in range(n):  # without the sway a chain goes with the bone of the body that carries it
        if carrier[i] >= body:
            carrier[i] = carrier[carrier[i] - body]
    return dict(
        carrier=carrier.tolist(),
        rest=pack(rest),
        turns=pack(np.round(turns * 32767), "<i2"),
        places=pack(places),
    )


def played(sk, film):
    """A motion as the viewer plays it: the bones of the body, and what swings by itself."""
    n = 0 if film.swayed is None else film.swayed.shape[1]
    head, body = sk.index("Head"), slice(len(sk.names) - n)
    out = dict(
        label=film.label,
        track=pack(film.base[:, body].swapaxes(-1, -2)),
        headDelta=pack(head_displacement(sk.rest[head], film.base[:, head])),
        count=len(film.base),
        fps=film.fps[0] / film.fps[1],
        drivers=film.drivers,
    )
    if film.marks:
        out["marks"] = [[m["label"], m["frame"]] for m in film.marks]
    if film.report:
        out["away"] = film.report["travel"]
    if film.loose is not None:
        out["loose"] = pack(film.loose[:, body].swapaxes(-1, -2))
    if n:
        out["sway"] = sway_track(sk, film.swayed)
    return out


def light_mesh(mesh, materials, maps, size):
    """Fewer triangles over the same points, part by part, for shadows and outlines while things move."""
    part = mesh["part"][mesh["faces"][:, 0]]
    points = mesh["vertices"].astype(float)
    faces = np.concatenate([lighter(points, mesh["faces"][part == i], size) for i in np.unique(part)])
    draws = [
        [3 * first, 3 * (end - first), maps[path], cutoff]
        for first, end, path, cutoff in batches(dict(mesh, faces=faces), materials)
    ]
    return dict(faces=pack(faces, "<u4"), draws=draws)


def write_viewer(folder, design, mesh, sk, views, films, breath):
    """films: the motions that can be chosen, the main one first. breath: what is shown while none is played."""
    mats = read(folder / "materials.json")
    look = read(folder / "look.json")
    props = []
    rects = []
    skin, tones, inks = [], [], []
    finished = look.get("finish")
    gloss = glosses(mesh["materials"], mats, finished)
    glossy, places = gloss_sheet(gloss, folder, mats)
    lit = look["lit"]
    outline = look["toon"]["outline"]
    from PIL import Image

    with Image.open(folder / "paint.png") as im:
        w, h = im.size
    rows = zip(mesh["part_names"], mesh["materials"], look["shadow_masks"], gloss, strict=True)
    for name, material, mask, shine in rows:
        info = mats[material]
        group = GROUPS.index(info["group"])
        kind = KINDS.index(info["kind"])
        props.append([group, kind, mask, outline["widths"].get(name, 0) * 0.001])
        inks.append([*outline["colors"].get(name, [0, 0, 0]), outline.get("sinks", {}).get(name, 0) * 0.001])
        entry = lit.get("painted", {}).get(material, {})
        tones.append(
            [*entry.get("band", [0.30, 0.42]), int("shadow_only" in entry), int(material in lit.get("unlit", {}))]
        )
        options = lit.get("skin", {}).get(material, {})
        skin.append([options.get(k, 1) for k in SKIN])
        x, y, r, b = info["rect"]
        if shine:
            rects.append(places[shine[0]])
        elif "image" in info:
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
        films=[played(sk, film) for film in films],
        breath=played(sk, breath),
        hips=sk.rest[0].tolist(),
        ink=look["ink"],
        lights=look["lights"],
        brow=look["brow"],
        views=views,
        maps=[encoded((folder / path).read_bytes()) for path in maps],
        draws=draws,
    )
    if "chiaroscuro_rim" in look:
        data["chiaroscuro_rim"] = look["chiaroscuro_rim"]
    if finished is not None:
        low, high = mesh["vertices"][:, 2].min(), mesh["vertices"][:, 2].max()
        margin = design.data.get("atlas", {}).get("margin", 4)
        data["finish"] = dict(
            finished,
            levels=[int(np.log2(margin)) if path == "paint.png" else 1000 for path in maps],
            middle=[[i, *sk.rest[i].tolist()] for i in (sk.index("Hips"), head)],
        )
        data["sheen"] = pack([[{"screen": 1, "multiply": 2}[g[1]], g[2], 0, 0] if g else [0] * 4 for g in gloss])
        if glossy is not None:
            data["gloss"] = picture(glossy)
        if finished["coarse_from"] is not None and len(mesh["faces"]) > finished["coarse_from"]:
            data["coarse"] = light_mesh(mesh, mats, maps, float(high - low) / 1.6)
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
    sway = (ROOT / "sway.js").read_text("utf-8")
    template = template.replace("__CHAINS__", f"(() => {{\n{sway}\nreturn {{carried, solved, between}};\n}})()")
    finish = (ROOT / "finish.js").read_text("utf-8")
    names = "around, boxes, reach, seen, lightBox, nudge, line"
    template = template.replace("__FINISH__", f"(() => {{\n{finish}\nreturn {{{names}}};\n}})()")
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
