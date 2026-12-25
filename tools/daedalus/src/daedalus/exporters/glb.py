"""Deterministic glTF 2.0 binary writer with a shared skin, packed atlas and optional VRM 1.0 extension."""

import json
import struct
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..contract import canonical, read
from ..geometry.mesh import check_moves
from ..rig.skeleton import BODY, DIGITS, LIMBS, SIDES
from ..rig.skinning import LEVELS

# Orpheus (+Z up, -Y forward) -> glTF (+Y up, +Z forward).
BASIS = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])


def human_bones(sk):
    keys: dict[str, str] = {name: name[:1].lower() + name[1:] for name in BODY}
    for side in SIDES:
        prefix = "left" if side == "L" else "right"
        for name, target in zip(
            LIMBS, ("Shoulder", "UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot", "Toes"), strict=True
        ):
            keys[name + "." + side] = prefix + target
        for digit in DIGITS:
            parts = (
                ("Metacarpal", "Proximal", "Distal") if digit == "Thumb" else ("Proximal", "Intermediate", "Distal")
            )
            for i, target in enumerate(parts, 1):
                keys[f"{digit}{i}.{side}"] = prefix + digit + target
    return {key: {"node": sk.index(name)} for name, key in keys.items()}


def padded(b, fill=b"\x00"):
    return b + fill * ((-len(b)) % 4)


class Document:
    def __init__(self):
        self.binary = bytearray()
        self.doc: dict = dict(
            asset={"version": "2.0", "generator": "orpheus-daedalus"},
            scene=0,
            scenes=[dict(nodes=[0])],
            nodes=[],
            meshes=[],
            accessors=[],
            bufferViews=[],
            materials=[],
        )

    def view(self, raw, target=None):
        views = self.doc["bufferViews"]
        record = dict(buffer=0, byteOffset=len(self.binary), byteLength=len(raw))
        if target is not None:
            record["target"] = target
        views.append(record)
        self.binary.extend(padded(raw))
        return len(views) - 1

    def accessor(self, array, kind, component=5126, target=None, limits=False):
        data = np.asarray(array, dtype={5126: "<f4", 5125: "<u4", 5123: "<u2"}[component])
        if not np.isfinite(data).all() or not len(data):
            raise ValueError("invalid glTF accessor")
        info = dict(
            bufferView=self.view(data.tobytes(), target), count=len(data), type=kind, componentType=component
        )
        if limits:
            info.update(
                min=data.reshape(len(data), -1).min(0).tolist(), max=data.reshape(len(data), -1).max(0).tolist()
            )
        items = self.doc["accessors"]
        items.append(info)
        return len(items) - 1

    def move(self, count, rows, by):
        """Vectors for `count` vertices of which only `rows` are not zero."""
        limits = np.vstack([by, np.zeros((1, 3))]) if len(rows) < count else by
        info = dict(count=count, type="VEC3", componentType=5126)
        info.update(min=limits.min(0).astype("<f4").tolist(), max=limits.max(0).astype("<f4").tolist())
        info["sparse"] = dict(
            count=len(rows),
            indices=dict(bufferView=self.view(rows.astype("<u4").tobytes()), componentType=5125),
            values=dict(bufferView=self.view(by.astype("<f4").tobytes())),
        )
        items = self.doc["accessors"]
        items.append(info)
        return len(items) - 1

    def dumps(self):
        self.doc["buffers"] = [{"byteLength": len(self.binary)}]
        meta = padded(canonical(self.doc).encode("utf-8"), b" ")
        return (
            struct.pack("<4sIIII", b"glTF", 2, 28 + len(meta) + len(self.binary), len(meta), 0x4E4F534A)
            + meta
            + struct.pack("<II", len(self.binary), 0x004E4942)
            + self.binary
        )


def add_animation(doc, sk, matrices, fps):
    """Global affine skinning maps to local TRS channels. No animation is stored in a VRM."""
    anim: dict = dict(name="motion", channels=[], samplers=[])
    times = np.arange(len(matrices)) * fps[1] / fps[0]
    clock = doc.accessor(times, "SCALAR", limits=True)
    world = matrices[:, :, :3, :3]
    points = np.einsum("tnij,nj->tni", world, sk.rest) + matrices[:, :, :3, 3]
    for i, parent in enumerate(sk.parent):
        local = world[:, i]
        shift = points[:, i]
        if parent >= 0:
            inverse = world[:, parent].swapaxes(-1, -2)
            shift = np.einsum("tij,tj->ti", inverse, shift - points[:, parent])
            local = inverse @ local
        quaternion = Rotation.from_matrix(BASIS @ local @ BASIS.T).as_quat()
        flip = (quaternion[:-1] * quaternion[1:]).sum(1) < 0
        quaternion[1:] *= np.where(np.cumsum(flip) % 2, -1.0, 1.0)[:, None]
        for key, values, kind in (("translation", shift @ BASIS.T, "VEC3"), ("rotation", quaternion, "VEC4")):
            anim["channels"].append(dict(sampler=len(anim["samplers"]), target=dict(node=i, path=key)))
            anim["samplers"].append(dict(input=clock, output=doc.accessor(values, kind), interpolation="LINEAR"))
    doc.doc["animations"] = [anim]


def expressions(table, targets):
    """The faces of `craft.moods.Cast` as VRM expressions. targets is {"channel.shape": [(node, target), ...]}.

    VRM adds weights and cannot let a blink take the place of a moved eye. So a face with its own eyes holds the blink
    back, and one with its own mouth the vowels. The iris, tears and marks on the skin have no place in a GLB.
    """

    def binds(*names):
        return [dict(node=n, index=i, weight=1.0) for name in names for n, i in targets.get(name, [])]

    preset, custom = {}, {}
    for name in table["order"]:
        f = table["faces"][name]
        eyes = ["eye" + s + "." + shape for s, shape in zip("LR", f["eyes"], strict=True) if shape != "rest"]
        brows = ["brow" + s + "." + shape for s, shape in zip("LR", f["brows"], strict=True) if shape != "rest"]
        mouth = [] if f["mouth"] == "rest" else ["mouth." + f["mouth"]]
        if rows := binds(*eyes, *brows, *mouth):
            blink, vowels = ("blend" if part else "none" for part in (eyes, mouth))
            entry = dict(morphTargetBinds=rows, isBinary=False, overrideBlink=blink, overrideMouth=vowels)
            (preset if f["vrm"] else custom)[f["vrm"] or name] = entry
    for vowel, key in (("a", "aa"), ("i", "ih"), ("u", "ou"), ("e", "ee"), ("o", "oh")):
        if vowel in table["vowels"]:
            preset[key] = dict(morphTargetBinds=binds("mouth." + table["vowels"][vowel]), isBinary=False)
    if table["blink"]:
        for key, names in (
            ("blink", ("eyeL.blink", "eyeR.blink")),
            ("blinkLeft", ("eyeL.blink",)),
            ("blinkRight", ("eyeR.blink",)),
        ):
            preset[key] = dict(morphTargetBinds=binds(*names), isBinary=False)
    return {k: v for k, v in (("preset", preset), ("custom", custom)) if v}


def export(folder, mesh, sk, meta=None, motion=None, fps=(30, 1)):
    doc = Document()
    g = doc.doc
    rest = sk.rest @ BASIS.T
    for i, (name, parent) in enumerate(zip(sk.names, sk.parent, strict=True)):
        p = rest[i] - rest[parent] if parent >= 0 else rest[i]
        node = dict(name=name, translation=p.tolist())
        children = np.flatnonzero(sk.parent == i).tolist()
        if children:
            node["children"] = children
        g["nodes"].append(node)
    inverse = np.broadcast_to(np.eye(4), (len(rest), 4, 4)).copy()
    inverse[:, :3, 3] = -rest
    g["skins"] = [
        dict(
            name="humanoid",
            skeleton=0,
            joints=list(range(len(rest))),
            inverseBindMatrices=doc.accessor(inverse.transpose(0, 2, 1), "MAT4"),
        )
    ]
    g["images"], g["textures"] = [], []
    g["samplers"] = [dict(magFilter=9729, minFilter=9729, wrapS=33071, wrapT=33071)]
    mats = sorted(set(mesh["materials"].tolist()))
    entries = read(folder / "materials.json")
    images = {}
    for name in mats:
        entry = entries[name]
        image = entry.get("image", "paint.png")
        if image not in images:
            idx = len(images)
            images[image] = idx
            path = folder / image
            g["images"].append(dict(name=path.stem, bufferView=doc.view(path.read_bytes()), mimeType="image/png"))
            g["textures"].append(dict(sampler=0, source=idx))
        g["materials"].append(
            dict(
                name=name,
                doubleSided=True,
                pbrMetallicRoughness=dict(
                    baseColorTexture=dict(index=images[image]), metallicFactor=0, roughnessFactor=1
                ),
            )
        )
        if "alpha_cutoff" in entry:
            g["materials"][-1].update(alphaMode="MASK", alphaCutoff=entry["alpha_cutoff"])
    faces = mesh["faces"]
    shapes, targets = check_moves(mesh), {}
    for i, name in enumerate(mesh["part_names"].tolist()):
        ids = np.flatnonzero(mesh["part"] == i)
        indices = faces[mesh["part"][faces[:, 0]] == i].ravel() - ids[0]
        if indices.min() < 0 or indices.max() >= len(ids):
            raise ValueError("mesh must consist of contiguous disjoint parts")
        uv = mesh["uv"][ids].copy()
        uv[:, 1] = 1 - uv[:, 1]
        shares = mesh["weights"][ids] / LEVELS
        joints = np.where(shares > 0, mesh["joints"][ids], 0)
        attrs = dict(
            POSITION=doc.accessor(mesh["vertices"][ids] @ BASIS.T, "VEC3", target=34962, limits=True),
            NORMAL=doc.accessor(mesh["normals"][ids] @ BASIS.T, "VEC3", target=34962),
            TEXCOORD_0=doc.accessor(uv, "VEC2", target=34962),
            JOINTS_0=doc.accessor(joints, "VEC4", 5123, 34962),
            WEIGHTS_0=doc.accessor(shares, "VEC4", target=34962),
            COLOR_0=doc.accessor(np.repeat(mesh["ao"][ids, None], 3, axis=1), "VEC3", target=34962),
            _LINE_WIDTH=doc.accessor(mesh["line_width"][ids], "SCALAR", target=34962),
        )
        prim: dict[str, Any] = dict(
            attributes=attrs,
            indices=doc.accessor(indices, "SCALAR", 5125, 34963),
            material=mats.index(mesh["materials"][i]),
        )
        g["meshes"].append(dict(name=name, primitives=[prim]))
        labels = []
        for shape, (rows, by) in shapes.items():
            own = (rows >= ids[0]) & (rows <= ids[-1])
            if own.any():
                target = dict(POSITION=doc.move(len(ids), rows[own] - ids[0], by[own] @ BASIS.T))
                prim.setdefault("targets", []).append(target)
                targets.setdefault(shape, []).append((len(g["nodes"]), len(labels)))
                labels.append(shape)
        if labels:
            g["meshes"][-1].update(weights=[0.0] * len(labels), extras=dict(targetNames=labels))
        g["scenes"][0]["nodes"].append(len(g["nodes"]))
        g["nodes"].append(dict(name=name, mesh=i, skin=0))
    if meta is not None:
        if (
            not isinstance(meta, dict)
            or not isinstance(meta.get("name"), str)
            or not meta.get("name")
            or not isinstance(meta.get("authors"), list)
            or not meta["authors"]
            or not all(isinstance(x, str) and x for x in meta["authors"])
            or not isinstance(meta.get("licenseUrl"), str)
            or not meta.get("licenseUrl")
        ):
            raise ValueError("VRM export requires name, authors and licenseUrl in vrm")
        # Write the avatar before adding any animation buffers. Removing only
        # the animation channels would still embed the source motion in VRM.
        g["extensionsUsed"] = ["VRMC_vrm"]
        g["extensions"] = dict(
            VRMC_vrm=dict(specVersion="1.0", meta=meta, humanoid=dict(humanBones=human_bones(sk)))
        )
        if shapes:
            g["extensions"]["VRMC_vrm"]["expressions"] = expressions(read(folder / "faces.json"), targets)
        (folder / "model.vrm").write_bytes(doc.dumps())
        del g["extensionsUsed"], g["extensions"]
    if motion is not None:
        add_animation(doc, sk, motion, fps)
    (folder / "model.glb").write_bytes(doc.dumps())


def inspect(path):
    raw = path.read_bytes()
    if len(raw) < 28:
        raise ValueError("truncated GLB")
    magic, version, size, n, kind = struct.unpack_from("<4sIIII", raw)
    if (magic, version, size, kind) != (b"glTF", 2, len(raw), 0x4E4F534A) or n > size - 28:
        raise ValueError("invalid GLB header")
    g = json.loads(raw[20 : 20 + n])
    length, code = struct.unpack_from("<II", raw, 20 + n)
    if length != size - 28 - n or code != 0x004E4942 or length != g["buffers"][0]["byteLength"]:
        raise ValueError("invalid GLB buffer")
    for view in g["bufferViews"]:
        if not 0 <= view["byteOffset"] <= length - view["byteLength"]:
            raise ValueError("invalid GLB view")
    return g
