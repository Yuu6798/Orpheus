"""A figure as this renderer needs it, read from a Daedalus take or put together by hand."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

from ..cloth import MeshOffsets, bracket, samples
from ..contract import load_npz, relative
from ..deform import load_poses
from ..skin import LEVELS, validate_skin
from .kernels import BUNDLE, order
from .paint import (
    BAND,
    CAP,
    CUBIC,
    FLESH,
    GLOSS,
    GROUP,
    HOW,
    INK,
    KIND,
    LIT,
    MATCAP,
    ONLY,
    PAINTED,
    PICTURE,
    SHINE,
    SKIN,
    TINT,
)
from .pictures import Album

GROUPS = ("face", "hair", "body", "legs")
KINDS = dict(painted=PAINTED, skin=SKIN, matcap=MATCAP, over=PAINTED)
COARSE = 0.0045  # metres on a body of 1.6 m: the grain of the figure that lights and mirrors look at


def joint_pose(bones, pivots, at, shot=None):
    """Interpolate rigid skin transforms about their rest joints, in world space."""
    i, j, u = bracket(bones, at, shot)
    if i == j or u == 0:
        return bones[i].copy()
    a, b = bones[i].astype(float), bones[j].astype(float)
    r, s = a[:, :, :3], b[:, :, :3]
    step = Rotation.from_matrix(r.transpose(0, 2, 1) @ s).as_rotvec()
    turn = r @ Rotation.from_rotvec(u * step).as_matrix()
    start = np.einsum("nij,nj->ni", r, pivots) + a[:, :, 3]
    end = np.einsum("nij,nj->ni", s, pivots) + b[:, :, 3]
    shift = start + u * (end - start) - np.einsum("nij,nj->ni", turn, pivots)
    return np.concatenate([turn, shift[:, :, None]], axis=2).astype(bones.dtype)


def _joints(skeleton, bones, rigid):
    rest = np.asarray(skeleton.get("rest", []))
    if rest.shape != (bones.shape[1], 3) or rest.dtype.kind not in "fiu" or not np.isfinite(rest).all():
        raise ValueError("expected finite skeleton.rest [bones, 3] in metres")
    if rigid:
        for pose in bones:
            rot = pose[:, :3, :3]
            if (
                not np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), rtol=0, atol=1e-5)
                or (np.linalg.det(rot) <= 0).any()
            ):
                raise ValueError("film.joint_pivots requires rigid poses without scale, reflection or shear")
    return rest.astype(float)


@dataclass
class Figure:
    rest: np.ndarray
    normal: np.ndarray
    tangent: np.ndarray
    uv: np.ndarray  # v downwards
    ao: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    slope: np.ndarray
    extra_at: np.ndarray
    extra: np.ndarray
    faces: np.ndarray
    part: np.ndarray  # of each point
    names: list
    whole: np.ndarray  # per part, see paint
    other: np.ndarray
    line: np.ndarray  # width of the line at each point, metres
    sink: np.ndarray  # how far its line goes back from the eye, metres
    closed: np.ndarray  # per part: its back is never seen
    lined: np.ndarray  # per part: it has a line
    casts: np.ndarray  # per part: bits of the lights in which it throws a shadow
    over: np.ndarray  # per part: how strongly it shows through what lies over it, 0 for ordinary parts
    pull: np.ndarray  # per part: how far such parts are pulled towards the eye, metres
    album: Album
    lights: np.ndarray  # four directions as they are when the camera looks from the front
    bones: np.ndarray  # frame x bone x 3 x 4
    fps: float
    moves: dict = field(default_factory=dict)  # name: (points, metres)
    coarse: np.ndarray | None = None
    face_bone: int | None = None
    cloth: MeshOffsets | None = None
    pivots: np.ndarray | None = None
    bone_names: tuple = ()
    joint_pivots: bool = False

    def __post_init__(self):
        for key in ("rest", "normal", "tangent", "uv", "ao", "weights", "slope", "extra", "line", "sink"):
            setattr(self, key, np.ascontiguousarray(getattr(self, key), np.float32))
        self.faces = np.ascontiguousarray(self.faces[order(self.rest, self.faces, self.part)], np.int32)
        self.joints = np.ascontiguousarray(self.joints, np.uint16)
        self.extra_at = np.ascontiguousarray(self.extra_at, np.int32)
        self.whole = np.ascontiguousarray(self.whole, np.int64)
        self.other = np.ascontiguousarray(self.other, np.float32)
        self.face_part = self.part[self.faces[:, 0]].astype(np.int32)
        self.high = float(np.ptp(self.rest[:, 2]))
        self.body = self.high / 1.6
        solid = self.over == 0
        self.side = np.where(solid, np.where(self.closed, 1, 0), 3).astype(np.uint8)[self.face_part]
        self.hull = np.where(solid & self.lined, 2, 3).astype(np.uint8)[self.face_part]
        self.top = np.where(solid, 3, 0).astype(np.uint8)[self.face_part]
        self.rise = -np.asarray(self.pull, np.float32)[self.part]
        lit = self.whole[:, LIT].astype(bool)
        self.group = np.where(lit, self.whole[:, GROUP], -1).astype(np.int8)[self.part]
        self.soft = (self.whole[:, KIND] == SKIN).astype(np.uint8)[self.part]
        if self.coarse is None:
            self.coarse = simpler(self.rest, self.faces[solid[self.face_part]], self.part, COARSE * self.body)
        self.coarse = np.ascontiguousarray(self.coarse, np.int32)
        self.coarse_part = self.part[self.coarse[:, 0]].astype(np.int32)
        self.coarse_side = np.where(self.closed, 1, 0).astype(np.uint8)[self.coarse_part]
        # Per bundle of faces whether any has a line, how wide that is at most, and how far it goes back at most
        at, lined = np.arange(0, len(self.faces), BUNDLE), self.hull != 3
        self.outlined = np.logical_or.reduceat(lined, at).astype(np.uint8)
        self.swell, self.back = (
            np.maximum.reduceat(np.where(lined, v[self.faces].max(1), 0), at) for v in (self.line, self.sink)
        )
        self.tops = np.nonzero(self.top != 3)[0].astype(np.int32)
        self.few, flat = np.unique(self.coarse, return_inverse=True)
        self.small = flat.reshape(-1, 3).astype(np.int32)
        self.near, self.share = neighbours(self.rest, self.normal, self.part, self.few)

    def pose(self, at, shot=None):
        """Frame zero is the first. Extrapolate up to half a frame within a shot, never across a cut."""
        if self.joint_pivots:
            return joint_pose(self.bones, self.pivots, at, shot)
        return samples(self.bones, at, shot)

    def shape(self, weights):
        """The figure at rest with some of its moves, for example of a face."""
        points = self.rest
        for name, k in weights.items():
            if k:
                at, by = self.moves[name]
                if points is self.rest:
                    points = self.rest.copy()
                points[at] += np.float32(k) * by
        return points


def simpler(points, faces, part, grain):
    """Points of one part in one small cube become one of them. For shadows and mirrors, never for the picture."""
    if len(faces) < 60_000:
        return faces
    cell = np.floor(points / grain).astype(np.int64)
    cell -= cell.min(0)
    n = cell.max(0) + 1
    key = ((part.astype(np.int64) * n[0] + cell[:, 0]) * n[1] + cell[:, 1]) * n[2] + cell[:, 2]
    _, first, place = np.unique(key, return_index=True, return_inverse=True)
    f = first[place][faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    _, keep = np.unique(np.sort(f, 1), axis=0, return_index=True)
    return f[np.sort(keep)].astype(np.int32)


def neighbours(points, normals, part, few):
    """For every point three of the few points of its own part, and their shares."""
    near = np.zeros((len(points), 3), np.int32)
    share = np.zeros((len(points), 3), np.float32)
    share[:, 0] = 1
    looks = 0.01  # a point on the other side of a thin sheet is as far as one centimetre more
    room = np.concatenate([points, normals * looks], 1)
    owner = part[few]
    for q in np.unique(part):
        mine, rows = np.nonzero(part == q)[0], np.nonzero(owner == q)[0]
        if not len(rows):
            rows = np.arange(len(few))
        k = min(3, len(rows))
        d, i = KDTree(room[few[rows]]).query(room[mine], k=k)
        d, i = d.reshape(len(mine), k), i.reshape(len(mine), k)
        w = 1 / (d + 1e-5)
        near[mine[:, None], np.arange(k)] = rows[i]
        share[mine[:, None], np.arange(k)] = w / w.sum(1, keepdims=True)
    return near, share


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _crop(image, rect):
    x, y, r, b = (int(v) for v in rect)
    return image[y:b, x:r]


def take(folder, poses="poses.npz", *, cloth=None, joint_pivots=False, capsules=False):
    """A Daedalus take: model.npz, materials.json, look.json, its pictures and its bones."""
    folder = Path(folder)
    m = load_npz(folder / "model.npz")
    validate_skin(m, len(m["vertices"]), source=True)
    mats, look, skeleton = (read(folder / f) for f in ("materials.json", "look.json", "skeleton.json"))
    finish = look.get("finish") or {}
    images, index = [], {}

    def picture(path, rect=None):
        key = (path, tuple(rect) if rect else None)
        if key not in index:
            with Image.open(folder / path) as im:
                if im.has_transparency_data and np.asarray(im.convert("RGBA"))[..., 3].min() < 255:
                    raise ValueError(f"{path}: pictures with holes are not drawn yet")
                image = np.asarray(im.convert("RGB"))
            index[key] = len(images)
            images.append(_crop(image, rect) if rect else image)
        return index[key]

    names, outline, lit = m["part_names"].tolist(), look["toon"]["outline"], look["lit"]
    n = len(names)
    whole, other = np.zeros((n, 7), np.int64), np.zeros((n, 15), np.float32)
    width, sink, over, lined = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool)
    for q, (name, material) in enumerate(zip(names, m["materials"].tolist(), strict=True)):
        info = mats[material]
        kind = info["kind"]
        whole[q, KIND], whole[q, GROUP] = KINDS[kind], GROUPS.index(info["group"])
        path = info.get("image", "paint.png")
        whole[q, PICTURE] = picture(path, info["rect"] if kind == "matcap" else None)
        whole[q, CUBIC] = bool(finish.get("smooth"))
        whole[q, LIT] = kind in ("painted", "skin") and material not in lit.get("unlit", {})
        given = lit.get("painted", {}).get(material, {})
        other[q, TINT : TINT + 3] = info.get("shade", [0.68, 0.68, 0.79])
        other[q, BAND : BAND + 2] = given.get("band", [0.30, 0.42])
        other[q, ONLY] = "shadow_only" in given
        flesh = lit.get("skin", {}).get(material, {})
        other[q, FLESH : FLESH + 4] = [flesh.get(k, 1) for k in ("depth", "red", "sheen", "edge")]
        other[q, CAP] = 0.5
        other[q, INK : INK + 3] = outline["colors"].get(name, [0, 0, 0])
        width[q] = outline["widths"].get(name, 0) * 0.001
        sink[q] = outline.get("sinks", {}).get(name, 0) * 0.001
        lined[q] = width[q] > 0
        over[q] = look["brow"]["alpha"] if kind == "over" else 0
        if gloss := info.get("gloss"):
            row = mats[gloss["material"]]
            whole[q, GLOSS] = picture(row.get("image", "paint.png"), row["rect"])
            whole[q, HOW] = {"screen": 1, "multiply": 2}[gloss.get("how", "screen")]
            other[q, SHINE] = gloss.get("amount", 1)
    album = Album(images)
    for (path, rect), k in index.items():  # colours in one sheet must not run into each other
        if path == "paint.png" and rect is None:
            album.places[k, 3:] = album.places[k, 2]
    part = m["part"].astype(np.int32)
    names_to_check = skeleton["names"] if joint_pivots or capsules else None
    poses_path = poses if isinstance(poses, Path) else folder / poses
    bones, fps = load_poses(poses_path, expected_names=names_to_check)
    count = bones.shape[1]
    if count != len(skeleton["names"]) or max(m["joints"].max(), m["gradient_extra"][:, 0].max(initial=0)) >= count:
        raise ValueError(f"{poses}: not the bones of this model")
    moves = {}
    if "move_names" in m:
        for i, name in enumerate(m["move_names"].tolist()):
            a, b = m["move_index"][i : i + 2]
            moves[name] = m["move_vertex"][a:b], m["move_offset"][a:b].astype(np.float32)
    bone = skeleton["names"].index("Head") if "Head" in skeleton["names"] else None
    result = Figure(
        rest=m["vertices"],
        normal=m["normals"],
        tangent=m["tangent"],
        uv=np.stack([m["uv"][:, 0], 1 - m["uv"][:, 1]], 1),
        ao=m["ao"],
        joints=m["joints"],
        weights=m["weights"] / LEVELS,
        slope=np.concatenate([m["aU"], m["aV"]], 1),
        extra_at=m["gradient_range"],
        extra=m["gradient_extra"].reshape(-1, 3),
        faces=m["faces"],
        part=part,
        names=names,
        whole=whole,
        other=other,
        line=m["line_width"] * width[part],
        sink=sink[part],
        closed=np.zeros(n, bool),
        lined=lined,
        casts=np.array(look["shadow_masks"], np.int64),
        over=over,
        pull=np.where(over > 0, look["brow"]["distance_m"], 0),
        album=album,
        lights=np.array(look["lights"], float),
        bones=bones[:, :, :3].astype(np.float32),
        fps=fps,
        moves=moves,
        face_bone=bone,
        pivots=_joints(skeleton, bones, joint_pivots) if names_to_check is not None else None,
        bone_names=tuple(skeleton["names"]),
        joint_pivots=joint_pivots,
    )
    if cloth is not None:
        cloth_path = cloth if isinstance(cloth, Path) else folder / relative(cloth)
        table = load_npz(cloth_path)
        result.cloth = MeshOffsets(table, len(result.rest), result.faces, len(bones))
    return result
