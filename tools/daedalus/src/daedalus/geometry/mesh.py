"""Single-index triangles with explicit UV seams and per-vertex line width."""

from collections.abc import Callable
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np

from ..crew import away, together


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def area_vectors(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def normals(vertices, faces, seam=None):
    n = np.zeros_like(vertices, dtype=float)
    fn = area_vectors(vertices, faces)
    for corner in faces.T:
        np.add.at(n, corner, fn)
    if seam is not None:
        merged = np.zeros_like(n)
        np.add.at(merged, seam, n)
        n = merged[seam]
    out = unit(n)
    flat = np.linalg.norm(out, axis=1) < 0.5
    if flat.any():  # both sides of a surface that is folded flat cancel out, as within a closed mouth: take one
        one = np.zeros_like(out)
        for corner in faces.T:
            one[corner if seam is None else seam[corner]] = unit(fn)
        out[flat] = (one if seam is None else one[seam])[flat]
    return out


def check_seam(vertices, seam):
    if (
        seam.shape != (len(vertices),)
        or seam.dtype.kind not in "iu"
        or seam.min() < 0
        or seam.max() >= len(vertices)
        or not np.array_equal(seam[seam], seam)
        or not np.allclose(vertices[seam], vertices, rtol=0, atol=1e-12)
    ):
        raise ValueError("UV seams must refer to a common vertex at the same position")


def grid(height, width):
    """Two triangles per cell, parameter order (down, right)."""
    a = np.arange(height * width).reshape(height, width)[:-1, :-1].ravel()
    b, c, d = a + width, a + width + 1, a + 1
    return np.vstack((np.column_stack((a, b, c)), np.column_stack((a, c, d))))


def check_surface(v, f, uv, line):
    if v.ndim != 2 or v.shape[1] != 3 or uv.shape != (len(v), 2) or line.shape != (len(v),):
        raise ValueError("incorrect vertex attributes")
    if f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= len(v):
        raise ValueError("invalid triangle indices")
    if not all(np.isfinite(a).all() for a in (v, uv, line)):
        raise ValueError("nonfinite surface")
    if (uv < 0).any() or (uv > 1).any() or (line < 0).any() or (line > 1).any():
        raise ValueError("UV or line width outside [0,1]")
    if (np.linalg.norm(area_vectors(v, f), axis=1) < 1e-15).any():
        raise ValueError("degenerate triangle")


@dataclass
class PartMesh:
    part_id: str
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray
    line_width: np.ndarray | float = 1.0
    sdf_ref: Callable | None = None
    ao: np.ndarray | float = 1.0
    seam: np.ndarray | None = None
    material: str = ""
    shares: dict | None = None  # {bone: share of every vertex}, instead of an entry in rig.bindings
    moves: dict | None = None  # {"channel.shape": metres that every vertex moves in an expression}
    owner: str | None = None  # the part that a rim or a lock was made with. It follows the binding of that part

    def __post_init__(self):
        if not isinstance(self.part_id, str) or not self.part_id or any(c.isspace() for c in self.part_id):
            raise ValueError("expected a nonempty part name without whitespace")
        self.vertices = np.asarray(self.vertices, float)
        self.faces = np.asarray(self.faces)
        self.uv = np.asarray(self.uv, float)
        self.line_width, self.ao = [
            np.broadcast_to(np.asarray(a, float), (len(self.vertices),)).copy() for a in (self.line_width, self.ao)
        ]
        if not np.isfinite(self.ao).all() or self.ao.min() < 0 or self.ao.max() > 1:
            raise ValueError("invalid ambient occlusion")
        check_surface(self.vertices, self.faces, self.uv, self.line_width)
        if self.seam is not None:
            self.seam = np.asarray(self.seam)
            check_seam(self.vertices, self.seam)
        self.moves = {name: np.asarray(move, float) for name, move in (self.moves or {}).items()}
        for name, move in self.moves.items():
            if not isinstance(name, str) or not name or any(c.isspace() for c in name):
                raise ValueError("expected a nonempty name of a move without whitespace")
            if move.shape != self.vertices.shape or not np.isfinite(move).all():
                raise ValueError(f"{self.part_id}: move {name} needs one finite vector for every vertex")
            if self.seam is not None and not np.array_equal(move, move[self.seam]):
                raise ValueError(f"{self.part_id}: move {name} tears a UV seam")

    @property
    def normals(self):
        return normals(self.vertices, self.faces, self.seam)


def from_kit(path: Path, part_id, source, cache=None, *, keep_uv=False):
    """Read one part of an NPZ with vertices, uv, faces and part_<name> face numbers. Its texture is not read.

    The addresses of the part are stretched to 0..1. keep_uv leaves them as they are, for a picture that all parts of
    the file share.
    """
    if cache is None:
        cache = {}
    if path not in cache:
        with np.load(path, allow_pickle=False) as data:
            cache[path] = {
                k: data[k] for k in data.files if k in ("vertices", "uv", "faces", "line") or k.startswith("part_")
            }
    model = cache[path]
    faces = model["faces"][model["part_" + source]]
    keep, index = np.unique(faces.ravel(), return_inverse=True)
    uv = model["uv"][keep]
    if not keep_uv:
        uv = (uv - uv.min(0)) / np.maximum(np.ptp(uv, axis=0), 1e-12)
    return PartMesh(
        part_id,
        model["vertices"][keep],
        index.reshape(-1, 3),
        uv,
        model["line"][keep] if "line" in model else 1.0,
    )


def gather(parts, offsets):
    """The moves of all parts as one sparse table. Rows index[i]:index[i+1] of vertex and offset belong to name i."""
    names = list(dict.fromkeys(name for p in parts for name in p.moves))
    if not names:
        return {}
    vertex, offset, index = [np.zeros(0, int)], [np.zeros((0, 3))], [0]
    for name in names:
        for p, start in zip(parts, offsets, strict=True):
            if name in p.moves:
                rows = np.flatnonzero(p.moves[name].any(axis=1))
                vertex.append(rows + start)
                offset.append(p.moves[name][rows])
        index.append(sum(map(len, vertex)))
    return dict(
        move_names=np.array(names),
        move_index=np.array(index, np.int32),
        move_vertex=np.concatenate(vertex).astype(np.int32),
        move_offset=np.concatenate(offset),
    )


def check_moves(mesh):
    """Raise unless the table of `gather` fits the mesh. Returns {name: (vertices, offsets)}."""
    if "move_names" not in mesh:
        return {}
    names, index, vertex, offset = (mesh["move_" + k] for k in ("names", "index", "vertex", "offset"))
    if (
        index.shape != (len(names) + 1,)
        or index[0] != 0
        or index[-1] != len(vertex)
        or (np.diff(index) < 0).any()
        or offset.shape != (len(vertex), 3)
        or not np.isfinite(offset).all()
        or len(set(names.tolist())) != len(names)
    ):
        raise ValueError("invalid table of moves")
    result = {}
    for name, a, b in zip(names.tolist(), index[:-1], index[1:], strict=True):
        rows, by = vertex[a:b], offset[a:b]
        full = np.zeros_like(mesh["vertices"])
        if len(rows):
            if rows[0] < 0 or rows[-1] >= len(full) or (np.diff(rows) <= 0).any():
                raise ValueError(f"invalid vertices in move {name}")
            full[rows] = by
        if not np.array_equal(full, full[mesh["seam"]]):
            raise ValueError(f"move {name} tears a UV seam")
        result[name] = rows, by
    return result


def combine(parts, atlas):
    names = [p.part_id for p in parts]
    if not names or len(set(names)) != len(names):
        raise ValueError("provide at least one part and unique part names")
    offsets = np.cumsum([0, *(len(p.vertices) for p in parts[:-1])])
    seams = [
        (p.seam if p.seam is not None else np.arange(len(p.vertices))) + start
        for p, start in zip(parts, offsets, strict=True)
    ]
    return dict(
        vertices=np.vstack([p.vertices for p in parts]),
        seam=np.concatenate(seams).astype(np.int32),
        faces=np.vstack([p.faces + start for p, start in zip(parts, offsets, strict=True)]).astype(np.int32),
        normals=np.vstack([p.normals for p in parts]),
        uv=np.vstack([atlas.map(p.material, p.uv) for p in parts]),
        line_width=np.concatenate([p.line_width for p in parts]),
        ao=np.concatenate([p.ao for p in parts]),
        part_names=np.array(names),
        materials=np.array([p.material for p in parts]),
        part=np.repeat(np.arange(len(parts), dtype=np.int32), [len(p.vertices) for p in parts]),
        **gather(parts, offsets),
    )


def save_obj(path, mesh):
    """Single atlas, UV origin at bottom left. OBJ groups follow contiguous parts."""
    jobs = [
        *((_rows, label, mesh[attr]) for label, attr in (("v", "vertices"), ("vt", "uv"), ("vn", "normals"))),
        (_faces, mesh["faces"], mesh["part"], mesh["part_names"]),
    ]
    large = len(mesh["faces"]) > 100_000  # then each kind of line is written in a process of its own
    path.write_bytes(b"".join(together(lambda job: away(*job) if large else job[0](*job[1:]), jobs)))


def _rows(label, values):
    out = StringIO()
    np.savetxt(out, values, fmt=label + " " + " ".join(["%.17g"] * values.shape[1]))
    return out.getvalue().encode()


def _faces(faces, part, names):
    out, last = StringIO(), -1
    for face, own in zip((faces + 1).tolist(), part[faces[:, 0]].tolist(), strict=True):
        if own != last:
            out.write(f"g {names[own]}\n")
            last = own
        out.write("f " + " ".join(f"{i}/{i}/{i}" for i in face) + "\n")
    return out.getvalue().encode()
