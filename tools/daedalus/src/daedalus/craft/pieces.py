"""Quads with a picture address at every corner, and the one conversion to Daedalus parts.

Craft code keeps quads and per-corner UVs because a tile may start or end on any edge of a surface.
"""

from dataclasses import dataclass, field

import numpy as np

from ..coords import Coords
from ..geometry.mesh import PartMesh, area_vectors
from .curves import unit


def quads(rows, columns, *, ring=False, tube=False, flip=False):
    """Faces of a (rows, columns) grid. Rows run down, columns to the right as seen from outside.

    ring joins the last column to the first, tube the last row to the first.
    """
    iu, iv = np.arange(columns if ring else columns - 1), np.arange(rows if tube else rows - 1)
    v, u = np.meshgrid(iv, iu, indexing="ij")
    a, b = v * columns + u, v * columns + (u + 1) % columns
    c, d = ((v + 1) % rows) * columns + (u + 1) % columns, ((v + 1) % rows) * columns + u
    q = np.stack([a, d, c, b], axis=-1).reshape(-1, 4)
    return q[:, ::-1] if flip else q


def quad_uv(rows, columns, box=(0, 0, 1, 1), *, ring=False):
    """Corner UVs of the same grid. box is left, top, right, bottom of the picture, from its upper left corner."""
    n = columns + 1 if ring else columns
    u, w = np.linspace(box[0], box[2], n), 1.0 - np.linspace(box[1], box[3], rows)
    i, j = (a.ravel() for a in np.meshgrid(np.arange(rows - 1), np.arange(n - 1), indexing="ij"))

    def at(a, b):
        return np.stack([u[b], w[a]], axis=-1)

    return np.stack([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], axis=1)


def upright(p):
    """Sheet rows grow downwards. Turn them over so that cross products point outwards."""
    return np.stack([p[..., 0], p[..., 1], -p[..., 2]], axis=-1)


def square(faces):
    """Always four corners. A triangle repeats its third one."""
    f = np.asarray(faces)
    return np.where(f < 0, f[:, 2:3], f) if f.shape[1] == 4 else np.hstack([f, f[:, 2:3]])


def volume(points, faces):
    """Positive when a closed surface faces outwards."""
    a, b, c, d = upright(np.asarray(points, float))[square(faces)].transpose(1, 0, 2)
    first = np.einsum("ij,ij->i", a, np.cross(b, c)).sum()
    return float((first + np.einsum("ij,ij->i", a, np.cross(c, d)).sum()) / 6)


def grid_normals(p, ring=False):
    """Normals of a (rows, columns, 3) grid, facing the viewer when columns run right and rows down."""
    du = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1) if ring else np.gradient(p, axis=1)
    return upright(unit(np.cross(upright(np.gradient(p, axis=0)), upright(du))))


@dataclass
class Piece:
    """points (n,3), faces (m,4) where -1 closes a triangle, uv (m,4,2) and the line width of every point.

    tags hold anything else that is known per point, such as the lock it belongs to.
    """

    points: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None = None
    line: np.ndarray | float = 1.0
    tags: dict = field(default_factory=dict)

    def __post_init__(self):
        self.points, f = np.asarray(self.points, float), np.asarray(self.faces, np.int64)
        uv = np.full((len(f), f.shape[1], 2), 0.5) if self.uv is None else np.asarray(self.uv, float)
        if f.shape[1] == 3:
            f, uv = np.hstack([f, -np.ones((len(f), 1), np.int64)]), np.concatenate([uv, uv[:, 2:3]], axis=1)
        self.faces, self.uv = f, uv
        self.line = np.broadcast_to(np.asarray(self.line, float), (len(self.points),)).copy()


def join(pieces):
    """One piece from many that share a picture."""
    pieces = list(pieces)
    start = np.cumsum([0, *(len(p.points) for p in pieces)])
    tags = {
        k: np.concatenate([p.tags[k] for p in pieces]) for k in pieces[0].tags if all(k in p.tags for p in pieces)
    }
    return Piece(
        np.vstack([p.points for p in pieces]),
        np.vstack([np.where(p.faces < 0, -1, p.faces + s) for p, s in zip(pieces, start, strict=False)]),
        np.concatenate([p.uv for p in pieces]),
        np.concatenate([p.line for p in pieces]),
        tags,
    )


@dataclass
class Finished(PartMesh):
    """A part that knows which point of its piece is behind every vertex, and that point's tags."""

    point: np.ndarray | None = None
    tags: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Frame:
    """Where the pixels of a drawing sit on the body sheet.

    A head drawn 3.4 times larger than on the body sheet has scale=1/3.4. origin is the (across, back, row)
    of the drawing that lands on `at` of the body sheet.
    """

    coords: Coords
    scale: float = 1.0
    origin: tuple = (0.0, 0.0, 0.0)
    at: tuple = (0.0, 0.0, 0.0)

    def body(self, points):
        """Drawing pixels to body sheet pixels, still (across, back, row)."""
        return (np.asarray(points, float) - self.origin) * self.scale + self.at

    def drawing(self, points):
        return (np.asarray(points, float) - self.at) / self.scale + self.origin

    def metres(self, points):
        q = self.body(points)
        return self.coords.to_xyz(q[..., 0], -q[..., 1], q[..., 2])

    def part(self, piece, part_id, material, *, line=1.0, ao=1.0, shares=None, moves=None):
        """Triangles with one vertex per (point, picture address). Extra copies keep the first as their seam.

        shares is a `weights.Table` for the points of the piece. moves are the points of the same piece in every
        expression, {"mouth.a": points}, see `moods.moves`. Returns a `Finished` part, which still knows the point
        behind every vertex.
        """
        q, uv = piece.faces, np.clip(piece.uv, 0.0, 1.0)
        four = q[:, 3] >= 0
        v = self.metres(piece.points)
        # Cut every quad along its shorter diagonal
        c = v[square(q)]
        flat = np.linalg.norm(c[:, 1] - c[:, 3], axis=1) * (1 + 1e-9) < np.linalg.norm(c[:, 0] - c[:, 2], axis=1)
        first = np.where((flat & four)[:, None], [0, 1, 3], [0, 1, 2])
        second = np.where(flat[:, None], [1, 2, 3], [0, 2, 3])
        row = np.arange(len(q))
        face = np.r_[row, row[four]]
        order = np.argsort(np.r_[2 * row, 2 * row[four] + 1], kind="stable")
        face, corner = np.repeat(face[order], 3), np.vstack([first, second[four]])[order].ravel()
        at = uv[face, corner]
        key = np.column_stack([q[face, corner], np.round(at * 2**24).astype(np.int64)])
        _, keep, index = np.unique(key, axis=0, return_index=True, return_inverse=True)
        faces, src, at = index.reshape(-1, 3), key[keep, 0], at[keep]
        moved = {name: self.metres(points) for name, points in (moves or {}).items()}
        empty = np.linalg.norm(area_vectors(v[src], faces), axis=1) < 1e-14
        for name, w in moved.items():
            if w.shape != v.shape:
                raise ValueError(f"{part_id}: {name} does not have the points of the standing piece")
            if (np.linalg.norm(area_vectors(w[src], faces[empty]), axis=1) > 1e-12).any():
                raise ValueError(f"{part_id}: {name} opens a surface that has no area in the standing face")
        faces = faces[~empty]
        used, faces = np.unique(faces.ravel(), return_inverse=True)
        src, at = src[used], at[used]
        _, head, back = np.unique(src, return_index=True, return_inverse=True)

        def spread(a):
            return np.clip(np.broadcast_to(np.asarray(a, float), (len(piece.points),))[src], 0, 1)

        return Finished(
            part_id,
            v[src],
            faces.reshape(-1, 3),
            at,
            spread(piece.line * line),
            ao=spread(ao),
            seam=head[back],
            material=material,
            shares=None if shares is None else shares.take(src).w,
            point=src,
            tags={k: np.asarray(a)[src] for k, a in piece.tags.items()},
            moves={name: w[src] - v[src] for name, w in moved.items()},
        )
