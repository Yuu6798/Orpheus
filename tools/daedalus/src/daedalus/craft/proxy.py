"""A rough shell that settles how a thing moves before its details are made: a skirt, a sleeve, hair down the back.

    shell, chains = hung(sway, "skirt", grid, "Hips", SKIRT, 12, 5, inner=4, outer=7, avoid=("leg",))
    piece, shares = shell.rough()        # first build: the bare shell. Try every posture, move bars and chains
    piece = pleats(shell)                # later: folds, a lining, lace, locks, anything within its thickness
    shares = shell.shares(piece.points)  # and nothing is tuned again

The shell is a grid with a thickness: `inner` pixels towards the body and `outer` away from it. Shares belong to a place
on the grid and not to the points of a mesh, so any mesh can take its shares from there, whatever its points are called.
They are the same at every depth. Therefore a line straight through the shell stays a straight line in every posture, and
a detail between the two walls stays between them, in the same order as at rest. A posture in which both walls keep off
the body is good for everything that is laid between them later.

That holds inside of the shell only. `shares` refuses points that lie outside, and tells how far.
Points are (across, back, row) in pixels of the drawing.
"""

import numpy as np
from scipy.spatial import KDTree

from .pieces import Piece, grid_normals, quads
from .weights import Table, between, hang, rung

EDGES = ("top", "bottom", "left", "right")
NEAR = 1e-8  # pixels that count as nothing
SLACK = 0.1  # pixels that a detail may stand out of the shell before anybody is told


class Proxy:
    def __init__(self, grid, table, *, ring=False, inner=4.0, outer=4.0):
        """grid: (rows, columns, 3), rows from the top down, columns to the right as seen from outside. table: the
        shares of its points, row by row. ring joins the last column to the first."""
        self.grid = np.array(grid, float)
        rows, columns, _ = self.grid.shape
        if rows < 2 or columns < (3 if ring else 2) or not (inner >= 0 and outer >= 0 and inner + outer > 0):
            raise ValueError("a shell needs a grid and a thickness")
        self.ring, self.inner, self.outer = bool(ring), float(inner), float(outer)
        self.normals = grid_normals(self.grid, ring)
        self.bones, shares = table.matrix()
        total = shares.sum(axis=1, keepdims=True)
        if not (total > 0).all():
            raise ValueError("a point of the shell has no shares")
        self.w = (shares / total).reshape(rows, columns, -1)

    # ---- Places: v counts rows from the top, u columns from the left, h pixels outwards. All may be fractions

    def _cell(self, v, u):
        """The four corners around places, and how much of each of them."""
        rows, columns = self.grid.shape[:2]
        i = np.clip(np.floor(v).astype(int), 0, rows - 2)
        j = np.floor(u).astype(int)
        j = j if self.ring else np.clip(j, 0, columns - 2)
        a, b, right = v - i, u - j, (j + 1) % columns if self.ring else j + 1
        j = j % columns
        corners = (i, j), (i, right), (i + 1, j), (i + 1, right)
        return corners, ((1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b), a, b

    @staticmethod
    def _mix(values, corners, shares):
        return sum(values[c] * k[..., None] for c, k in zip(corners, shares, strict=True))

    def at(self, v, u, h=0.0):
        """Points of the shell, to draw details right on it: a pleat is a number h for every place."""
        v, u, h = np.broadcast_arrays(*(np.asarray(q, float) for q in (v, u, h)))
        corners, shares, _, _ = self._cell(v, u)
        return self._mix(self.grid, corners, shares) + h[..., None] * self._mix(self.normals, corners, shares)

    def out(self, v, u):
        """The way out at places of the shell."""
        v, u = np.broadcast_arrays(np.asarray(v, float), np.asarray(u, float))
        n = self._mix(self.normals, *self._cell(v, u)[:2])
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def place(self, points, rounds=30):
        """(v, u, h) of points near the shell: the way back from `at`, beyond its edges as well."""
        p = np.asarray(points, float).reshape(-1, 3)
        columns = self.grid.shape[1]
        _, near = KDTree(self.grid.reshape(-1, 3)).query(p)
        v, u = (q.astype(float) for q in divmod(near, columns))
        h = ((p - self.at(v, u)) * self.normals.reshape(-1, 3)[near]).sum(axis=1)
        for _ in range(rounds):
            corners, shares, a, b = self._cell(v, u)
            along = {
                "v": (b - 1, -b, 1 - b, b),  # how the shares of the corners change from row to row
                "u": (a - 1, 1 - a, -a, a),  # and from column to column
            }
            n = self._mix(self.normals, corners, shares)
            rest = p - self._mix(self.grid, corners, shares) - h[:, None] * n
            if (np.abs(rest) < NEAR).all():
                break
            ways = [
                self._mix(self.grid, corners, k) + h[:, None] * self._mix(self.normals, corners, k)
                for k in along.values()
            ]
            # Cramer's rule. Where the shell has no way to turn (det 0), stay
            x, y = np.cross(ways[1], n), np.cross(n, ways[0])
            det = (ways[0] * x).sum(axis=1)
            det = np.where(np.abs(det) < 1e-12, np.inf, det)
            v = v + np.clip((rest * x).sum(axis=1) / det, -1, 1)
            u = u + np.clip((rest * y).sum(axis=1) / det, -1, 1)
            h = h + (rest * np.cross(ways[0], ways[1])).sum(axis=1) / det
        return v, u % columns if self.ring else u, h

    def far(self, points, past=()):
        """(places on the shell, how many pixels outside of it) for points. Beyond an edge named in `past` a detail
        may go on: it goes with that edge, and only the depth counts."""
        if unknown := set(past) - set(EDGES):
            raise ValueError(f"unknown edges {sorted(unknown)}, use {EDGES}")
        p = np.asarray(points, float).reshape(-1, 3)
        rows, columns = self.grid.shape[:2]
        v, u, h = self.place(p)

        def within(value, last, before, after):
            return np.clip(value, -np.inf if before in past else 0, np.inf if after in past else last)

        q = within(v, rows - 1, "top", "bottom")
        r = u if self.ring else within(u, columns - 1, "left", "right")
        away = np.linalg.norm(p - self.at(q, r, np.clip(h, -self.inner, self.outer)), axis=1)
        return (np.clip(v, 0, rows - 1), u if self.ring else np.clip(u, 0, columns - 1)), away

    def shares(self, points, past=()):
        """The `weights.Table` of points inside of the shell: details take over how it moves."""
        (v, u), away = self.far(points, past)
        if (away > SLACK).any():
            raise ValueError(
                f"{int((away > SLACK).sum())} of {len(away)} points lie up to {away.max():.2f} px outside of the shell. Make "
                "it thicker (inner, outer) and look at it in every posture again, or name the edge they go past"
            )
        w = self._mix(self.w, *self._cell(v, u)[:2])
        return Table(len(w), {bone: w[:, k] for k, bone in enumerate(self.bones)})

    def rough(self):
        """The shell itself as a closed thing, and its shares: down the outer wall, around the hem and up the inner
        one."""
        rows, columns, _ = self.grid.shape
        walls = [self.grid + self.outer * self.normals, (self.grid - self.inner * self.normals)[::-1]]
        faces = [quads(2 * rows, columns, ring=self.ring, tube=True)]
        if not self.ring:  # and its two sides
            i = np.arange(rows - 1)
            for j, turn in ((0, 1), (columns - 1, -1)):
                a, b = i * columns + j, (2 * rows - 1 - i) * columns + j
                faces.append(np.stack([a, b, b - columns, a + columns], axis=1)[:, ::turn])
        w = np.concatenate([self.w, self.w[::-1]]).reshape(2 * rows * columns, -1)
        table = Table(len(w), {bone: w[:, k] for k, bone in enumerate(self.bones)})
        return Piece(np.concatenate(walls).reshape(-1, 3), np.concatenate(faces)), table


def hung(
    sway, name, grid, at, feel, columns, links, *, inner=4.0, outer=4.0, ring=True, top=0, body=None, gap=1.0, **more
):  # fmt: skip
    """A shell on chains of `Sway`: one down every so many columns, all of them one sheet. Returns the shell and the
    chains.

    The chains, and in a ring the cloth between them as well, keep the whole thickness off what they avoid: the chains
    `gap` pixels more than the inner wall is deep.
    top    the row of the grid where they begin. What is above goes with the body
    body   the shares of the body for every point of the grid, a `Table`. Without it: the bone `at`
    more   what `Sway.chain` takes, and `stretch` and `even` of `Sway.sheet`
    """
    rows, around, _ = np.shape(grid)
    step = around / columns if ring else (around - 1) / (columns - 1)
    if step != int(step):
        raise ValueError(f"{name}: {columns} chains do not fit a grid with {around} columns")
    together = {k: more.pop(k) for k in ("stretch", "even") if k in more}
    joints = np.linspace(top, rows - 1, links + 1).round().astype(int)
    chains = [
        sway.chain(f"{name}.{i:02}", grid[joints, i * int(step)], at, feel, gap=inner + gap, **more)
        for i in range(columns)
    ]
    sway.sheet(chains, ring=ring, thick=inner, **together)
    down, side = np.meshgrid(rung(joints, np.arange(rows)), np.arange(around) / step, indexing="ij")
    table = hang(between(chains, side.ravel(), ring), down.ravel(), body or Table.one(rows * around, at))
    return Proxy(grid, table, ring=ring, inner=inner, outer=outer), chains
