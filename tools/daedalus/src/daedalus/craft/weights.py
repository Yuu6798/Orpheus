"""Shares of bones for every point: bodies, clothes in layers, hair and hard ornaments.

Think in joints first. The value of a joint at a point says how far the point follows that joint and everything
beyond it, from 0 to 1. Values fall along the body and are easy to draw: `by_row` for a trunk, `beyond` for limbs
solved inside a solid. `Rig.shares` then turns them into bones, and passes every bend through the helper bones.

Three rules kept layers from swapping places on two characters:
    every layer of a trunk reads the same function of the row, whatever its radius;
    clothes copy their shares from the surface under them, and only from points that face the same way;
    a cross-section of a lock, a bead or a buckle has one set of shares, so its shape survives.

`Rig.shares` reads points in the unit of its skeleton: `Frame.metres(points)` with that of a build. All others work on
the sheet, with rows that grow downward. The distances they choose themselves are sheet pixels, so points in metres
come out wrong there without a warning.
"""

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import splu
from scipy.spatial import KDTree

from .curves import smoothstep


class Table:
    """Shares by bone name, one value per point."""

    def __init__(self, n, shares=None):
        self.n, self.w = n, dict(shares or {})

    @classmethod
    def one(cls, n, bone):
        return cls(n, {bone: np.ones(n)})

    def add(self, bone, share):
        if np.any(share > 0):
            self.w[bone] = self.w.get(bone, 0.0) + np.asarray(share, float)

    def matrix(self):
        """Bone names and an (n, bones) array."""
        names = list(self.w)
        if not names:
            return names, np.zeros((self.n, 0))
        return names, np.stack([np.broadcast_to(self.w[k], (self.n,)) for k in names], axis=1)

    def take(self, index):
        """The shares of some points, or of the points behind split vertices."""
        index = np.asarray(index)
        return Table(len(index), {k: np.broadcast_to(v, (self.n,))[index] for k, v in self.w.items()})


def _full(table, bone):
    return np.array(np.broadcast_to(table.w.get(bone, 0.0), (table.n,)), float)


def mix(a, b, k):
    """a where k is 0, b where it is 1."""
    out = Table(a.n)
    for table, share in ((a, 1 - k), (b, k)):
        for bone, w in table.w.items():
            out.add(bone, share * w)
    return out


# From joints to bones


def hats(place, levels):
    """Split a place among neighbouring levels. Two of them share every point."""
    s = np.clip(place, 0, 1)
    out = np.zeros((len(levels), len(s)))
    for k in range(len(levels) - 1):
        a, b = levels[k], levels[k + 1]
        m = (s >= a) & ((s < b) | (k == len(levels) - 2))
        u = (s[m] - a) / (b - a)
        out[k][m] += 1 - u
        out[k + 1][m] += u
    return out


def along(points, a, b, lo=0.0, hi=1.0):
    """The place between two joints, where lo and hi of the way count as 0 and 1."""
    d = b - a
    return np.clip((((points - a) @ d) / (d @ d) - lo) / (hi - lo), 0, 1)


def by_row(bands, rows):
    """Values of the joints of an upright trunk: {joint: (row where it is 0, row where it is 1)}."""
    return {joint: smoothstep(a, b, rows) for joint, (a, b) in bands.items()}


class Rig:
    """What the shares need to know of a skeleton.

    parent  {joint: the joint before it}, parents first, None for the root
    at      {joint: position}
    bends   {joint: ((part of the turn, bone), ...)} helpers that turn part of the way into a joint
    twists  {bone: (joint at its end, lo, hi, (levels...), (bones...))} helpers that share the twist of a limb
    """

    def __init__(self, parent, at, bends=None, twists=None):
        self.parent, self.at, self.bends, self.twists = parent, at, bends or {}, twists or {}
        self.root = next(j for j, p in parent.items() if p is None)

    @classmethod
    def of(cls, skeleton, lo=0.10, hi=0.94, ball=(0.20, 0.92)):
        """The rig of a `rig.skeleton.Skeleton`, in metres.

        The twist of a hand or a foot spreads between lo and hi of the limb before it. With `helpers: "full"` the
        twist of an upper arm or a thigh spreads along that limb itself, between the two places of `ball`. It starts
        later than in a forearm, so that the cap of the shoulder stays whole.
        """
        chains = [*skeleton.chains.values(), *skeleton.sway.values()]
        loose = set(skeleton.helpers) | {b for chain in chains for b in chain}
        names = skeleton.names
        joints = [i for i, name in enumerate(names) if name not in loose]
        parent = {names[i]: names[skeleton.parent[i]] if skeleton.parent[i] >= 0 else None for i in joints}
        bends, twists = {}, {}
        for name, info in skeleton.helpers.items():
            kind, start, end = info["kind"], info["start"], info["end"]
            if kind == "bend":
                bends.setdefault(end, []).append((info["share"], name))
            elif kind == "ball" and info["swing"] == 1:
                twists.setdefault(end, [info["tip"], ball, [(1.0, end)]])[2].append((info["twist"], name))
            elif kind in ("ball", "wrist") and info["swing"]:
                bends.setdefault(end, []).append((info["swing"], name))
            else:
                share = info["twist" if kind == "wrist" else "share"]
                twists.setdefault(start, [end, (lo, hi), [(0.0, start)]])[2].append((share, name))
        bends = {joint: tuple(sorted(parts)) for joint, parts in bends.items()}
        twists = {
            bone: (end, *way, *zip(*sorted(parts), strict=True)) for bone, (end, way, parts) in twists.items()
        }
        return cls(parent, {names[i]: skeleton.rest[i] for i in joints}, bends, twists)

    def beyond(self, table):
        """The way back from `shares`: how much of a point lies at a joint or past it.

        Shares that were solved per bone inside a solid become values that way, and can be mixed with drawn ones.
        """
        of = {name: ((1.0, name),) for name in self.parent}
        for bone, (*_, names) in self.twists.items():
            of.update({name: ((1.0, bone),) for name in names})
        for joint, steps in self.bends.items():
            of.update({name: ((1 - part, self.parent[joint]), (part, joint)) for part, name in steps})
        out = {}
        for name, w in table.w.items():
            for part, joint in of[name]:
                out[joint] = out.get(joint, 0.0) + part * w
        for joint in reversed(self.parent):  # tips first
            if joint in out and self.parent[joint] is not None:
                out[self.parent[joint]] = out.get(self.parent[joint], 0.0) + out[joint]
        out.pop(self.root, None)
        return out

    def shares(self, points, values, scale=1.0):
        """Shares of bones from values of joints. The root is 1 everywhere, whatever the table says.

        A joint that is missing gets nothing itself. It counts as 0 when nothing beyond it is given either, and
        otherwise passes on what the joints beyond it take.
        """
        n, out = len(points), Table(len(points))
        given = {j: np.clip(v, 0, 1) for j, v in values.items() if j != self.root}
        for j in reversed(self.parent):  # tips first
            beyond = [given[c] for c, a in self.parent.items() if a == j and c in given]
            if beyond and j != self.root and j not in given:
                given[j] = np.minimum(sum(beyond), 1)
        order = [j for j in self.parent if j in given]
        kids = {}
        for c in order:
            kids.setdefault(self.parent[c], []).append(c)
        val = {self.root: np.ones(n)}
        for j in order:  # never more than the joint before it
            val[j] = np.minimum(given[j], val[self.parent[j]])

        def shrink(j, k):
            val[j] = val[j] * k
            for d in kids.get(j, []):
                shrink(d, k)

        for q, children in kids.items():  # nor may the children together
            total = sum(val[c] for c in children)
            k = np.where(total > val[q], val[q] / np.maximum(total, 1e-12), 1.0)
            if np.any(k < 1):
                for c in children:
                    shrink(c, k)
        own = {j: np.maximum(val[j] - sum((val[c] for c in kids.get(j, [])), np.zeros(n)), 0) for j in val}
        # Give both sides of every joint to that joint, and lead them through its helpers
        near = {j: np.zeros(n) for j in own}
        for c in order:
            a = self.parent[c]
            near[a] = near[a] + own[c]
            near[c] = near[c] + own[a]
        rest = {j: w.copy() for j, w in own.items()}

        def put(bone, w):
            if bone not in self.twists:
                out.add(bone, scale * w)
                return
            end, lo, hi, levels, names = self.twists[bone]
            top = max(levels)
            place = along(points, self.at[bone], self.at[end], lo, hi)
            place = place if top == 1 else np.minimum(place, top) / top
            for name, h in zip(names, hats(place, [v / top for v in levels]), strict=True):
                out.add(name, scale * w * h)

        for c in order:
            a = self.parent[c]
            pa = own[a] * np.where(near[a] > 1e-9, own[c] / np.maximum(near[a], 1e-9), 0)
            pc = own[c] * np.where(near[c] > 1e-9, own[a] / np.maximum(near[c], 1e-9), 0)
            rest[a], rest[c] = rest[a] - pa, rest[c] - pc
            both, steps = pa + pc, self.bends.get(c, ())
            h = hats(np.where(both > 1e-9, pc / np.maximum(both, 1e-9), 0), [0.0, *(f for f, _ in steps), 1.0])
            put(a, both * h[0])
            for (_, name), share in zip(steps, h[1:-1], strict=True):
                out.add(name, scale * both * share)
            put(c, both * h[-1])
        for j, w in rest.items():
            put(j, np.maximum(w, 0))
        return out


def pull(distance, points, depth=2.0, turns=4):
    """Move points to `depth` inside a solid, so that clothes can read a field that lives in the body.

    distance(points) is negative inside. Shoulders and hems read noise if you ask at their own place.
    """
    q = np.array(points, float)
    for _ in range(turns):
        d = distance(q)
        g = np.stack([distance(q + e) - distance(q - e) for e in np.eye(3) * 0.5], axis=1)
        far = np.minimum(1.0, 25.0 / np.maximum(np.abs(d), 1e-6))
        q -= g / np.maximum((g * g).sum(1, keepdims=True), 1e-6) * (d + depth)[:, None] * far[:, None]
    return q


# Hanging chains


def rung(rows, row):
    """The place of a row on a chain, counted in bones from its head. rows are the joints from the top down."""
    rows = np.asarray(rows, float)
    s = np.interp(row, rows, np.arange(len(rows)))
    return np.where(row < rows[0], (row - rows[0]) / (rows[1] - rows[0]), s)


def between(columns, place, ring=False):
    """Share a place between the two neighbouring chains of a sheet. ring joins the last one to the first."""
    n, out = len(columns), []
    for c in range(n):
        d = np.abs(place - c)
        if ring:
            d = np.minimum(d, n - d)
        k = np.clip(1 - d, 0, 1)
        if np.any(k > 0):
            out.append((columns[c], k))
    return out


def hang(columns, place, body, part=1.0, into=None):
    """Go over from the body into hanging chains.

    columns = [(bone names from the top down, share per point), ...], place from `rung`. Half a bone above the
    head everything still belongs to `body`. Below the end of a shorter chain everything hangs on its last bone.
    """
    out = into or Table(body.n)
    up = np.clip(0.5 - place, 0, 1)
    for bone, w in body.w.items():
        out.add(bone, part * up * w)
    n = max(len(c) for c, _ in columns)
    for i in range(n):
        low = np.clip(place - (i - 0.5), 0, 1) if i else np.clip(place + 0.5, 0, 1)
        h = low - (np.clip(place - (i + 0.5), 0, 1) if i < n - 1 else 0)
        for bones, share in columns:
            out.add(bones[min(i, len(bones) - 1)], part * h * share)
    return out


def lane(nodes, rows, centres):
    """Which chains of a sheet a lock hangs between, for the centre of every cross-section.

    nodes (chains, joints, 3) with the rows of their joints. Returns places for `between`.
    """
    n, out = len(nodes), np.empty(len(centres))
    for i, c in enumerate(centres):
        g = np.stack([[np.interp(c[2], rows, nodes[k][:, a]) for a in (0, 1)] for k in range(n)])
        best = (1e9, 0.0)
        for k in range(n - 1):
            d = g[k + 1] - g[k]
            u = np.clip((c[:2] - g[k]) @ d / max(d @ d, 1e-9), 0, 1)
            e = np.linalg.norm(g[k] + u * d - c[:2])
            if e < best[0]:
                best = (e, k + u)
        out[i] = best[1]
    return out


def sections(place, points):
    """Centres of the cross-sections of a lock, and the section of every point: solve one, `take` it for all."""
    _, at = np.unique(place, return_inverse=True)
    count = np.bincount(at)
    return np.stack([np.bincount(at, points[:, k]) / count for k in range(3)], axis=1), at


# From one surface to another


def _edges(faces):
    f = np.asarray(faces)
    e = [np.stack([f[:, k], f[:, (k + 1) % f.shape[1]]], axis=1) for k in range(f.shape[1])]
    if f.shape[1] == 4:
        three = f[f[:, 3] < 0]
        e.append(np.stack([three[:, 2], three[:, 0]], axis=1))
    e = np.concatenate(e)
    return e[(e >= 0).all(axis=1) & (e[:, 0] != e[:, 1])]


def _near(points, to, k):
    """Distances and indices of the nearest points, a row for every point of `to`."""
    d, i = KDTree(points, leafsize=16).query(to, k=min(k, len(points)))
    return d.reshape(len(to), -1), i.reshape(len(to), -1)


def copy(points, table, to, k=6):
    """The shares of the nearest points."""
    d, i = _near(points, to, k)
    w = 1 / np.maximum(d, 0.05) ** 2
    w /= w.sum(1, keepdims=True)
    out = Table(len(to))
    for bone in table.w:
        out.add(bone, (_full(table, bone)[i] * w).sum(1))
    return out


def copy_facing(points, normals, table, to, to_normals, k=60, first=12, near=0.4):
    """The shares of near points that face the same way.

    Under an arm the side of the trunk and the inside of the sleeve touch back to back. Distance alone gives the
    trunk's points to the arm. `first` neighbours are enough when half of them face the right way.
    """
    d, i = _near(points, to, k)
    w = np.maximum((normals[i] * to_normals[:, None]).sum(-1), 1e-6) ** 3 / np.maximum(d, near) ** 3
    w[:, first:] *= np.where((w[:, :first] > 1e-9).sum(1, keepdims=True) >= first // 2, 0, 1)
    w /= w.sum(1, keepdims=True)
    out = Table(len(to))
    for bone in table.w:
        out.add(bone, (_full(table, bone)[i] * w).sum(1))
    return out


def relax(table, faces, rounds=6, rim=4):
    """Smooth shares over a surface. Its open edges stay, so that seams with other parts keep fitting.

    Steps in the shares show as jagged shadow edges once an arm is raised.
    """
    n, e = table.n, np.sort(_edges(faces), axis=1)
    u, count = np.unique(e, axis=0, return_counts=True)
    pairs = np.r_[u[:, 0], u[:, 1]], np.r_[u[:, 1], u[:, 0]]
    a = sparse.coo_matrix((np.ones(2 * len(u)), pairs), shape=(n, n)).tocsr()
    degree = np.maximum(np.asarray(a.sum(1)).ravel(), 1)
    far = np.full(n, rim)  # steps from an open edge
    far[np.unique(u[count == 1])] = 0
    for k in range(1, rim):
        far[(far == rim) & (np.asarray(a @ (far == k - 1).astype(float)).ravel() > 0)] = k
    m = 0.5 * far / rim
    names, w0 = table.matrix()
    w = w0
    for _ in range(rounds):
        w = w + m[:, None] * (sparse.diags(1 / degree) @ (a @ w) - w)
    lone = np.ones(n, bool)
    lone[np.unique(u)] = False
    w = np.where(lone[:, None], w0, w)
    out = Table(n)
    for k, bone in enumerate(names):
        out.add(bone, w[:, k])
    return out


def _solve(table, laplacian, free):
    _, piece = csgraph.connected_components(laplacian)
    held = np.zeros(piece.max() + 1, bool)
    held[np.unique(piece[~free])] = True
    free = free & held[piece]  # nothing tells what a loose bit should get
    names, w = table.matrix()
    w = np.array(w)
    if free.any():
        rhs = -(laplacian[free][:, ~free] @ w[~free])
        w[free] = np.maximum(splu(laplacian[free][:, free].tocsc()).solve(rhs), 0)
    out = Table(table.n)
    for k, bone in enumerate(names):
        out.add(bone, w[:, k])
    return out


def membrane(table, faces, free):
    """Replace the shares of the marked points by the smoothest ones that fit their surroundings.

    For cloth that dives into other cloth and has no surface of its own to copy from. Loose bits without a single
    fixed point stay as they are.
    """
    e = _edges(faces)
    pairs = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    a = sparse.coo_matrix((np.ones(2 * len(e)), pairs), shape=(table.n, table.n)).tocsr()
    a.data[:] = 1.0
    return _solve(table, sparse.diags(np.asarray(a.sum(1)).ravel()) - a, free)


def even_out(table, points, faces, crease, poses, *, band=42.0, limit=1.0, hard=0.7, rounds=6, finish=12):
    """Spread the stretch at an armpit or a hip over a band of cloth.

    Shares solved inside a body change along the one line where two solids meet, and cloth opens there: on one
    character to 6 times its length, after this to 2.5. The band around the `crease` (point indices) is solved
    again as a membrane whose edges grow harder where they stretch.

    poses(table) returns the bent points of every pose that must look right. limit scales the band per point, 0
    where nothing may change, for example on top of the shoulder. Loose bits that lie wholly inside the band keep
    their shares.
    """
    n, e = len(points), np.unique(np.sort(_edges(faces), axis=1), axis=0)
    long = np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1)

    def graph(c):
        a = sparse.coo_matrix((c, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
        return a + a.T

    way = csgraph.dijkstra(graph(np.maximum(long, 1e-6)), directed=False, indices=crease, min_only=True)
    free, rest = way < band * limit, np.maximum(long, 0.2)
    c = 1 / rest
    for k in range(rounds + 1):
        a = graph(c)
        out = _solve(table, sparse.diags(np.asarray(a.sum(1)).ravel()) - a, free)
        if k == rounds:
            return relax(out, faces, finish, 1)
        bent = [np.linalg.norm(q[e[:, 0]] - q[e[:, 1]], axis=1) for q in poses(out)]
        c = c * np.clip(np.max(bent, axis=0) / rest, 0.6, 6) ** hard


def islands(faces, n):
    """The number of connected bits, and the bit of every point."""
    e = _edges(faces)
    graph = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    return csgraph.connected_components(graph, directed=False)


def rigid(table, bit, bits):
    """One set of shares for every connected bit. Beads, buckles and stones must not bend."""
    count = np.bincount(bit, minlength=bits)
    return Table(table.n, {b: (np.bincount(bit, _full(table, b), minlength=bits) / count)[bit] for b in table.w})
