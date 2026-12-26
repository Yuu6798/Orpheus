"""Reading horns, ornaments and bands from their own layers: which things there are, and how each is drawn."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage as N

from . import maps
from .heads import DOWN
from .solids import horn_table
from .views import Front, Side

BOX = (-330, -260, 330, 620)  # left, top, right, bottom of what is looked at, on the table
STEP = 0.5
ONES = np.ones((3, 3))


@dataclass
class Thing:
    """One thing of a layer. mask lies on the grid that starts at the corner of BOX, box is on the table."""

    thick: bool
    mask: np.ndarray
    box: tuple
    area: float

    @property
    def wide(self):
        return self.box[2] - self.box[0]

    @property
    def tall(self):
        return self.box[3] - self.box[1]

    @property
    def middle(self):
        return 0.5 * (self.box[0] + self.box[2]), 0.5 * (self.box[1] + self.box[3])

    @property
    def lace(self):
        """A chain or a band, which has no size of its own."""
        return not self.thick and self.wide > 60


def index(value, axis):
    """The pixel of the grid at a place on the table."""
    return int((value - BOX[axis]) / STEP)


def span(mask):
    return maps.span(mask, BOX[0], BOX[1], STEP)


def split(a, wide=6.0):
    """Thick things and thin ones of a layer apart: a flower and the chain that starts at it."""
    disc = np.hypot(*np.mgrid[-12:13, -12:13]) <= wide / STEP
    core = N.binary_opening(a > 0.5, disc)
    thick = N.binary_dilation(core, iterations=int(5 / STEP)) & (a > 0.5)
    rest = (a > 0.5) & ~thick
    number, _ = N.label(rest, ONES)
    for i, b in enumerate(N.find_objects(number)):  # small ends belong to the thick thing they grow from
        m = number[b] == i + 1
        if max(m.shape) * STEP < 26 and N.binary_dilation(number == i + 1, iterations=2)[thick].any():
            thick[b] |= m
    return np.where(thick, a, 0), np.where((a > 0.5) & ~thick, a, 0)


def belong(p, q):
    """Whether q is a part of the bigger or higher thing p: a crumb inside it, or what hangs right below it."""
    b, g = p.box, q.box
    mx, my = q.middle
    within = b[0] - 10 < g[0] and g[2] < b[2] + 10 and b[1] - 10 < g[1] and g[3] < b[3] + 10
    crumb = q.area < 260 or (q.area < 0.6 * p.area and within)
    if crumb and p.area > q.area and b[0] - 14 < mx < b[2] + 14 and b[1] - 8 < my < b[3] + 12:
        return True
    if p.lace or q.lace or not (b[0] - 8 < mx < b[2] + 8 and g[3] > b[3]):
        return False
    touch = N.binary_dilation(p.mask, ONES, iterations=9) & q.mask
    return bool(touch[index(g[1], 1) :][:40].any())


def things(a):
    """The things of a layer, the largest first."""
    found = []
    for thick, m in zip((True, False), split(a), strict=True):
        for p in maps.pieces_of(m, STEP, near=2.0 if thick else 6.0, least=40 if thick else 60):
            found.append(Thing(thick, p, span(p), float((p & (a > 0.5)).sum() * STEP * STEP)))

    def pair():
        for i, p in enumerate(found):
            for j, q in enumerate(found):
                if i != j and belong(p, q):
                    return i, j
        return None

    while two := pair():
        p, q = (found[i] for i in two)
        mask = p.mask | q.mask
        found[two[0]] = Thing((p if p.area >= q.area else q).thick, mask, span(mask), p.area + q.area)
        del found[two[1]]
    return sorted(found, key=lambda q: -q.area)


def match(p, others, least=0.55):
    """The same thing in the other drawing: the rows it spans agree."""

    def same(q):
        a, b = p.box, q.box
        return max(min(a[3], b[3]) - max(a[1], b[1]), 0) / (max(a[3], b[3]) - min(a[1], b[1]))

    best = max(others, key=same, default=None)
    return best if best is not None and same(best) > least else None


def around(p):
    """Whether a thing is a cord or a ribbon that goes around the head: thin for its length, with an upper edge that
    stays level. A bow is no ribbon, and a hairband goes over the head."""
    on = p.mask.any(0)
    thick, top = np.percentile(p.mask.sum(0)[on], 30), np.percentile(p.mask.argmax(0)[on], [5, 95])
    return thick * STEP < 0.12 * p.wide and np.ptp(top) * STEP < 0.3 * p.wide


def horns(front, side):
    """Up to two horns of the front view, each measured in both drawings, and the paint of the side view."""
    here = maps.pieces_of(front[1], STEP, least=600)[:2]
    there = maps.pieces_of(side[1], STEP, least=600)[:1]
    if not here:
        return {"horns": []}
    if not there:
        raise ValueError("the horns of the front view are missing from the side view (layer left.solid)")
    s = maps.window(*side, there[0], BOX[0], BOX[1], STEP)
    out = []
    for m in here:
        w = maps.window(*front, m, BOX[0], BOX[1], STEP)
        t = horn_table(w[1:], s[1:], STEP)
        out.append(dict(side=1 if t[:, 1:3].mean() > 0 else -1, table=t.tolist(), front=maps.paint(*w)))
    return {"horns": out, "horn_side": dict(paint=maps.paint(*s), top=float(span(there[0])[1]))}


def charms(front, side):
    """Ornaments, chains and bands. A cushion is a thing with a size of its own, `turn` degrees around the head."""
    out, used = [], []
    here, there = things(front[1]), things(side[1])
    drawn = {"front": front, "left": side}

    def paint(view, p):
        return maps.paint(*maps.window(*drawn[view], p.mask, BOX[0], BOX[1], STEP))

    across = [p for p in here if p.box[0] < -20 and p.box[2] > 20]
    for p in sorted((q for q in here if not any(q is m for m in across)), key=lambda q: q.box[0]):
        b, mid, wide = p.box, p.middle[0], p.wide
        s = 1 if mid > 0 else -1
        view, best, y, ws, turn = "front", p, None, None, 0.0
        q = match(p, there)
        if q is not None:
            y, ws = q.middle[0], q.wide
            if ws > 2.2 * wide and p.tall > 1.6 * wide:
                # It hangs, and touches something else in that drawing: take it for round and cut it off there
                i0, i1 = index(b[1], 1), index(b[1] + 0.3 * p.tall, 1)
                x = np.nonzero(q.mask[i0:i1] & (side[1][i0:i1] > 0.5))[1]
                if len(x):
                    y, ws = BOX[0] + float(np.median(x)) * STEP, wide
                if s > 0:
                    j0, j1 = index(y - 0.5 * wide - 4, 0), index(y + 0.5 * wide + 4, 0)
                    q.mask = q.mask.copy()
                    q.mask[: index(b[3], 1) + 3, j0:j1] = False
                    q.box, q.area = span(q.mask), float((q.mask & (side[1] > 0.5)).sum() * STEP * STEP)
            elif s > 0:
                used.append(q)
                if q.area > p.area:
                    view, best = "left", q
            turn = round(float(np.degrees(np.arctan2(ws, wide))) * s, 1)
            y, ws = round(float(y), 1), round(float(ws), 1)
        at, size = [round(float(mid), 1), y], [round(float(wide), 1), ws]
        out.append(dict(kind="cushion", side=s, at=at, turn=turn, wide=size, view=view, paint=paint(view, best)))
    for p in across:
        kind = "band" if p.middle[1] > DOWN - 20 else "chain"
        out.append(dict(kind=kind, paint=paint("front", p), view="front"))
        if kind == "chain" and around(p):
            out[-1]["sides"] = []
        # A band hangs lower in front than behind: from the side it spans more rows
        q = match(p, [q for q in there if not any(q is u for u in used)], 0.3) if kind == "band" else None
        if q is not None:
            used.append(q)
            out.append(dict(kind=kind, paint=paint("left", q), view="left"))
    # A chain runs on around the head: what the side view shows of it, from its front end to the back
    rest = [p for p in there if not any(p is u for u in used) and p.wide > 60 and p.box[3] < DOWN - 40]
    chains = [[q, *q["paint"]["box"][1::2]] for q in out if "sides" in q]
    for p in sorted(rest, key=lambda p: p.box[0]):
        near = [c for c in chains if p.box[1] < c[2] + 40 and p.box[3] > c[1] - 40]
        if near:
            c = min(near, key=lambda c: abs(0.5 * (c[1] + c[2]) - p.middle[1]))
            c[0]["sides"].append(paint("left", p))
            c[1:] = min(c[1], p.box[1]), max(c[2], p.box[3])
        else:
            out.append(dict(kind="chain", paint=paint("left", p), view="left"))
    return out


def read(kit, face):
    """Horns, ornaments and bands as a table. face: the table of the face, see `face.read`."""
    got = {}
    for name, view in (("front", Front(face)), ("left", Side(face))):
        none = Image.new("RGBA", kit.need(name, "head").size)
        got[name] = [maps.on_table(kit.layer(name, i) or none, view, BOX, STEP) for i in ("solid", "charm")]
    solid, charm = zip(got["front"], got["left"], strict=True)
    return dict(horns(*solid), charms=charms(*charm))
