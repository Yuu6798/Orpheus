"""Reading horns, ornaments and bands from their own layers: which things there are, and how each is drawn."""

from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage as N

from . import maps
from .heads import DOWN
from .solids import horn_table
from .views import Front, Side

BOX = (-330, -260, 330, 620)  # left, top, right, bottom of what is looked at, on the table
STEP = 0.5
SMALL = 36.0  # how tall a stone may be that is a part of its chain
ONES = np.ones((3, 3))
DISC = np.hypot(*np.mgrid[-3:4, -3:4]) < 3.3  # what an opening with it takes away is a line


@dataclass
class Thing:
    """One thing of a layer. mask lies on the grid that starts at the corner of BOX, box is on the table. on: it is worn
    on a cord, which goes on behind it. tips: the rows where a cord ends, left and right. parts: those of a cord that
    something cuts in the drawing."""

    thick: bool
    mask: np.ndarray
    box: tuple
    area: float
    on: bool = False
    tips: tuple = ()
    parts: list = field(default_factory=list)

    @classmethod
    def of(cls, thick, mask, a):
        """A thing of a layer with that alpha."""
        return cls(thick, mask, span(mask), float((mask & (a > 0.5)).sum() * STEP * STEP))

    def become(self, mask):
        """Takes another shape. What was added or taken away counts as painted."""
        self.area += float((mask & ~self.mask).sum() - (self.mask & ~mask).sum()) * STEP * STEP
        self.mask, self.box = mask, span(mask)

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


def split(a, wide=6.0, near=5.0):
    """Thick things and thin ones of a layer apart: a flower and the chain that starts at it. wide: thin is what holds
    no disc of this radius. near: what is this close to a thick thing belongs to it."""
    deep = N.distance_transform_edt(np.pad(a > 0.5, 1))[1:-1, 1:-1] > wide / STEP
    core = N.distance_transform_edt(~deep) <= wide / STEP if deep.any() else deep
    thick = N.binary_dilation(core, iterations=int(near / STEP)) & (a > 0.5)
    rest = (a > 0.5) & ~thick
    number, _ = N.label(rest, ONES)
    for i, b in enumerate(N.find_objects(number)):  # small ends belong to the thick thing they grow from
        m = number[b] == i + 1
        if max(m.shape) * STEP < 26 and N.binary_dilation(number == i + 1, iterations=2)[thick].any():
            thick[b] |= m
    return np.where(thick, a, 0), np.where((a > 0.5) & ~thick, a, 0)


def pieces(a, thick, thin):
    """What hangs together in the two parts of a layer with that alpha, thick things first. See `split`."""
    for m, near, least in ((thick, 2.0, 40), (thin, 6.0, 60)):
        for q in maps.pieces_of(m, STEP, near=near, least=least):
            yield Thing.of(m is thick, q, a)


def parted(a):
    """The things of a layer with that alpha, cords and what they carry apart. What counts as thick next to a ribbon
    depends on how wide the ribbon is."""
    ribbons = []
    for m in maps.pieces_of(a, STEP, near=0, least=400):
        p = Thing.of(True, m & (a > 0.5), a)
        if p.middle[1] < DOWN - 20 and thickness(p) > 8 and around(p, 55):
            ribbons.append(p)
    rest = np.where(np.any([p.mask for p in ribbons], axis=0), 0, a) if ribbons else a
    yield from pieces(rest, *split(rest))
    for p in ribbons:
        yield from off_ribbon(p, a)


def thickness(p):
    """How thick a thing is for the most part, in rows."""
    return float(np.percentile(p.mask.sum(0)[p.mask.any(0)], 30)) * STEP


def off_ribbon(p, a):
    """A wide ribbon and what is worn on it apart: in the drawing they are one thing."""
    thick = thickness(p)
    worn = split(np.where(p.mask, a, 0), wide=0.7 * thick, near=1.5)[0] > 0.5
    # What shows its edge, as a flower at the side does in front, may be no thicker than the ribbon. But there the
    # ribbon gets taller at once, and not little by little as it does on a slope, and it does so at its upper edge too,
    # unlike above a pendant
    tall, top = (np.pad(v * STEP, 24) for v in (p.mask.sum(0), p.mask.argmax(0)))
    high, n = N.label(N.binary_closing(tall > 1.25 * thick, np.ones(7)))
    cols, rows, more = np.arange(len(tall)), np.arange(len(p.mask))[:, None] * STEP, []
    for i in range(1, n + 1):
        on = cols[high == i]
        beside = [[on[0] - 24, on[0] - 12], [on[-1] + 12, on[-1] + 24]]
        near = np.ravel([q for q in beside if tall[q].min() > 0 and tall[q].max() <= 1.25 * thick]).astype(int)
        if len(on) * STEP < 8 or not len(near):
            continue
        x = (cols - on.mean()) / len(on)
        upper, lower = (np.polyval(np.polyfit(x[near], v[near], len(near) // 2), x) for v in (top, top + tall))
        rises = (upper - top)[on].max() > max(0.15 * thick, 3)
        if not rises or tall[on].max() < 1.25 * tall[near].min():
            continue
        m = p.mask & (high == i)[24:-24]
        if not (m & worn).any():
            more.append(m)
        elif (m & worn).any(1).sum() < 0.9 * m.any(1).sum():  # only the middle of it is that thick
            worn |= m
        else:  # the ribbon does not leave its own lines
            worn |= m & ((rows < upper[24:-24] - 1.5) | (rows > lower[24:-24] + 1.5))
    if len(more) < 3:  # as many as that are pendants
        worn = np.any([worn, *more], axis=0)
    if not worn.any():
        p.thick = thick > 12
        return [p]
    return list(pieces(a, worn, p.mask & ~worn))


def let_go(t, p, c):
    """Parts a thing from a cord at the line around it. Where the two meet, a short end of the cord was taken for a part
    of the thing: what goes on there in the colour of the cord. If that does not end, the cord passes in front of the
    thing, and only what sticks out beside it goes back. A thing in the same colour stays as it is."""
    touch = N.binary_dilation(t.mask, ONES) & p.mask
    if not touch.any():
        return
    reach = 0.25 * thickness(p) + 8  # how far such an end can go
    b = N.find_objects(N.binary_dilation(touch, ONES, iterations=int((reach + 12) / STEP)).astype(int))[0]
    away, c_, own = N.distance_transform_edt(~touch[b]) * STEP, c[b], t.mask[b]
    deep = N.distance_transform_edt(p.mask[b]) * (away < 12)
    like = np.median(c_[deep > 0.6 * deep.max()], axis=0)
    same, _ = N.label(own & (np.linalg.norm(c_ - like, axis=-1) < 40), ONES)
    ends = [i for i in np.unique(same[N.binary_dilation(touch[b], ONES, iterations=2)]) if i]
    short = [i for i in ends if away[same == i].max() < reach]
    left = own & ~N.binary_dilation(np.isin(same, short or ends), ONES)
    if short:
        left &= (away >= reach) | N.binary_opening(left, DISC)  # no lines that lead nowhere,
        bits, _ = N.label(left, ONES)  # nor what is cut off by that
        left &= np.isin(bits, np.unique(bits[left & (away >= reach)]))
    elif ends and (body := N.binary_opening(left, DISC).any(0)).any():
        cols, at = np.arange(len(body)), np.flatnonzero(touch[b].any(0)).mean()
        first, last = np.flatnonzero(body)[[0, -1]]
        left = own & ~((at < first) & (cols < first - 2) | (at > last) & (cols > last + 2))
    if not ends or left.sum() < 0.5 * own.sum():
        return
    gone = np.zeros_like(t.mask)
    gone[b] = own & ~left
    p.become(p.mask | gone)
    t.become(t.mask & ~gone)


def trim(p, t):
    """Takes the ragged ends off a wide ribbon: beside a thing on it that hides a part of its width."""
    thick, ragged = thickness(p), np.zeros(p.mask.shape[1], bool)
    ragged[index(t.box[0] - 3, 0) : index(t.box[2] + 3, 0)] = thick > 12
    p.become(p.mask & ~(ragged & (p.mask.sum(0) * STEP < 0.9 * thick)))


def level(p):
    """Whether a thing goes across like a cord, and does not hang down like the end of a bow."""
    top = p.mask.argmax(0)[p.mask.any(0)]
    return not p.thick and np.ptp(np.percentile(top, [5, 95])) * STEP < 1.5 * p.wide


def end(p, side):
    """The row of the upper edge where a cord ends. side: -1 for its left end."""
    cols = np.flatnonzero(p.mask.any(0))
    return BOX[1] + STEP * float(np.median(p.mask[:, cols[-16:] if side > 0 else cols[:16]].argmax(0)))


def both(p, q, **more):
    """Two thin things as one."""
    mask = p.mask | q.mask
    return Thing(False, mask, span(mask), p.area + q.area, **more)


def strung(found, c):
    """Cords as wholes. Something that is worn on a cord cuts it in the drawing. What is small there, a stone or a bead,
    becomes a part of a thin cord, anything else stays a thing of its own that the cord goes on behind. c: the colours
    of the layer."""
    cords = [p for p in found if level(p) and p.middle[1] < DOWN - 20]
    thick = [p for p in found if p.thick and p.middle[1] < DOWN - 20]
    rest = [p for p in found if not any(p is q for q in cords)]
    for p in cords:
        p.tips = end(p, -1), end(p, 1)
    for t in thick:
        close = N.binary_dilation(t.mask, ONES, iterations=int(3 / STEP))
        near = [p for p in cords if p.lace and thickness(p) < 12 and (close & p.mask).any()]
        if near and t.tall < SMALL:
            p = max(near, key=lambda p: p.area)
            p.become(p.mask | t.mask)
            rest = [q for q in rest if q is not t]
            continue
        for p in cords:
            if (p.lace or p.wide > 1.5 * p.tall) and (close & p.mask).any():
                let_go(t, p, c)
                trim(p, t)

    def after(p):
        """The cord that goes on where this one ends."""
        for q in sorted(cords, key=lambda q: q.box[0]):
            gap, step = q.box[0] - p.box[2], abs(q.tips[0] - p.tips[1])
            behind = any(t.box[0] < p.box[2] + 12 and t.box[2] > q.box[0] - 12 for t in rest if t.thick)
            if (p.lace or q.lace) and -6 < gap < (140 if behind else 40) and step < 0.35 * abs(gap) + 8:
                return q
        return None

    while two := next(((p, q) for p in cords if (q := after(p)) is not None), None):
        p, q = two
        cords = [r for r in cords if r is not p and r is not q]
        a, b = p.parts or [p], q.parts or [q]
        if q.box[0] - p.box[2] < 6:  # nothing is missing between them
            a, b = a[:-1], [both(a[-1], b[0]), *b[1:]]
        cords.append(both(p, q, tips=(p.tips[0], q.tips[1]), parts=a + b))
    for t in thick:
        around_it = [p for p in cords if p.lace and p.box[0] < t.middle[0] < p.box[2]]
        t.on = any(p.box[1] < t.box[3] and p.box[3] > t.box[1] for p in around_it)
    return rest + cords


def belong(p, q):
    """Whether q is a part of the bigger or higher thing p: a crumb inside it, or what hangs right below it."""
    if q.on:
        return False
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


def things(c, a):
    """The things of a layer, the largest first."""
    found = strung(list(parted(a)), c)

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


def agree(p, q):
    """How much of the rows that two things span is common to both, as a share."""
    a, b = p.box, q.box
    return max(min(a[3], b[3]) - max(a[1], b[1]), 0) / (max(a[3], b[3]) - min(a[1], b[1]))


def match(p, others, least=0.55):
    """The same thing in the other drawing: the rows it spans agree."""
    best = max(others, key=lambda q: agree(p, q), default=None)
    return best if best is not None and agree(p, best) > least else None


def around(p, alike=90):
    """Whether a thing is a cord or a ribbon that goes around the head: thin for its length, with an upper edge that
    stays level. A wide one has to reach from side to side, as wide as it is for `alike` percent of that. A bow is no
    ribbon, and a hairband goes over the head."""
    on = p.mask.any(0)
    thick, half, most = np.percentile(p.mask.sum(0)[on], [30, 45, alike]) * STEP
    top = np.percentile(p.mask.argmax(0)[on], [5, 95])
    if p.wide > 180 and most < 1.2 * thick:
        limit = 0.3
    else:
        limit = 0.12 if half < 1.2 * thick or not p.thick else 0
    return thick < limit * p.wide and np.ptp(top) * STEP < 0.3 * p.wide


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
    """Ornaments, chains and bands. A cushion is a thing with a size of its own, `turn` degrees around the head. What
    one drawing alone shows has no place in the other one: see `solids.placed`."""
    out, used = [], []
    here, there = things(*front), things(*side)
    drawn = {"front": front, "left": side}

    def paint(view, p):
        return maps.paint(*maps.window(*drawn[view], p.mask, BOX[0], BOX[1], STEP))

    across = [p for p in here if p.box[0] < -20 and p.box[2] > 20 and not p.on]
    alone = []
    for p in sorted((q for q in here if not any(q is m for m in across)), key=lambda q: q.box[0]):
        b, mid, wide = p.box, p.middle[0], p.wide
        s = 1 if mid > 0 else -1
        view, best, y, ws, turn = "front", p, None, None, 0.0
        q = None
        if p.on and abs(mid) < 0.25 * wide:  # above the nose: from the side its edge is seen
            used += [v for v in there if v.middle[0] < -50 and not v.lace and match(p, [v], 0.3)]
        else:
            hangs = p.tall > 1.6 * wide  # then it may touch a chain in the other drawing
            q = match(p, [q for q in there if p.lace or not q.lace])
            q = q or (match(p, [q for q in there if q.wide > 2.2 * wide]) if hangs else None)
            alone += [p] if q is None and s > 0 else []
        if q is not None:
            y, ws = q.middle[0], q.wide
            if ws > 2.2 * wide and hangs and not (q.on and agree(p, q) > 0.8):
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
    rest = [p for p in there if not any(p is u for u in used) and not p.on and p.wide > 60 and p.box[3] < DOWN - 40]
    chains = [[q, *q["paint"]["box"][1::2]] for q in out if "sides" in q]
    for p in sorted(rest, key=lambda p: p.box[0]):
        near = [c for c in chains if p.box[1] < c[2] + 40 and p.box[3] > c[1] - 40]
        if near:
            c = min(near, key=lambda c: abs(0.5 * (c[1] + c[2]) - p.middle[1]))
            c[0]["sides"] += [paint("left", q) for q in p.parts or [p]]
            c[1:] = min(c[1], p.box[1]), max(c[2], p.box[3])
        else:
            out.append(dict(kind="chain", paint=paint("left", p), view="left"))
    # What the side view alone shows is hidden in front, by the hair or behind an ear
    rows = [c[1:] for c in chains] + [q["paint"]["box"][1::2] for q in out if q["kind"] == "chain"]
    for p in there:
        # Of a chain that was read already
        crumb = not p.thick and any(p.box[1] < low + 40 and p.box[3] > high - 40 for high, low in rows)
        if any(p is u for u in used) or crumb or p.area < 200 or p.box[3] > DOWN - 40 or (p.wide > 60 and not p.on):
            continue
        if match(p, alone, 0.2) is None:  # else it is that one, drawn a little higher or lower
            at, wide = ([None, round(float(v), 1)] for v in (p.middle[0], p.wide))
            out.append(
                dict(kind="cushion", side=1, at=at, turn=90.0, wide=wide, view="left", paint=paint("left", p))
            )
    return out


def read(kit, face):
    """Horns, ornaments and bands as a table. face: the table of the face, see `face.read`."""
    got = {}
    for name, view in (("front", Front(face)), ("left", Side(face))):
        none = Image.new("RGBA", kit.need(name, "head").size)
        got[name] = [maps.on_table(kit.layer(name, i) or none, view, BOX, STEP) for i in ("solid", "charm")]
    solid, charm = zip(got["front"], got["left"], strict=True)
    return dict(horns(*solid), charms=charms(*charm))
