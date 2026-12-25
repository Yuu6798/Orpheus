"""Shapes of a face that changes: lids, brows, mouth and iris on a made-up head. The tables are those of the example."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from daedalus.craft import curves, eyes, pen
from daedalus.craft.gaze import LOOK, Gaze, Tile
from daedalus.craft.lids import Lids, Lines, Rim, border, brow, brush, carry, inner_edge
from daedalus.craft.mouth import Mouth, address, enamel, interior, level, whole
from daedalus.craft.patch import Depth, Relax, edges, fill, inside, lift, loops, oval, over, zipper
from daedalus.craft.pieces import Piece, quad_uv, quads, square

DOLL = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "face_build.py"))
UNDER, OVER, LID, FOLD, SPIKES = (DOLL[k] for k in ("UNDER", "OVER", "LID", "FOLD", "SPIKES"))
LINE, MOUTHS = DOLL["LINE"], DOLL["MOUTHS"]
PARTS = ("white", "lashes", "cover", "pouch", "crease", "lower", "spike")


def times(value, k):
    """Tables, lips and lines of a drawing that is k times larger."""
    if isinstance(value, dict):
        return {name: v if name in ("shut", "width") else times(v, k) for name, v in value.items()}
    if isinstance(value, bool) or value is None:
        return value
    return [times(v, k) for v in value] if isinstance(value, (list, tuple, np.ndarray)) else value * k


def head(k=1.0):
    """An egg as a (rows, columns, 3) ring grid with narrow columns in front, and its front depth."""
    row = (250 - 214 * np.cos(np.pi * np.linspace(0, 1, 130)))[:, None]
    turn = np.linspace(-np.pi, np.pi, 181)[:-1]
    turn, r = (turn - 0.5 * np.sin(turn))[None], np.sqrt(1 - ((row - 250) / 215) ** 2)
    grid = np.stack(np.broadcast_arrays(190 * r * np.sin(turn), -170 * r * np.cos(turn), row), axis=-1)

    def depth(x, y):
        f = 1 - (np.asarray(x) / (190 * k)) ** 2 - ((np.asarray(y) - 250 * k) / (215 * k)) ** 2
        return -170 * k * np.sqrt(np.maximum(f, 0.0001))

    return grid * k, depth


def triangles(faces):
    f = square(faces)
    return np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])


class Face:
    """One eye of the head with every shape of the example."""

    def __init__(self, side=1, k=1.0):
        self.grid, depth = head(k)
        opening = DOLL["TOP"] + DOLL["white_low"](LID[0])[-2:0:-1]
        under, over_, opening, shut = (times(t, k) for t in (UNDER, OVER, opening, DOLL["SHUT"]))
        self.eye = eyes.Eye(depth, side, under=under, over=over_, opening=opening, shut=shut, scale=k)
        self.lids = Lids(self.eye, crease=times(FOLD[0], k), lower=times(LID[0], k))
        self.plate, self.k = self.eye.plate(times([(56, 274), (88, 274)], k)), k
        band, raised = DOLL["band"], DOLL["raised"]
        self.shapes = {
            "blink": self.lids.closed(),
            "joy": self.lids.closed(times(DOLL["JOY"], k)),
            "soft": times(dict(band([(a, y + 3) for a, y in UNDER]), **raised(DOLL["RAISED"])), k),
            **{n: times(band(DOLL[n.upper()]), k) for n in ("wide", "sharp", "droop", "half")},
        }

    def part(self, name, lines):
        x, k = self.lids, self.k
        if name == "white":
            return Piece(x.white(lines, self.plate.points), self.plate.faces)
        if name == "spike":
            return x.spike(lines, times(SPIKES[0][0], k), SPIKES[0][1] * k)
        if name in ("crease", "lower"):
            points, width = FOLD if name == "crease" else LID
            return getattr(x, name)(lines, times(points, k), times(width, k))
        span = dict(cover=dict(span=(31 * k, 113 * k)), pouch=dict(span=(40 * k, 109 * k))).get(name, {})
        return getattr(x, name)(lines, **span)

    def between(self, name, lines, share):
        a = self.part(name, None)
        return a.points + share * (self.part(name, lines).points - a.points), triangles(a.faces)


# ---- Tools for a finished skin
def test_heat_passes_a_slope_on_and_a_zipper_never_turns_over():
    y, x = np.mgrid[:9, :11]
    p, cells = np.stack([x.ravel(), y.ravel()], axis=1).astype(float), quads(9, 11)
    f = triangles(cells)
    rim = (p == 0).any(axis=1) | (p[:, 0] == 10) | (p[:, 1] == 8)
    # Every edge passes on by its length, so the diagonals do not bend a straight slope
    relax = Relax(p, edges(f), np.flatnonzero(~rim), np.flatnonzero(rim))
    slope = 0.3 * p[:, 0] - 0.7 * p[:, 1] + 2
    assert np.allclose(relax(slope[rim]), slope)
    assert len(loops(f)) == 1 and len(loops(f)[0]) == 2 * (8 + 10)
    left = cells[~inside([(3, 2), (7, 2), (7, 5), (3, 5)], p[cells].mean(axis=1))]
    assert sorted(len(q) for q in loops(triangles(left))) == [2 * (4 + 3), 36]
    outer, inner = oval(40, 30, 50, 10, 24), oval(20, 5, 9, 12, 15)
    assert outer.shape == (48, 2) and np.allclose(outer[0], (-40, 10)) and np.allclose(outer[24], (40, 10))
    assert np.isclose(outer[:, 1].min(), -20) and np.isclose(outer[:, 1].max(), 60)
    both = outer, inner
    q = np.array([[both[r][i] for r, i in t] for t in zipper(outer, inner)])
    u, v = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    area = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    assert len(q) == 48 + 30 and (area * np.sign(area.sum()) > 0).all()


def test_a_drawn_line_is_lifted_off_a_picture():
    y, x = np.mgrid[:90, :120]
    clean = np.stack([150 + 0.4 * x, 120 + 0.5 * y, 200 - 0.3 * x], axis=-1)
    hole = (np.abs(y - 45 - 4 * np.sin(x / 20)) < 3) & (x > 30) & (x < 90)
    drawn = np.where(hole[..., None], 40.0, clean)
    out, box = lift(drawn, hole, grain=0)
    r, c = np.nonzero(hole)
    far = np.hypot(y[..., None] - r, x[..., None] - c).min(axis=2) > 4.5
    assert np.array_equal(out[far], drawn[far]) and np.abs(out - clean).max() < 2.5
    assert np.allclose(
        np.multiply(box, (120, 90, 120, 90)), (c.min() - 19, r.min() - 19, c.max() + 20, r.max() + 20)
    )
    hole[0, 5] = True  # nothing to read above it
    with pytest.raises(ValueError, match="around"):
        fill(drawn, hole)


def test_depth_is_defined_beyond_the_skin():
    grid, depth = head()
    t = Depth(lambda x, y: np.where(np.abs(x) < 100, depth(x, y), np.nan), (-120, 150, 120, 400))
    assert np.isclose(t(12.25, 300.25), depth(12.25, 300.25), atol=0.01)
    assert np.isclose(t(115.0, 300.0), depth(99.5, 300.0), atol=0.6)
    f = triangles(quads(*grid.shape[:2], ring=True))
    x, y = np.array([0.0, 40.0, 500.0]), np.array([300.0, 260.0, 0.0])
    assert np.allclose(over(grid.reshape(-1, 3), f, x, y)[:2], depth(x[:2], y[:2]), atol=0.5)
    assert np.isinf(over(grid.reshape(-1, 3), f, x, y)[2])


# ---- Eyes
@pytest.mark.parametrize("side", [1, -1])
def test_no_skin_shows_in_an_eye_on_its_way(side):
    face = Face(side)
    skin, lids = triangles(quads(*face.grid.shape[:2], ring=True)), face.lids
    solid, sunk = face.grid.reshape(-1, 3), face.eye.hollow(face.grid).reshape(-1, 3)
    assert np.array_equal(sunk[:, [0, 2]], solid[:, [0, 2]]) and (sunk[:, 1] >= solid[:, 1]).all()
    assert np.ptp(sunk[:, 1] - solid[:, 1]) > 5
    near = solid[skin].mean(axis=1) * (side, 1, 1)
    skin = skin[(near[:, 0] > 25) & (near[:, 0] < 125) & (near[:, 1] < 0) & (abs(near[:, 2] - 275) < 55)]
    away = np.linspace(41, 107, 45)  # its inner corner is round, and outside it ends before the lashes
    rest = np.array(lids.rims(None, away, border(face.plate.points)[1]))
    bare = 0
    for name, lines in face.shapes.items():
        ends = np.array(lids.rims(lines, away, border(face.plate.points)[1]))
        for share in (0.18, 0.5, 0.8, 1.0):
            top, low = rest + share * (ends - rest)
            if lines.get("shut"):
                low = low + share * (top - low)  # the white leaves with the lashes
            y = top + (low - top) * np.linspace(0, 1, 30)[:, None]
            x, ok = side * np.broadcast_to(away, y.shape), (y > top + 0.8) & (y < low - 0.8)
            if not ok.any():
                continue
            front = np.min([over(*face.between(n, lines, share), x[ok], y[ok]) for n in PARTS[:6]], axis=0)
            hidden = front < over(sunk, skin, x[ok], y[ok])
            assert hidden.all(), f"{name} {share}: skin shows at {np.c_[x[ok], y[ok]][~hidden][:4]}"
            bare += int((front >= over(solid, skin, x[ok], y[ok])).sum())
    assert bare > 100  # without the hollow this head fails, so the check above says something


def test_a_closing_eye_takes_its_lower_line_along():
    face = Face()
    a = np.linspace(45, 110, 60)
    for name, shut in (("blink", DOLL["SHUT"]), ("joy", DOLL["JOY"])):
        lines = face.shapes[name]
        assert lines["shut"] and lines["width"] == dict(lower=0, hairs=0, spikes=1)
        under, lower = (np.interp(a, *np.array(lines[k]).T) for k in ("under", "lower"))
        assert np.abs(under - lower - 1.4).max() < 0.05  # where the white goes, behind the lashes
        assert np.abs(under - curves.table(shut)(a)).max() < 1.2
        thick = under - np.interp(a, *np.array(lines["over"]).T)
        assert (thick >= 0.7 - 1e-9).all() and (thick < 4.3).all()
    # Lashes that the drawing of a closed eye does not show go with it
    points, width = SPIKES[0]
    plain, bare = (face.lids.spike(face.lids.closed(spikes=k), points, width).points for k in (1, 0))
    seen, hidden = (np.ptp(p, axis=0)[[0, 2]].max() for p in (plain, bare))
    assert seen > 9 and hidden < 0.3
    # On the way the line stays at the lower end of the white: no skin opens between the two
    for name, share in (("blink", 0.5), ("blink", 0.95), ("joy", 0.5), ("joy", 0.95)):
        white, _ = face.between("white", face.shapes[name], share)
        line, _ = face.between("lower", face.shapes[name], share)
        p, middle = white.reshape(13, -1, 3)[0], line.reshape(90, 5, 3)[:, 2]
        q = np.roll(p, -1, axis=0)
        for at, _, row in middle[6:84:6]:
            k = (p[:, 0] - at) * (q[:, 0] - at) < 0
            low = np.max(p[k, 2] + (at - p[k, 0]) / (q[k, 0] - p[k, 0]) * (q[k, 2] - p[k, 2]))
            assert -0.6 < low - row < 1.8


def test_a_lash_keeps_its_length_and_every_part_grows_with_the_drawing():
    one, two = Face(-1), Face(-1, 2.0)

    def length(piece):
        return np.linalg.norm(np.diff(piece.points.reshape(22, 5, 3)[:, 2, [0, 2]], axis=0), axis=1).sum()

    points, width = SPIKES[0]
    rest = length(one.lids.spike(None, points, width))
    assert abs(length(one.lids.spike(one.shapes["blink"], points, width)) / rest - 1) < 0.01
    assert length(one.lids.spike(one.shapes["blink"], points, width, stiff=False)) / rest > 1.2
    for name in one.shapes:
        for part in PARTS:
            a, b = one.part(part, one.shapes[name]).points, two.part(part, two.shapes[name]).points
            assert np.abs(2 * a - b).max() < (0.02 if part == "spike" else 1e-6), (name, part)
    for part in PARTS[:-1]:
        assert one.part(part, None).points.shape == one.part(part, one.shapes["blink"]).points.shape


def test_the_white_starts_at_the_edge_of_the_line_below_it():
    assert np.allclose(inner_edge([(0, 5), (4, 5), (8, 5)], [2, 2, 1]), [(0, 0.5), (4, 0.5), (8, 0)])
    steep = dict(inner_edge([(0, 0), (4, 4), (8, 8)], [2, 2, 2], lap=0))
    assert np.isclose(steep[4], 2**0.5)
    face = Face()
    top, low = border(face.plate.points)
    corners = np.array(face.eye.opening)
    for a, y in corners[1:6]:
        assert abs(curves.steps(top, a) - y) < 0.6
    for a, y in corners[8:-1]:
        assert abs(curves.steps(low, a) - y) < 0.6
    assert np.array_equal(face.lids.white(None, face.plate.points), face.plate.points)


def test_brows_keep_their_width_on_another_line():
    depth = head()[1]
    line, up = DOLL["BROW"], DOLL["BROWS"]["up"]
    middle, half = brush(line, 9)
    assert half[4] > 0.95 * half.max() and half[36] > 0.99 * half.max() and half[-1] < 0.1 * half.max()
    standing = np.c_[middle, half]
    c, h = carry(standing)
    assert np.allclose(c[[0, -1]], middle[[0, -1]]) and abs(h.max() - half.max()) < 0.01
    c, h = carry(standing, up, wide=1.5)
    assert abs(h.max() / half.max() - 1.5) < 0.01 and np.allclose(c[[0, -1]], np.array(up)[[0, -1]], atol=1e-6)
    left, right = (brow(depth, s, middle, half).points for s in (1, -1))
    assert np.allclose(left * (-1, 1, 1), right) and (left[:, 1] < depth(left[:, 0], left[:, 2])).all()


def test_lines_may_be_arrays_reach_the_corners_and_have_few_points():
    depth, a = head()[1], np.array
    k = eyes.Eye(depth, 1, under=a(UNDER, float), over=a(OVER, float), shut=a(DOLL["SHUT"], float))
    lids = Lids(k, crease=a(FOLD[0], float), lower=a(LID[0], float))
    listed = Lids(eyes.Eye(depth, 1, under=UNDER, over=OVER, shut=DOLL["SHUT"]), crease=FOLD[0], lower=LID[0])
    assert np.array_equal(lids.closed()["under"], listed.closed()["under"])
    # A line that was read all the way to the outer corner ends in the same point as one that stops before it
    half = [(p, y) for p, y in DOLL["HALF"] if p < k.last]
    end = half, [(p, y - 9) for p, y in half]
    longer = [[*line, (k.last, line[-1][1])] for line in end]
    assert lids.pointed(*longer, 281) == lids.pointed(*end, 281)
    for points in ([(103, 248), (123, 236)], [(103, 248), (110, 246), (117, 242), (123, 236)]):
        assert np.isfinite(lids.spike(None, points, 5.0).points).all()
    for points in ([(80, 309), (86, 320)], [(80, 309), (83, 312), (85, 316), (86, 320)]):
        assert np.isfinite(lids.hair(None, points, 2.0).points).all()
    # An eye that never closes needs no closed line for its other shapes
    open_eye = Lids(eyes.Eye(depth, 1, under=UNDER, over=OVER), crease=FOLD[0], lower=LID[0])
    assert np.isfinite(open_eye.lashes(open_eye.closed(DOLL["JOY"])).points).all()
    with pytest.raises(ValueError, match="needs its line"):
        open_eye.closed()
    standing = [(42, 206, 0.4), (66, 196, 2.7), (92, 196, 2.1), (112, 206, 0.2)]
    assert np.allclose(carry(standing, wide=2.0)[1], 2 * carry(standing)[1])
    # A closed outline may name its first point twice, and a lid may reach past both corners
    ring = [(0, 0), (30, -12), (60, 0), (30, 12)]
    assert np.allclose(curves.spline([*ring, ring[0]], True)(0.3), curves.spline(ring, True)(0.3))
    assert np.isfinite(k.lid((k.first - 2, k.last + 2))[0].points).all()


def rim_of(face):
    """The same head with a hole for the eye, and the lids of that skin."""
    p, t = face.grid.reshape(-1, 3), triangles(quads(*face.grid.shape[:2], ring=True))
    front = (p[t][..., 1] < -20).all(axis=1)
    t = t[~(front & inside(face.eye.opening, p[t].mean(axis=1)[:, [0, 2]] * (face.eye.side, 1)))]
    line = curves.resample(face.eye.opening, 900, closed=True) * (face.eye.side, 1)
    p, r = p.copy(), min(loops(t), key=len)
    x, y = line[np.linalg.norm(p[r][:, None, [0, 2]] - line, axis=2).argmin(axis=1)].T
    p[r] = np.stack([x, face.eye.depth(x, y), y], axis=1)
    high = curves.table(inner_edge(*LID, lap=0))
    white = [(a, y - float(high(a))) for a, y in LID[0]]
    lines = Lines(under=UNDER, over=OVER, crease=FOLD[0], white=white, tip=(118, 265), ends=(20, 126), corner=33,
                  crease_in=(50, 108), lower_in=(45, 105))  # fmt: skip
    return p, t, Rim(lines, face.eye.depth, face.eye.side, p, t, at=(73, 274), box=(5, 205, 140, 330)), high


@pytest.mark.parametrize("side", [1, -1])
def test_a_skin_with_real_holes_closes_over_the_eye(side):
    p, t, rim, high = rim_of(Face(side))

    def area(points):
        x, y = points[rim.rim][:, [0, 2]].T
        return 0.5 * abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))

    def shape(name, **more):
        band = DOLL["band"](DOLL[name])
        return dict(band, tip=band["under"][-1][1] - 1, crease=[(a, y + 4) for a, y in FOLD[0]], **more)

    raised = [(a, y - float(high(a))) for a, y in DOLL["RAISED"]]
    half, joy = shape("HALF", white=raised), shape("JOY", shut=True)
    far = (np.abs(p[:, 0]) > 145) | (p[:, 2] > 335) | (p[:, 2] < 200) | (side * p[:, 0] < 0) | (p[:, 1] > 0)
    normal = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])[:, 1]
    for lines, most in ((half, 0.75), (joy, 0.05)):
        move = rim.skin(lines)
        assert not move[far].any() and np.abs(move[rim.rim, 2]).max() > 3
        assert area(p + move) < most * area(p)
        q = p + move
        now = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]])[:, 1]
        away, turned = q[t].mean(axis=1)[:, 0] * side, np.maximum(-0.5 * now * np.sign(normal), 0)
        assert turned[(away > 36) & (away < 110)].sum() < 5  # it folds only in the corners, below the lashes
    fold = rim.stroke(half, *FOLD, goes=rim.with_crease)
    assert fold.points.shape == rim.stroke(None, *FOLD).points.shape
    lowered = fold.points.reshape(60, 5, 3)[30, 2, 2] - rim.stroke(None, *FOLD).points.reshape(60, 5, 3)[30, 2, 2]
    assert abs(lowered - 4) < 0.3
    with pytest.raises(ValueError, match="hole"):
        Rim(rim.lines, rim.depth, side, p, t, at=(73, 350), box=(5, 205, 140, 330))


# ---- The mouth
def mouth_of(k=1.0, kind="grid", **more):
    grid, depth = head(k)
    how = dict(hinge=(0, 300 * k), chin=448 * k, ramp=(0, 60 * k), deep=(10 * k, -70 * k), firm=False, scale=k,
               ink=dict(upper=(2.0 * k, 1.0 * k)))  # fmt: skip
    table = Depth(depth, (-120 * k, 300 * k, 120 * k, 450 * k), h=0.5 * k)
    faces = quads(*grid.shape[:2], ring=True)
    if kind == "grid":
        box = more.pop("box", (-42 * k, 324 * k, 42 * k, 434 * k))
        m = Mouth.on_grid(grid, table, times(LINE, k), box, **dict(how, front=-40 * k, laid="skin", **more))
        return m, Piece(grid.reshape(-1, 3), faces, quad_uv(*grid.shape[:2], ring=True))
    p, f = grid.reshape(-1, 3), triangles(faces)
    m = Mouth.on_mesh(p, f, table, LINE, oval(34, 34, 48, 373, 40), near=2.0, **dict(how, **more))
    return m, Piece(p, f, np.stack([p[:, 0] / 500 + 0.5, p[:, 2] / 500], axis=-1)[f])


@pytest.mark.parametrize("kind", ["grid", "mesh"])
def test_a_mouth_opens_in_a_finished_skin(kind):
    m, plain = mouth_of(kind=kind)
    n, skull = len(plain.points), m.open(plain)
    assert np.array_equal(skull.points[:n], plain.points) and np.array_equal(m.skin(), skull.points)
    f = triangles(skull.faces)
    before, after = loops(triangles(plain.faces)), loops(f)
    assert len(after) == len(before) + 1  # the cut, and nothing else, has opened
    cut = min(after, key=lambda q: np.abs(skull.points[q][:, 2] - 373).max())
    assert len(cut) == m.around
    # The standing face stays where it was, and the cut is closed
    new = skull.points[n:]
    assert np.abs(new[:, 1] - m.depth(new[:, 0], new[:, 2])).max() < 1e-9
    upper, lower = m.edges(None)
    assert np.array_equal(upper, lower)
    x, y = (v.ravel() for v in np.meshgrid(np.linspace(-30, 30, 41), np.linspace(345, 420, 51)))
    assert np.isfinite(over(skull.points, f, x, y)).all()
    counts = {name: len(p.points) for name, p in m.parts().items()}
    for name, lips in MOUTHS.items():
        skin, parts = m.skin(lips), m.parts(lips)
        assert {k: len(p.points) for k, p in parts.items()} == counts
        assert m.turned(lips) < 3, name
        assert np.array_equal(m.points[m.first : m.first + m.around, 0].shape, (m.around,))
        up, low = m.edges(lips)
        assert np.allclose(skin[m.first : m.first + m.half + 1][:, [0, 2]], up)
        back = n - (skin[:n] != skull.points[:n]).any(axis=1).sum()
        assert back == n if not lips.get("jaw") else back > 0.5 * n
        # Nothing but the inside shows between the lips, and it has no gap
        y = up[:, 1] + (low[:, 1] - up[:, 1]) * np.linspace(0, 1, 30)[:, None]
        x, ok = np.broadcast_to(up[:, 0], y.shape), (y > up[:, 1] + 1.0) & (y < low[:, 1] - 1.0)
        if "lower" in lips:
            front = np.min([over(p.points, triangles(p.faces), x[ok], y[ok]) for p in parts.values()], axis=0)
            assert ok.sum() > 100 and np.isfinite(front).all(), name
            assert (front < over(skin, f, x[ok], y[ok])).all(), name
        # The lines lie in front of the skin, all the way
        for line in ("upper", "lower"):
            if max(m.ink_of(lips, line)):
                q = parts[line].points.reshape(90, 5, 3)[2:-2, 2]
                assert (q[:, 1] < over(skin, f, q[:, 0], q[:, 2]) + 1e-6).all(), (name, line)


def test_a_closed_mouth_hides_what_is_in_it():
    m, plain = mouth_of()
    skin, f = m.open(plain).points, None
    f = triangles(m.open(plain).faces)
    for lips in (None, MOUTHS["smile"]):
        now = m.skin(lips)
        for name in ("bag", "teeth", "teeth_low", "tongue"):
            q = m.parts(lips)[name].points
            hit = over(now, f, q[:, 0], q[:, 2])
            assert (q[:, 1] >= hit - 0.35).all(), name
    assert len(skin) == len(m.points)
    faint = m.thin()
    assert (faint[: len(plain.points)] == 1).all() and faint[m.first] == 0 and faint.max() == 1


def test_rings_do_not_fold_and_new_skin_reads_the_same_picture():
    m, plain = mouth_of()
    loose, _ = mouth_of(unfold=False)
    assert loose.turned(MOUTHS["joy"]) > 5 > 1 > m.turned(MOUTHS["joy"])
    p = plain.points
    slope = np.stack([0.002 * p[:, 0] + 0.5, 0.001 * p[:, 2]], axis=-1)
    x = m.points[len(p) :]
    assert np.allclose(m.spread(slope), np.stack([0.002 * x[:, 0] + 0.5, 0.001 * x[:, 2]], axis=-1))
    held, moved = m.open(plain, {"eyeL.half": p + 1.0})
    assert len(moved["eyeL.half"]) == len(held.points) and np.array_equal(moved["eyeL.half"][len(p) :], x)
    with pytest.raises(ValueError, match="skin"):
        m.open(Piece(p[:-1], plain.faces[:1]))
    with pytest.raises(ValueError, match="box"):
        grid, depth = head()
        Mouth.on_grid(grid, m.depth, LINE, (300, 336, 340, 424), front=-40, hinge=(0, 300), chin=448, ramp=(0, 60),
                      deep=(10, -70))  # fmt: skip


def test_the_box_of_a_mouth_is_as_wide_as_it_says_at_the_mouth():
    # The columns of a head run together towards the chin, so a column is far out at the mouth and near below it
    grid = head()[0].copy()
    grid[..., 0] *= np.interp(grid[..., 2], [370, 440], [1, 0.4])
    how = dict(front=-40, hinge=(0, 300), chin=448, ramp=(0, 60), deep=(10, -70), laid="skin", firm=False)
    m = Mouth.on_grid(grid, mouth_of()[0].depth, LINE, (-42, 324, 42, 434), **how)
    i0, i1, j0, j1 = m.block
    middle = (i0 + i1) // 2
    assert 38 < -grid[middle, j0, 0] <= 42 and 38 < grid[middle, j1, 0] <= 42
    assert grid[i0, 90, 2] > 324 and grid[i1, 90, 2] < 434 and np.ptp(grid[[i0, i1], 90, 2]) > 80
    # Flat boxes fold the corners, and a mouth that leaves the box stops the build
    flat = mouth_of(box=(-42, 350, 42, 398))[0]
    assert flat.turned(MOUTHS["joy"]) > 1.5 * mouth_of()[0].turned(MOUTHS["joy"])
    with pytest.raises(ValueError, match="wider than the box"):
        mouth_of(box=(-26, 324, 26, 434))[0].skin(MOUTHS["joy"])


def test_a_mouth_grows_with_the_drawing():
    one, two = mouth_of()[0], mouth_of(2.0)[0]

    def lips(name, k):
        g = times({q: v for q, v in MOUTHS[name].items() if q != "tongue"}, k)
        return dict(g, tongue=times(MOUTHS[name]["tongue"], k)) if "tongue" in MOUTHS[name] else g

    for name in ("joy", "grit", "u"):
        a, b = lips(name, 1.0), lips(name, 2.0)
        assert np.abs(2 * one.skin(a) - two.skin(b)).max() < 0.02, name
        for part, piece in one.parts(a).items():
            assert np.abs(2 * piece.points - two.parts(b)[part].points).max() < 0.05, (name, part)


def test_lines_of_a_mouth_that_was_drawn_askew():
    half = [(0, 374), (8, 375), (17, 371)]
    line = whole(half)
    assert line == [(-17, 371), (-8, 375), (0, 374), (8, 375), (17, 371)]
    askew = [(x + 60, y + 0.1 * x) for x, y in line]
    assert np.allclose(level(askew, 60, 0.1), line)


def test_the_picture_of_the_mouth_has_one_place_for_everything():
    tooth = enamel((200, 100, 100), (255, 250, 245), (230, 220, 220), (90, 60, 60))
    im = interior([(0, (150, 60, 60)), (1, (40, 10, 20))], (tooth, (0, 0, 0), 0.0, 0.5, 0.7),
                  [(0, (240, 130, 120)), (1, (210, 100, 100))], (150, 60, 60), [(0, (80, 40, 40)), (1, (80, 40, 40))],
                  [(0, (170, 70, 70)), (1, (80, 40, 40))])  # fmt: skip
    assert im.shape == (224, 256, 3)

    def at(name, u, v):
        x, y = address(name, u, v)
        return im[int((1 - y) * 224), int(x * 256)]

    assert np.allclose(at("teeth", 0.5, 0.5), (255, 250, 245)) and np.allclose(at("teeth", 0.5, 1.0), (90, 60, 60))
    assert np.allclose(at("upper", 0.3, 0.5), (80, 40, 40)) and np.allclose(
        at("lower", 0.5, 0.5), (170, 70, 70), atol=1
    )
    assert np.allclose(at("bag", 0.5, 0.0), (150, 60, 60)) and np.allclose(at("bag", 0.5, 1.0), (40, 10, 20))


# ---- The iris
def test_an_iris_moves_and_grows_but_never_stretches():
    gaze = DOLL["gaze"]()
    away, row = np.meshgrid(np.linspace(40, 105, 80), np.linspace(246, 302, 70))
    upper, lower = (gaze.sample(lambda a, t=t: curves.steps(t, a)) for t in (UNDER, [(30, 330), (118, 330)]))
    high = upper - 200  # far away: no shadow of the lid
    rest = gaze.look(1)
    assert len(rest) == LOOK
    still = gaze.paint(away, row, high, lower)
    moved = gaze.paint(away + 6, row + 3, high, lower, look=gaze.look(1, iris=(6, 3, 0, 1, 1)))
    inner = np.hypot((away - 73) / 25, (row - 274) / 32) < 0.95
    assert np.abs(still - moved)[inner].max() < 1e-9
    # To the character's left is outwards in the left eye and inwards in the right one. The nose is inwards in both
    assert gaze.look(1, iris=(6, 0, 0, 1, 1))[0] == 79 and gaze.look(-1, iris=(6, 0, 0, 1, 1))[0] == 67
    assert gaze.look(1, iris=(0, 0, 6, 1, 1))[0] == gaze.look(-1, iris=(0, 0, 6, 1, 1))[0] == 67
    # A narrow pupil leaves the ring around the iris alone
    small = gaze.paint(away, row, high, lower, look=gaze.look(1, pupil=(0.6, 0.6)))
    edge = np.hypot((away - 73) / 25, (row - 274) / 32)
    assert np.abs(small - still)[(edge > 0.97)].max() < 0.03 and np.abs(small - still)[edge < 0.4].max() > 0.2
    # The white and the shadow of the lid follow the lid
    lowered = gaze.paint(away, row + 5, upper + 5, lower, look=gaze.look(1, iris=(0, 5, 0, 1, 1)))
    assert np.abs(lowered - gaze.paint(away, row, upper, lower)).max() < 1e-9
    wet = gaze.paint(away, row, upper, lower, wet=1.0)
    assert np.isfinite(wet).all() and np.abs(wet - gaze.paint(away, row, upper, lower)).max() > 0.2


def test_an_eye_comes_back_from_its_record():
    gaze = DOLL["gaze"]()
    other = Gaze.of(gaze.record(), gaze.white.picture, gaze.iris.picture)
    upper, lower = gaze.sample(lambda a: curves.steps(UNDER, a)), gaze.sample(lambda a: 0 * a + 303)
    look = gaze.look(-1, iris=(4, 2, 1, 0.9, 1.1), pupil=(0.8, 0.9), lights=(1, 2, 0.8, 0.7))
    a = gaze.picture(3, upper, lower, look=look, wet=0.7, side=-1)
    assert np.array_equal(a, other.picture(3, upper, lower, look=look, wet=0.7, side=-1))
    assert a.shape == ((322 - 214) * 3, (128 - 22) * 3, 3)
    assert other.record() == gaze.record()
    # On a drawing at twice the scale an eye that looks aside goes twice as far
    box, centre, radii, ends = (tuple(2 * v for v in q) for q in (gaze.box, gaze.centre, gaze.radii, gaze.ends))
    twice = Gaze(box, gaze.white, gaze.iris, centre=centre, radii=radii, pupil=(0, -2, 18, 24), shade=gaze.shade,
                 ends=ends, scale=2.0).record()  # fmt: skip
    assert twice["travel"] == [2 * v for v in gaze.record()["travel"]]
    with pytest.raises(ValueError, match="four lights"):
        Gaze((0, 0, 1, 1), gaze.white, gaze.iris, centre=(0, 0), radii=(1, 1), pupil=(0, 0, 1, 1), shade=[],
             ends=(0, 1), lights=[(0, 0, 1, 1)] * 5)  # fmt: skip


def test_a_tile_is_read_where_its_pixels_are():
    picture = np.arange(4 * 5 * 3, dtype=float).reshape(4, 5, 3)
    tile = Tile(picture, (10.0, 20.0, 20.0, 28.0))  # pixels of 2 by 2
    x, y = np.meshgrid(11 + 2.0 * np.arange(5), 21 + 2.0 * np.arange(4))
    assert np.allclose(tile.at(x, y) * 255, picture)
    assert np.allclose(tile.at(12.0, 21.0) * 255, picture[0, :2].mean(axis=0))
    assert np.allclose(tile.at(-99.0, 999.0) * 255, picture[-1, 0])
    field = pen.Field.over((0, 0, 8, 6), 2, (1, 2, 3))
    assert np.allclose(Tile.of(field).box, (0, 0, 8, 6))
