"""What is worn is fitted to what lies under it. Every shape here is made by a formula, so that the answer is known."""

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy import ndimage as N

from daedalus.craft.fitting import Band, Reach, Sight, clear, dense, stand_off, taut
from daedalus.craft.pieces import Piece, quads
from daedalus.craft.relief import Relief
from daedalus.craft.trims import tube
from daedalus.drawn import chains, maps, things
from daedalus.drawn.solids import bring_out, cushion, gear, lay_on, placed

# Half the width and the depth of an oval head, and where its axis stands
HEAD, BACK = np.array([116.0, 138.0]), 24.0
FRONT, LEFT = (0, -1), (1, 0)


def oval(angle, out=0.0):
    """Points around the head: angle 0 in front, 90 on the character's left."""
    a = np.radians(angle)
    return np.stack([(HEAD[0] + out) * np.sin(a), BACK - (HEAD[1] + out) * np.cos(a)], axis=-1)


def head(bumps=0.0):
    """The surface of the head from row 40 to 300. bumps: how far its locks stand out."""
    angle, row = np.meshgrid(np.arange(0, 360, 3.0), np.arange(40, 301, 5.0))
    out = bumps * (0.5 + 0.5 * np.cos(np.radians(12 * angle)) * np.cos(row / 17))
    p = np.concatenate([oval(angle, out), row[..., None]], axis=-1)
    return Piece(p.reshape(-1, 3), quads(*angle.shape, ring=True))


@pytest.fixture(scope="module")
def bumpy():
    piece = head(8.0)
    return dense(piece.points, piece.faces, 1.5)


def test_a_surface_is_filled_with_points_that_lie_on_it():
    square = np.array([[0, 0, 0], [9, 0, 0], [9, 0, 6], [0, 0, 6]], float)
    p = dense(square, np.array([[0, 1, 2, 3]]), 1.0)
    assert np.allclose(p[:, 1], 0) and p[:, [0, 2]].min() == 0 and np.allclose(p.max(0), [9, 0, 6])
    grid = np.stack(np.meshgrid(np.arange(0, 9.1, 0.5), np.arange(0, 6.1, 0.5)), -1).reshape(-1, 2)
    gap = np.linalg.norm(grid[:, None] - p[None, :, [0, 2]], axis=2).min(1)
    assert gap.max() < 1.0


def test_the_reach_of_a_surface_is_never_less_than_a_point_of_it(bumpy):
    reach = Reach([bumpy[::2], bumpy[1::2]], (0.0, BACK))
    over = -reach.above(bumpy)
    assert over.min() >= -1e-9 and np.median(over) < 3.0
    angle, out = reach.polar(bumpy)
    np.testing.assert_allclose(reach.at(angle, out, bumpy[:, 2]), bumpy, atol=1e-9)
    # Where nothing was it says what is next to it, and that nothing was there
    part = bumpy[(np.abs(reach.polar(bumpy)[0] - 200) > 15) & (bumpy[:, 2] < 200)]
    some = Reach(part, (0.0, BACK))
    assert not some.covers(200, 120) and some.covers(100, 120) and not some.covers(100, 250)
    assert abs(float(some(200, 120)) - float(reach(200, 120))) < 14


def test_a_string_bridges_hollows_and_touches_what_stands_out():
    circle = np.full(360, 100.0)
    np.testing.assert_allclose(taut(circle), 100, atol=0.01)
    dent = circle.copy()
    dent[60:121] = 70
    pulled = taut(dent)
    assert (pulled >= dent - 1e-9).all()
    assert pulled[90] == pytest.approx(100 * np.cos(np.radians(31)), abs=0.01)  # the chord from side to side
    np.testing.assert_allclose(pulled[180:300], 100, atol=0.01)


@pytest.mark.parametrize("smooth", [1.0, 4.0, 10.0])
def test_a_band_stays_clear_of_everything_and_hangs_plumb(bumpy, smooth):
    angle = np.arange(360.0)
    band = Band(Reach(bumpy, (0.0, BACK)), 120 + 25 * np.cos(np.radians(angle)), gap=2.0, deep=30, smooth=smooth)
    near = Reach(bumpy, (0.0, BACK), step=1.0, turn=1.0)
    for drop in (0, 10, 30):
        assert near.above(band.at(angle, drop)).min() > 1.0  # between the points it was made of too
    line, low = band.at(angle), band.at(angle, 30.0)
    out = near.polar(low)[1] - near.polar(line)[1]
    assert out.min() > -1e-6 and np.median(out) < 6  # straight down, or further out where something is in its way
    np.testing.assert_allclose(line[:, 2], 120 + 25 * np.cos(np.radians(angle)), atol=1e-9)
    way = band.place(np.arange(-400.0, 800.0, 7.0))
    np.testing.assert_allclose(band.angle(way), np.arange(-400.0, 800.0, 7.0), atol=1e-6)
    assert band.length == pytest.approx(
        np.linalg.norm(np.diff(band.at(np.arange(361.0)), axis=0), axis=1).sum(), 0.01
    )
    with pytest.raises(ValueError, match="90 directions"):
        Band(near, np.zeros(36))


def test_layers_come_out_and_keep_their_order(bumpy):
    reach = Reach(bumpy, (0.0, BACK))
    out = np.linspace(80, 200, 61)
    line = reach.at(37.0, out, 150.0)
    moved = clear(line, reach, gap=1.5, soft=4.0)
    far = reach.polar(moved)[1]
    assert (np.diff(far) > 0).all() and reach.above(moved).min() > 1.5
    np.testing.assert_allclose(moved[reach.above(line) > 40], line[reach.above(line) > 40], atol=0.01)
    rows = np.stack(
        [reach.at(np.array([30.0, 40.0, 50.0]), 100.0, 150.0), reach.at(np.array([30.0, 40, 50]), 190.0, 150.0)]
    )
    whole = clear(rows, reach, sections=True)
    push = np.linalg.norm(whole - rows, axis=2)
    np.testing.assert_allclose(push, push[:, :1].repeat(3, 1), atol=1e-9)  # a row keeps its shape
    assert push[0, 0] > 15 and push[1, 0] < 0.01


def test_a_stiff_thing_comes_forward_as_far_as_it_has_to(bumpy):
    sight = Sight(bumpy, FRONT)
    p = np.column_stack([np.linspace(-10, 10, 21), np.full(21, -90.0), np.full(21, 150.0)])
    assert sight.above(p).max() < 0
    for share in (0.0, 0.25):
        moved = p + stand_off(p, sight, gap=1.0, share=share) * sight.way
        assert np.mean(sight.above(moved) < 1.0 - 1e-9) <= share
    assert stand_off(p - [0, 200, 0], sight) == 0
    assert np.isinf(sight.above(np.array([[400.0, 0, 150]]))).all()  # nothing behind it
    np.testing.assert_allclose(Sight(bumpy, LEFT).way, [1, 0, 0])


def test_an_ornament_that_was_drawn_in_front_comes_out_of_the_hair():
    piece = head()
    hair = dense(piece.points, piece.faces, 2.0)

    def patch(half, back):
        """A flat plate that looks to the front, half the width it has, and how far back it lies."""
        x, z = np.meshgrid(np.linspace(-half, half, 41), np.linspace(130, 170, 9))
        p = np.stack([x, 0 * x + back, z], axis=-1).reshape(-1, 3)
        f = quads(9, 41)
        a, b, c = p[f[0, :3]]
        assert np.cross(b - a, c - a)[1] > 0  # outward is minus the cross product, because rows run down
        return Piece(p, f)

    def hanging(x, back):
        """Hair that hangs in front of the head: how far it comes forward at every place across."""
        x, z = np.meshgrid(np.asarray(x, float), np.arange(100, 200.0))
        return np.stack([x, 0 * x + back(x), z], axis=-1).reshape(-1, 3)

    def moved(piece, *hairs, ways=(FRONT, FRONT)):
        by = bring_out(piece, [Sight([hair, *hairs], way) for way in ways]).points - piece.points
        np.testing.assert_allclose(np.ptp(by, axis=0), 0, atol=1e-9)  # it is stiff
        return by[0]

    on = Sight([hair], FRONT)
    small, wide = patch(12, -100.0), patch(70, -100.0)
    for one, share in ((small, 0.05), (wide, 0.03)):
        up = on.above(one.points + moved(one))
        assert np.mean(up < 1.0) <= share and up.min() > -3
    assert not moved(patch(12, 60.0)).any()  # that was drawn behind the head
    # A strand that hangs free in front of a part of it says nothing about where it is, although it hangs less than `most`
    # before an ornament that has come out
    for back, one in ((-190, small), (-190, wide), (-158, wide)):
        strand = hanging(np.arange(-14, -9 if one is small else 5), lambda x, back=back: back)
        np.testing.assert_allclose(moved(one, strand), moved(one), atol=4)
    # What hides more than a half is the hair that a wide one is pinned to. An earring stays at the ear
    curtain = hanging(np.arange(-80, 81), lambda x: -170 - 0.2 * np.abs(x))
    assert not moved(small, curtain).any()
    assert np.mean(Sight([hair, curtain], FRONT).above(wide.points + moved(wide, curtain)) < 1.0) <= 0.03
    # An earring that turns to the side comes out to the side first, whatever hangs before it in the front view
    ear = patch(8, 0.0)
    ear = Piece(ear.points[:, [1, 0, 2]] * [-1, 1, 1] + [100.0, 24.0, 0], ear.faces)
    out = moved(ear, ways=(LEFT, FRONT))
    assert out[0] > 14 and abs(out[1]) < 1e-9


def test_the_back_of_an_ornament_may_lie_in_the_hair():
    piece = head()
    sight = Sight([dense(piece.points, piece.faces, 2.0)], FRONT)
    y, x = np.mgrid[0:80, 0:80]
    disc = np.clip(24.5 - np.hypot(x - 40, y - 40), 0, 1)
    told = maps.paint(np.full((80, 80, 3), 120.0), disc, -20.0, 130.0, 0.5)
    flower = cushion(told, (0.0, -80.0), 0.0)
    thick = np.ptp(flower.points[:, 1])
    assert sight.above(flower.points).max() < 0  # it was put into the hair as a whole
    out = sight.above(bring_out(flower, [sight, sight]).points)
    # What is seen lies on the hair, as a flower does that is pinned to it. It does not float before it
    assert 0.5 * thick < out.max() < 0.75 * thick + 2 and out.min() < -0.25 * thick


def test_a_relief_passes_through_the_places_that_were_measured():
    at, move = [(20, 100), (34, 112), (60, 80)], [5.0, 3.0, -2.0]
    soft = Relief(at, move, (18, 22), hold=[(0, 100), (0, 78)], mirror=True)
    np.testing.assert_allclose(soft(*np.transpose(at)), move, atol=1e-9)
    np.testing.assert_allclose(soft(-np.array([20, 34, 60]), [100, 112, 80]), move, atol=1e-9)
    np.testing.assert_allclose(soft([0, 0], [100, 78]), 0, atol=1e-9)
    assert abs(float(soft(200, 300))) < 1e-9 and soft(np.zeros((3, 4)), 100.0).shape == (3, 4)
    one = Relief([(0, 0)], 4.0, [(10, 20)])
    np.testing.assert_allclose(one([10, 0, 20], [0, 20, 0]), 4 * np.exp([-1.0, -1.0, -4.0]))
    with pytest.raises(ValueError, match="too close"):
        Relief([(20, 100), (20.05, 100)], [5, -5], 20)
    with pytest.raises(ValueError, match="above 0"):
        Relief([(20, 100)], 5, 0)


# A chain around the oval head with a pendant every 20 degrees, as somebody would draw it from the front and the left
CORD, HANG, EVERY = 3.0, 16.0, 20
TONE = (40, 190, 60)


def row_at(angle):
    return 130 + 18 * np.cos(np.radians(angle))


def seen_from_axis(angle):
    """The direction of a place of the oval, which is not the angle that it was made with."""
    x, y = oval(angle).T
    return np.degrees(np.arctan2(x, BACK - y)) % 360


def drawn(
    view, *, cut=None, big=None, cover=None, noise=0.0, cord=CORD, hang=tuple(range(-80, 181, EVERY)), lower=0
):
    """Colours and alpha on the grid of `things`: what one view shows of the chain. cut: the angle of a pendant of
    which half is missing. big: of one that is larger. cover: angles behind something else. cord: how wide it is. hang:
    the angles of the pendants. lower: how many rows it lies lower."""
    k, (left, top, right, bottom) = 4, things.BOX
    size = round((right - left) / things.STEP), round((bottom - top) / things.STEP)
    im = Image.new("L", [k * n for n in size])
    pen = ImageDraw.Draw(im)

    def on(x, y):
        return (np.stack([x - left, y - top], axis=-1) + 0.5 * things.STEP) * k / things.STEP

    angle = np.arange(-80, 80.5) if view == "front" else np.arange(8, 180.5)
    seen = [a for a in angle if cover is None or not cover[0] < a < cover[1]]
    axis = 0 if view == "front" else 1
    shift = lower + (0.0 if view == "front" else noise)
    for start in np.split(np.array(seen), np.flatnonzero(np.diff(seen) > 1.5) + 1):
        p = on(oval(start, 3.0)[:, axis], row_at(start) + shift)
        pen.line([tuple(q) for q in p], fill=255, width=round(cord * k / things.STEP), joint="curve")
    for a in hang:
        if a not in seen:
            continue
        x, y = oval(a, 3.0)[axis], row_at(a) + shift
        size = 1.5 if a == big else 1.0
        t = np.linspace(0, 2 * np.pi, 40)
        drop = np.stack([x + 4.5 * size * np.sin(t), y + HANG * size * (0.62 - 0.38 * np.cos(t))], axis=-1)
        if a == cut:
            drop = drop[drop[:, 1] < y + 0.55 * HANG]
        pen.polygon([tuple(q) for q in on(*drop.T)], fill=255)
        pen.line([tuple(q) for q in on(np.array([x, x]), np.array([y, y + 0.5 * HANG]))], fill=255, width=2 * k)
    a = np.asarray(im.resize([round(im.width / k), round(im.height / k)], Image.Resampling.BOX), float) / 255
    return np.broadcast_to(np.array(TONE, float), (*a.shape, 3)), a


def places():
    """Where the pixels of a layer lie on the table."""
    return np.meshgrid(*(np.arange(*things.BOX[i::2], things.STEP) for i in (0, 1)))


def ribbon(view, cord):
    """A wide ribbon without pendants, with round ends as they are drawn where it turns away."""
    angle = np.arange(-88, 88.5) if view == "front" else np.arange(8, 172.5)
    across = oval(angle, 3.0)[:, 0 if view == "front" else 1]
    order, (x, y) = np.argsort(across), places()
    off = np.abs(y - np.interp(x, across[order], row_at(angle[order])))
    beyond = np.maximum(np.maximum(across.min() - x, x - across.max()) + 0.5 * cord, 0)
    a = (np.hypot(beyond, off) < 0.5 * cord).astype(float)
    return np.where(a[..., None] > 0, TONE, (30.0, 20, 40)), a


def striped(layer, cord):
    """The same ribbon with a dark line around it and a pale stripe along its middle."""
    c, a = layer
    deep = N.distance_transform_edt(a > 0.5) * things.STEP
    c = np.where((deep > 0.32 * cord)[..., None], (240.0, 235, 220), c)
    return np.where(((deep > 0) & (deep < 1.8))[..., None], (30.0, 20, 40), c), a


def bead(layer, across, row, half, tone=(230, 120, 90)):
    """The same layer with a round thing in another colour on it, with a dark line around that. half: half its width and
    its height."""
    (c, a), (x, y) = (np.array(v, float) for v in layer), places()
    x, y, half = x - across, y - row, np.asarray(half, float)
    on = np.hypot(x / half[0], y / half[1]) < 1
    c[on], a[on] = (30, 20, 40), 1.0
    c[np.hypot(x / (half[0] - 1.5), y / (half[1] - 1.5)) < 1] = tone
    return c, a


def flower(layer, across, row, size, flat=1.0):
    """The same layer with a flower on it: five petals, `size` from its middle to their tips. flat: how wide it looks."""
    for turn in np.radians(np.arange(180, 540, 72)):
        at = across + 0.56 * size * flat * np.sin(turn), row + 0.56 * size * np.cos(turn)
        layer = bead(layer, *at, (0.44 * size * flat, 0.44 * size))
    return bead(layer, across, row, (0.3 * size * flat, 0.3 * size), (250, 210, 110))


def share(paint, tone):
    """How much of what is painted has that colour."""
    on = maps.cover(paint["edge"], paint["box"], 4.0) > 0.9
    c = maps.painted(paint, 4.0)[: on.shape[0], : on.shape[1]][on]
    return (np.linalg.norm(c - tone, axis=1) < 40).mean()


def read_chain(front, left):
    found = things.charms(front, left)
    assert [q["kind"] for q in found] == ["chain"]  # one, however many pieces it was drawn in
    return found[0]


def ring_of(q, hair):
    return chains.Ring(chains.Strand(q["paint"]), [chains.Strand(v) for v in q["sides"]], hair)


@pytest.fixture(scope="module")
def under():
    piece = head()
    return Reach(dense(piece.points, piece.faces, 2.0), (0.0, BACK))


@pytest.fixture(scope="module")
def ring(under):
    q = read_chain(drawn("front", cut=40, big=0), drawn("left", noise=6.0))
    front, sides = chains.Strand(q["paint"]), [chains.Strand(p) for p in q["sides"]]
    return q, front, sides, chains.Ring(front, sides, under)


def test_a_chain_that_two_views_show_becomes_one_closed_ring(under, ring):
    q, front, sides, chain = ring
    assert len(q["sides"]) == 1 and front.thick == pytest.approx(CORD, abs=1.0)
    assert chain.closed and chain.shown.all()
    places = chain.places()
    angle = np.sort(chain.band.angle([p[0] for p in places]) % 360)
    assert len(places) == 360 // EVERY
    gap = (angle[:, None] - seen_from_axis(np.arange(0, 360, EVERY)) + 180) % 360 - 180
    assert np.abs(gap).min(1).max() < 3  # each hangs where it was drawn
    # The two drawings lie 6 rows apart. The ring runs between them, without a step
    line, turn = chain.band.row, np.arange(360.0)
    off = np.interp(seen_from_axis(turn), turn, line) - row_at(turn)
    assert off.min() > -2 and off.max() < 8 and np.abs(np.diff(np.r_[line, line[0]])).max() < 0.7


def test_a_pendant_with_a_fault_is_replaced_and_a_larger_one_stays(ring):
    _, front, _, chain = ring
    by_place = {round(float(chain.facing(q.at)) / EVERY) * EVERY: q for q in front.pendants}
    assert not by_place[40].whole and by_place[20].whole and by_place[20].plain
    assert by_place[0].whole and not by_place[0].plain
    hangs = {round(float(chain.band.angle(p[0]))) // EVERY * EVERY: p[2] for p in chain.places()}
    assert sum(q is by_place[0] for q in hangs.values()) == 1  # one that is meant to be larger is not repeated
    assert not any(q is by_place[40] for q in hangs.values())


def test_a_chain_lies_on_what_it_is_worn_on(under, ring):
    q, *_ = ring
    piece, picture = chains.chain(ring_of(q, under))
    out = under.above(piece.points)
    assert out.min() > -1.0 and out.max() < 16
    assert np.isfinite(piece.points).all() and piece.uv.min() >= 0 and piece.uv.max() <= 1
    at = np.stack([(1 - piece.uv[..., 1]) * picture.shape[0], piece.uv[..., 0] * picture.shape[1]], -1).astype(int)
    seen = picture[tuple(np.minimum(at.reshape(-1, 2), np.array(picture.shape[:2]) - 1).T)]
    np.testing.assert_allclose(np.median(seen, axis=0), TONE, atol=3)


def test_a_chain_ends_where_something_is_worn_on_top_of_it(under, ring):
    q, front, sides, _ = ring
    way = tube(np.array([[*oval(80, 14.0), 120.0], [*oval(80, 14.0), 170.0]]), 22.0, 16)
    over = Reach(dense(way.points, way.faces, 2.0), (0.0, BACK))
    chain = chains.Ring(front, sides, under).under(over)
    hidden = np.flatnonzero(~chain.free)
    assert 70 < hidden.mean() < 90 and 10 < len(hidden) < 40
    # The cord goes down under it and runs on a little: from another side its end would show
    missing = np.flatnonzero(~chain.shown)
    assert missing[0] - hidden[0] == hidden[-1] - missing[-1] == chains.UNDER
    way = np.flatnonzero(chain.shown & ~chain.free)
    assert over.above(chain.band.at(way, lift=chain.height(way) + 0.5 * front.thick)).max() < 0.5
    assert chain.height(hidden.mean() + 180) == chain.lift
    places = chain.places()
    angle = chain.band.angle([p[0] for p in places]) % 360
    assert not any(hidden[0] < a < hidden[-1] for a in angle)
    ends, closed = chain.cords(places)[0]
    assert not closed and len(chain.cords(places)) == 1
    assert ends[-1] - ends[0] < chain.band.length * (1 - 10 / 360)


def test_a_chain_does_not_sink_into_the_hair_before_a_petal_that_lies_in_it(under, ring):
    """The tip of the petal lies 8 deep in the hair. The rest of it comes out from 57 degrees on."""
    _, front, sides, _ = ring
    angle, row = np.meshgrid(np.arange(40, 101, 2.0), np.arange(96, 196, 4.0))
    petal = under.at(angle, under(angle, row) + 28 * (angle - 57) / 60, row)
    over = Reach(petal.reshape(-1, 3), (0.0, BACK), step=4.0)
    chain = chains.Ring(front, sides, under).under(over)
    assert over.covers(42, row_at(42)) and chain.free[:55].all()
    on = np.flatnonzero(chain.shown)
    inner, outer = (chain.band.at(on, chain.half, chain.height(on) + s * chain.half) for s in (-1, 1))
    assert under.above(inner).min() > 0.5
    last = on[on < 80].max()  # and there it lies under the petal
    assert 57 < last < 70 and over.above(outer)[on == last] < 1


def test_a_chain_that_only_the_front_shows_ends_at_the_sides(under):
    front = drawn("front")
    q = read_chain(front, (front[0], 0 * front[1]))
    assert q["sides"] == []
    chain = chains.Ring(chains.Strand(q["paint"]), [], under)
    assert not chain.closed and not chain.shown[120:240].any() and chain.shown[:70].all()
    angle = np.abs((chain.band.angle([p[0] for p in chain.places()]) + 180) % 360 - 180)
    assert len(angle) >= 7 and angle.max() < 95


def test_a_ribbon_lies_flat_on_the_hair_from_edge_to_edge():
    q = read_chain(drawn("front", cord=18.0, hang=()), drawn("left", cord=18.0, hang=()))
    slope = head()  # hair that stands out further and further towards its lower end
    p = slope.points - [0, BACK, 0]
    p[:, :2] *= 1 + (p[:, 2:] - 130) / 170
    hair = Reach(dense(p + [0, BACK, 0], slope.faces, 2.0), (0.0, BACK))
    ring = ring_of(q, hair)
    assert ring.closed and not ring.places()
    piece, _ = chains.chain(ring)
    angle, _ = hair.polar(piece.points)
    drop = piece.points[:, 2] - np.interp(angle, np.arange(361), np.r_[ring.band.row, ring.band.row[0]])
    near = [np.ptp(drop[np.abs(angle - a) < 4]) for a in range(20, 341, 20)]
    np.testing.assert_allclose(near, 18, atol=1.5)
    out = hair.above(piece.points)
    assert out.min() > -1 and out.max() < 15  # the upper edge of one that stands upright would be 14 further off


def test_what_hangs_alone_from_one_side_is_not_mirrored(under):
    q = read_chain(drawn("front", hang=()), drawn("left", hang=(100,)))
    chain = ring_of(q, under)
    assert chain.closed
    ((way, _, _, mirrored),) = chain.places()
    assert not mirrored and abs(float(chain.band.angle(way)) - seen_from_axis(100)) < 3
    # Nor does the one in front keep it away
    q = read_chain(drawn("front", hang=(0,)), drawn("left", hang=(100,)))
    chain = ring_of(q, under)
    assert len(chain.places()) == 2


@pytest.mark.parametrize(("cord", "half"), [(3.0, 5), (3.0, 9), (3.0, 15), (3.0, 26), (15.0, 13), (15.0, 26)])
def test_what_is_worn_in_the_middle_of_a_chain_does_not_cut_it(under, cord, half):
    front, left = drawn("front", cord=cord, hang=()), drawn("left", cord=cord, hang=())
    row, tone = row_at(0), (230, 120, 90)
    found = things.charms(
        bead(front, 0.0, row, (half, half)), bead(left, oval(0, 3.0)[1], row, (0.3 * half + 2, half))
    )
    *worn, chain = found
    assert chain["kind"] == "chain" and np.ptp(chain["paint"]["box"][::2]) > 220
    ring = ring_of(chain, under)
    assert ring.closed and ring.shown.all()  # what lies before it in both drawings does not end it
    assert np.abs(ring.band.row[0] - row_at(0) + 0.5 * cord).max() < 3
    if cord < 6 and half < 18:  # a stone of a thin chain is one of its parts
        assert not worn
        return
    (stone,) = worn
    assert stone["kind"] == "cushion" and stone["at"][1] is None and abs(stone["at"][0]) < 1
    assert stone["wide"][0] == pytest.approx(2 * half, abs=2)
    # Each of them has its own colours, also where they met
    for q, own, other in ((stone, tone, TONE), (chain, TONE, tone)):
        assert share(q["paint"], other) < 0.002 and share(q["paint"], own) > 0.5


@pytest.mark.parametrize("cord", [3.0, 15.0, 30.0])
@pytest.mark.parametrize("leaf", [(16.0, 32.0), (-18.0, -28.0)])
def test_a_loose_leaf_beside_a_flower_cuts_no_ring_and_goes_with_the_flower(cord, leaf):
    front, left = (drawn(view, cord=cord, hang=()) for view in ("front", "left"))
    row = row_at(0)
    layer = bead(flower(front, 0.0, row, 26), leaf[0], row + leaf[1], (7, 4))
    worn, chain = sorted(things.charms(layer, left), key=lambda q: q["kind"], reverse=True)
    assert (worn["kind"], chain["kind"]) == ("cushion", "chain") and "sides" in chain
    assert worn["at"] == [pytest.approx(0, abs=6), None] and np.ptp(chain["paint"]["box"][::2]) > 220


@pytest.mark.parametrize(("dx", "dy"), [(26, 24), (-26, 24), (28, 20)])
def test_a_leaf_as_thick_as_the_ribbon_goes_with_the_flower_as_a_whole(dx, dy):
    front, left = (ribbon(view, 20.0) for view in ("front", "left"))
    worn, chain = things.charms(bead(flower(front, 0.0, row_at(0), 26), dx, row_at(0) + dy, (6, 10)), left)
    assert (worn["kind"], chain["kind"]) == ("cushion", "chain") and "sides" in chain
    # The flower alone is 51 wide
    assert np.ptp(worn["paint"]["box"][::2]) > 56 and share(chain["paint"], (230, 120, 90)) < 0.002


def test_what_has_no_two_pixels_alike_has_a_colour_too():
    many = np.stack(np.meshgrid(*3 * [np.arange(0, 256, 16.0)]), axis=-1).reshape(-1, 3)
    assert len(things.tones(many)) and np.isfinite(things.far(many, things.tones(many))).all()


def test_a_leaf_that_lies_under_the_end_of_a_cord_does_not_take_its_place(under):
    (_, y), row = oval(90, 3.0), row_at(90)
    front, left = (drawn(view, cord=8.0, hang=()) for view in ("front", "left"))
    layer = bead(flower(left, y, row, 36), y + 44, row + 24, (3, 10))
    chain = next(q for q in things.charms(front, layer) if "sides" in q)
    # The two long stretches of it are its parts, and the leaf is none
    assert [np.ptp(v["box"][::2]) > 90 for v in chain["sides"]] == [True, True] and ring_of(chain, under).closed


def test_a_stone_on_the_edge_of_a_cord_does_not_cut_it_and_keeps_no_end_of_it():
    row = row_at(0)

    def read(cord, up, half):
        front, left = (drawn(view, cord=cord, hang=()) for view in ("front", "left"))
        side = bead(left, oval(0, 3.0)[1], row - up, (0.3 * half + 2, half))
        return things.charms(bead(front, 0.0, row - up, (half, half)), side)

    chain = read(3.0, 8.0, 9.0)[-1]  # it stands on a thin one
    assert chain["kind"] == "chain" and np.ptp(chain["paint"]["box"][::2]) > 220
    stone, chain = read(12.0, 6.0, 11.0)
    assert (stone["kind"], chain["kind"]) == ("cushion", "chain") and np.ptp(chain["paint"]["box"][::2]) > 220
    assert stone["wide"][0] == pytest.approx(22, abs=3) and share(chain["paint"], (230, 120, 90)) < 0.002


@pytest.mark.parametrize("cord", [8.0, 12.0, 13.0, 20.0])
def test_pendants_are_a_part_of_the_band_that_they_hang_from(cord):
    q = read_chain(drawn("front", cord=cord), drawn("left", cord=cord))
    assert len(q["sides"]) == 1


@pytest.mark.parametrize("cord", [20.0, 36.0, 56.0])
def test_a_wide_band_goes_around_the_head(under, cord):
    q = read_chain(ribbon("front", cord), ribbon("left", cord))
    ring = ring_of(q, under)
    assert ring.closed and 2 * ring.half == pytest.approx(cord, abs=2)
    # Its colours come from where it is as wide as that, and not from its round ends
    for strand in (ring.front, *ring.sides):
        (a, b), box = strand.stretches()[0], strand.paint["box"]
        assert box[0] + 0.45 * cord < a < b < box[2] - 0.45 * cord


def test_a_flower_whose_edge_is_seen_in_front_is_read_apart_from_a_wide_band(under):
    (x, y), row = oval(70, 3.0), row_at(70)
    front, left = flower(ribbon("front", 44.0), x, row, 44, 0.4), flower(ribbon("left", 44.0), y, row, 44)
    worn, chain = things.charms(front, left)
    assert (worn["kind"], chain["kind"]) == ("cushion", "chain") and worn["view"] == "left"
    assert worn["at"] == [pytest.approx(x, abs=4), pytest.approx(y, abs=4)]
    np.testing.assert_allclose(np.array(worn["paint"]["box"])[[1, 3]], (row - 44, row + 44), atol=5)  # to its tips
    assert len(chain["sides"]) == 2 and ring_of(chain, under).closed
    for paint in (chain["paint"], *chain["sides"]):
        assert share(paint, (230, 120, 90)) < 0.02 and share(paint, TONE) > 0.9
    assert share(worn["paint"], TONE) < 0.05


@pytest.mark.parametrize(
    ("cord", "size", "angle"),
    [(30.0, 26, 0), (44.0, 34, 0), (20.0, 37, 0), (44.0, 38, 15), (30.0, 30, 35), (30.0, 33, 70)],
)
def test_a_flower_keeps_the_petals_that_do_not_leave_its_ribbon(under, cord, size, angle):
    (x, y), row, a = oval(angle, 3.0), row_at(angle), np.radians(angle)
    front, left = (striped(ribbon(view, cord), cord) for view in ("front", "left"))
    front = flower(front, x, row, size, np.cos(a))
    if angle > 20:
        left = flower(left, y, row, size, np.sin(a))
    worn, chain = things.charms(front, left)
    assert (worn["kind"], chain["kind"]) == ("cushion", "chain") and ring_of(chain, under).closed
    assert worn["at"] == [pytest.approx(x, abs=4), pytest.approx(y, abs=4) if angle > 20 else None]
    # From petal to petal, with a little of the ribbon beside them. Nothing of them stays with the ribbon
    box, flat = np.reshape(worn["paint"]["box"], (2, 2)), np.sin(a) if worn["view"] == "left" else np.cos(a)
    assert np.ptp(box, axis=0) == pytest.approx((1.95 * size * flat + 3, 1.9 * size + 3), abs=6)
    assert share(chain["paint"], (230, 120, 90)) < 0.005 and share(worn["paint"], (240, 235, 220)) < 0.03


def test_a_flower_whose_petals_run_along_the_edge_of_a_wide_ribbon_is_no_part_of_it(under):
    front, left = (ribbon(view, 44.0) for view in ("front", "left"))
    worn, chain = things.charms(flower(front, 0.0, row_at(0) - 8, 39.1), left)
    assert (worn["kind"], chain["kind"]) == ("cushion", "chain") and ring_of(chain, under).closed
    assert np.ptp(worn["paint"]["box"][::2]) == pytest.approx(1.95 * 39.1, abs=6)


@pytest.mark.parametrize("angle", [50, 55])
def test_a_wide_ribbon_goes_on_behind_a_flower_that_hides_its_end(under, angle):
    (x, y), row, a = oval(angle, 3.0), row_at(angle), np.radians(angle)
    front = flower(ribbon("front", 40.0), x, row, 50, np.cos(a))
    worn, chain = things.charms(front, flower(ribbon("left", 40.0), y, row, 50, np.sin(a)))
    assert worn["at"] == [pytest.approx(x, abs=8), pytest.approx(y, abs=8)]
    assert chain["paint"]["box"][2] < 90 and ring_of(chain, under).closed  # short in front, but a ring


def test_a_flower_on_a_ribbon_is_read_apart_from_it(under):
    front, left = (drawn(view, cord=15.0, hang=()) for view in ("front", "left"))
    (x, y), row = oval(60, 3.0), row_at(60)
    worn, chain = things.charms(bead(front, x, row, (14, 24)), bead(left, y, row, (24, 24)))
    assert (worn["kind"], chain["kind"]) == ("cushion", "chain") and worn["view"] == "left"
    # In front the ribbon ends right beside it. Such a short end stays with the flower
    assert worn["at"] == [pytest.approx(x, abs=3), pytest.approx(y, abs=1)]
    assert worn["wide"] == [pytest.approx(28, abs=4), pytest.approx(48, abs=2)]
    assert len(chain["sides"]) == 2  # the side view shows the ribbon before the flower and behind it
    ring = ring_of(chain, under)
    assert ring.closed and ring.shown.all()
    # A chain that passes in front of the flower is a part of what is painted there
    over = drawn("left", hang=())
    c, a = bead((over[0], 0 * over[1]), y, row, (24, 24))
    c[over[1] > 0.5] = TONE
    worn, *_ = things.charms(bead(front, x, row, (14, 24)), (c, np.maximum(a, over[1])))
    assert share(worn["paint"], TONE) > 0.04


def test_a_flower_keeps_the_tassel_that_hangs_from_it_by_a_string():
    (x, y), none = places(), (drawn("front")[0], 0 * drawn("front")[1])

    def layer(across):
        c, a = bead(bead(none, across, 130.0, (24, 24)), across, 225.0, (9, 26), (120, 80, 200))
        string = (np.abs(x - across) < 1.6) & (y > 152) & (y < 201)
        c[string], a[string] = TONE, 1.0
        return c, a

    (q,) = things.charms(layer(110.0), layer(30.0))
    assert q["kind"] == "cushion"
    np.testing.assert_allclose(np.array(q["paint"]["box"])[[1, 3]], (106, 251), atol=3)


def test_what_the_side_view_alone_shows_is_worn_too():
    none = drawn("front")[0], 0 * drawn("front")[1]
    (q,) = things.charms(none, bead(none, 40.0, 140.0, (20, 22)))
    assert (q["kind"], q["view"], q["at"][0], q["turn"]) == ("cushion", "left", None, 90.0)
    assert q["at"][1] == pytest.approx(40, abs=1) and q["wide"][1] == pytest.approx(40, abs=2)
    # The same thing drawn a little higher in front is not worn twice
    (q,) = things.charms(bead(none, 110.0, 118.0, (12, 22)), bead(none, 40.0, 140.0, (20, 22)))
    assert q["at"][0] == pytest.approx(110, abs=1)


def ahead(across, row):
    return BACK - HEAD[1] * np.sqrt(np.maximum(1 - (across / HEAD[0]) ** 2, 0)) + 0 * row


def beside(back, row):
    return HEAD[0] * np.sqrt(np.maximum(1 - ((back - BACK) / HEAD[1]) ** 2, 0)) + 0 * row


def facing(p):
    """Which way the oval head faces there."""
    return np.degrees(np.arctan2(p[..., 0] / HEAD[0] ** 2, (BACK - p[..., 1]) / HEAD[1] ** 2))


@pytest.mark.parametrize(
    ("view", "angle"),
    [("front", 0), ("front", 25), ("front", -60), ("front", 80), ("left", 25), ("left", 90), ("left", 150)],
)
def test_an_ornament_with_an_open_place_lies_on_the_hair_and_faces_as_it_does(view, angle):
    front, (x, y) = view == "front", oval(angle)
    turn = facing(np.array([x, y]))
    # A round flower that lies flat on the hair, 44 wide and high. Its drawing shows it as narrow as it looks from there
    seen = 44 * np.abs([np.cos(np.radians(turn)), np.sin(np.radians(turn))])
    at, wide = ([x, None], [seen[0], None]) if front else ([None, y], [None, seen[1]])
    q = dict(kind="cushion", at=at, wide=wide, paint=dict(box=[0, 118, seen[0 if front else 1], 162]))
    got = placed(q, ahead, beside, facing)
    np.testing.assert_allclose(got["at"], (x, y), atol=0.5)
    assert got["turn"] == pytest.approx(turn, abs=2.5)
    np.testing.assert_allclose(got["wide"], seen, atol=6)
    whole = dict(kind="cushion", at=[x, y], wide=[20.0, 9.0], turn=3.0)
    assert placed(whole, ahead, beside, facing) is whole


@pytest.mark.parametrize("x", [0.0, 6.0])
def test_what_only_the_front_view_shows_is_as_wide_as_it_was_drawn(x):
    none = drawn("front")[0], 0 * drawn("front")[1]
    (q,) = things.charms(bead(none, x, 140.0, (20, 20)), none)
    assert q["at"][1] is None and q["wide"] == [pytest.approx(40, abs=2), None]
    ((_, piece, _),) = gear(dict(horns=[], charms=[placed(q, ahead, beside, facing)]), ahead, beside, (None,) * 3)
    size = np.ptp(piece.points, axis=0)
    assert size[0] == pytest.approx(size[2], abs=1.5)


def test_an_ornament_drawn_beyond_the_outline_of_the_hair_faces_to_the_side():
    q = dict(kind="cushion", at=[-1.06 * HEAD[0], None], wide=[12.0, None], paint=dict(box=[-129, 118, -117, 162]))
    got = placed(q, ahead, beside, facing)
    assert got["turn"] == pytest.approx(-90, abs=8) and got["at"][1] == pytest.approx(BACK, abs=1)
    assert got["wide"] == [12.0, pytest.approx(44, abs=2)]
    # A bead is as wide from every side, however steep the hair is there
    q = dict(kind="cushion", at=[None, oval(20)[1]], wide=[None, 20.0], paint=dict(box=[-90, 130, -70, 150]))
    assert max(placed(q, ahead, beside, facing)["wide"]) == 20.0


def test_an_ornament_comes_forward_until_no_end_of_its_ribbon_comes_through():
    x, z = np.meshgrid(np.linspace(-20, 20, 41), np.linspace(130, 170, 41))
    plate = Piece(np.stack([x, 0 * x - 100.0, z], axis=-1).reshape(-1, 3), quads(41, 41))

    def wall(back, high=(120, 180), wide=30):
        u, w = np.meshgrid(np.arange(-wide, wide + 1.0), np.arange(*high, 1.0))
        return np.stack([u, back(u) if callable(back) else 0 * u + back, w], axis=-1).reshape(-1, 3)

    def by(ribbon, hair, most=15.0):
        moved = lay_on(plate, Sight([ribbon], FRONT), Sight([hair], FRONT), most).points - plate.points
        np.testing.assert_allclose(np.ptp(moved, axis=0), 0, atol=1e-9)
        return -moved[0, 1]

    hair = wall(-90.0)  # it lies on that
    assert by(wall(-104.0, (145, 155)), hair) == pytest.approx(5, abs=0.1)
    assert by(wall(-95.0, (145, 155)), hair) == 0  # that is under it
    assert by(wall(-140.0, (145, 155)), hair) == 0  # and that is no ribbon on which it lies
    # What is covered by the hair is not seen, and the ribbon in front of that does not count
    assert by(wall(-104.0, (145, 155)), wall(lambda u: np.where(np.abs(u) < 25, -110.0, -90.0))) == 0


def test_two_chains_keep_what_the_side_view_shows_of_each(under):
    views = [[drawn(view, lower=n) for n in (0, 90)] for view in ("front", "left")]
    found = things.charms(*((a[0], np.maximum(a[1], b[1])) for a, b in views))
    assert [q["kind"] for q in found] == ["chain", "chain"]
    middle = [np.mean(q["paint"]["box"][1::2]) for q in found]
    assert abs(abs(middle[1] - middle[0]) - 90) < 2
    for q, m in zip(found, middle, strict=True):
        assert len(q["sides"]) == 1 and abs(np.mean(q["sides"][0]["box"][1::2]) - m) < 30


def test_a_bow_and_a_hairband_do_not_go_around_the_head():
    x, y = places()
    level = np.abs(y - 130 + 20 * np.cos(x / 100)) < 12
    shapes = {
        "ribbon": level & (np.abs(x) < 160),
        "hairband": (np.abs(np.hypot(x, y - 200) - 150) < 8) & (y < 200),
        "bow": (np.abs(x) < 80) & (np.abs(y - 90) < 10 + 0.4 * np.abs(x)),
        "long bow": (np.abs(x) < 140) & (np.abs(y - 90) < 8 + 0.2 * np.abs(x)),
    }
    for name, on in shapes.items():
        (q,) = things.things(np.zeros((*on.shape, 3)), on.astype(float))
        assert things.around(q) == (name == "ribbon"), name
