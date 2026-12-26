"""What is worn is fitted to what lies under it. Every shape here is made by a formula, so that the answer is known."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from daedalus.craft.fitting import Band, Reach, Sight, clear, dense, stand_off, taut
from daedalus.craft.pieces import Piece, quads
from daedalus.craft.relief import Relief
from daedalus.craft.trims import tube
from daedalus.drawn import chains, maps, things
from daedalus.drawn.solids import bring_out, cushion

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


def read_chain(front, left):
    found = things.charms(front, left)
    assert [q["kind"] for q in found] == ["chain"]  # one, however many pieces it was drawn in
    return found[0]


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
    piece, picture = chains.chain(q["paint"], q["sides"], under)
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
    chain = chains.Ring(front, sides, under, over)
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
    chain = chains.Ring(front, sides, under, over)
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
    ring = chains.Ring(chains.Strand(q["paint"]), [chains.Strand(v) for v in q["sides"]], hair)
    assert ring.closed and not ring.places()
    piece, _ = chains.chain(q["paint"], q["sides"], hair)
    angle, _ = hair.polar(piece.points)
    drop = piece.points[:, 2] - np.interp(angle, np.arange(361), np.r_[ring.band.row, ring.band.row[0]])
    near = [np.ptp(drop[np.abs(angle - a) < 4]) for a in range(20, 341, 20)]
    np.testing.assert_allclose(near, 18, atol=1.5)
    out = hair.above(piece.points)
    assert out.min() > -1 and out.max() < 15  # the upper edge of one that stands upright would be 14 further off


def test_what_hangs_alone_from_one_side_is_not_mirrored(under):
    q = read_chain(drawn("front", hang=()), drawn("left", hang=(100,)))
    chain = chains.Ring(chains.Strand(q["paint"]), [chains.Strand(v) for v in q["sides"]], under)
    assert chain.closed
    ((way, _, _, mirrored),) = chain.places()
    assert not mirrored and abs(float(chain.band.angle(way)) - seen_from_axis(100)) < 3
    # Nor does the one in front keep it away
    q = read_chain(drawn("front", hang=(0,)), drawn("left", hang=(100,)))
    chain = chains.Ring(chains.Strand(q["paint"]), [chains.Strand(v) for v in q["sides"]], under)
    assert len(chain.places()) == 2


def test_two_chains_keep_what_the_side_view_shows_of_each(under):
    views = [[drawn(view, lower=n) for n in (0, 90)] for view in ("front", "left")]
    found = things.charms(*((a[0], np.maximum(a[1], b[1])) for a, b in views))
    assert [q["kind"] for q in found] == ["chain", "chain"]
    middle = [np.mean(q["paint"]["box"][1::2]) for q in found]
    assert abs(abs(middle[1] - middle[0]) - 90) < 2
    for q, m in zip(found, middle, strict=True):
        assert len(q["sides"]) == 1 and abs(np.mean(q["sides"][0]["box"][1::2]) - m) < 30


def test_a_bow_and_a_hairband_do_not_go_around_the_head():
    left, top, right, bottom = things.BOX
    x, y = np.meshgrid(np.arange(left, right, things.STEP), np.arange(top, bottom, things.STEP))
    level = np.abs(y - 130 + 20 * np.cos(x / 100)) < 12
    shapes = {
        "ribbon": level & (np.abs(x) < 160),
        "hairband": (np.abs(np.hypot(x, y - 200) - 150) < 8) & (y < 200),
        "bow": (np.abs(x) < 80) & (np.abs(y - 90) < 10 + 0.4 * np.abs(x)),
    }
    for name, on in shapes.items():
        (q,) = things.things(on.astype(float))
        assert things.around(q) == (name == "ribbon"), name
