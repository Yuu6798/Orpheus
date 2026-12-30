import numpy as np
import pytest
from PIL import Image

from daedalus.contract import digest, hashes, read, write
from daedalus.coords import Coords
from daedalus.demo import demo
from daedalus.inbetween import inbetween
from daedalus.inbetween.bridge import sealed
from daedalus.inbetween.gaps import LIMITS, ask, checks, choose, request
from daedalus.inbetween.surface import FAR, Camera, Line, Points, compose, drawn, pose, sight, visible

PLAN = dict(
    schema_version="daedalus-inbetween/0.2",
    first=0,
    last=24,
    px_to_m=0.0045,
    floor_row=346,
    view="oblique",
    scale=0.5,
    size=[168, 190],
    origin=[84, 8],
)
CAMERA = Camera(Coords(1.0, 40), "front", (40, 40), (20.0, 0.0), 1.0)


def cards():
    """A small red card slides in front of a large card, painted green on the left and blue on the right."""

    def card(left, right, bottom, top, y):
        return [[left, y, bottom], [right, y, bottom], [right, y, top], [left, y, top]]

    points = np.array(card(-12, 12, 8, 32, 0.0) + card(-4, 4, 16, 24, -9.0))
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    uv = np.array([[0.01, 0.5], [0.49, 0.5], [0.49, 0.6], [0.01, 0.6]] + [[0.75, 0.5]] * 4)
    ink = np.zeros((4, 100, 3), np.uint8)
    ink[:, :25], ink[:, 25:50], ink[:, 50:] = [0, 200, 0], [0, 0, 200], [200, 0, 0]
    mesh = dict(
        vertices=points,
        faces=faces,
        uv=uv,
        ao=np.ones(8),
        part=np.repeat([0, 1], 4),
        part_names=np.array(["wall", "card"]),
        materials=np.array(["paint", "paint"]),
        joints=np.repeat([[0, 0, 0, 0], [1, 0, 0, 0]], 4, axis=0),
        weights=np.tile([4095, 0, 0, 0], (8, 1)),
    )

    def at(across, turn=0):
        bones = np.tile(np.eye(4), (2, 1, 1))
        bones[1, 0, 3] = across
        c, s = np.cos(np.deg2rad(turn)), np.sin(np.deg2rad(turn))
        bones[0, :2, :2] = [[c, -s], [s, c]]
        return pose(mesh, ink, bones, CAMERA)

    return mesh, at


def test_hidden_paint_is_counted_and_never_taken_from_the_card_in_front():
    mesh, at = cards()
    left, right, now = drawn(mesh, at(-8), 1.0), drawn(mesh, at(8), 1.0), at(0)
    flat, points = visible(mesh, now)
    wall = points.faces < 2
    hidden = np.isinf(sight(mesh, points, left, 1.0))
    assert np.all(~wall | (hidden == np.isin(flat % 40, range(8, 16)) & np.isin(flat // 40, range(16, 24))))
    np.testing.assert_allclose(checks(np.where(hidden, np.inf, 1.0), ~wall), [100 * hidden.mean(), 0, 0])
    alone = compose(mesh, now, {0: left}, 4, 1.0)
    both = compose(mesh, now, {0: left, 8: right}, 4, 1.0)
    assert np.isinf(alone[1]).any() and np.isfinite(both[1]).all()
    assert np.array_equal(both[0], now.pixels)
    # Without a second drawing the gap takes the paint of the wall around it, not the red of the card.
    assert not np.any(alone[0][..., 0][(now.which >= 0) & (now.which < 2)])
    # A hole in a picture is looked up in the next one, even on the frame of the picture itself.
    torn = left.pixels.copy()
    torn[25:30, 10:30] = 0
    views = {0: drawn(mesh, at(-8), 1.0, pixels=torn), 8: right}
    mended, best, _ = compose(mesh, at(-8), views, 0, 1.0)
    assert np.isfinite(best).all() and np.array_equal(mended, left.pixels)
    empty = drawn(mesh, at(-8), 1.0, pixels=np.zeros((40, 40, 4), np.uint8))
    with pytest.raises(ValueError, match="frame 4"):
        compose(mesh, now, {0: empty}, 4, 1.0)


def test_turned_away_and_enlarged_faces():
    mesh, at = cards()
    now = at(0)
    flat, points = visible(mesh, now, 50)
    assert len(flat) == 50 and np.allclose(points.shares.sum(1), 1)
    drawing = drawn(mesh, now, 1.0)
    np.testing.assert_allclose(sight(mesh, points, drawing, 1.0), 1)
    assert np.isinf(sight(mesh, Points(points.faces, points.shares, -points.area), drawing, 1.0)).all()
    np.testing.assert_allclose(sight(mesh, Points(points.faces, points.shares, 16 * points.area), drawing, 1.0), 4)


def test_a_steep_view_nearby_gives_way_to_a_square_view_far_off():
    mesh, at = cards()
    steep = at(500, 85)
    wrong = np.where(steep.pixels[..., 3:] > 0, [255, 0, 255, 255], 0).astype(np.uint8)
    views = {4: drawn(mesh, steep, 1.0, pixels=wrong), 6: drawn(mesh, steep, 1.0, pixels=wrong)}
    now = at(500)
    alone = compose(mesh, now, views, 5, 1.0)[1]
    assert np.isfinite(alone).any() and np.all(alone > FAR)
    pixels, best, _ = compose(mesh, now, views | {90: drawn(mesh, now, 1.0)}, 5, 1.0)
    np.testing.assert_allclose(best, 1)
    assert abs(pixels[12:28, 12:28].astype(int) - now.pixels[12:28, 12:28]).max() < 12


def test_a_wanted_frame_is_drawn_even_if_nothing_is_visible():
    mesh, _ = cards()
    ink = np.full((4, 4, 3), 90, np.uint8)
    bones = np.tile(np.eye(4), (3, 2, 1, 1))
    bones[1, :, 0, 3] = 1000
    assert ask(mesh, ink, bones, range(3), CAMERA, LIMITS) == [0]
    assert ask(mesh, ink, bones, range(3), CAMERA, LIMITS, keys=[1]) == [0, 1]
    bones[:, :, 0, 3] = 1000
    assert ask(mesh, ink, bones, range(3), CAMERA, LIMITS, keys=[1]) == [1]
    with pytest.raises(ValueError, match="window"):
        ask(mesh, ink, bones, range(3), CAMERA, LIMITS)


@pytest.mark.parametrize(("width", "card"), [(2, "paint"), (5, "ribbon")])
def test_an_outline_stays_on_the_contour(width, card):
    """The black rim of a picture by hand must not be carried onto the surface.

    The wide line leaves the ribbon nothing but its middle. That must not turn into the paint of the wall.
    """
    mesh, at = cards()
    mesh["materials"] = np.array(["paint", card])
    line = Line(width, "#000000")
    views = {}
    for frame, across in ((0, -8), (8, 8)):
        now = at(across)
        picture = line.draw(now.pixels, now.contour(mesh, 1.0))
        views[frame] = drawn(mesh, now, 1.0, line, picture)
    now = at(0)
    expected = line.draw(now.pixels, now.contour(mesh, 1.0))
    pixels, best, _ = compose(mesh, now, views, 4, 1.0, line)
    assert np.isfinite(best).all()
    assert (expected[..., :3].max(-1) == 0).sum() > 100
    assert np.array_equal(pixels, expected)


def test_a_frame_that_no_drawing_shows_does_not_stop_the_export():
    mesh, at = cards()
    ink, line = np.full((4, 4, 3), 90, np.uint8), Line(4, "#102030")
    bones = np.tile(np.eye(4), (3, 2, 1, 1))
    bones[1, :, 0, 3], bones[2, :, 0, 3] = 30, 1000
    # A strip two pixels wide at the edge of the window. The line covers all of it, so it needs no paint.
    strip = pose(mesh, ink, bones[1], CAMERA)
    assert np.flatnonzero((strip.which >= 0).any(0)).tolist() == [38, 39]
    assert ask(mesh, ink, bones, range(3), CAMERA, LIMITS, line=line) == [0]
    assert ask(mesh, ink, bones[1:], range(2), CAMERA, LIMITS, keys=[0], line=line) == [0]
    pixels, best, points = compose(mesh, strip, {0: drawn(mesh, strip, 1.0, line)}, 0, 1.0, line)
    assert (pixels[strip.which >= 0] == [16, 32, 48, 255]).all() and len(best) == len(points.faces) == 0
    # The line leaves four pixels in the middle of the card. They do need paint, and they are counted.
    line = Line(6, "#102030")
    bones[1:, 0, 0, 3], bones[1:, 1, 0, 3] = 1000, 0
    card = pose(mesh, ink, bones[1], CAMERA)
    assert ask(mesh, ink, bones[1:], range(2), CAMERA, LIMITS, line=line) == [0]
    pixels, best, _ = compose(mesh, card, {0: drawn(mesh, card, 1.0, line)}, 0, 1.0, line)
    assert best.tolist() == [1, 1, 1, 1]
    assert np.unique(pixels[card.which >= 0], axis=0).tolist() == [[16, 32, 48, 255], [90, 90, 90, 255]]
    # What no drawing shows is painted like the average of what is known, and counted.
    back, now = drawn(mesh, at(500, 180), 1.0), at(500)
    pixels, best, _ = compose(mesh, now, {0: back}, 4, 1.0)
    assert checks(best, np.zeros(len(best), bool)).tolist() == [100, 0, 0]
    assert np.unique(pixels[now.which >= 0], axis=0).tolist() == [[0, 100, 100, 255]]


def test_a_smooth_edge_is_not_an_outline():
    mesh, at = cards()
    now = at(0)
    steep = dict(now.__dict__, slope=np.full(4, 40.0))
    inside = type(now)(**steep).contour(mesh, 1.0)
    assert np.isclose(inside[20, 16], 8.5)  # the slope excuses the step to the card, only the silhouette is left
    assert now.contour(mesh, 1.0)[20, 16] == 0.5


def test_choose_drops_drawings_that_others_replace():
    far, gone = FAR + 1, np.inf
    face = np.zeros(4, bool)
    tables = [
        (np.array([[1, 1, 1, 1], [gone] * 4, [1, 1, 1, 1], [gone] * 4]), face),
        (np.array([[1, gone, gone, gone], [1, 1, gone, gone], [1, 1, 1, far], [gone, gone, 1, 1]]), face),
    ]
    assert choose([0, 5, 9, 12], tables, np.array([3, 3, 3]), ()) == [9, 12]
    assert choose([0, 5, 9, 12], tables, np.array([3, 25, 3]), ()) == [9]
    assert choose([0, 5, 9, 12], tables, np.array([3, 25, 3]), (5,)) == [5, 9]


def test_half_of_a_small_face_does_not_pass():
    best = np.ones(4000)
    face = np.arange(4000) < 200
    best[:100] = np.inf
    assert checks(best, face).tolist() == [2.5, 0, 50]
    assert checks(best, np.arange(4000) < 10)[2] == 0  # too small on the sheet to count


def test_reject_invalid_requests():
    assert request(PLAN, 25)[2] == {"unseen": 3.0, "stretched": 25.0, "face": 3.0}
    for change in (
        dict(last=25),
        dict(first=24),
        dict(first=True),
        dict(keys=[4, 4]),
        dict(keys=[30]),
        dict(limits=dict(unseen=0)),
        dict(limits=dict(other=3)),
        dict(line=dict(width=3)),
        dict(line=dict(width=0, ink="#000")),
        dict(line=dict(width=3, ink="none")),
        dict(omega=8),
        dict(view="above"),
    ):
        with pytest.raises(ValueError):
            request(dict(PLAN, **change), 25)


def test_full_turn_with_few_drawings_and_supplied_pictures(tmp_path):
    demo(tmp_path / "doll")
    take, plan = tmp_path / "doll/take", tmp_path / "plan.json"
    with np.load(take / "poses.npz", allow_pickle=False) as poses:
        matrices, fps = poses["matrices"][:25].copy(), poses["fps"]
    angle = np.linspace(0, 2 * np.pi, 25)
    turn = np.tile(np.eye(4), (25, 1, 1))
    turn[:, 0, 0] = turn[:, 1, 1] = np.cos(angle)
    turn[:, 1, 0], turn[:, 0, 1] = np.sin(angle), -np.sin(angle)
    np.savez(take / "poses.npz", matrices=np.einsum("fij,fbjk->fbik", turn, matrices), fps=fps)
    manifest = read(take / "manifest.json")
    manifest["files"]["poses.npz"] = digest(take / "poses.npz")
    write(take / "manifest.json", manifest)

    # The bending of version 0.1 has to refuse a turn.
    old = {k: v for k, v in PLAN.items() if k not in ("first", "last")}
    write(plan, dict(old, schema_version="daedalus-inbetween/0.1", keys=[0, 6, 12, 18, 24]))
    with pytest.raises(ValueError, match="3D"):
        inbetween(take, plan, tmp_path / "old")
    with pytest.raises(ValueError, match="0.2"):
        inbetween(take, plan, tmp_path / "old", drawings=tmp_path)

    write(plan, PLAN)
    first = inbetween(take, plan, tmp_path / "first")
    assert first["frames"] == 25 and 3 <= first["drawings"] <= 12 and first["accepted"] is False
    assert first["over"] == 0 and first["worst"]["unseen"] <= 3
    inbetween(take, plan, tmp_path / "again")
    assert hashes(tmp_path / "first") == hashes(tmp_path / "again")
    data = read(tmp_path / "first/inbetween.json")
    assert len(data["checks"]) == 25 and data["supplied"] is False and "redrawn" not in data
    assert data["files"] == {k: v for k, v in hashes(tmp_path / "first").items() if k != "inbetween.json"}

    mesh, _, paint = sealed(take)
    camera = Camera(Coords(0.0045, 346), "oblique", (168, 190), (84, 8), 0.5)
    with np.load(take / "poses.npz", allow_pickle=False) as poses:
        for frame, bones in enumerate(poses["matrices"]):
            truth = pose(mesh, paint, bones, camera).pixels.astype(int)
            made = np.asarray(Image.open(tmp_path / f"first/frames/{frame:06}.png")).astype(int)
            assert np.array_equal(made[..., 3], truth[..., 3])
            off = abs(made - truth).max(-1)[truth[..., 3] > 0]
            assert (off > 32).mean() < 0.06 and (frame not in first["asked"] or not off.any())

    # The same frames are asked for, whoever paints them.
    painted = tmp_path / "painted"
    painted.mkdir()
    with pytest.raises(ValueError, match=f"{first['asked'][0]:06}.png"):
        inbetween(take, plan, tmp_path / "none", drawings=painted)
    for frame in first["asked"]:
        picture = np.array(Image.open(tmp_path / f"first/drawings/{frame:06}.png"))
        picture[..., :3] = [10, 120, 230]
        Image.fromarray(picture).save(painted / f"{frame:06}.png")
    second = inbetween(take, plan, tmp_path / "second", drawings=painted)
    assert second["asked"] == first["asked"]
    for path in (tmp_path / "second/frames").iterdir():
        picture = np.asarray(Image.open(path))
        assert (picture[picture[..., 3] > 0] == [10, 120, 230, 255]).all()
    Image.new("RGB", (20, 20)).save(painted / f"{first['asked'][0]:06}.png")
    with pytest.raises(ValueError, match="168x190"):
        inbetween(take, plan, tmp_path / "small", drawings=painted)
