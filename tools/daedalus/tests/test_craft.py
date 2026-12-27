"""Craft parts on made-up shapes. No private pixels, paths or character parameters."""

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from daedalus.build import build
from daedalus.contract import read, write
from daedalus.coords import Coords
from daedalus.craft import cloth, curves, eyes, forms, locks, pen, raster, reading, tint, tresses, trims, weights
from daedalus.craft.hairpaint import Dark, Pale, silky_pale
from daedalus.craft.pieces import Frame, Piece, grid_normals, join, quad_uv, quads, volume
from daedalus.craft.shell import Curtain, Outline, Shell
from daedalus.demo import doll
from daedalus.geometry.mesh import check_seam, check_surface
from daedalus.geometry.sdf import surface_nets
from daedalus.look.paint import atlas
from daedalus.rig.skeleton import humanoid
from daedalus.verify import replay, verify

C = Coords(0.005, 346)
BALL = [(50, 6, -5, 5, 2, 2), (90, 90, -85, 90, 2, 2), (150, 118, -112, 120, 2, 2), (230, 110, -100, 112, 2, 2)]
RED = Dark(
    rows=((0, (60, 20, 16), (112, 40, 30), (160, 66, 50), (204, 104, 76)),),
    sheen=((206, 104, 76), (240, 158, 116), (255, 214, 176)),
)
WHITE = Pale(
    line=(60, 62, 76),
    shade=(150, 154, 172),
    grey=(206, 208, 220),
    white=(250, 250, 252),
    band=((0, 0.2), (120, 1.0)),
)


def face(across, row):
    return -80 * np.sqrt(
        np.maximum(1 - (np.asarray(across) / 110) ** 2 - ((np.asarray(row) - 170) / 140) ** 2, 0.02)
    )


def cape(shell, painter=RED, **options):
    """Five locks from the crown to the back of a ball."""
    made = []
    for i, angle in enumerate((120, 150, 180, 210, 240)):
        rows = np.linspace(140, 220, 8)
        way = tresses.parting(shell, shell.top(0.0, 10.0), shell.around(angle, 130.0), (0, 20, -4))
        line = tresses.flow(way, shell.around(np.full(8, float(angle)), rows), n=40)
        a, b, out = tresses.sides(line, np.linspace(6, 60, 40), shell.normal(line))
        a, b = tresses.crescent(a, b)
        made.append(
            locks.Lock(f"l{i}", a, b, paint=painter, normal=out, seed=i, density=2, lift=2.0 * (i % 2), **options)
        )
    return made


@pytest.fixture(scope="module")
def shell():
    return Shell.from_outline((0, 5, 150), Outline(BALL), low=-40)


def test_raster_counts_area_and_leaves_no_holes_under_slivers():
    p = np.array([[4.2, 3.1], [30.6, 8.4], [18.3, 27.9]])
    d = p[1:] - p[0]
    area = 0.5 * abs(d[0, 0] * d[1, 1] - d[0, 1] * d[1, 0])
    for shape in (p, p[::-1]):
        assert raster.polygon(shape, (34, 40)).sum() == pytest.approx(area, rel=1e-3)
    thin = np.array([[5.0, 2], [5.0, 30], [5.1, 30], [5.1, 2]])
    wide = np.array([[2.0, 10], [2.0, 14], [25, 14], [25, 10]])
    seen = raster.nearest_surface(np.array([thin, wide, wide - 100]), [3, 2, 9], (40, 40))
    assert (seen[3:30, 5] == 3).all() and (seen[11:14, 7:24] == 2).all()
    assert seen.max() == 3 and seen[20, 20] < -1e8
    assert (raster.nearest_surface(np.zeros((0, 4, 2)), [], (3, 4)) < 0).all()


def test_blur_and_shrink_keep_the_amount_of_ink():
    ink = np.zeros((60, 60), np.float32)
    ink[24:36, 27:33] = 200
    soft = raster.blur(ink, 2.5)
    assert soft.sum() == pytest.approx(ink.sum(), rel=1e-4) and np.allclose(soft, soft[:, ::-1], atol=1e-3)
    assert soft.max() < 200 and soft[30, 22] > 1
    small = raster.shrink(np.stack([ink, 2 * ink], axis=-1), (20, 30))
    assert small.shape == (20, 30, 2) and small[..., 0].sum() * 6 == pytest.approx(ink.sum(), rel=1e-5)
    assert np.allclose(small[8:12, 14:16, 1], 400) and np.allclose(small[:8], 0)


def test_shell_answers_the_same_place_from_every_view(shell):
    p = shell.around(40.0, 160.0)
    assert np.allclose(shell.snap(p), p, atol=1e-6)
    assert np.allclose(shell.front(p[0], p[2]), p, atol=0.3)
    assert np.allclose(shell.side(p[1], p[2], 1), p, atol=0.3)
    assert shell.normal(p) @ (p - shell.centre) > 0
    wrapped = Shell.from_points(
        shell.centre, shell.at(*np.random.default_rng(1).uniform((-180, -35), (180, 88), (9000, 2)).T)
    )
    assert np.abs(wrapped.reach(30.0, 20.0) - shell.reach(30.0, 20.0)) < 2
    side, back = (Curtain([(200, 90, 20, 100), (400, 70, 30, 90)]).point(a, 300.0)[0] for a in (90.0, 180.0))
    assert side[0] > 75 and abs(back[0]) < 1e-9 and back[1] > side[1]


@pytest.mark.parametrize("painter", [RED, WHITE])
def test_hair_is_closed_painted_and_repeatable(shell, painter):
    def make():
        return locks.dress(locks.settle(cape(shell, painter), shell), width=512)

    picture, groups = make()
    again, _ = make()
    assert np.array_equal(picture, again)
    assert np.isfinite(picture).all() and picture.min() >= 0 and picture.max() <= 255 and np.ptp(picture) > 60
    hair = groups["hair"]
    assert volume(hair.points, hair.faces) > 0
    part = Frame(C, scale=0.2).part(hair, "hair", "hair")
    check_surface(part.vertices, part.faces, part.uv, part.line_width)
    check_seam(part.vertices, part.seam)
    assert np.allclose(part.vertices, Frame(C, scale=0.2).metres(hair.points[part.point]))
    assert set(part.tags["lock"]) == set(range(5))
    with pytest.raises(ValueError, match="no setting shine"):
        cape(shell, painter, shine=3)


def test_locks_hide_the_sky_only_where_they_are(shell):
    made = locks.settle(cape(shell), shell)
    quads_ = locks.covers(made, 3)
    turn, row = np.meshgrid(np.arange(-180, 180, 6.0), np.linspace(70, 220, 24))
    grid = shell.around(turn, row)
    grid = grid - 4 * shell.normal(grid)
    n = grid_normals(grid, ring=True)
    way = curves.directions(24, (0, 1, 0), 60)
    warm = tint.warmth(grid, n, quads_, inside=np.ones(turn.shape, bool), ways=way, folds=0)
    behind, before = warm[16, 58:60].mean(), warm[16, 28:32].mean()
    assert behind > 0.5 and before < 0.05
    picture = tint.stain(np.full((60, 90, 3), 200.0), tint.spread(warm, (60, 90)), (0.8, 0.6, 0.6))
    assert picture.shape == (60, 90, 3) and picture.max() <= 200.001 and picture[..., 1].min() < 165
    # Bowls are hollow, domes are not
    bowl = grid_normals(grid, ring=True)
    f = quads(*turn.shape, ring=True)
    points = grid.reshape(-1, 3)
    assert (
        np.median(tint.hollow(points, f, bowl.reshape(-1, 3)))
        < 0
        < np.median(tint.hollow(points, f, -bowl.reshape(-1, 3)))
    )
    dark = tint.deepen(np.array([[250.0, 200, 180]]), np.array([0.5]))
    assert dark[0, 0] / 250 > dark[0, 1] / 200


def test_fringe_comes_closer_to_the_face_and_strands_need_a_direction(shell):
    skin = tresses.Envelope(face, (-100, 60, 100, 230))
    fringe = tresses.Fringe(shell, curves.table([r[:2] for r in BALL]), (120, 170), face=skin)
    edge, own = fringe.edge([(0, 70), (-30, 110), (-40, 200)], 30)
    assert edge.shape == (30, 3) and not own.any() and np.allclose(edge[[0, -1]][:, [0, 2]], [(0, 70), (-40, 200)])
    near, far = fringe.toward(1.0, 6.0)(-20.0, 190.0, 1.0), fringe.toward(0.0)(-20.0, 190.0, 1.0)
    assert near == pytest.approx(skin(-20.0, 190.0) - 6, abs=1e-6) and far < near
    with pytest.raises(ValueError, match="needs face"):
        tresses.Fringe(shell, curves.table([r[:2] for r in BALL]), (120, 170)).toward(0.5)
    with pytest.raises(ValueError, match="shell or a normal"):
        tresses.strand("s", [(0, 0, 0), (0, 5, 9), (2, 5, 20)], 2)


@pytest.mark.parametrize("side", [1, -1])
def test_open_and_closed_eyes_share_their_points(side):
    tables = dict(
        under=[(30, 170), (50, 156), (70, 158), (84, 172)],
        over=[(28, 168), (50, 146), (72, 148), (88, 168)],
        opening=[(31, 170), (50, 158), (70, 160), (82, 172), (74, 194), (56, 198), (38, 190)],
        shut=[(30, 186), (56, 194), (84, 186)],
    )
    eye = eyes.Eye(face, side, **tables)
    lash = eye.lashes()
    shut = eye.lashes_shut()
    lid, down = eye.lid((32, 82), uv_at=lambda x, y: np.stack([x / 400 + 0.5, y / 400], axis=-1))
    assert shut.shape == lash.points.shape and down.shape == lid.points.shape
    middle = np.abs(np.abs(lash.points[:, 0]) - 57) < 6
    assert (shut[middle, 2] > lash.points[middle, 2]).all()
    for moved in (0.5 * (lash.points + shut), down):
        assert np.isfinite(moved).all() and (np.sign(moved[:, 0]) == side).all()
    white = eye.plate([(48, 178), (66, 178)])
    # The front of every surface looks at the viewer
    for piece in (lash, lid, white):
        p = piece.points[piece.faces] * (1, 1, -1)
        assert np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 1].sum() < 0
    f = pen.Field.over((26, 140, 92, 204), 3, (250, 250, 250))
    iris = eyes.Iris(f, (58, 178), (14, 18))
    iris.rows([(160, (60, 20, 20)), (196, (240, 160, 90))], 58)
    iris.pupil((58, 177), (5, 7), (20, 8, 12))
    iris.shade(0.8, eye.below(f), (2, 8), (0.6, 0.5, 0.6))
    iris.put(3)
    assert f.c[int(37 * 3), int(32 * 3)].max() < 60 and f.c[2, 2].min() > 240
    fold = np.stack(
        [side * np.linspace(40, 78, 9), face(np.linspace(40, 78, 9), 140) - 1, np.full(9, 140.0)], axis=1
    )
    assert eye.droop(fold, down=3.0, window=(30, 45, 70, 88))[4, 2] > 142
    with pytest.raises(ValueError, match="window"):
        eye.droop(fold, down=3.0)


def test_rings_layers_pleats_and_sleeves():
    rings = forms.Rings(
        [
            (20, -14, 14, 0, 2, 2, 100, 98, 98),
            (30, -20, 22, 0, 2.4, 2.4, 140, 140, 140),
            (50, -34, 36, 0, 2, 2, 200, 198, 198),
        ]
    )
    angle, s, skin = rings.grid(48, 20)
    over = rings(angle[None], s[:, None], 1.5)
    assert np.allclose(((over - skin) * grid_normals(skin, ring=True)).sum(-1)[2:-2], 1.5, atol=0.12)
    assert skin[0, 24] == pytest.approx([0, -14, 100], abs=1e-9)
    at = rings.at_row(np.array([0.0, 90.0]), 150.0)
    assert np.allclose(rings(np.array([0.0, 90.0]), at)[:, 2], 150, atol=0.05)
    turn, valley, place, face_ = forms.pleats(np.arange(-170, 180, 36.0))
    assert (np.diff(turn) > 0).all() and turn[-1] - turn[0] < 360 and len(set(face_)) == 10
    lift = forms.pleat_lift(valley, place, 1.0)
    assert lift[valley == 1].max() < -6 and lift[valley == 0].min() >= 0
    sleeve = forms.Sleeve([(30, 100, 16, 110, 0, 8), (60, 140, 40, 152, 0, 10), (84, 176, 58, 190, 0, 13)])
    a, d = np.arange(-180, 180, 15.0)[None], np.linspace(0, sleeve.length, 12)[:, None]
    assert np.allclose(sleeve(a, d, -1), sleeve(a, d) * (-1, 1, 1))
    assert sleeve.cuff(a, np.linspace(0, 1, 5)[:, None], 6.0)[-1, :, 2].max() > sleeve(a, d)[-1, :, 2].max()
    k, w = np.linspace(0, 1, 60)[None], np.linspace(0, 1, 6)[:, None]
    hem = forms.frill(lambda q: np.stack([100 * q, 0 * q, 0 * q], axis=-1), k, w, np.array([0, 0, 1.0]), 12.0, 7)
    assert np.isfinite(hem).all() and hem[-1, 30, 2] > 8


def test_cloth_gets_thickness_and_a_pattern_that_does_not_shear():
    rings = forms.Rings([(20, -14, 14, 0, 2, 2, 100, 100, 100), (60, -50, 50, 0, 2, 2, 200, 200, 200)])
    _, _, grid = rings.grid(40, 16)
    seen = {}

    def paint(t):
        seen.update(t)
        s, d = cloth.lengths(t, (np.floor(t["u"] * 8) + 0.5) / 8)
        seen["s"], seen["d"] = s, d
        inside = cloth.florets(s, d, 12, 4, 3)[0]
        folds = cloth.Folds(t, 3, wrap=True)
        folds.line(pen.OnView(t, "front"), [(5, 120), (12, 190)], 2.0)
        return folds.on(
            pen.blend(np.full((*s.shape, 3), 120.0), (240, 200, 90), pen.cover(inside)), (0.5, 0.5, 0.6)
        )

    c = cloth.Cloth(width=1024, density=3)
    c.add("skirt", grid, paint, ring=True, thick=2.0, rims=("top", "bottom"), lining=True)
    c.add("patch", grid[:, 10:20], lambda t: np.dstack([200 * t["u"]] * 3), rims=("left",))
    picture, outside, inside = c.finish()
    assert picture.shape[1] == 1024 and np.ptp(picture) > 100
    assert np.abs(seen["s"]).max() < 0.5 * 360 / 8 * 1.2 and (np.diff(seen["d"][:, 0]) > 0).all()
    whole = join([Piece(outside["skirt"].points, outside["skirt"].faces), inside["skirt"]])
    assert volume(whole.points, whole.faces) > 0
    assert len(outside["skirt"].points) == 2 * 40 * 16
    gap = outside["skirt"].points[: 40 * 16] - inside["skirt"].points
    assert np.allclose(np.linalg.norm(gap, axis=1), 2.0)
    for piece in (outside["skirt"], outside["patch"]):
        part = Frame(C).part(piece, "p", "m")
        check_surface(part.vertices, part.faces, part.uv, part.line_width)
        check_seam(part.vertices, part.seam)


def test_small_things_are_solid_and_face_outwards():
    ring = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    belt = np.stack([20 * np.cos(ring), 14 * np.sin(ring), 150 + 0 * ring], axis=1)
    axes = np.array(trims.facing(30.0, 10.0))[[1, 2, 0]]
    outline = [(0, 0.2), (0.6, 1.0), (1, 0.05)]
    petal = trims.petal(20, 16, outline)
    pieces = [
        trims.tube(np.array([[0, 0, 0], [0, 2, 9], [3, 6, 20.0]]), 1.5, tip=0.5),
        trims.tube(belt, 1.2, closed=True),
        *trims.rope(belt, 1.6, 1.2, 8.0),
        trims.turned((0, 0, 0), (0, 0.2, 1), [(0, 0.1), (3, 4), (8, 5), (9, 0.1)]),
        trims.ball((3, 4, 5), axes, (4, 3, 2), power=2.8),
        trims.drum((3, 4, 5), axes, (4, 3, 3)),
        *(trims.place(petal, (50, -40, 60), 30.0, 10.0, 72 * i) for i in range(5)),
        *(p for p, _ in trims.tassel((0, 0, 0), (0, 0, 1), (0, -1, 0), 30, 4, 8, 3, strands=12)),
    ]
    for piece in pieces:
        assert volume(piece.points, piece.faces) > 0
        assert piece.uv.min() >= -1e-9 and piece.uv.max() <= 1 + 1e-9
    seeds = np.array(trims.scatter(20, 10.0))
    gaps = np.linalg.norm(seeds[:, None] - seeds[None], axis=2)[~np.eye(20, dtype=bool)]
    assert np.linalg.norm(seeds, axis=1).max() <= 10 and gaps.min() > 1.5
    box = trims.Trims()
    box.tile(
        "cord",
        trims.cord_tile(30, 1.5, [(90, 40, 10), (180, 110, 40), (240, 190, 90), (255, 240, 190)], (60, 20, 5)),
    )
    box.add("belt", pieces[0], "cord")
    box.add("belt", pieces[1], "cord")
    box.add("bead", pieces[4])
    picture, named = box.finish(width=256)
    assert picture is not None and np.ptp(picture) > 60 and set(named) == {"belt", "bead"}
    assert trims.Trims().finish()[0] is None


def test_hand_is_one_solid_with_known_joints():
    axes = [(0, 0, 1), (0, -1, 0), (1, 0, 0)]
    fingers = {
        name: ((9, r, 0), (10, 15, 10), (4, 3, 2), (1.7, 1.5, 1.3, 1.0), r)
        for name, r in (("a", 3), ("b", -1), ("c", -5))
    }
    palm = [(-6, 4, 3, 0, 0), (9, 5.5, 2.5, 0, 0)]
    field = forms.Hand((60, 0, 180), axes, palm, fingers, ([(1, 4, 0), (5, 7, -1), (9, 8, -2)], [2, 1.8, 1.2]))
    part = surface_nets("hand", field, [(48, -14, 170), (72, 14, 206)], 0.7)
    points, radii = field.chain("a")
    tip = field.world(points[-1])
    assert len(radii) == len(points) == 4
    assert np.linalg.norm(part.vertices - tip, axis=1).min() < 1.5
    assert (field(field.world(points)) < 0).all() and field(np.array([60.0, 0, 200])) > 0
    # Closed: every edge belongs to two triangles
    e = np.sort(np.concatenate([part.faces[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1)
    assert (np.unique(e, axis=0, return_counts=True)[1] == 2).all()


def test_shares_pass_through_the_helpers_of_a_skeleton():
    skeleton = humanoid(C, {})
    rig = weights.Rig.of(skeleton)
    rows = np.linspace(80, 200, 60)
    trunk = Frame(C).metres(np.stack([0 * rows, 0 * rows, rows], axis=1))
    values = weights.by_row({"Spine": (180, 160), "Chest": (140, 124), "Neck": (100, 92)}, rows)
    values["UpperChest"] = values["Chest"]
    table = rig.shares(trunk, values)
    names, w = table.matrix()
    assert np.allclose(w.sum(axis=1), 1) and (w >= 0).all()
    assert table.w["Hips"][-1] == 1 and table.w["Neck"][0] == 1
    a, b, c = (rig.at[k + ".L"] for k in ("UpperArm", "Forearm", "Hand"))
    arm = np.concatenate(
        [a + (b - a) * np.linspace(0, 1, 30)[:, None], b + (c - b) * np.linspace(0, 1, 30)[:, None]]
    )
    full = {j: np.ones(60) for j in ("Spine", "Chest", "UpperChest", "Clavicle.L", "UpperArm.L")}
    full["Forearm.L"] = curves.smoothstep(24, 36, np.arange(60))
    table = rig.shares(arm, full)
    names, w = table.matrix()
    assert np.allclose(w.sum(axis=1), 1)
    assert table.w["Forearm.L.f50"][30] > 0.5 and table.w["Forearm.L.twist"][-1] > 0.5
    assert set(names) <= set(skeleton.names)
    # The other way round: shares give the joints back, also through the helpers
    for points, given in ((trunk, values), (arm, full)):
        back = rig.beyond(rig.shares(points, given))
        assert all(np.allclose(back.get(j, 0), v) for j, v in given.items())
    taken = table.take([3, 3, 40])
    assert taken.n == 3 and np.allclose(taken.matrix()[1].sum(axis=1), 1)


def test_long_hair_hangs_from_its_foremost_point_and_a_section_moves_as_one():
    head = Frame(C, scale=0.25, origin=(400, 0, 90), at=(0, 2, 60))
    p = np.array([[410.0, -8, 200], [390, 30, 120]])
    assert np.allclose(head.drawing(head.body(p)), p)
    chest = np.array([50.0, 50, -6, -14, -20, -17, -9, -4])  # still above the clothes, over the chest, below it
    fall = tresses.falling(chest, 3.0, soft=1e-6)
    assert np.allclose(fall[2:], [-9, -17, -23, -23, -23, -23]) and (fall <= chest - 3 + 1e-9).all()
    assert np.allclose(tresses.falling(chest, 3.0, bound=np.full(8, -30.0), soft=1e-6), -30)
    ring = 6 * np.stack([np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)], axis=1)
    rows = np.repeat([100.0, 120, 140], 8)
    centres, at = weights.sections(rows, np.column_stack([np.tile(ring, (3, 1)) + (70, 5), rows]))
    assert np.allclose(centres, [[70, 5, 100], [70, 5, 120], [70, 5, 140]])
    one = weights.Table(3, {"Head": np.array([1.0, 0.4, 0]), "Chest": np.array([0, 0.6, 1.0])}).take(at)
    assert one.n == 24 and all(np.ptp(one.w["Chest"].reshape(3, 8), axis=1) == 0)


def test_clothes_copy_only_from_what_faces_the_same_way():
    x = np.linspace(0, 10, 11)
    side = np.stack([np.full(11, 0.0), 0 * x, x], axis=1)  # the trunk, facing +x
    arm = side + (0.6, 0, 0)  # the inside of the sleeve, facing -x
    points = np.concatenate([side, arm])
    n = np.repeat([[1.0, 0, 0], [-1.0, 0, 0]], 11, axis=0)
    table = weights.Table(22, {"Chest": np.repeat([1.0, 0], 11), "UpperArm.L": np.repeat([0, 1.0], 11)})
    cloth_ = side + (0.4, 0, 0)  # closer to the arm
    assert weights.copy(points, table, cloth_, k=2).w["UpperArm.L"].min() > 0.5
    facing = weights.copy_facing(points, n, table, cloth_, n[:11])
    assert facing.w["Chest"].min() > 0.99
    f = np.vstack([quads(2, 5), quads(2, 5) + 10])
    count, bit = weights.islands(f, 20)
    stiff = weights.rigid(weights.Table(20, {"a": np.linspace(0, 1, 20), "b": np.linspace(1, 0, 20)}), bit, count)
    assert count == 2 and np.ptp(stiff.w["a"][:10]) < 1e-12 and stiff.w["a"][0] < stiff.w["a"][15]


def test_pictures_and_shares_of_a_recipe_survive_the_build(tmp_path):
    data = doll()
    data["parts"] = [p for p in data["parts"] if p["id"] == "head"]
    data["materials"]["weave"] = dict(picture="weave", group="body", width_mm=1.0)
    data["recipe"] = "make.py"
    data["views"] = {"front": {"size": [120, 180], "origin": [60, 6]}}
    recipe = """
import numpy as np
from daedalus.craft import cloth, forms, weights
from daedalus.craft.pieces import Frame

def assemble(ctx):
    yield from ctx.spec["parts"]
    rings = forms.Rings([(9, -8, 8, 0, 2, 2, 100, 100, 100), (22, -14, 14, 0, 2, 2, 150, 150, 150)])
    c = cloth.Cloth(width=512, density=2)
    _, _, grid = rings.grid(24, 12)
    c.add("coat", grid, lambda t: np.dstack([90 + 120 * t["v"]] * 3), ring=True, rims=("bottom",))
    picture, outside, _ = c.finish()
    ctx.picture("weave", picture)
    p = outside["coat"]
    frame = Frame(ctx.coords)
    rig = weights.Rig.of(ctx.skeleton)
    shares = rig.shares(frame.metres(p.points), weights.by_row({"Spine": (150, 110)}, p.points[:, 2]))
    yield frame.part(p, "coat", "weave", shares=shares)
"""
    (tmp_path / "make.py").write_text(recipe, encoding="utf8")
    spec = tmp_path / "spec.json"
    write(spec, data)
    out = tmp_path / "take"
    build(spec, out)
    assert verify(out, spec)["technical_pass"]
    assert replay(spec, out, tmp_path / "again")["identical"]
    assert read(out / "materials.json")["weave"]["image"].startswith("picture-")
    with np.load(out / "model.npz") as m:
        coat = m["part"] == m["part_names"].tolist().index("coat")
        assert (m["weights"][coat, 1] > 0).any() and (m["weights"][coat].sum(axis=1) == 4095).all()

    def fails(text, match):
        (tmp_path / "make.py").write_text(text, encoding="utf8")
        with pytest.raises(ValueError, match=match):
            build(spec, tmp_path / match.split()[0])

    fails(
        recipe.replace(
            'ctx.picture("weave", picture)', 'ctx.picture("weave", picture); ctx.picture("weave", picture)'
        ),
        "painted twice",
    )
    data["rig"] = {"bindings": {"coat": "Chest"}}
    write(spec, data)
    fails(recipe, "both a binding and shares")


def test_a_painted_picture_must_be_used():
    im = np.zeros((4, 4, 3))
    assert "image" in atlas({"a": dict(picture="p")}, pictures={"p": im}).materials["a"]
    with pytest.raises(ValueError):
        atlas({"a": dict(color="#112233")}, pictures={"p": im})
    with pytest.raises(ValueError):
        atlas({"a": dict(picture="q")}, pictures={"p": im})
    assert quad_uv(3, 4).shape == (6, 4, 2)


def test_a_sheet_is_enlarged_under_its_own_numbers_and_read_lines_go_back_to_the_same_place(tmp_path):
    ink = np.full((40, 60, 3), 255, np.uint8)
    ink[12:14, 30:32] = 0
    Image.fromarray(ink).save(tmp_path / "sheet.png")
    (tmp_path / "read.json").write_text(json.dumps({"dot": {"points": [[31, 13], [41, 13]], "from": "front"}}))
    box, m = ["20", "5", "50", "25", "--zoom", "10"], reading.MARGIN

    def run(name, *options):
        reading.main([str(tmp_path / "sheet.png"), str(tmp_path / name), *box, *options])
        with Image.open(tmp_path / name) as made:
            assert made.size == (300 + m, 200 + m)
            return np.asarray(made).astype(int)[m:, m:]

    big = run("big.png", "--step", "0")
    assert np.allclose(np.argwhere(big.max(-1) < 90).mean(0), (80, 110), atol=1)
    over = run("over.png", "--lines", str(tmp_path / "read.json"))
    drawn = np.flatnonzero(np.abs(over - big).max(-1)[80] > 60)
    assert drawn.min() <= 114 and drawn.max() >= 206
    assert (np.abs(run("grid.png", "--step", "5") - big).max(-1).mean(0) > 20).sum() >= 5
    with pytest.raises(ValueError, match="does not fit"):
        reading.magnify(Image.new("RGB", (10, 10)), (0, 0, 11, 5))


def test_drawn_lines_that_nobody_has_read_stay_pink():
    sheet = Image.new("RGB", (120, 80), "#4a7890")
    pen_ = ImageDraw.Draw(sheet)
    for row in (20, 40, 60):
        pen_.line((10, row, 110, row), fill="#101820", width=2)
    pen_.rectangle((0, 70, 120, 80), fill="#101820")  # an area is no line
    pen_.point((60, 30), fill="#101820")  # nor is a speck
    lines = {"a": [(10, 20), (60, 20.5), (110, 20)], "b": {"points": [(110, 42), (10, 42)]}}
    rest = np.argwhere(reading.unread(sheet, lines))
    assert len(rest) > 180 and set(rest[:, 0]) <= {59, 60, 61}
    assert set(np.argwhere(reading.unread(sheet, {}))[:, 0]) >= {20, 40, 60}
    shown = np.asarray(reading.overlay(sheet, (0, 0, 120, 80), lines, zoom=2)).astype(int)[reading.MARGIN :]
    pink = np.argwhere((shown[..., 0] > 180) & (shown[..., 1] < 70) & (shown[..., 2] > 120))
    assert len(pink) > 300 and 116 <= pink[:, 0].min() and pink[:, 0].max() <= 124


def test_lines_that_begin_together_keep_their_names_readable():
    sheet = Image.new("RGB", (200, 120), "#e8dcd0")
    down, away = [(20, 20), (20, 60), (20, 100)], [(20, 20), (80, 60), (140, 100)]

    def drawn(**lines):
        return np.asarray(reading.overlay(sheet, (0, 0, 200, 120), lines, zoom=4, rest=False)).astype(int)

    alone, both = drawn(first=down), drawn(first=down, second=away)
    name = (alone != drawn(**{" ": down})).any(-1)
    assert name.sum() > 100 and np.array_equal(both[name], alone[name])
    assert (both != drawn(**{"first": down, " ": away})).any(-1).sum() > 100  # the second has its name too


@pytest.mark.parametrize("view", ["front", "back", "left", "right"])
def test_views_drawn_at_another_size_meet_in_the_tables_and_in_the_camera(view):
    head = Frame(C, 1 / 5, origin=(0, 12, 100), at=(0, 2, 20))
    points = np.random.default_rng(4).uniform((-90, -80, 60), (90, 80, 420), (24, 3))
    sheet = C.project(head.metres(points), view, np.array([333.0, 21.0]), 7.0)
    middle = C.project(head.metres((0, 0, 100)), view, np.array([333.0, 21.0]), 7.0)[0]
    near, far = (int(np.argmin(points[:, 2])), int(np.argmax(points[:, 2])))
    drawing = reading.Drawing(view, middle, [(sheet[i, 1], points[i, 2]) for i in (far, near)])
    assert drawing.scale == pytest.approx(5 / 7) and np.allclose(drawing.off, 0)
    table = points[:, [0 if view in ("front", "back") else 1, 2]]
    assert np.allclose(drawing.read(sheet), table) and np.allclose(drawing.place(table), sheet)
    camera = drawing.camera((40, 30, 440, 630), 1.5, head)
    assert camera["size"] == [600, 900]
    again = C.project(head.metres(points), view, camera["origin"], camera["scale"])
    assert np.allclose(again, (sheet - (40, 30)) * 1.5, atol=0.02)


def test_views_that_disagree_say_by_how_much(tmp_path):
    drawing = reading.Drawing("front", 100, [(10, 20), (110, 226), (210, 420)])
    assert np.allclose(drawing.off, (-2, 4, -2)) and drawing.read((100, 110))[1] == 226
    assert drawing.read((101, 230))[1] == pytest.approx(420 + 20 * drawing.scale)
    with pytest.raises(ValueError, match="grow in both"):
        reading.Drawing("left", 0, [(10, 20), (30, 5)])
    sheet, render = Image.new("RGB", (60, 40), "white"), Image.new("RGBA", (100, 60))
    sheet.paste("black", (10, 10, 20, 20))
    render.paste("black", (0, 0, 20, 20))
    for made, name in ((sheet, "sheet.png"), (render, "render.png")):
        made.save(tmp_path / name)
    where = [str(tmp_path / n) for n in ("sheet.png", "beside.png")]
    reading.main([*where, "10", "10", "60", "40", "--render", str(tmp_path / "render.png")])
    with Image.open(tmp_path / "beside.png") as image:
        three = [np.asarray(image.crop((108 * k, 0, 108 * k + 100, 60)).convert("L")) for k in range(3)]
    assert all(t[5, 5] < 10 and t[50, 90] > 245 for t in three)
    with pytest.raises(ValueError, match="does not show the box"):
        reading.beside(sheet, (0, 0, 60, 40), render)


def test_one_width_serves_a_whole_line():
    points, layer = [(4, 4), (12, 20), (30, 30)], pen.Field.over((0, 0, 40, 40), 4, (250, 250, 250))
    assert np.array_equal(layer.line(points, 1.5), layer.line(points, (1.5, 1.5, 1.5)))
    one, many = (eyes.ribbon(face, 1, points, w) for w in (2, (2, 2, 2)))
    assert np.array_equal(one.points, many.points)


def test_an_ear_leaves_the_head_and_wears_its_picture_outside():
    turn = np.linspace(0, 2 * np.pi, 13)[:-1]
    outline = np.stack([22 + 18 * np.cos(turn), 200 - 34 * np.sin(turn)], axis=-1)
    row, angle = np.meshgrid(np.linspace(80, 320, 61), np.linspace(-np.pi, np.pi, 181)[:-1], indexing="ij")
    wide = np.sqrt(np.maximum(120.0**2 - (row - 200) ** 2, 0))
    skin = forms.flank(np.stack([wide * np.sin(angle), -wide * np.cos(angle), row], axis=-1))
    assert np.allclose(skin([0, 60, 0], [200, 200, 260]), (120, 60 * 3**0.5, 60 * 3**0.5), atol=0.5)
    left, right = (forms.ear(outline, (18, 206), skin, (0, 160, 44, 240), side=s) for s in (1, -1))
    assert np.allclose(left.points * (-1, 1, 1), right.points)
    assert volume(left.points, left.faces) > 0 and volume(right.points, right.faces) > 0
    away = left.points[:, 0] - skin(left.points[:, 1], left.points[:, 2])
    outer = np.arange(len(away)) < len(away) // 2
    behind, before = left.points[:, 1] > 36, left.points[:, 1] < 6
    assert away[outer & behind].min() > 8 and away[outer & before].max() < 3
    shown = np.abs(left.uv[..., 0] * 44 - left.points[left.faces, 1]).max(axis=1) < 1e-6
    assert shown[: len(shown) // 2 - 144].all() and not shown[-1440:].any()


def test_lace_web_concentrates_ink_in_rosette_cores_and_is_repeatable():
    s, t = np.meshgrid(np.linspace(0, 60, 72), np.linspace(0, 80, 96))
    core, web, combined = cloth.lace_web(s, t, cell=12.0, seed=7)
    core2, web2, combined2 = cloth.lace_web(s, t, cell=12.0, seed=7)
    assert np.array_equal(core, core2) and np.array_equal(web, web2) and np.array_equal(combined, combined2)
    for arr in (core, web, combined):
        assert arr.shape == s.shape and np.isfinite(arr).all() and arr.min() >= 0 and arr.max() <= 1
    # Core-first floral clusters reach strong ink density while background stays airy
    assert core.max() > 0.8 and core.mean() < 0.35 and web.max() > 0.7
    # Vertical zone bands modulate lower band brighter/denser than upper band; zero band_floor clears empty zone
    bands = np.linspace(0.0, 1.0, s.shape[0])[:, None]
    _, _, banded = cloth.lace_web(s, t, cell=12.0, seed=7, bands=bands)
    assert banded[-24:].mean() > banded[:24].mean()
    zero_zone = np.zeros_like(s)
    zero_zone[48:] = 1.0
    _, _, cleared = cloth.lace_web(s, t, cell=12.0, seed=7, bands=zero_zone, band_floor=(0.0, 0.0))
    assert cleared[:48].max() == 0.0 and cleared[48:].max() > 0.7
    with pytest.raises(ValueError, match="positive"):
        cloth.lace_web(s, t, cell=0.0, seed=7)


def test_leather_and_sheer_matcaps_shape_and_shading_profile():
    boot = pen.leather((26, 24, 30), (10, 9, 14), (240, 242, 248), glints=[(0.0, 0.25, 0.08, 0.9)], n=128)
    assert boot.shape == (128, 128, 3) and np.isfinite(boot).all() and boot.min() >= 0 and boot.max() <= 255
    # Parabolic toe-cap reflection band near y=+0.47 (row ~ 0.265*128) is much brighter than base near y=-0.3
    assert boot[int(0.265 * 128), 64].mean() > boot[int(0.65 * 128), 64].mean() + 90
    # North-pole boot-cuff rim (y > +0.92, row ~ 4) stays dark (no bright white collar stripe!)
    assert boot[4, 64].mean() < 45.0
    # Glint dot near (0, +0.25) raises luminance over glints=()
    plain = pen.leather((26, 24, 30), (10, 9, 14), (240, 242, 248), n=128)
    assert boot[int(0.375 * 128), 64].mean() > plain[int(0.375 * 128), 64].mean() + 40

    nylon = pen.sheer((235, 224, 220), (36, 30, 42), tint=((90, 72, 104), 0.25), n=128)
    assert nylon.shape == (128, 128, 3) and np.isfinite(nylon).all() and nylon.min() >= 0 and nylon.max() <= 255
    # Centre is bright and grazing rim darkens sharply
    assert nylon[64, 64].mean() > nylon[64, 122].mean() + 120
    with pytest.raises(ValueError, match="positive"):
        pen.sheer((240, 230, 225), (30, 30, 40), power=0.0)


def test_plated_cone_produces_closed_outward_plates_and_rivets():
    t = np.linspace(0, 1, 9)
    spine = np.column_stack([12.0 * t + 4.0 * t**2, -6.0 * t**1.5, 40.0 - 52.0 * t])
    radii = np.column_stack([9.0 * (1 - 0.82 * t), 7.5 * (1 - 0.82 * t)])
    plates, rivets = trims.plated_cone(spine, radii, 5, notch=0.25, rivets=4)
    assert len(plates) == 5 and len(rivets) == 16
    frame = Frame(C, scale=0.25)
    for piece in (*plates, *rivets):
        assert volume(piece.points, piece.faces) > 0
        assert piece.uv.min() >= -1e-9 and piece.uv.max() <= 1 + 1e-9
    part = frame.part(join(plates), "horn", "horn")
    check_surface(part.vertices, part.faces, part.uv, part.line_width)
    check_seam(part.vertices, part.seam)
    explicit, no_rivets = trims.plated_cone(spine, radii[:, 0], [(0.0, 0.55), (0.45, 1.0)], rivets=0)
    assert len(explicit) == 2 and no_rivets == [] and all(volume(p.points, p.faces) > 0 for p in explicit)
    # Open-ended armor (e.g. gauntlets/greaves): taper_tip=False places rivets on every plate and honors lobes/tuck
    open_plates, open_rivets = trims.plated_cone(
        spine, radii, 3, notch=0.2, cusp=0.14, lobes=6, tuck=0.65, taper_tip=False, rivets=5
    )
    assert len(open_plates) == 3 and len(open_rivets) == 15
    assert all(volume(p.points, p.faces) > 0 for p in (*open_plates, *open_rivets))
    tile = trims.plate_tile(seed=3)
    assert tile.shape == (240, 512, 3) and np.isfinite(tile).all() and tile.min() >= 0 and tile.max() <= 255
    # Top undercut (row ~ 2) is strictly darker than flared rim catchlight (row ~ 0.974*240)
    assert tile[2].mean() < tile[int(0.974 * 240)].mean() - 60
    with pytest.raises(ValueError, match="spine"):
        trims.plated_cone(spine[:2], radii[:2], 3)
    with pytest.raises(ValueError, match="intervals"):
        trims.plated_cone(spine, radii, [(0.6, 0.4)])
    with pytest.raises(ValueError, match="lobes"):
        trims.plated_cone(spine, radii, 3, lobes=0)


def test_silhouette_diff_reports_exact_edge_offsets_and_board():
    truth = Image.new("RGBA", (80, 60), (0, 0, 0, 0))
    render = Image.new("RGBA", (80, 60), (0, 0, 0, 0))
    ImageDraw.Draw(truth).rectangle((20, 10, 50, 45), fill=(180, 120, 90, 255))
    ImageDraw.Draw(render).rectangle((20, 10, 50, 45), fill=(180, 120, 90, 255))
    exact, board = reading.silhouette_diff(truth, render, step=10)
    assert exact["iou"] == 1.0 and exact["rgb_mae"] == 0.0 and exact["max_abs_edge_px"] == 0
    assert exact["top_diff_px"] == 0 and exact["bot_diff_px"] == 0
    assert board.size == (240, 60)

    # Render protrudes 5 px left and 3 px right
    shifted = Image.new("RGBA", (80, 60), (0, 0, 0, 0))
    ImageDraw.Draw(shifted).rectangle((15, 10, 53, 45), fill=(200, 120, 90, 255))
    left_rep, left_board = reading.silhouette_diff(truth, shifted, box=(10, 5, 70, 55), side="left", step=10)
    right_rep, _ = reading.silhouette_diff(truth, shifted, box=(10, 5, 70, 55), side="right", step=10)
    assert left_board.size == (180, 50)
    assert left_rep["max_abs_edge_px"] == 5 and all(r["diff_px"] == -5 for r in left_rep["rows"])
    assert right_rep["max_abs_edge_px"] == 3 and all(r["diff_px"] == 3 for r in right_rep["rows"])
    assert left_rep["rows"][0]["truth_x"] == 20 and left_rep["rows"][0]["render_x"] == 15
    assert left_rep["iou"] < 1.0 and left_rep["rgb_mae"] == pytest.approx(20.0 / 3.0, abs=0.1)
    with pytest.raises(ValueError, match="matching image sizes"):
        reading.silhouette_diff(truth, Image.new("RGBA", (40, 40)))
    with pytest.raises(ValueError, match="foreground"):
        reading.silhouette_diff(Image.new("RGBA", (20, 20)), Image.new("RGBA", (20, 20)))


def test_ortho_sections_mask_contour_and_mask_spine():
    front = Image.new("RGBA", (120, 160), (0, 0, 0, 0))
    left = Image.new("RGBA", (120, 160), (0, 0, 0, 0))
    back = Image.new("RGBA", (120, 160), (0, 0, 0, 0))
    ImageDraw.Draw(front).rectangle((40, 20, 80, 140), fill=(200, 180, 170, 255))
    ImageDraw.Draw(left).rectangle((48, 20, 76, 140), fill=(200, 180, 170, 255))
    ImageDraw.Draw(back).rectangle((42, 20, 78, 140), fill=(200, 180, 170, 255))
    res = reading.ortho_sections(front, left, back, rows=13)
    assert res["bounds"]["top"] == 20 and res["bounds"]["bottom"] == 140
    assert len(res["sections"]) == 13 and len(res["craft_outline"]) == 13 and len(res["back_half_widths"]) == 13
    # Front half-width = 20, left front/back depths symmetric around left_axis (~62 -> +14, -14)
    assert res["sections"][6][1] == pytest.approx(20.0, abs=0.5)
    assert res["sections"][6][2] == pytest.approx(-res["craft_outline"][6][2], abs=1e-6)
    assert res["sections"][6][2] > 10.0 > res["sections"][6][3]

    # Multi-component mask (e.g. L/R ornaments) + spiky lower edge
    mask = Image.new("RGBA", (100, 80), (0, 0, 0, 0))
    d = ImageDraw.Draw(mask)
    d.polygon([(10, 10), (40, 10), (35, 55), (25, 35), (15, 60)], fill=(255, 255, 255, 255))
    d.rectangle((65, 20, 85, 50), fill=(255, 255, 255, 255))
    mc = reading.mask_contour(mask, max_points=32)
    assert mc["bounds"] == [10, 10, 85, 60] and len(mc["components"]) == 2
    assert mc["components"][0]["area"] > mc["components"][1]["area"]
    assert len(mc["lower_edge"]) > 10 and max(p[1] for p in mc["lower_edge"]) == 60

    # Curved vertical horn/sleeve spine
    horn_m = np.zeros((100, 80), bool)
    for y in range(10, 90):
        cx = int(round(30 + 18 * ((y - 10) / 80.0) ** 2))
        hw = max(2, int(round(2 + 8 * ((y - 10) / 80.0))))
        horn_m[y, cx - hw : cx + hw + 1] = True
    sp = reading.mask_spine(horn_m, samples=9)
    assert len(sp) == 9 and sp[-1][0] > sp[0][0] + 12 and sp[-1][2] > sp[0][2] + 4
    with pytest.raises(ValueError, match="no foreground"):
        reading.mask_contour(np.zeros((16, 16), bool))


def test_fringe_window_locks_and_eye_clearance(shell):
    skin = tresses.Envelope(face, (-100, 60, 100, 230))
    fringe = tresses.Fringe(shell, curves.table([r[:2] for r in BALL]), (120, 175), face=skin)
    # Build a synthetic multi-peak front-hair lower window edge
    wx = np.linspace(-75.0, 75.0, 61)
    wy = 152.0 + 14.0 * np.cos(wx / 12.0) ** 2 + 8.0 * np.exp(-((wx / 18.0) ** 2))
    window_xy = np.column_stack([wx, wy])
    specs = fringe.window_locks(window_xy, (0.0, 56.0), base_locks=4, mid_locks=5, accent_locks=3)
    assert len(specs) == 12
    assert {s["tier"] for s in specs} == {"base", "mid", "accent"}
    # Every generated lock produces valid FrontLock edges & builds via settle/dress
    built_edges = []
    for s in specs:
        a, _ = fringe.edge(s["left"], 24)
        b, _ = fringe.edge(s["right"], 24)
        built_edges.append((a, b))
        assert a.shape == (24, 3) and b.shape == (24, 3)

    # Far eye at x=-50, back=-72, row=175: protruding bang at back=-135 occludes it at yaw=42 deg
    eye_pts = np.array([[-58.0, -68.0, 172.0], [-48.0, -72.0, 176.0], [-38.0, -70.0, 174.0]])
    protruding = (
        np.array([[-32.0, -145.0, 160.0], [-32.0, -145.0, 185.0]]),
        np.array([[-20.0, -145.0, 160.0], [-20.0, -145.0, 185.0]]),
    )
    bad = fringe.solve_eye_clearance(protruding, eye_pts, yaw_deg=42.0)
    assert bad["occluded"] is True and bad["required_pull_back_px"] > 5.0 and bad["recommended_toward"] > 0.0
    # Pulling the bang back by the solved amount clears the far eye completely!
    pull = bad["required_pull_back_px"] + 0.5
    fixed = (protruding[0] + [0.0, pull, 0.0], protruding[1] + [0.0, pull, 0.0])
    good = fringe.solve_eye_clearance(fixed, eye_pts, yaw_deg=42.0)
    assert good["occluded"] is False and good["max_overlap_px"] == 0.0


def test_relief_patch_projects_mask_onto_curved_surface_as_closed_solid():
    mask = np.zeros((64, 64), bool)
    yy, xx = np.mgrid[0:64, 0:64]
    # Star-like crest silhouette inside mask
    dx, dy = xx - 32.0, yy - 32.0
    ang = np.arctan2(dy, dx)
    mask[(np.hypot(dx, dy) <= 18.0 + 5.0 * np.cos(4.0 * ang))] = True
    piece_f = forms.relief_patch(
        mask, (-24.0, 140.0, 24.0, 188.0), face, thick=2.4, lift=0.8, step=2.5, view="front"
    )
    piece_b = forms.relief_patch(
        mask, (-24.0, 140.0, 24.0, 188.0), face, thick=2.4, lift=0.8, step=2.5, view="back"
    )
    for pc in (piece_f, piece_b):
        assert volume(pc.points, pc.faces) > 0
        assert pc.uv.min() >= -1e-6 and pc.uv.max() <= 1.0 + 1e-6
        part = Frame(C).part(pc, "crest", "metal")
        check_surface(part.vertices, part.faces, part.uv, part.line_width)
        check_seam(part.vertices, part.seam)
    # Front view lifts toward -back; back view lifts toward +back
    assert piece_f.points[:, 1].mean() < piece_b.points[:, 1].mean()
    with pytest.raises(ValueError, match="no foreground"):
        forms.relief_patch(np.zeros((16, 16), bool), (0, 0, 10, 10), face)


@pytest.mark.parametrize("view", ["front", "back"])
@pytest.mark.parametrize("slope", [(0, 0), (0.5, 0), (0, 0.5), (0, -1), (0.8, 1.5)])
def test_relief_patch_keeps_its_clearance_on_a_leaning_surface(slope, view):
    mask = np.zeros((41, 41), bool)
    mask[8:33, 8:33] = True
    side = 1 if view == "front" else -1

    def plane(across, row):
        return side * (slope[0] * across + slope[1] * row)

    p = forms.relief_patch(mask, (0, 0, 40, 40), plane, thick=2.0, lift=1.0, bevel=0.0, view=view).points
    height = side * (plane(p[:, 0], p[:, 2]) - p[:, 1]) / np.sqrt(1 + slope[0] ** 2 + slope[1] ** 2)
    face, base = height[: len(p) // 2], height[len(p) // 2 :]
    assert np.allclose(face, 3.0) and np.allclose(base, 1.0)


def test_a_mask_reads_the_same_from_an_array_a_grey_picture_and_an_alpha_layer(shell):
    m = np.zeros((160, 140), bool)
    y, x = np.mgrid[0:160, 0:140]
    m[10:70, 25:116] = True
    m[(y >= 65) & (y <= 150) & (np.abs(x - 70) >= 34) & (np.abs(x - 70) <= 46)] = True
    grey = Image.fromarray(m.astype(np.uint8) * 255)
    layer = Image.new("RGBA", grey.size, (200, 180, 190, 0))
    layer.putalpha(grey)
    fringe = tresses.Fringe(shell, curves.table([r[:2] for r in BALL]), (120, 175))

    def made(mask):
        piece = forms.relief_patch(mask, (-30.0, 140.0, 30.0, 200.0), face)
        locks_ = fringe.from_hair_mask(mask, None, (0.0, 71.0), 56.0, eye_row=150.0, jaw_row=210.0)
        return piece.points.tolist(), locks_

    for picture in (grey, grey.convert("1"), layer):
        assert made(picture) == made(m)
    with pytest.raises(ValueError, match="alpha layer or a greyscale mask"):  # not a full rectangle of hair
        made(grey.convert("RGB"))
    with pytest.raises(ValueError, match="rows and columns"):
        made(np.asarray(layer))


def test_eyes_from_masks_and_reading_ortho_spine(shell):
    # Almond eye masks (width 56, height 22 -> aspect ratio > 2.5, upper eyelid clips top of iris)
    lash = np.zeros((100, 140), bool)
    white = np.zeros((100, 140), bool)
    iris = np.zeros((100, 140), bool)
    yy, xx = np.mgrid[0:100, 0:140]
    white[((xx - 92.0) / 28.0) ** 2 + ((yy - 56.0) / 11.0) ** 2 <= 1.0] = True
    lash[(xx >= 62) & (xx <= 122) & (yy >= 40) & (yy <= 46)] = True
    iris[white & (np.hypot((xx - 92.0) / 11.0, (yy - 52.0) / 12.0) <= 1.0)] = True
    drawing = reading.Drawing("front", 40.0, [(0.0, 100.0), (100.0, 200.0)])
    ep = eyes.from_masks(lash, white, iris, drawing.read, face_half_width=100.0, samples=7)
    assert len(ep["under"]) == 7 and len(ep["over"]) == 7 and len(ep["opening"]) == 12
    assert ep["iris_radii"][1] >= ep["iris_radii"][0]  # anime iris is not wider than tall
    assert ep["visible_top"] < ep["visible_bottom"] and "gap_to_eye_ratio" in ep["metrics"]
    # Resulting Eye builds cleanly on face surface
    eye = eyes.Eye(
        face, 1, under=ep["under"], over=ep["over"], opening=ep["opening"], shut=ep["shut"], scale=ep["scale"]
    )
    assert len(eye.lashes().points) > 0 and len(eye.plate(ep["core"]).points) > 0

    # Independently cropped eye masks (different dimensions!) must raise in from_masks and succeed in fit_masks
    crop_lash = lash[38:52, 58:130]  # wider because of outer lash wing
    crop_white = white[44:68, 63:121]  # tight sclera crop
    crop_iris = iris[44:66, 80:104]  # tight iris crop
    with pytest.raises(ValueError, match="fit_masks"):
        eyes.from_masks(crop_lash, crop_white, crop_iris, drawing.read)
    fp = eyes.fit_masks(
        crop_lash, crop_white, crop_iris, (38.0, 160.0, 102.0, 182.0), face_half_width=126.0, samples=7
    )
    # Exact sclera span preserved (zero spacing drift or iris shrinking from outer lash wing!)
    assert fp["metrics"]["eye_width"] == pytest.approx(64.0, abs=1.5)
    assert fp["metrics"]["gap_to_eye_ratio"] == pytest.approx(76.0 / 64.0, abs=0.05)
    assert fp["metrics"]["inner_over_face_hw"] == pytest.approx(38.0 / 126.0, abs=0.02)
    assert fp["over"][-1][0] > 102.0  # outer lash wing extends naturally past outer sclera corner
    greys = [Image.fromarray(k.astype(np.uint8) * 255) for k in (crop_lash, crop_white, crop_iris)]
    grey_fp = eyes.fit_masks(*greys, (38.0, 160.0, 102.0, 182.0), face_half_width=126.0, samples=7)
    assert grey_fp["metrics"] == fp["metrics"]
    # preserve_aspect=True keeps exact native almond aspect ratio even if sclera_rect is vertically over-tall
    fp_tall = eyes.fit_masks(
        crop_lash, crop_white, crop_iris, (38.0, 145.0, 102.0, 195.0), face_half_width=126.0, samples=7
    )
    assert fp_tall["metrics"]["aspect_ratio"] == pytest.approx(fp["metrics"]["aspect_ratio"], abs=0.05)
    # Mirrored right-eye mask (inner_side="right") gives identical geometry
    fp_r = eyes.fit_masks(
        crop_lash[:, ::-1],
        crop_white[:, ::-1],
        crop_iris[:, ::-1],
        (38.0, 160.0, 102.0, 182.0),
        face_half_width=126.0,
        inner_side="right",
        samples=7,
    )
    assert fp_r["metrics"] == fp["metrics"] and np.allclose(fp_r["over"], fp["over"], atol=0.5)
    eye_f = eyes.Eye(
        face, 1, under=fp["under"], over=fp["over"], opening=fp["opening"], shut=fp["shut"], scale=fp["scale"]
    )
    assert len(eye_f.lashes().points) > 0 and len(eye_f.plate(fp["core"]).points) > 0
    # v6/v8/v9: crease, lower_lash, lower_hairs, 4 inboard spikes, sleek low brow (+ brow_mask), lash_tile, paint_jewel_eye, paint_anime_face
    assert (
        len(fp["crease"]) >= 3
        and len(fp["lower_lash"]) >= 3
        and len(fp["spikes"]) == 4
        and len(fp["lower_hairs"]) == 6
    )
    assert len(fp["brow"]) >= 4 and len(fp["brow_widths"]) == len(fp["brow"])
    assert fp["brow"][1][1] < fp["over"][0][1]  # sleek brow sits above upper lash
    brow_m = np.zeros((24, 70), bool)
    brow_m[8:14, 4:66] = True
    fp_b = eyes.fit_masks(
        crop_lash,
        crop_white,
        crop_iris,
        (38.0, 160.0, 102.0, 182.0),
        brow_mask=brow_m,
        face_half_width=126.0,
        samples=7,
    )
    assert len(fp_b["brow"]) >= 4 and len(fp_b["brow_widths"]) == len(fp_b["brow"])
    assert all(pt[0] <= fp["over"][-1][0] + 1e-6 for sp in fp["spikes"] for pt in sp)
    lt = eyes.lash_tile(size=64)
    assert lt.shape == (64, 64, 3) and lt.min() >= 0 and lt.max() <= 255
    eye_pic = eyes.paint_jewel_eye(
        eye_f, fp, stops=[(0.0, (90, 20, 8)), (0.5, (230, 110, 15)), (1.0, (255, 232, 95))], density=4
    )
    assert eye_pic.ndim == 3 and eye_pic.shape[2] == 3 and np.isfinite(eye_pic).all()
    face_f = pen.Field.over((-140, 120, 140, 260), 2, (252, 224, 217))
    face_pic = eyes.paint_anime_face(
        face_f, blush=(248, 188, 176), nose_row=196.0, mouth_row=222.0, mouth_hw=18.0, eye_spec=fp
    )
    assert face_pic.shape == face_f.c.shape and np.isfinite(face_pic).all() and (face_pic != 252).any()

    # v6/v7/v8/v9: Fringe.flank_wings, Fringe.from_hair_mask (both explicit & to_craft=None auto-fit!), hairpaint.silky_pale, locks.add_split_ends, trims.rimmed_petal_tile
    skin_e = tresses.Envelope(face, (-100, 60, 100, 230))
    fr = tresses.Fringe(shell, curves.table([r[:2] for r in BALL]), (120, 175), face=skin_e)
    flanks = fr.flank_wings(face_hw=68.0, ear_row=155.0, jaw_row=215.0, layers=2)
    assert (
        len(flanks) == 6
        and {f["tier"] for f in flanks} == {"frame", "flank"}
        and {f["side"] for f in flanks} == {1, -1}
    )
    # Synthetic arched wolf-cut front-hair mask with central dip, outward cheek wings, and hanging tresses
    hm = np.zeros((160, 140), bool)
    hy, hx = np.mgrid[0:160, 0:140]
    hm[
        (hy >= 10)
        & (hy <= 75 - 12 * np.cos((hx - 70) / 14.0))
        & (np.abs(hx - 70) <= 45 + 16 * np.exp(-(((hy - 55) / 16.0) ** 2)))
    ] = True
    hm[(hy >= 65) & (hy <= 150) & (np.abs(hx - 70) >= 34) & (np.abs(hx - 70) <= 46)] = True
    mask_specs = fr.from_hair_mask(
        hm,
        lambda pts: np.column_stack([(pts[:, 0] - 70.0) * 1.6, 56.0 + pts[:, 1] * 1.5]),
        (0.0, 71.0),
        face_hw=56.0,
        eye_row=150.0,
        jaw_row=210.0,
        mid_locks=4,
        flank_layers=2,
    )
    assert {"base", "mid", "flank", "frame", "tress"} <= {s["tier"] for s in mask_specs}
    auto_specs = fr.from_hair_mask(
        hm, None, (0.0, 71.0), face_hw=56.0, eye_row=150.0, jaw_row=210.0, mid_locks=4, flank_layers=2
    )
    assert {"base", "mid", "flank", "frame", "tress"} <= {s["tier"] for s in auto_specs}
    assert any(s["name"] == "bang.temple.L" for s in auto_specs)
    a0, f0 = fr.edge(flanks[0]["left"], 24)
    b0, _ = fr.edge(flanks[0]["right"], 24)
    pale = silky_pale(60.0, 150.0, 210.0, role="bangs")
    assert pale.base >= 0.75 and pale.lines_scale < 0.60 and pale.edge_width > 0.50
    parent = locks.FrontLock("flank.L.0", a0, b0, fr.toward(0.4), free=f0, paint=pale, seed=3)
    family = locks.add_split_ends(parent, count=2)
    assert len(family) == 3 and all(isinstance(k, locks.FrontLock) for k in family)
    pic_h, grp_h = locks.dress(locks.settle(family, shell), width=1024)
    assert pic_h.shape[1] == 1024 and "hair" in grp_h
    rpt = trims.rimmed_petal_tile(
        52.0, 36.0, [(0, 0.28), (0.5, 1.0), (1.0, 0.02)], stops=[(0, (96, 0, 8)), (1, (240, 60, 40))], size=128
    )
    assert rpt.shape == (128, 128, 3) and rpt.min() >= 0 and rpt.max() <= 255 and rpt[64, 1].mean() > 160.0

    # Orthogonal horn masks -> 3D craft spine & (rx, r_back) radii from base to tip
    fm = np.zeros((100, 100), bool)
    sm = np.zeros((100, 100), bool)
    for y in range(15, 85):
        u = (y - 15) / 70.0
        cx_f = int(round(62 + 12 * np.sin(np.pi * u)))
        cx_s = int(round(45 + 14 * (1 - u)))
        hw_f = max(2, int(round(2 + 9 * u)))
        hw_s = max(2, int(round(2 + 7 * u)))
        fm[y, cx_f - hw_f : cx_f + hw_f + 1] = True
        sm[y, cx_s - hw_s : cx_s + hw_s + 1] = True
    sp3, rad2 = reading.ortho_spine(fm, sm, front_axis=50.0, side_axis=50.0, samples=9)
    assert sp3.shape == (9, 3) and rad2.shape == (9, 2)
    assert sp3[0, 2] > sp3[-1, 2] and rad2[0, 0] > rad2[-1, 0]  # base (bottom, wide) -> tip (top, narrow)
    plates, rivets = trims.plated_cone(sp3, rad2, 5, cusp=0.12, rivets=4)
    assert len(plates) == 5 and all(volume(p.points, p.faces) > 0 for p in (*plates, *rivets))
