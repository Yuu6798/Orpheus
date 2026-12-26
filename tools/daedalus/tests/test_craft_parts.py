"""Craft parts that no recipe here uses, each called on a small made-up shape, and inputs at the edge of what they take."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy.spatial import KDTree
from test_craft import BALL, RED, WHITE, C, cape

from daedalus import measure
from daedalus.contract import Design, digest, read, write
from daedalus.craft import cloth, curves, forms, locks, pen, reading, tint, tresses, trims, weights
from daedalus.craft.hairpaint import silky_pale
from daedalus.craft.pieces import quads, volume
from daedalus.craft.shell import Outline, Shell
from daedalus.demo import doll
from daedalus.exporters.model3d import artifacts, publish
from daedalus.geometry.head import front_uv
from daedalus.geometry.sdf import ellipsoid, surface_nets
from daedalus.layers import coverage
from daedalus.look.paint import atlas
from daedalus.rig.skeleton import humanoid
from daedalus.tables import Sections

GOLD = [(90, 40, 10), (180, 110, 40), (240, 190, 90), (255, 240, 190)]
STOPS = [(0, GOLD[0]), (0.5, GOLD[1]), (1, GOLD[2])]


@pytest.fixture(scope="module")
def shell():
    return Shell.from_outline((0, 5, 150), Outline(BALL), low=-40)


@pytest.fixture
def skirt():
    """The surface of a skirt, and what a painter is told about its unrolled picture."""
    rings = forms.Rings([(20, -14, 14, 0, 2, 2, 100, 100, 100), (60, -50, 50, 0, 2, 2, 200, 200, 200)])
    seen, board = {}, cloth.Cloth(width=1024, density=3)

    def paint(texels):
        seen.update(texels)
        return np.full((*texels["s"].shape, 3), 120.0)

    board.add("skirt", rings.grid(40, 16)[2], paint, ring=True)
    board.finish()
    return rings, seen


def painted(made, shell, **options):
    """The picture of settled locks, checked for holes in the numbers."""
    picture, named = locks.dress(locks.settle(made, shell), width=1024, **options)
    assert np.isfinite(picture).all() and all(np.isfinite(p.points).all() for p in named.values())
    return picture, named


def test_masks_with_sixteen_bits_are_scaled_to_eight(tmp_path):
    m = np.zeros((24, 32), np.uint16)
    m[3:21, 4:28] = 30000  # darker than the middle, so it does not count
    m[8:16, 10:22] = 65535
    fine, plain = Image.fromarray(m), Image.fromarray((m >> 8).astype(np.uint8))
    assert fine.mode == "I;16"
    for mask in (fine, plain, m, np.asarray(plain)):
        assert np.array_equal(coverage(mask), m == 65535)
    fine.save(tmp_path / "fine.png")
    plain.save(tmp_path / "plain.png")
    Image.new("RGB", (32, 24), "#442211").save(tmp_path / "sheet.png")
    files = {name: name + ".png" for name in ("fine", "plain", "sheet")}
    write(tmp_path / "spec.json", dict(schema_version="daedalus-spec/0.1", files=files))
    design, frame = Design.load(tmp_path / "spec.json"), dict(size=[32, 24], sheet="sheet")
    a, b = (np.asarray(measure.reference(design, dict(frame, mask=name))) for name in ("fine", "plain"))
    assert np.array_equal(a, b)
    assert a[10, 12, 3] == 255 and a[5, 6, 3] == 30000 >> 8


def test_a_transparent_colour_of_a_palette_is_the_alpha_of_a_mask(tmp_path):
    mask = Image.new("P", (32, 24))
    mask.putpalette([255, 255, 255, 20, 30, 40])  # the figure is darker than what is around it
    mask.paste(1, (6, 4, 25, 20))
    mask.save(tmp_path / "mask.png", transparency=0)
    Image.new("RGB", (32, 24), "#442211").save(tmp_path / "sheet.png")
    files = dict(sheet="sheet.png", mask="mask.png")
    write(tmp_path / "spec.json", dict(schema_version="daedalus-spec/0.1", files=files))
    design, figure = Design.load(tmp_path / "spec.json"), np.zeros((24, 32), bool)
    figure[4:20, 6:25] = True
    for left, top, right, bottom in ((0, 0, 32, 24), (4, 2, 30, 22)):
        frame = dict(sheet="sheet", mask="mask", crop=[left, top, right, bottom], size=[right - left, bottom - top])
        seen = np.asarray(measure.reference(design, frame))[..., 3]
        assert np.array_equal(seen, np.where(figure[top:bottom, left:right], 255, 0))
    with Image.open(tmp_path / "mask.png") as again:
        assert np.array_equal(coverage(again), figure)


def test_a_flat_handoff_holds_every_image_that_its_materials_name(tmp_path):
    data = doll()
    data["parts"] = [p for p in data["parts"] if p["id"] == "head"]
    data["views"] = {"front": {"size": [60, 90], "origin": [30, 3], "scale": 0.5}}
    data["materials"]["skin"] = dict(group="face", texture="skin.png")
    pictures = dict(tartan="weave", ribbon="weave", badge="enamel")
    data["materials"] |= {name: dict(picture=picture) for name, picture in pictures.items()}
    data["recipe"] = "make.py"
    recipe = """
import numpy as np

def assemble(ctx):
    ctx.picture("weave", np.full((4, 6, 3), 120))
    ctx.picture("enamel", np.full((2, 2, 3), 220))
    return ctx.spec["parts"]
"""
    (tmp_path / "make.py").write_text(recipe, encoding="utf8")
    Image.new("RGB", (8, 8), "#ddb8a0").save(tmp_path / "skin.png")
    write(tmp_path / "spec.json", data)
    design, flat = Design.load(tmp_path / "spec.json"), tmp_path / "flat"
    publish(design.path, flat, design.context())
    declared = set(artifacts(design).values())
    named = {m.get("image", "paint.png") for m in read(flat / "materials.json").values()}
    assert named == {"paint.png", "texture-000.png", "picture-000.png", "picture-001.png"} <= declared
    assert all(digest(flat / name) == digest(flat / "take" / name) for name in declared)


def test_a_picture_is_all_the_paint_of_its_material():
    pictures = dict(plain=np.zeros((2, 2, 3)))
    for extra in (dict(color="#ffffff"), dict(marks=[]), dict(texture="map.png"), dict(alpha_cutoff=0.5)):
        styles = dict(a=dict(picture="plain"), b=dict(picture="plain", **extra))
        with pytest.raises(ValueError, match="replaces"):
            atlas(styles, resolve=lambda _: Path(__file__), pictures=pictures)


def test_a_face_map_keeps_the_shares_and_moves_of_its_part():
    ball = surface_nets("head", ellipsoid((0, 0, 1), 0.1), [(-0.12, -0.12, 0.88), (0.12, 0.12, 1.12)], 0.03)
    ball.shares, ball.moves = {"Head": 0.25, "Neck": ball.vertices[:, 2]}, {"mouth.open": ball.vertices * 0.1}
    made = front_uv(ball, C, (-30, 110, 30, 180), rear_uv=(0.01, 0.01))
    assert len(made.vertices) > len(ball.vertices)
    assert np.array_equal(made.shares["Neck"], made.vertices[:, 2])
    assert made.shares["Head"].tolist() == [0.25] * len(made.vertices)
    assert np.array_equal(made.moves["mouth.open"], made.vertices * 0.1)


def test_tables_of_joints_may_leave_joints_out():
    rig = weights.Rig.of(humanoid(C, {}))
    points = np.zeros((3, 3))
    some = np.array([1.0, 0.5, 0])

    def shares(values):
        table = rig.shares(points, values)
        assert np.allclose(table.matrix()[1].sum(axis=1), 1)
        return {name: w for name, w in table.w.items() if np.any(w > 1e-12)}

    # The joints in between pass the value on and take nothing
    got = shares({"Neck": some})
    assert set(got) == {"Neck", "Hips"} and np.allclose(got["Neck"], some)
    got = shares({"Chest": 0.6 * some, "Neck": some})  # never more than the last joint before it that is given
    assert set(got) == {"Neck", "Hips"} and np.allclose(got["Neck"], 0.6 * some)
    got = shares({"Neck": 0.8 * some, "Clavicle.L": 0.8 * some, "Clavicle.R": 0 * some})
    assert np.allclose(got["Neck"], [0.5, 0.4, 0]) and np.allclose(got["Clavicle.L"], got["Neck"])
    # Everything follows the root: its own value says nothing
    for values in ({}, {"Hips": 0.2 * some}, {"Neck": 0 * some}):
        assert set(shares(values)) == {"Hips"}
    full = {j: some for j in ("Spine", "Chest", "UpperChest")}
    assert all(np.array_equal(w, shares(full)[j]) for j, w in shares(full | {"Hips": 0 * some}).items())


def test_chains_of_a_sheet_may_differ_in_length_and_loose_cloth_keeps_its_shares():
    place = np.linspace(-1, 4, 11)
    half = np.full(11, 0.5)
    table = weights.hang([(["a0", "a1", "a2"], half), (["b0", "b1"], half)], place, weights.Table.one(11, "Hips"))
    assert np.allclose(table.matrix()[1].sum(axis=1), 1)
    assert table.w["a2"][-1] == table.w["b1"][-1] == 0.5 and table.w["Hips"][0] == 1
    x, y = np.meshgrid(np.arange(9.0), np.arange(5.0))
    sheet = np.stack([x.ravel(), y.ravel(), 0 * x.ravel()], axis=1)
    points = np.concatenate([sheet, sheet[:, :3] * (0.1, 0.1, 1) + (4, 2, 1)])  # a small bit beside the crease
    faces = np.vstack([quads(5, 9), quads(5, 9) + 45])
    given = weights.Table(90, {"a": np.r_[sheet[:, 0] / 8, np.full(45, 0.3)]})
    given.w["b"] = 1 - given.w["a"]
    crease = [22, 45 + 22]
    out = weights.even_out(given, points, faces, crease, lambda t: [points * (1 + t.w["a"][:, None])], band=3)
    assert np.allclose(out.matrix()[1].sum(axis=1), 1) and np.allclose(out.w["a"][45:], 0.3)
    assert np.abs(out.w["a"][:45] - given.w["a"][:45]).max() > 1e-3


def test_light_from_straight_above_and_walls_that_turn_back():
    for axis in ((0, 0, 1), (0, 0, -2), (0.3, -1, 0.2)):
        ways = curves.directions(40, axis, 60)
        assert np.allclose(np.linalg.norm(ways, axis=1), 1)
        assert (ways @ (np.array(axis) / np.linalg.norm(axis)) >= 0.5 - 1e-9).all()
    x, y = (q.ravel() for q in np.meshgrid(np.linspace(-20, 20, 15), np.linspace(-20, 20, 15)))
    floor, up = np.stack([x, y, 0 * x], axis=1), np.tile([0, 0, -1.0], (len(x), 1))
    roof = np.array([[[0, -30, -9], [30, -30, -9], [30, 30, -9], [0, 30, -9.0]]])
    dark = tint.hidden(floor, up, roof, np.array([[0, 0, -1.0]]))
    assert (dark[x > 4] == 1).all() and not dark[x < -4].any()
    # A bell with an inside. Its tile runs along the wall, down one side and up the other
    for last, wall in ((0.0, False), (1e-15, False), (2.0, True)):
        bell = trims.turned((0, 0, 0), (0, 0, 1), [(0, 0.1), (0, 5), (10, 8), (9.5, 7), (last, 0.1)], wall=wall)
        assert np.ptp(bell.uv, axis=(0, 1)) == pytest.approx([1, 1]) and bell.uv.min() == 0
    coin = trims.turned((0, 0, 0), (0, 0, 1), [(0, 0.1), (0, 5)])  # flat, so it has no height at all
    assert np.ptp(coin.uv, axis=(0, 1)) == pytest.approx([1, 1])


def test_rays_have_to_come_out_of_a_solid():
    line = np.stack([np.zeros(9), np.zeros(9), np.linspace(-5, 5, 9)], axis=1)
    across, away = np.tile([1.0, 0, 0], (9, 1)), np.tile([0, 1.0, 0], (9, 1))

    def ball(x, y, z):
        return np.sqrt(x**2 + y**2 + z**2) - 90

    grid, r = forms.shoot(ball, line, across, away, np.arange(0, 360, 30.0), reach=95)
    assert np.allclose(np.linalg.norm(grid, axis=2), 90, atol=1e-3) and r.shape == (9, 12)
    with pytest.raises(ValueError, match="108 of 108 rays are still inside after 70"):
        forms.shoot(ball, line, across, away, np.arange(0, 360, 30.0))


def test_marks_go_on_over_the_seam_of_a_ring(skirt):
    box = [(-8, 10), (8, 10), (8, 30), (-8, 30)]
    for wrap in (True, False):
        flat, shaded = np.zeros((40, 100, 3), np.float32), np.zeros((40, 100, 3), np.float32)
        pen.Pen(flat, wrap=wrap).poly(box, (150, 0, 0))
        pen.Pen(shaded, wrap=wrap).gradient(box, [(0, (100, 0, 0)), (1, (200, 0, 0))], (0, 10), (0, 30))
        assert shaded[20, 3, 0] == pytest.approx(150, abs=6) and shaded[12, 3, 0] < shaded[28, 3, 0]
        assert (
            np.allclose(shaded[12:28, 95, 0], shaded[12:28, 3, 0] * wrap, atol=1) and (flat[20, 95, 0] > 0) == wrap
        )
    _, texels = skirt
    ground = np.full((*texels["s"].shape, 3), 100, np.float32)
    marks = pen.Pen(ground.copy(), to=pen.OnView(texels, "front"))
    marks.gradient(
        [(-6, 140), (6, 140), (0, 160)], STOPS, (0, 140), (0, 400)
    )  # a colour that ends beside the cloth
    assert np.array_equal(marks.c, ground)
    stamp = pen.Stamp(
        lambda p: (p.leaf((-4, 0), 0.2, 9, 2, (250, 20, 20)), p.dot((0, 0), 2, (20, 250, 20))), (-6, -6, 6, 6)
    )
    for angle, flip in ((0, 1), (90, -1)):
        done = stamp.on(texels, ground, (0, 150), angle, flip=flip)
        assert 100 < (np.abs(done - ground).max(axis=-1) > 20).sum() < 0.05 * ground[..., 0].size


def test_a_line_across_the_cut_of_a_ring_stays_in_its_view(skirt):
    _, texels = skirt  # its rings start, and are cut, at the back
    front, back = texels["n"][..., 1] < -0.3, texels["n"][..., 1] > 0.3

    def painted_by(view, *lines):
        c = np.zeros((*texels["s"].shape, 3), np.float32)
        for line in lines:
            pen.Pen(c, to=pen.OnView(texels, view), wrap=True).stroke(line, 1.5, (255, 255, 255))
        return c[..., 0] > 60

    across = [(-12, 150), (0, 151), (12, 150)]
    behind = painted_by("back", across)
    assert not (behind & front).any() and (behind & back).sum() > 1000
    halves = painted_by("back", across[:2], across[1:])
    assert (behind & halves).sum() > 0.9 * behind.sum()
    seen = painted_by("front", across)
    assert (seen & front).sum() > 1000 and not (seen & back).any()


def test_a_wide_line_is_as_thick_as_it_says():
    board = pen.Field.over((0, 0, 100, 60), 4, (0, 0, 0))
    for width in (3, 8, 20):
        line = board.line([(20, 30), (50, 30), (80, 30)], width)
        assert line[:, 200].sum() / 4 == pytest.approx(width, abs=0.3)


def test_no_rim_is_left_where_the_cloth_was_taken_away():
    x, y = np.linspace(-20, 20, 21)[None], np.linspace(100, 140, 21)[:, None]
    flat = np.stack(np.broadcast_arrays(x, -10.0, y), axis=-1)
    keep = np.ones((20, 20), bool)
    keep[-8:, 6:14] = False
    board = cloth.Cloth(width=512, density=4)
    board.add("a", flat, lambda t: np.full((*t["s"].shape, 3), 100.0), keep=keep, rims=("bottom", "left"))
    faces = board.finish()[1]["a"].faces
    kept, rims = faces[: keep.sum()], faces[keep.sum() :]
    assert len(rims) == 12 + 20
    assert np.isin(rims[rims < 21 * 21], kept).all()


@pytest.mark.parametrize("wrist", [((26, 94), (15, 104)), ((200, 200), (200, 240)), ((180, 120), (215, 140))])
def test_a_cuff_goes_on_down_an_arm_that_hangs_or_is_raised(wrist):
    start = (15, 34, 4, 44) if wrist[0] == (26, 94) else (100, 200, 100, 240)
    sleeve = forms.Sleeve([(*start, 0, 20), (*wrist[0], *wrist[1], 0, 16)], tilt=(6.0, 0.0))
    turn = np.arange(-180, 180, 30.0)
    way = np.mean(wrist, axis=0) - 0.5 * (np.array(start[:2]) + start[2:])
    way /= np.linalg.norm(way)
    cuff = sleeve.cuff(turn[None], np.linspace(0, 1, 5)[:, None], 10.0).mean(axis=1)[:, [0, 2]]
    assert (cuff[-1] - cuff[0]) @ way > 12
    end = sleeve(turn, np.full(12, sleeve.length))[:, [0, 2]] @ way
    # The tilt draws the back of the sleeve further down the arm than its front, however it is held
    assert end[np.argmax(np.sin(np.radians(turn)))] - end[np.argmin(np.sin(np.radians(turn)))] > 10


def test_split_ends_shine_beside_their_lock(shell):
    lock = cape(shell)[2]
    lock.options["sheen"] = [(tresses.passes(lock.L, lock.R, 185.0), 20, 0.9)]
    for child in locks.add_split_ends(lock, count=3, start=(0.3, 0.4))[1:]:
        ((place, height, strength),) = child.options["sheen"]
        middle = 0.5 * (child.L + child.R)
        down = np.r_[0, np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))]
        assert np.interp(place, down, middle[:, 2]) == pytest.approx(185, abs=8) and (height, strength) == (20, 0.9)


def test_the_inside_of_a_lock_may_leave_out_its_painted_edges(shell):
    group = cape(shell)[0].group
    whole, inset = (painted(cape(shell)[:1], shell, inner=(group,), inset=v)[1][group] for v in (0.0, 0.4))
    moved = np.abs(whole.uv - inset.uv).max(axis=(1, 2)) > 1e-9
    assert np.allclose(whole.points, inset.points) and 0 < moved.sum() < len(moved)
    inside = whole.uv[moved][..., 0], inset.uv[moved][..., 0]
    assert np.ptp(inside[1]) == pytest.approx(0.6 * np.ptp(inside[0]), rel=0.02)


def test_a_layer_that_fills_its_crop_is_read_by_its_alpha():
    strap = Image.new("RGBA", (160, 24), (0, 0, 0, 0))
    ImageDraw.Draw(strap).rounded_rectangle((0, 0, 159, 23), 4, fill=(200, 40, 40, 255))
    found = reading.mask_contour(strap)
    assert found["area"] == coverage(strap).sum() > 3700 and found["bounds"] == [0, 0, 159, 23]
    assert reading.silhouette_diff(strap, strap)[0]["iou"] == 1
    with pytest.raises(ValueError, match="the render has none"):
        reading.silhouette_diff(strap, Image.new("RGB", strap.size, "white"))


def test_patterns_know_where_they_are(skirt):
    s, t = np.meshgrid(np.linspace(-30, 30, 120), np.linspace(0, 40, 90))
    for flowers in (cloth.florets, cloth.blooms, cloth.lilies):
        values = flowers(s, t, 12, 5, 3)
        assert all(np.isfinite(v).all() and v.shape == s.shape for v in values)
        assert 0.02 < (values[0] > 0).mean() < 0.6 and len(np.unique(values[-1])) > 6
    name, edge, high = cloth.shards(s, t, 6, 9, 1)
    assert edge.min() >= 0 and -1 <= high.min() < 0 < high.max() <= 1 and len(np.unique(name)) > 20
    assert 0 < np.abs(np.subtract(cloth.crumple(s, t, 4), (s, t))).max() < 3
    rings, texels = skirt
    ground = np.full((*texels["s"].shape, 3), 120.0)
    lace = cloth.lace_edge(ground, texels, 12, 5, *GOLD, (20, 10, 10))
    assert np.array_equal(lace[0], ground[0]) and np.ptp(lace[-9:]) > 40
    shade = cloth.form(texels, (0.5, 0.5, 0.6))
    assert shade.min() >= 0.5 - 1e-6 and shade.max() <= 1 and np.ptp(shade) > 0.3
    ramps = cloth.Ramps({"red": [(0, (0, 0, 0)), (1, (255, 0, 0))], "blue": [(0, (0, 0, 0)), (1, (0, 0, 255))]})
    red, blue = (ramps.lining(n, np.full((3, 4), 1.0), ring=True) for n in ("red", "blue"))
    assert red.shape == blue.shape == (8, 4, 2) and not np.allclose(red, blue)
    # A place read off a view is the same place on the surface
    for view, side in (("front", -1), ("back", 1)):
        angle, row = rings.near(view)(np.array([[5.0, 150.0]]))[0]
        at = rings(angle, row)
        assert np.allclose(at[[0, 2]], (5, 150), atol=0.05) and at[1] * side > 20
    assert np.isnan(rings.near()(np.array([[500.0, 150.0]]))).all()
    assert np.isfinite(rings.drawn([(5, 150), (90, 150)])).all()
    tree, places = rings.tree()
    k = tree.query(rings(30.0, 0.5))[1]
    assert np.allclose(rings(*places[k]), rings(30.0, 0.5), atol=2)
    lapel = [forms.seam(rings, [(a, 0.2), (a + 5, 0.5), (a + 9, 0.9)]) for a in (-20, -40)]
    for scallop in (0.0, 1.0):
        band = forms.strip(rings, *lapel, 1.0, 60, 5, scallop=scallop)
        assert all(np.isfinite(np.asarray(q, float)).all() for q in band)


def test_things_are_laid_on_what_lies_below():
    def ball(x, y, z):
        return np.sqrt(x**2 + y**2 + z**2) - 20

    front = forms.Facing(ball, (-25, 25), (-25, 25), (-40, 40))
    assert front(0, 0) == pytest.approx(-20, abs=1e-3) and front(24.9, 24.9) == pytest.approx(40)
    x, y = (q.ravel() for q in np.meshgrid(np.linspace(-20, 20, 60), np.linspace(-20, 20, 60)))
    sheets = [np.stack([x, 0 * x + d, y], axis=1) for d in (-3, 3)]
    for view, depth in (("front", -3), ("back", 3)):
        assert forms.Under(np.concatenate(sheets), view)(3.3, 4.4) == pytest.approx(depth)
    skin = KDTree(sheets[0]), sheets[0], np.tile([0, -1.0, 0], (len(x), 1))
    laid = forms.push_out(np.array([[0, -3.2, 0], [0, -9.0, 0]]), [skin], 1.0)
    assert np.allclose(laid[:, 1], (-4, -9), atol=0.05)
    grid = np.stack(np.meshgrid([0, 4.0, 9], [0, 4.0, 9], [15.0], indexing="ij"), axis=-1)
    limb = forms.rod(grid, [(0, 0, 0), (0, 0, 15), (0, 0, 30)], [(5, 2), (5, 2), (5, 2)])[..., 0]
    assert limb[0, 0] < 0 and limb[1, 0] < 0 < limb[0, 1] and limb[2, 2] > 0
    deep = weights.pull(lambda p: np.linalg.norm(p, axis=-1) - 20, np.array([[0, 0, 26.0], [15, 0, 0]]))
    assert np.allclose(np.linalg.norm(deep, axis=1), 18, atol=0.05)


def test_chains_share_what_hangs_between_them():
    one, two = (weights.Table.one(4, name) for name in ("a", "b"))
    half = weights.mix(one, two, np.array([0, 0.3, 0.7, 1.0]))
    assert np.allclose(half.w["b"], [0, 0.3, 0.7, 1]) and np.allclose(half.matrix()[1].sum(axis=1), 1)
    rows = np.array([10, 20, 35])
    assert np.allclose(weights.rung(rows, np.array([10, 15, 27.5])), [0, 0.5, 1.5])
    columns, place = [["a0"], ["b0"], ["c0"]], np.array([0, 0.4, 2, 2.6])
    shares = {chain[0]: k for chain, k in weights.between(columns, place, ring=True)}
    assert np.allclose(sum(shares.values()), 1) and np.allclose(shares["a0"], [1, 0.6, 0, 0.6])
    nodes = np.array([[[x, 0, y] for y in rows] for x in (-10, 0, 10)], float)
    assert np.allclose(weights.lane(nodes, rows, np.array([[-10, 1, 15], [5, 0, 22.0]])), [0, 1.5])
    free = np.zeros(36, bool)
    free[14:16] = True
    ramp = np.repeat(np.arange(6) / 5, 6)
    whole = weights.membrane(weights.Table(36, {"a": np.where(free, 0, ramp), "b": 1 - ramp}), quads(6, 6), free)
    assert np.allclose(whole.w["a"], ramp, atol=0.05) and np.allclose(whole.matrix()[1].sum(axis=1), 1)


def test_ornaments_and_their_tiles():
    leaf = trims.puff([(0, 0), (10, -4), (20, 0), (10, 4)], [(0, 0), (20, 0)], 3)
    assert leaf.points[:, 2].max() == pytest.approx(3, abs=0.3) and abs(volume(leaf.points, leaf.faces)) > 50
    outline = [(0, 0.2), (0.6, 1.0), (1, 0.05)]
    flowers = [
        (
            (x, back, 50.0),
            trims.facing(0.0),
            [trims.place(trims.petal(20, 16, outline), (x, back, 50), 0, 0, 72 * i + x) for i in range(5)],
        )
        for x, back in ((0, 0.0), (9, 3.0))
    ]
    assert trims.untangle(flowers)[1, 0] > 0 and not trims.untangle(flowers)  # the second time nothing crosses
    tiles = [
        trims.petal_tile(20, 16, outline, 3, stops=STOPS, fold=(0.7, 0.6, 0.6), vein=GOLD[0], rim=GOLD[3]),
        trims.strand_tile(3, STOPS, (0.6, 0.6, 0.7), GOLD[3], GOLD[0]),
        trims.threads_tile((80, 120), 3, STOPS, GOLD[0], GOLD[3]),
        trims.gem_tile(STOPS, GOLD[0], GOLD[3], (20, 10, 10), turn=2),
        pen.matcap(STOPS, spot=(0.2, 0.3, 0.1, GOLD[3]), rim=(GOLD[0], 0.5)),
        pen.metal(*GOLD),
    ]
    for tile in tiles:
        assert np.isfinite(tile).all() and tile.min() >= 0 and tile.max() <= 255.01 and np.ptp(tile) > 100


@pytest.mark.parametrize("role", ["bangs", "side", "back", "inner"])
def test_light_hair_of_every_place_and_locks_without_a_highlight(shell, role):
    picture, _ = painted(cape(shell, silky_pale(60, 150, 210, role=role))[:2], shell)
    assert np.ptp(picture) > 60
    grey = replace(WHITE, band=((0, 0.0), (400, 0.0), (500, 1.0)))  # the bright band lies below every lock
    painted(cape(shell, grey)[:2], shell)


def test_locks_are_piled_split_and_laid_like_tiles(shell):
    low, middle, high = cape(shell)[1:4]
    base, top = locks.settle([low, high], shell), [middle]
    up = locks.pile(top, base, shell)
    assert up[top[0].name] > 0
    tiles = cape(shell, RED, group="g")[:2]
    tiles = [
        locks.Shingle(q.name, q.L, q.R, paint=RED, group="g", density=2, tilt=t)
        for q, t in zip(tiles, (1.5, lambda s: 0.01 * s), strict=True)
    ]
    picture, named = painted(tiles, shell, inner=("g",), inside={"g": (0.3, 0.3, 0.3)})
    assert set(named) == {"g"} and np.ptp(picture) > 60
    lock = cape(shell)[2]
    assert [q is lock for q in locks.add_split_ends(lock, count=3)] == [True, False, False, False]
    hairs = [
        tresses.strand("a", [(0, 100, 60), (5, 120, 120), (0, 124, 170)], 3, shell=shell, paint=RED, density=3),
        tresses.strand(
            "b", [(9, 100, 60), (9, 120, 120), (9, 124, 170)], 3, normal=(0, 1, 0), paint=RED, density=3
        ),
    ]
    painted([*locks.add_split_ends(lock, count=2), *hairs], shell)
    assert tresses.sunk(1.0)(np.array([0, 30.0]), None).tolist() == [-11, 1]
    assert tresses.climb(1.0, (2.0, 0, 30), (1.0, 60, 90))(np.array([0, 45, 95.0]), None).tolist() == [1, 3, 4]
    assert 0 < tresses.passes(lock.L, lock.R, 150.0) < lock.s[-1]
    ground = tresses.cap(shell, 60.0, lambda a: 110 + 0.4 * a)
    assert (shell.normal(ground.points) * (shell.snap(ground.points) - ground.points)).sum(axis=1).min() > 5


def test_sections_read_from_two_views_fit_the_tables_that_take_them():
    y, x = np.mgrid[0:300, 0:240]
    share = 1 - np.abs(y - 140) / 120.5  # a diamond: both ends are one pixel wide

    def view(middle, half):
        return Image.fromarray(np.dstack([(np.abs(x - middle) <= half * share) * 255] * 4).astype(np.uint8))

    # The front view leans to one side further down. The profile stands behind its axis by 6 pixels
    front, left = view(118 + 0.1 * (y - 140), 60), view(110, 84)
    read_ = reading.ortho_sections(front, left, rows=25, front_axis=118, left_axis=104)
    table = Sections(read_["sections"])
    for row in (90.0, 140.0, 200.0):
        k = 1 - abs(row - 140) / 120.5
        half, ahead, behind, cheek, centre = table(row)
        assert np.allclose([half, ahead, behind], [60 * k, 84 * k - 6, -84 * k - 6], atol=1.2)
        assert cheek == ahead and centre == pytest.approx(0.1 * (row - 140), abs=0.6)
        across = centre + np.array([0, 0.6, 0.8]) * half  # an ellipse on that centre
        assert np.allclose(table.surface(across, row), -6 + 84 * k * np.array([1, 0.8, 0.6]), atol=1.5)
    rows = np.array(read_["craft_outline"])
    assert rows.shape == (25, 6) and (rows[:, 2] < 0).all() and (rows[:, 3] > 0).all()
    around = Shell.from_outline((0, 6, 140), Outline(rows), low=-40)
    assert around.front(0, 140)[1] == pytest.approx(-78, abs=1.2)
    assert around.around(180, 140)[1] == pytest.approx(90, abs=1.2)
    assert abs(around.around(90, 140)[0]) == pytest.approx(60, abs=1.2)
