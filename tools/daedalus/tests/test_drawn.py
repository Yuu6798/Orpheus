"""Heads read from drawn layers. The layers are those of `examples/layers.py`: what it draws is what has to be found."""

import json
import re
import runpy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy.ndimage import binary_closing, binary_fill_holes

from daedalus.build import build
from daedalus.cli import main
from daedalus.contract import read, write
from daedalus.craft.pieces import square
from daedalus.drawn import hairs, lines, maps, solids
from daedalus.drawn.bust import Head
from daedalus.drawn.combing import comb
from daedalus.drawn.heads import FrontHead, SideHead
from daedalus.drawn.kit import PARTS, Kit, crops
from daedalus.drawn.mane import Choice, blunt, head_of_hair
from daedalus.drawn.mantle import Mantle, mantles, oval
from daedalus.drawn.recipe import gaps, head
from daedalus.drawn.strands import OUT, pointed, rooted
from daedalus.drawn.traced import sheet
from daedalus.drawn.views import Side
from daedalus.verify import verify_take

DOLL = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "layers.py"))
TONE = np.array(DOLL["HAIR"], float)


@pytest.fixture(scope="module")
def kit(tmp_path_factory):
    folder = tmp_path_factory.mktemp("drawn") / "kit"
    DOLL["draw"](folder)
    return folder / "kit.json"


@pytest.fixture(scope="module")
def design(kit):
    folder = kit.parents[1] / "design"
    head(kit, folder)
    return folder


@pytest.fixture(scope="module")
def tables(design):
    return {name: read(design / f"{name}.json") for name in ("read", "hair", "parts", "report", "spec")}


@pytest.fixture(scope="module")
def take(design):
    """Two small views are enough to see whether everything lies where it was drawn."""
    spec = read(design / "spec.json")
    views = {view: spec["views"][view] for view in ("front", "left")}
    write(design / "small.json", spec | {"views": views})
    folder = design.parent / "take"
    build(design / "small.json", folder)
    return folder


def near(value, drawn, by):
    np.testing.assert_allclose(value, drawn, atol=by)


def test_the_face_is_found_where_it_was_drawn(tables):
    face = tables["read"]
    for eye in face["eyes"]:
        near(eye["iris"]["centre"], (62, 265), 2)
        near(eye["iris"]["radii"], (19, 23), 1)
        opening = np.array(eye["opening"])
        near([opening[:, 0].min(), opening[:, 0].max()], (30, 95), 3)
        near([opening[:, 1].min(), opening[:, 1].max()], (243, 286), 4)
    near(face["mouth"], 370, 3)
    ear = np.array(face["ear"])
    near([ear[:, 1].min(), ear[:, 1].max()], (254, 340), 17)
    near(face["skins"]["skin"], DOLL["SKIN"], 2)
    rows, at = np.array(face["skull"]["rows"]), np.array(face["skull"]["at"])
    drawn = np.array(DOLL["FACE"], float)
    inner = (rows > 80) & (rows < 400)
    near(at[inner, 0], np.interp(rows[inner], drawn[:, 1], drawn[:, 0]), 5)  # half the width of the face
    # The side view fits it from the crown over the mouth to the chin: there lies the front of the skin
    line = DOLL["curve"](DOLL["PROFILE"], 400)[20:]
    line = Side(face).table((line[: np.argmax(line[:, 1])] - DOLL["VIEWS"]["left"][1]) * DOLL["SCALE"])
    skin = Head(face["skull"]).depth(0 * line[:, 1], line[:, 1])
    near(np.percentile(np.abs(skin - line[:, 0]), [50, 90]), 0, 6)


def test_every_lock_is_found_with_its_colour(tables):
    hair = tables["hair"]
    assert {k: v["count"] for k, v in tables["report"]["locks"].items()} == {"bangs": 11, "back": 15, "left": 11}
    for lock in tables["report"]["locks"].values():
        assert lock["covered"] > 0.97 and lock["spill"] < 0.02 and lock["filled"] < 0.2
    near(hair["palette"][3][1:], TONE, 3)
    assert np.sum(hair["ink"]) < 0.6 * np.sum(hair["palette"][0][1:])
    ends = sorted(max(q["left"][-1][1], q["right"][-1][1]) for q in hair["left"])
    drawn = sorted(way[-1][1] for way, _ in DOLL["SIDE"])
    near(ends[-5:], drawn[-5:], 8)
    near(hair["root"], (0, 24), 6)


def test_horns_and_ornaments_are_told_apart(tables):
    parts = tables["parts"]
    assert sorted(h["side"] for h in parts["horns"]) == [-1, 1]
    for horn in parts["horns"]:
        table = np.array(horn["table"])
        near([table[0, 0], abs(table[0, 1:3].mean())], (-44, 108), 5)
        near(table[0, 3:5].mean(), -52 - 28, 4)  # on the axis of the head, 28 units behind that of the drawing
    kinds = [(q["kind"], q["view"]) for q in parts["charms"]]
    assert kinds == [("cushion", "left"), ("band", "front"), ("band", "left")]
    near(parts["charms"][0]["at"][0], 158, 3)
    assert tables["report"]["charms"] == [k for k, _ in kinds] and tables["report"]["horns"] == 2


def test_the_design_names_what_it_shows(design, tables):
    spec = tables["spec"]
    assert set(spec["files"]) == {"read", "hair", "parts", "sheet_front", "sheet_portrait", "sheet_left"}
    assert all((design / name).is_file() for name in spec["files"].values())
    assert {p.stem for p in (design / "check").iterdir()} == {
        "face",
        "locks_bangs",
        "locks_back",
        "locks_left",
        "worn",
    }
    for view in ("front", "portrait", "left"):
        sheet_ = np.asarray(Image.open(design / spec["files"][f"sheet_{view}"]))
        assert list(sheet_.shape[1::-1]) == spec["views"][view]["size"]
        assert sheet_[..., 3].min() == 0 and sheet_[..., 3].max() == 255
    assert spec["materials"]["hair"]["sink_mm"] == 6 and not tables["report"]["accepted"]
    assert not list(gaps(tables["read"], "read"))


def test_the_head_is_built_from_the_tables_and_lies_on_the_drawing(design, take):
    assert verify_take(take, design / "small.json")["technical_pass"]
    seen = {}
    for view in ("front", "left"):
        drawn = np.asarray(Image.open(design / f"sheet_{view}.png"))
        made = np.asarray(Image.open(take / f"{view}.png").convert("RGBA"))
        rows = slice(
            0, round(0.93 * len(drawn))
        )  # the drawing goes on over the shoulders, the head ends with the neck
        a, b = drawn[rows, :, 3] > 127, made[rows, :, 3] > 127
        seen[view] = (a & b).sum() / (a | b).sum()
        above = b[: round(0.4 * len(b))]  # nowhere over the brow paper shows through the hair
        assert (binary_fill_holes(binary_closing(above)) & ~above).sum() < 25, view
    assert min(seen.values()) > 0.9, seen
    with np.load(take / "model.npz") as model:
        names = [str(v) for v in model["part_names"]]
        at, part = model["vertices"] / 0.00055, model["part"]
        assert np.isfinite(at).all()
    assert {"horn.L", "horn.R", "hair.front", "hair.back", "hair.side"} <= set(names)
    # The flower was drawn on the hair: from its own side it shows
    flower, side = (at[part == names.index(name)] for name in ("cushion.0", "hair.side"))
    beside = side[np.abs(side[:, 2] - flower[:, 2].mean()) < 20]
    assert flower[:, 0].max() > np.percentile(beside[:, 0], 90)


@pytest.fixture
def small(tmp_path):
    """A function that writes a kit of small tiles, which passes the first check, with changes. And one tile."""
    folder = tmp_path / "small"
    folder.mkdir()
    disc = np.zeros((40, 60, 4), np.uint8)
    disc[10:30, 10:40] = (200, 180, 160, 255)
    layers = {view: {} for view in ("front", "left", "eyes")}
    for view, part in [("front", "head"), ("front", "bangs"), ("left", "head"), ("left", "hair")] + [
        ("eyes", p) for p in PARTS["eyes"]
    ]:
        Image.fromarray(disc).save(folder / f"{view}_{part}.png")
        layers[view][part] = f"{view}_{part}.png"
    table = dict(schema_version="daedalus-kit/0.1", layers=layers)

    def change(update=None, **pictures):
        for name, picture in pictures.items():
            Image.fromarray(picture).save(folder / f"{name}.png")
        data = json.loads(json.dumps(table))
        if update:
            update(data)
        write(folder / "kit.json", data)
        return folder / "kit.json"

    return change, disc


def test_a_kit_says_what_is_wrong_with_it(small):
    small, disc = small
    assert Kit(small()).check().layer("front", "charm") is None
    for match, path in (
        ("expected daedalus-kit/0.1", lambda: small(lambda t: t.update(schema_version="other"))),
        (
            "lacks layers: front.bangs, left.hair",
            lambda: small(lambda t: (t["layers"]["front"].pop("bangs"), t["layers"]["left"].pop("hair"))),
        ),
        ("the views and their parts", lambda: small(lambda t: t["layers"]["front"].update(hat="hat.png"))),
        ("layers needs the name of a picture", lambda: small(lambda t: t.update(layers=["front.png"]))),
        ("relative", lambda: small(lambda t: t["layers"]["left"].update(hair="../hair.png"))),
        ("differ in size", lambda: small(front_bangs=disc[:30])),
        ("layer front.bangs is empty", lambda: small(front_bangs=np.zeros_like(disc))),
        (
            "layer front.bangs is opaque everywhere",
            lambda: small(front_bangs=disc | np.array([0, 0, 0, 255], np.uint8)),
        ),
    ):
        with pytest.raises(ValueError, match=match):
            Kit(path()).check()
    with pytest.raises(ValueError, match="is a folder: name the kit file"):
        Kit(small().parent)


def test_the_layers_that_every_kit_has_are_enough(kit, tmp_path):
    """No hair behind the bangs, no horns, no ornaments: the crown and the back come from the side view."""
    data = read(kit)
    for part in ("back", "solid", "charm"):
        del data["layers"]["front"][part]
    for part in ("solid", "charm"):
        del data["layers"]["left"][part]
    write(kit.parent / "plain.json", data)
    report = head(kit.parent / "plain.json", tmp_path / "plain")
    assert set(report["locks"]) == {"bangs", "left"} and not report["horns"] and not report["charms"]
    hair = read(tmp_path / "plain" / "hair.json")
    assert not hair.get("back") and np.isfinite(hair["body"]["half_all"]).all()


class Slit(Kit):
    """A kit whose side view shows the hair parted from high above the brow down to the ear."""

    def layer(self, view, part):
        picture = super().layer(view, part)
        if (view, part) == ("left", "hair"):
            picture = picture.copy()
            corner = np.array(DOLL["VIEWS"]["left"][1])
            slit = (np.array([(-30, 100), (-8, 100), (-8, 420), (-30, 420)]) - corner) * DOLL["SCALE"]
            ImageDraw.Draw(picture).polygon([*map(tuple, slit)], fill=(0, 0, 0, 0))
        return picture


def test_a_gap_between_two_locks_on_the_crown_is_no_hanging_lock(kit, tables):
    face = tables["read"]
    front, side = hairs.Front(face), hairs.Side(face)
    eye = face["eyes"][face["use"]]["iris"]["centre"][1]
    first = hairs.body(Slit(kit), face, front, side)["strand"][0]
    assert first == pytest.approx(eye - 85)


class Whole(Kit):
    """A kit whose side view shows one piece of hair from the bangs to the nape: it covers the ear."""

    def layer(self, view, part):
        picture = super().layer(view, part)
        if (view, part) == ("left", "hair"):
            picture = np.array(picture)
            edge = int((-85 - DOLL["VIEWS"]["left"][1][0]) * DOLL["SCALE"])  # from the lock before the ear on
            hair = picture[:, edge:, 3] > 127
            between = np.logical_or.accumulate(hair, 1) & np.logical_or.accumulate(hair[:, ::-1], 1)[:, ::-1]
            picture[:, edge:][between & ~hair] = [*DOLL["HAIR"], 255]
            picture = Image.fromarray(picture)
        return picture


@pytest.mark.parametrize("apart", [True, False])
def test_hair_without_a_lock_before_the_ear_is_laid_all_the_same(kit, tables, apart):
    """The front of the piece that covers the ear takes the place of that lock. Without any, nothing goes missing."""
    face, whole = tables["read"], Whole(kit)
    views = hairs.Front(face), hairs.Side(face)
    volume = hairs.body(whole, face, *views)
    eye = face["eyes"][face["use"]]["iris"]["centre"][1]
    assert volume["strand"][0] < eye and volume["strand"][1] > eye + 60
    if not apart:
        volume |= dict(strand=None, strand0=None, strand1=None)
    hair = tables["hair"] | dict(body=volume, masks=hairs.masks(whole, face, *views))
    locks, (under, _), _ = head_of_hair(hair, Head(face["skull"]), eye)
    assert len(locks) > 20 and np.isfinite(under.points).all()


def test_crops_are_cut_and_asked_for(kit, tmp_path, small):
    made = crops(kit, tmp_path / "out")
    assert made["accepted"] is False and set(made["crops"]) == {"front", "left", "eyes"}
    whole = Image.open(kit.parent / "sheet.png").convert("RGB")
    for view, cut in made["crops"].items():
        picture, job = Image.open(tmp_path / "out" / f"{view}.png"), read(tmp_path / "out" / f"job_{view}.json")
        assert list(picture.size) == cut["size"] and picture.width >= 1200
        assert job["schema_version"] == "image-job/0.1" and job["inputs"] == [
            {"role": "base", "path": f"{view}.png"}
        ]
        assert not re.search(r"[{}]", job["prompt"])
        x0, y0, x1, y1 = cut["box"]
        assert abs((x1 - x0) / (y1 - y0) - eval(job["settings"]["aspect_ratio"].replace(":", "/"))) < 0.02
    front = read(tmp_path / "out" / "job_front.json")["prompt"]
    assert "Layer 4: the two grey horns only." in front and "Layer 5: the orange flower" in front
    middle = np.asarray(Image.open(tmp_path / "out" / "front.png"))[660, 880]
    near(middle, np.asarray(whole)[660, 880], 3)

    def words(t, **more):
        t.update(
            sheet="front_head.png",
            crops={"front": [30, 20, 20]},
            words=dict.fromkeys(("hair", "short", "eyes", "bare", "bangs"), "x"),
        )
        t.update(more)

    for match, more in (
        ("words lacks", {"words": {"hair": "x"}}),
        ("lies outside the sheet", {"crops": {"front": [500, 20, 20]}}),
        ("needs the middle and the width", {"crops": {}}),
        ("three numbers", {"crops": {"front": [30, 20]}}),
        ("three numbers", {"crops": {"front": [30, "20", 20]}}),
        ("boxes of four numbers", {"erase": [[0, 0, 5]]}),
    ):
        with pytest.raises(ValueError, match=match):
            crops(small[0](lambda t, more=more: words(t, **more)), tmp_path / "none")
    with pytest.raises(ValueError, match="sheet needs the name"):
        crops(small[0](lambda t: (words(t), t.pop("sheet"))), tmp_path / "none")
    assert not (tmp_path / "none").exists()


def test_a_head_that_cannot_be_read_says_why(kit):
    front, left = (Image.open(kit.parent / view / "head.png") for view in ("front", "left"))
    with pytest.raises(ValueError, match="must look to the left"):
        SideHead(left.transpose(Image.Transpose.FLIP_LEFT_RIGHT))

    def above(picture, row):
        """Without anything below a row of the table."""
        a = np.array(picture)
        a[round((row + 80) * DOLL["SCALE"]) :] = 0
        return Image.fromarray(a)

    with pytest.raises(ValueError, match="from the side shows no neck"):
        SideHead(above(left, 420))
    with pytest.raises(ValueError, match="shows no neck"):
        FrontHead(above(front, 250))
    plain = np.array(left)
    plain[..., :3] = DOLL["SKIN"]
    with pytest.raises(ValueError, match="shows no eye"):
        SideHead(Image.fromarray(plain))


def test_the_commands_answer_in_json(kit, tmp_path, capsys):
    assert main(["crops", str(kit), str(tmp_path / "crops")]) == 0
    assert json.loads(capsys.readouterr().out)["command"] == "crops"
    bad = tmp_path / "kit.json"
    write(bad, dict(schema_version="daedalus-kit/0.1", layers={}))
    assert main(["head", str(bad), str(tmp_path / "head")]) == 2
    said = json.loads(capsys.readouterr().err)
    assert not said["ok"] and "front.head" in said["error"]
    assert not (tmp_path / "head").exists()


def ring(radius=10.0, size=48, middle=(24.0, 24.0)):
    y, x = np.mgrid[:size, :size]
    return np.clip(radius + 0.5 - np.hypot(x - middle[0], y - middle[1]), 0, 1)


def test_outlines_and_corners():
    loops = lines.contours(ring(14) - ring(6))
    assert len(loops) == 2 and lines.area(loops[0]) * lines.area(loops[1]) < 0  # a hole runs the other way
    near(np.abs([lines.area(q) for q in loops]), np.pi * np.array([14, 6]) ** 2, 8)
    near(np.hypot(*(loops[0] - 24).T), 14, 0.2)
    square_ = lines.even([(0, 0), (60, 0), (60, 60), (0, 60)], 2.0, closed=True)
    sharp, sign, _ = lines.bends(square_, spans=(6, 10))
    corners = lines.peaks(sharp, sharp < 140, 5)
    assert len(corners) == 4 and len(set(sign[corners])) == 1


def test_a_drawn_thing_is_described_and_painted_anew():
    grid = np.zeros((80, 80, 3))
    grid[..., 0], grid[..., 2] = np.linspace(40, 220, 80), 90
    alpha = ring(30, 80, (40, 40))
    told = json.loads(json.dumps(lines.plain(maps.paint(grid, alpha, -20.0, -20.0, 0.5))))
    left, _, _, _ = told["box"]
    near(told["box"], (-20, -20, 19.5, 19.5), 0.01)
    near(np.hypot(*np.array(told["edge"][0]).T), 15, 0.3)
    made = maps.painted(told, 2.0)
    across = left + (np.arange(made.shape[1]) + 0.5) / 2
    inner = np.abs(across) < 10
    near(made[len(made) // 2, inner, 0], np.interp(across[inner], np.linspace(-20, 19.5, 80), grid[0, :, 0]), 14)


def test_an_ornament_is_closed_and_faces_its_way():
    alpha = ring(24, 80, (40, 40))
    told = maps.paint(np.full((80, 80, 3), 120.0), alpha, -20.0, 80.0, 0.5)
    piece = solids.cushion(told, (100.0, 10.0), 90.0)
    faces = square(piece.faces)
    tri = faces[:, :3]
    p = piece.points
    n = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    volume = (p[tri[:, 0]] * n).sum() / 6
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    assert abs(volume) > 1000 and np.sign(volume) == -1  # outward is minus the cross product, as everywhere here
    near(p.mean(0), (100, 10, 100), 1.5)
    # Turned by a quarter it is as deep as it was wide, and it looks to the side
    near(np.ptp(p[:, 1]), 24, 2)
    assert solids.buried(p, (100.0, 10.0), 90.0, lambda a, r: a * 0 - 50, lambda b, r: b * 0 + 200) == 1
    assert solids.buried(p, (100.0, 10.0), 90.0, lambda a, r: a * 0 - 50, lambda b, r: b * 0 + 90) == 0


def parting(goes, thick=0, size=900):
    """Hair that falls from one point to both sides, with nothing between. goes: past the lower edge. thick: how much
    hair there is over the crown."""
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    s = np.linspace(0, 1, 60)
    low = size + 60 if goes else 0.86 * size
    for k in (-1, 1):

        def arc(wide, high, top, k=k):
            x = size / 2 + k * wide * np.sin(np.pi / 2 * np.minimum(1.6 * s, 1)) * (1 - 0.12 * s)
            return np.column_stack([x, top + (low - top) * (high * s + (1 - high) * s**2)])

        outer, inner = arc(330, 0.05, 90), arc(150, 0.30, 90 + thick)
        d.polygon([*map(tuple, np.vstack([outer, inner[::-1]]))], fill=(90, 100, 170, 255))
        for q in (outer, inner, 0.5 * (outer + inner), np.vstack([outer[-1:], inner[-1:]])):
            d.line([*map(tuple, q)], fill=(20, 20, 50, 255), width=5)
    return im


@pytest.mark.parametrize(("goes", "thick"), [(False, 0), (True, 0), (False, 110)])
def test_locks_run_from_the_parting_down_even_past_the_edge(goes, thick):
    top, picture = np.array([450.0, 90.0]), parting(goes, thick)
    if not thick:
        locks = comb(picture, centre=0.1)
        near(locks.out(locks.root), top, 45)
    locks = comb(picture, top)
    assert locks.filled < 0.05 and locks.covered > 0.95
    assert goes or locks.spill < 0.05  # nothing is made up between the two sides
    for q in locks.strips:
        away = np.linalg.norm(q.middle - locks.root, axis=1)
        assert away.min() < 170 + thick and away[-1] > 0.9 * away.max() > 900 and q.goes == goes


def lock(wide, rows=(100.0, 300.0), n=64):
    """A hanging lock as a table: wide(t) is its width from the root (0) to the end (1)."""
    y, half = np.linspace(*rows, n), 0.5 * wide(np.linspace(0, 1, n))
    left, right = (np.column_stack([k * half, y]) for k in (-1, 1))
    grid = np.linspace(0, 200, 44)[:, None, None] * np.ones((1, 9, 3))
    return dict(
        left=left, right=right, tones=grid, lines=[[[0.0, 0.5, 1.0], [1.0, 0.5, 1.0]]], edge=np.ones((44, 2))
    )


def test_a_drawn_tip_stays_and_a_straight_end_gets_one():
    none = np.zeros(64)
    tip = lock(lambda t: 40 * np.sqrt(1 - t))
    assert blunt(tip, none).max() < 0.35  # the lock keeps its width, or skin shows beside it
    straight = blunt(lock(lambda t: 40 + 0 * t), none)
    assert straight[-1] > 0.9 and not straight[:44].any()
    # The same in the round: the drawing shows the lock edge-on, and its end is broad all the same
    y = np.linspace(100, 300, 40)
    flat = np.stack(np.broadcast_arrays(OUT * 30.0, 0.0, y[:, None]), -1)
    keeps = pointed(flat)
    assert keeps[-1] < 0.05 and (keeps[:28] == 1).all() and (np.diff(keeps[28:]) <= 0).all()
    assert (pointed(flat * [0.1, 1, 1]) == 1).all()


def test_a_lock_that_begins_in_the_middle_comes_out_from_under_the_others():
    q = lock(lambda t: 40 * np.sqrt(1 - t))
    new, at, more = rooted(q, np.arange(64.0))
    wide = np.linalg.norm(np.array(new["left"]) - new["right"], axis=1)
    assert more == pytest.approx(44) and wide[0] < 1 and wide.max() > 38
    near(new["left"][0], (0, 100 - more), 1)
    near(new["left"][-1], q["left"][-1], 1e-6)
    assert at[0] == 0 and at[-1] == 63 and (np.diff(at) >= 0).all()
    # What was read stays at its place: the colours of a row, and the line inside
    row = np.interp(200, new["left"][:, 1], np.arange(64)) / 63 * 43
    near(np.interp(row, np.arange(44), new["tones"][:, 4, 0]), 100, 4)
    near(new["lines"][0][0][0], more / (more + 200), 1e-6)
    # It never grows over what is not hair, such as a jaw that the lock comes out from behind
    assert 10 < rooted(q, np.arange(64.0), lambda x, row: 1.0 * (row > 85))[2] < 16
    same, _, more = rooted(q, np.arange(64.0), lambda x, row: 0.0 * row)
    assert same is q and more == 0


def test_regions_are_filled_with_triangles():
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    loop = np.column_stack([10 * np.cos(t), 10 * np.sin(t)])
    p, tri, far = sheet([loop, 0.4 * loop[::-1]], (-12, -12, 12, 12))
    a, b, c = (p[tri[:, i]] for i in range(3))
    whole = 0.5 * np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum()
    near(whole, np.pi * (100 - 16), 6)
    assert far.min() >= -0.5 and 2 < far.max() < 4


def test_the_volume_of_the_hair_keeps_both_outlines():
    def radius(rows, th):
        w, d = 40 + 0.5 * np.minimum(rows - 20, 200), 60 + 0.4 * np.minimum(rows - 20, 200)
        return oval(th[None], w[:, None], -d[:, None], 0.0, d[:, None], 2.2)

    shell = Mantle(20, 420, lambda rows: 0 * rows, radius)
    rows = np.array([150.0, 250, 400])
    wide, deep = 40 + 0.5 * np.minimum(rows - 20, 200), 60 + 0.4 * np.minimum(rows - 20, 200)
    near(shell.side(0 * rows, rows), wide, 1)
    near(shell.front(0 * rows, rows), -deep, 1)
    near(shell.back(0 * rows, rows), deep, 1)
    out = shell.normal(np.column_stack([wide, 0 * rows, rows]))
    assert (out[:, 0] > 0.8).all() and (np.abs(out[:, 1]) < 0.1).all()


def test_behind_a_narrow_fringe_the_hair_is_as_wide_as_drawn(tables):
    face, body = tables["read"], dict(tables["hair"]["body"])
    rows, wide = (np.array(body[k], float) for k in ("rows", "half_all"))
    body["half_bangs"] = 0.8 * wide
    eye = face["eyes"][face["use"]]["iris"]["centre"][1]
    _, far, _ = mantles(body, Head(face["skull"]), eye, (rows, 0 * rows - 10))
    at = np.arange(130, 330, 10.0)
    near(np.interp(at, far.rows, far.W), np.interp(at, rows, wide), 4)
    on = (far.rows > 130) & (far.rows < 330)
    assert (far.y[on].max(1) < far.B[on] + 2).all()  # and not deeper than the side view shows it


def strip(x0, x1):
    """A lock as a flat strip of the front view: (rows, places across, 3)."""
    x, rows = np.linspace(x0, x1, 5), np.linspace(100, 300, 40)
    return np.stack(np.broadcast_arrays(x[None], 0.0 * rows[:, None], rows[:, None]), -1)


def test_whole_locks_give_way_to_a_better_drawing():
    choice, n = Choice(3), np.ones(40)
    on = n > 0
    a, b = strip(-40, 40), strip(-40, 40)
    lone = strip(100, 140)
    choice.add(0, "front", a, on)
    for k, p in ((1, b), (2, lone)):
        choice.add(k, "left", p, on)
        choice.add(k, "front", p, on)
    choice.judge(1, "left", b, n, {"front": n})
    choice.judge(2, "left", lone, n, {"front": n})
    # The front view shows the first lock of the side as well, and shows it better. The second one is its own only cover
    choice.settle()
    assert choice.on[0] and choice.on.sum() < 3


def test_a_table_with_a_hole_is_named():
    assert list(gaps({"a": [1.0, {"b": [2, float("nan")]}], "c": "x"}, "read")) == ["read.a.1.b.1"]
