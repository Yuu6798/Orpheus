"""Heads read from drawn layers. The layers are those of `examples/layers.py`: what it draws is what has to be found."""

import json
import re
import runpy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy.ndimage import binary_closing, binary_fill_holes

from daedalus.build import Assembly, build
from daedalus.cli import main
from daedalus.contract import Design, read, write
from daedalus.coords import Coords
from daedalus.craft.moods import BLINK, REST, Cast
from daedalus.craft.pieces import Piece, square
from daedalus.craft.stills import Stills, reached
from daedalus.drawn import boards, bust, face, hairs, lines, maps, solids
from daedalus.drawn.bust import Head
from daedalus.drawn.combing import comb
from daedalus.drawn.crown import beneath, cap
from daedalus.drawn.features import mouth_corner
from daedalus.drawn.heads import FrontHead, SideHead
from daedalus.drawn.kit import PARTS, Kit, crops
from daedalus.drawn.mane import Beside, Choice, Places, Strip, blunt, head_of_hair
from daedalus.drawn.mantle import Hull, Mantle, mantles, oval
from daedalus.drawn.recipe import fits, gaps, head, spec
from daedalus.drawn.skull import MUZZLE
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


def test_both_views_place_the_corners_of_the_mouth(kit, tables):
    """The front shows how wide it is, the profile how far back its line runs."""
    face = tables["read"]
    near(face["lips"], (19, 15), 3)
    half, deep = face["lips"]
    row, skin, plain = face["mouth"], Head(face["skull"]), Head(face["skull"] | {"corners": None})
    assert skin.depth(half, row) - skin.depth(0, row) == pytest.approx(MUZZLE * deep, abs=0.01)
    assert skin.depth(half, row) - plain.depth(half, row) > 2
    for down in (-22, -11, 0, 11, 22):
        near(skin.depth(0, row + down), plain.depth(0, row + down), 0.3)  # the profile stays as it was drawn
    near(skin.depth(80, row), plain.depth(80, row), 0.1)
    across = skin.depth(np.arange(0, 60.0), row)
    assert (np.diff(across) > -0.01).all()  # no dent beside the mouth
    # Without a line there is nothing to say
    layers = Kit(kit)
    picture = layers.need("left", "head").copy()
    x, y = (np.array([-122, 354]) - DOLL["VIEWS"]["left"][1]) * DOLL["SCALE"]
    ImageDraw.Draw(picture).rectangle([x, y, x + 60, y + 30], fill=(*DOLL["SKIN"], 255))
    assert mouth_corner(SideHead(layers.need("left", "head"))) == deep
    assert mouth_corner(SideHead(picture)) is None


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
    assert spec["materials"]["hair"]["sink_mm"] == 6
    assert tables["report"]["ears"] and not tables["report"]["accepted"]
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
    frame = read(design / "small.json")["views"]["front"]
    assert np.abs(at[:, 0]).max() + 10 < 0.5 * frame["size"][0] / frame["scale"]  # nothing is cut off at the sides
    # The flower was drawn on the hair: from its own side it shows
    flower, side = (at[part == names.index(name)] for name in ("cushion.0", "hair.side"))
    beside = side[np.abs(side[:, 2] - flower[:, 2].mean()) < 20]
    assert flower[:, 0].max() > np.percentile(beside[:, 0], 90)


def test_the_open_eyes_close(take):
    """There is no drawing of closed eyes. Nothing of an iris may be left to see, from no side."""
    stills = Stills(take)
    assert stills.table["order"] == [REST] and stills.table["blink"]
    assert sorted(stills.mesh["move_names"].tolist()) == ["eyeL.blink", "eyeR.blink"]

    def iris(view, name, share=1.0):
        frame = stills.views[view]
        top, end = (frame["origin"][1] + row * frame["scale"] for row in (225, 310))
        picture = stills.draw(reached(stills.table, name, share), view, box=(0, top, frame["size"][0], end))
        return int((np.abs(np.asarray(picture.convert("RGB"), float) - DOLL["IRIS"][1]).max(axis=-1) < 25).sum())

    whole = iris("front", REST)
    assert whole > 2000 and 0.1 * whole < iris("front", BLINK, 0.5) < 0.7 * whole
    assert iris("front", BLINK) == iris("left", BLINK) == 0


def test_a_design_keeps_its_own_faces(design):
    r = read(design / "read.json")
    ctx = Assembly(Design.load(design / "spec.json"), Coords(0.00055, 2950))
    ctx.expressions(cast := Cast())
    names = [part.part_id for part in bust.assemble(ctx, r)]
    assert ctx.cast is cast and {"lid.L", "lid.R", "lash.L", "lash.R"} <= set(names)


def test_the_hair_of_a_head_swings_and_its_face_does_not(take):
    report = read(take / "sway.json")
    assert report["bones"] > 30 and report["inside_mm"] < 1 and report["apart_mm"] < 10
    skeleton = read(take / "skeleton.json")
    with np.load(take / "model.npz") as model:
        names, part = [str(v) for v in model["part_names"]], model["part"]
        hangs = np.array([b.startswith(("hair.", "cushion.")) for b in skeleton["names"]])[model["joints"]]
        share = np.where(hangs, model["weights"], 0).sum(axis=1) / model["weights"].sum(axis=1)
        rows = 2950 - model["vertices"][:, 2] / 0.00055
    for i, name in enumerate(names):
        mine = share[part == i]
        if name.startswith("hair.") or name == "under":
            low = rows[part == i] > 300
            assert not low.any() or mine[low].min() > 0.9, name
            assert mine[rows[part == i] < 100].max(initial=0) < 0.01, name
        else:  # the flower sits above the roots of the hair
            assert mine.max() == 0, name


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


BALD = '''"""The head without hair."""

from daedalus.contract import read
from daedalus.drawn.bust import assemble as bust


def assemble(ctx):
    yield from bust(ctx, read(ctx.design.file("read")))
'''


@pytest.fixture(scope="module")
def rounder(kit, design):
    """The kit with two drawings of the turned head, whose cheeks are rounder than front and side can tell."""
    folder = design.parent / "rounder"
    folder.mkdir()
    table, plan = read(design / "read.json"), read(design / "spec.json")
    at = np.array(table["skull"]["at"])
    at[:, 4] += 0.4 * np.clip((np.array(table["skull"]["rows"]) - 290) / 40, 0, 1)
    table["skull"]["at"] = at.tolist()
    write(folder / "read.json", table)
    (folder / "build.py").write_text(BALD, encoding="utf-8")
    views = {view: plan["views"][view] for view in ("oblique", "oblique_right")}
    worn = {name: m for name, m in plan["materials"].items() if m["group"] == "face"}
    write(folder / "spec.json", plan | dict(files={"read": "read.json"}, materials=worn, views=views))
    build(folder / "spec.json", design.parent / "turned")
    data = read(kit) | {"turned": {}}
    for view in views:
        picture = Image.open(design.parent / "turned" / f"{view}.png")
        picture.save(kit.parent / f"{view}.png")
        data["turned"][view] = {"picture": f"{view}.png", "box": [0, 0, *picture.size]}
    write(kit.parent / "turned.json", data)
    return kit.parent / "turned.json", np.array(table["skull"]["rows"]), at[:, 4]


def test_a_drawing_half_from_the_side_tells_how_round_the_cheek_is(rounder, tables):
    path, rows, drawn = rounder
    layers = Kit(path)
    table = face.read(layers)
    plain, now = (np.array(t["skull"]["at"])[:, 4] for t in (tables["read"], table))
    cheek = (rows > 320) & (rows < 390)
    assert (drawn - plain)[cheek].min() > 0.3 and (now - plain)[cheek].min() > 0.2
    assert np.array_equal(now[rows < 280], plain[rows < 280])  # above the lower lid nothing is asked for
    for view, side in (("oblique", 1), ("oblique_right", -1)):
        seen = table["turned"][view]
        near(seen["turn"], (45, 0, 0), 2.5)
        before, after = seen["miss"]
        assert before > 3 and after < 0.7
        eye, far = (seen["found"][name][0] for name in ("near", "far"))
        assert side * (eye - far) > 0  # in the drawing as it is, not turned over
    assert "turned" not in tables["read"] and boards.turned(layers, table).width > 1000
    assert set(fits(table)["oblique"]) == {"degrees", "fits", "miss_mm"}


def test_a_drawing_of_something_else_says_why(rounder, tables):
    path, *_ = rounder
    data = read(path)
    good = data["turned"]["oblique"]
    for match, drawings in (
        ("turned needs a picture", {"front": good}),
        ("turned needs a picture", {"oblique": {"box": [0, 0, 9, 9]}}),
        ("box of turned.oblique does not lie inside", {"oblique": good | {"box": [0, 0, 9, 9999]}}),
        ("turned.oblique_right", {"oblique_right": good}),  # it looks the other way
        ("turned.oblique: no face", {"oblique": good | {"box": [0, 0, 300, 300]}}),
    ):
        write(path.parent / "wrong.json", data | {"turned": drawings})
        with pytest.raises(ValueError, match=match):
            face.read(Kit(path.parent / "wrong.json").check())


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


def test_the_layer_under_the_locks_leaves_no_thorns():
    """A scrap of drawn hair, as high as one cell when its border is taken off, reaches out in front of the rest."""

    def radius(rows, th):
        return np.broadcast_to(12 * np.sqrt(np.minimum(rows, 120) - 19)[:, None], (len(rows), len(th)))

    shell = Mantle(20, 420, lambda rows: 0 * rows, radius)
    back, row = np.arange(-200, 200, 2), np.arange(0, 420, 2)[:, None]
    scrap = (row > 236) & (row < 254) & (back > -20)
    masks = dict(x0=-200, y0=0, step=2, front=["1" * 200] * 210)
    masks["side"] = ["".join("01"[int(v)] for v in line) for line in (back > 60) | (row < 200) | scrap]
    p = cap(shell, -5.0, masks, lambda y, x, r, gap: y, 340, 1000, np.array([0.0, 0, 20])).points

    def first(low, high):
        return p[(p[:, 2] > low) & (p[:, 2] < high) & (np.abs(p[:, 0]) > 70), 1].min()

    assert first(100, 190) < -60  # hair is drawn there as far as it goes
    assert min(first(206, 232), first(236, 254), first(258, 270)) > 50


def test_the_layer_under_the_locks_never_shows_before_one_of_them():
    """Locks that were read badly lie deep: there the layer goes deeper still, but not into the skin."""
    angle, row = np.arange(0, 360, 1.0), np.arange(100, 200, 2.0)[:, None]

    def tube(at, out):
        a = np.radians(at)
        return np.stack(np.broadcast_arrays(out * np.sin(a), -out * np.cos(a), row), -1).reshape(-1, 3)

    there = (angle < 200) | (angle > 240)
    locks = [tube(angle[there], np.where(np.abs(angle - 90) < 20, 90.0, 100.0)[there])]
    layer = Piece(tube(angle[::4], 95.0), np.array([[0, 1, 2, -1]]))
    out = beneath(layer, locks, tube(angle, 70.0)).points
    moved = np.linalg.norm(out - layer.points, axis=1).reshape(len(row), -1)
    at = angle[::4]
    assert moved[:, np.abs(at - 90) < 16].min() > 5
    assert not moved[:, (at > 120) & (at < 190)].any()  # it lay under them already
    assert not moved[:, (at > 210) & (at < 230)].any()  # and here there is none
    near(np.hypot(*beneath(layer, locks, tube(angle, 92.0)).points[:, :2].T).min(), 93.6, 0.7)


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


def test_hair_before_the_ear_is_looked_up_on_the_layer_of_the_fringe():
    """In the front view the layer behind shows as well, all the way out. What the side view shows before the ear is on
    the layer of the fringe, and that may lie differently on both sides."""

    def rows(*runs):
        return ["".join("1" if any(a <= 4 * i - 200 <= b for a, b in runs) else "0" for i in range(101))] * 40

    hull = Hull(
        dict(
            x0=-200,
            y0=0,
            step=4,
            front=rows((-180, 180)),
            side=rows((-60, -20)),
            fringe=rows((-160, -132), (96, 124)),
        )
    )
    row = np.linspace(20, 140, 30)
    before = row > 60
    for sign, (a, b) in ((1, (96, 124)), (-1, (-160, -132))):
        x = np.full(30, sign * 118.0)
        key = hull.layer(x, row, before)
        assert set(key[before]) == {"fringe"} and set(key[~before]) == {"front"}
        move, off = hull.path(key, x, row, out=sign)
        assert a < (x + move)[-1] < b and abs(move[0]) < 1 and off[-1] == 0 and off.max() < 4
    # Too far away: that hair was drawn on another layer
    assert set(hull.layer(np.full(30, 20.0), row, before)) == {"front"}
    near(hull.nearest("fringe", [0, 100], [80, 80]).T, [(96, 124), (96, 124)], 0)
    assert np.isnan(hull.nearest("fringe", [0], [900])).all()


def test_a_lock_that_is_narrow_from_the_front_is_turned_and_not_cut():
    row = np.linspace(100, 200, 20)
    strip = Strip(row, np.array([np.full(20, 96.0), np.full(20, 124.0)]))
    x = np.array([80.0, 96, 110, 124, 140, 150])
    near(strip(x, np.full(6, 150.0), margin=4.0), (100, 100, 110, 120, 120, 120), 1e-9)
    soft = strip(x, np.full(6, 150.0), soft=3.0)
    assert (np.diff(soft) > 0).all() and soft.min() > 93 and soft.max() < 127  # in, and still one after the other
    near(strip(x, np.full(6, 40.0)), x, 1e-9)  # above it nothing is said
    turned = strip.turned(lambda p, move=0.0: p[..., 1] + move)
    near(turned(np.array([[0, 130.0, 150], [0, 90.0, 150]]), 8.0), (120, 100), 1e-9)


def test_the_fringe_over_the_forehead_does_not_hang_before_the_ear(tables):
    r, body = tables["read"], tables["hair"]["body"]
    places = Places(tables["hair"], Head(r["skull"]), r["eyes"][r["use"]]["iris"]["centre"][1])
    first, last = body["strand"]
    row = np.linspace(first + 80, last - 80, 7)  # where both have come apart, and before the tip
    front, end = (np.interp(row, body["rows"], body[k]) for k in ("strand0", "strand1"))
    assert places.ahead(0.5 * (front + end), row).all()
    # It is further in front than the lock before the ear, and what lies behind that lock belongs to the back
    assert not places.ahead(front - 30, row).any() and not places.ahead(end + 40, row).any()
    # As long as the layer under the locks goes on, that hair lies on it
    assert first < places.under < row[0]
    assert not places.ahead(np.full(2, 0.5 * (front + end)[0]), np.array([first - 20, places.under - 5])).any()


def test_hair_passes_beside_an_ornament_that_the_front_view_shows_whole():
    edge = np.array([(100, 340), (140, 340), (140, 420), (100, 420)], float)
    ornament = Beside(dict(paint=dict(edge=[edge]), at=[120, 20]))
    row = np.linspace(280, 470, 60)

    def lock(middle, back=-12.0, half=8.0):
        x = middle + half * np.linspace(-1, 1, 5)
        return np.stack(np.broadcast_arrays(x, back, row[:, None]), -1)

    level = (row > 344) & (row < 416)
    for middle, side in ((108, -1), (133, 1)):  # to the side that is nearer
        p = lock(middle)
        assert ornament.side(p) == side
        x = ornament.past(p, side)
        assert (x[level] < 104).all() if side < 0 else (x[level] > 136).all()
        assert (np.diff(x, axis=1) > 0).all()  # still one point after the other
        near(x[row < 296], p[row < 296, :, 0], 1e-9)
        assert np.abs(np.diff(x[:, 2])).max() < 4  # no kink where it begins
    # What lies on it, hangs far before it, passes it already or hides all of it stays where it is
    assert not any(ornament.side(lock(*at)) for at in ((108, 14), (108, -90), (80,), (152,)))
    wide = Beside(dict(paint=dict(edge=[edge * [2, 1] - [120, 0]]), at=[120, 20]))
    assert wide.side(lock(120)) == 0
    # A bead and what hangs from it may be drawn apart
    ends = edge * [1, 0.3] + [0, 238], edge * [1, 0.3] + [0, 294]
    apart = Beside(dict(paint=dict(edge=list(ends)), at=[120, 20]))
    assert apart.side(lock(108)) == -1 and (apart.past(lock(108), -1)[level] < 104).all()


def test_the_locks_before_the_ear_hang_where_the_front_view_shows_them(tables):
    h, r = (json.loads(json.dumps(tables[k])) for k in ("hair", "read"))
    places = Places(h, Head(r["skull"]), r["eyes"][r["use"]]["iris"]["centre"][1])
    m = h["masks"]
    # The front view as somebody might draw it: on one side the hair before the ear hangs further out
    v = np.array([[c == "1" for c in row] for row in m["fringe"]])
    x = m["x0"] + m["step"] * np.arange(v.shape[1])
    rows = m["y0"] + m["step"] * np.arange(len(v))
    hang = (rows > 270) & (rows < 350)
    v[hang] = (x > 104) & (x < 132) | (x > -176) & (x < -148)
    m["fringe"] = ["".join("01"[int(c)] for c in row) for row in v]
    # An ornament that only the front view shows is in nobody's way
    flower = dict(kind="cushion", view="front", at=[120.0, None], wide=[30.0, None])
    eye = r["eyes"][r["use"]]["iris"]["centre"][1]
    locks, _, _ = head_of_hair(h, Head(r["skull"]), eye, density=1.0, worn=[flower])
    assert not any(q.past for q in locks if q.group == "hair.side")
    for sign, a, b in ((1, 104, 132), (-1, 148, 176)):
        p = []
        for q in locks:
            if q.group == "hair.side" and q.strip:
                q.mesh(q.shell, q.push)
                p.append(q.P.reshape(-1, 3))
        p = np.concatenate(p)
        p = p[(p[:, 0] * sign > 0) & (p[:, 2] > 290) & (p[:, 2] < 335) & places.ahead(p[:, 1], p[:, 2])]
        across = p[:, 0] * sign
        assert len(p) > 50 and a - 8 < np.quantile(across, 0.02) and np.quantile(across, 0.98) < b + 8


def test_a_head_whose_ear_is_not_drawn_names_no_material_for_it(tables):
    r, h, o = (tables[k] for k in ("read", "hair", "parts"))
    assert "ear" in spec(r, h, o)["materials"]
    without = spec(r | dict(ear=None), h, o)["materials"]
    assert set(spec(r, h, o)["materials"]) - set(without) == {"ear"}


def test_a_table_with_a_hole_is_named():
    assert list(gaps({"a": [1.0, {"b": [2, float("nan")]}], "c": "x"}, "read")) == ["read.a.1.b.1"]
