"""The table of faces: how faces mix, and how they reach the mesh, the viewer, the GLB and still pictures."""

import base64
import json
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from daedalus.build import build
from daedalus.contract import read, write
from daedalus.coords import Coords
from daedalus.craft import stills
from daedalus.craft.gaze import LOOK, Gaze, Tile
from daedalus.craft.moods import CHANNELS, PRESETS, Cast, Mark, Player, blink, moves, posed
from daedalus.craft.patch import over
from daedalus.craft.pieces import Frame, Piece, quad_uv, quads
from daedalus.exporters.glb import BASIS, inspect
from daedalus.geometry.mesh import PartMesh, check_moves, gather
from daedalus.look.paint import Atlas
from daedalus.verify import verify
from daedalus.viewer.builder import ROOT

EXAMPLES = Path(__file__).parents[1] / "examples"
META = dict(name="Test", authors=["Test author"], licenseUrl="https://vrm.dev/licenses/1.0/")


@pytest.fixture(scope="module")
def doll(tmp_path_factory):
    """The example, built once."""
    folder = tmp_path_factory.mktemp("doll")
    write(folder / "spec.json", dict(read(EXAMPLES / "face_spec.json"), vrm=META))
    shutil.copy(EXAMPLES / "face_build.py", folder)
    build(folder / "spec.json", folder / "take")
    return folder / "take"


def table_of(*faces, shut=(), pace=None):
    """A table without a mesh of its own."""
    cast = Cast(shut=shut, pace=pace)
    for name, more in faces:
        cast.face(name, **more)
    names = cast.shapes() | {"eyeL.blink", "eyeR.blink"}
    return cast.record(dict(move_names=np.array(sorted(names)), part_names=np.array(["head"])))[0]


# ---- Time
def test_player_and_viewer_agree_through_any_change(doll):
    table = read(doll / "faces.json")
    rng, t, events = np.random.default_rng(3), 0.0, []
    faces, vowels = table["order"], [*table["vowels"], None]
    for _ in range(400):
        t += float(rng.choice([0.01, 0.05, 0.2, 0.6]))
        kind = rng.choice(["show", "say", "state", "state"])
        name = {"show": faces[rng.integers(len(faces))], "say": vowels[rng.integers(6)]}.get(kind)
        lid = float(rng.choice([0.0, 0.0, 0.4, 1.0]))
        events.append([str(kind), t, name, lid, rng.uniform(-1, 1, 2).tolist()])
    player, expected = Player(table), []
    for kind, now, name, lid, gaze in events:
        if kind != "state":
            getattr(player, kind)(name, now)
        expected.append(dict(player.state(now, lid, gaze), busy=player.busy(now)))
    code = (
        (ROOT / "faces.js").read_text("utf-8")
        + """
const [table,events]=JSON.parse(require('fs').readFileSync(0,'utf8')), p=facePlayer(table);
process.stdout.write(JSON.stringify(events.map(([kind,t,name,lid,gaze])=>{
  if(kind!=='state')p[kind](name,t);
  return {...p.state(t,lid,gaze),busy:p.busy(t)};
})));"""
    )
    node = shutil.which("node")
    if node is None:
        pytest.fail("Node is required for the bilingual expression regression")
    data = json.dumps([table, events])
    result = json.loads(subprocess.check_output([node, "-e", code], input=data, encoding="utf-8", timeout=20))
    for ours, theirs in zip(expected, result, strict=True):
        assert ours["busy"] == theirs["busy"] and np.isclose(ours["closed"], theirs["closed"], atol=1e-12)
        assert np.allclose(ours["look"], theirs["look"], atol=1e-9)
        for c in CHANNELS:
            assert ours["weights"][c].keys() == theirs["weights"][c].keys()
            for shape, w in ours["weights"][c].items():
                assert np.isclose(w, theirs["weights"][c][shape], atol=1e-12)


def test_a_change_starts_from_the_face_as_it_is():
    table = table_of(
        ("a", dict(eyes="a", mouth="a")), ("b", dict(eyes="b", brows="b", mouth="b", quick=True, over=0))
    )
    player, t = Player(table), 1.0
    for name, wait in (("a", 0.09), ("b", 0.06), ("rest", 0.11), ("a", 0.03), ("b", 5.0)):
        before = {c: player.weights(c, t) for c in CHANNELS}
        player.show(name, t)
        for c in CHANNELS:
            after = player.weights(c, t)
            assert all(np.isclose(after.get(s, 0), before[c].get(s, 0)) for s in {*after, *before[c]})
        for step in np.linspace(0, wait, 20):
            for w in player.state(t + step)["weights"].values():
                assert min(w.values(), default=0) >= 0 and sum(w.values()) <= 1 + 1e-12
        t += wait
    assert player.state(t)["weights"]["eyeL"] == {"b": 1.0} and not player.busy(t)


def test_a_blink_takes_the_place_of_an_eye():
    table = table_of(("half", dict(eyes="half", quick=True)), ("joy", dict(eyes=("joy", "half"), quick=True)),
                     shut=["joy"])  # fmt: skip
    player = Player(table)
    player.show("half", 0.0)
    for lid in (0.0, 0.3, 1.0):
        w = player.state(9.0, lid)["weights"]["eyeR"]
        assert np.isclose(w.get("half", 0), 1 - lid) and np.isclose(w.get("blink", 0), lid)
    player.show("joy", 9.0)
    w = player.state(20.0, 1.0)["weights"]
    assert w["eyeL"] == {"joy": 1.0} and np.isclose(w["eyeR"]["blink"], 1)  # closed already, so nothing is added
    # A face that does not hurry blinks once while it changes. A sudden one keeps its eyes open
    calm = Player(table_of(("half", dict(eyes="half"))))
    calm.show("half", 0.0)
    assert np.isclose(calm.state(0.1)["weights"]["eyeL"]["blink"], 1) and calm.busy(0.28) and not calm.busy(0.3)
    assert blink(-1) == blink(0) == blink(0.29) == 0 and blink(0.075) == blink(0.1) == 1
    assert blink(0.03) > 0.3 and np.isclose(blink(0.205), 0.5)


def test_vowels_move_only_the_mouth_and_give_it_back(doll):
    player = Player(read(doll / "faces.json"))
    player.show("smile", 0.0)
    rest = player.state(3.0)
    player.say("a", 3.0)
    now = player.state(3.5)
    assert now["weights"]["mouth"] == {"a": 1.0} and now["closed"] == 0
    assert all(now["weights"][c] == rest["weights"][c] for c in CHANNELS[:4])
    player.say(None, 4.0)
    assert player.state(4.5) == rest


# ---- The table
def test_a_table_says_what_is_wrong_with_it():
    def record(cast, *names, parts=("head",)):
        return cast.record(dict(move_names=np.array(names or [""])[: len(names)], part_names=np.array(parts)))

    with pytest.raises(ValueError, match="no part carries the shapes .*eyeL.joy"):
        record(Cast().face("joy", eyes="joy"))
    with pytest.raises(ValueError, match="channel.shape"):
        record(Cast(), "eye.joy")
    with pytest.raises(ValueError, match="both eyes"):
        record(Cast(), "eyeL.blink")
    with pytest.raises(ValueError, match="twice"):
        Cast().face("a").face("a")
    with pytest.raises(ValueError, match="VRM"):
        Cast().face("a", vrm="cheerful")
    with pytest.raises(ValueError, match="two faces fill the VRM expression"):
        Cast().face("a", vrm="happy").face("b", vrm="happy")
    with pytest.raises(ValueError, match="vowels"):
        Cast().speak(x="a")
    with pytest.raises(ValueError, match="unknown times"):
        Cast(pace=dict(mouht=1))
    mark = Mark("blush", "cheek", Tile(np.zeros((2, 2, 3)), (0, 1, 1, 0)))
    with pytest.raises(ValueError, match="unknown marks"):
        Cast(marks=[mark]).face("a", marks=dict(blus=1))
    with pytest.raises(ValueError, match="no part cheek"):
        record(Cast(marks=[mark]))
    for marks in ([mark, mark], [Mark(str(i), "head", mark.tile) for i in range(9)]):
        with pytest.raises(ValueError, match="at most 8 marks, each with its own name"):
            Cast(marks=marks)
    table, sheet = record(Cast())
    assert table["order"] == ["rest"] and sheet is None and not table["blink"] and table["accepted"] is False


def test_a_mark_is_cut_from_a_picture_and_found_again_on_the_sheet():
    rng = np.random.default_rng(1)
    picture = np.full((40, 60, 3), 255.0)
    picture[10:16, 20:31] = np.rint(rng.uniform(0, 200, (6, 11, 3)))
    mark = Mark.cut("blush", "head", picture)
    assert np.allclose(mark.tile.box, (18 / 60, 1 - 8 / 40, 33 / 60, 1 - 18 / 40))
    assert np.array_equal(mark.tile.picture, picture[8:18, 18:33])
    line = Mark("line", "head", Tile(np.full((30, 7, 3), 9.0), (0, 1, 0.5, 0.5)), multiply=False, closed=True)
    cast = Cast(marks=[mark, line]).face("shy", marks=dict(blush=0.7))
    table, sheet = cast.record(dict(part_names=np.array(["head"])))
    for m in (mark, line):
        x, y, w, h = (
            np.multiply(table["tiles"]["mark." + m.name], np.tile(sheet.shape[1::-1], 2)).round().astype(int)
        )
        assert np.array_equal(sheet[y : y + h, x : x + w], m.tile.picture)
    assert table["faces"]["shy"]["look"] == [0.0] * (2 * LOOK + 1) + [0.7]  # a mark tied to the mouth has no number
    assert [m["closed"] for m in table["marks"]] == [False, True]
    with pytest.raises(ValueError, match="empty"):
        Mark.cut("none", "head", np.full((4, 4, 3), 255.0))


# ---- Moves of a part
def test_moves_pass_from_points_to_the_table_of_the_mesh():
    grid = np.dstack([*np.meshgrid(np.linspace(-5, 5, 4), [0.0]), np.zeros((1, 4))]) + np.linspace(0, 6, 3)[
        :, None, None
    ] * (0, 0, 1)
    points, faces = grid.reshape(-1, 3), quads(3, 4)
    uv = quad_uv(3, 4)
    uv[0] *= 0.5  # a seam: the same points at two places of the picture
    frame = Frame(Coords(0.01, 100), scale=0.5)

    def make(lines):
        return Piece(points + ((0, 0, lines * points[:, :1] ** 2) if lines else 0) * np.array([0, 0, 1]), faces, uv)

    def bend(k):
        return Piece(points + np.outer(k * points[:, 0] ** 2, (0, 0, 1)), faces, uv)

    worked = Piece(points + (0, -1, 0), faces, uv)
    shapes = moves("mouth", dict(a=0.1, o=-0.1), lambda k: bend(k or 0.0), worked)
    assert set(shapes) == {"mouth.a", "mouth.o"}
    assert np.allclose(shapes["mouth.a"], worked.points + np.outer(0.1 * points[:, 0] ** 2, (0, 0, 1)))
    part = frame.part(worked, "skin", "paper", moves=shapes)
    assert len(part.vertices) > len(points) and set(part.moves) == set(shapes)
    down = -0.01 * 0.5 * 0.1 * points[part.point, 0] ** 2  # rows count downwards, metres upwards
    assert np.allclose(part.moves["mouth.a"], np.outer(down, (0, 0, 1)))
    still = PartMesh("still", part.vertices, part.faces, part.uv, material="paper")
    mesh = dict(
        vertices=np.vstack([still.vertices, part.vertices]), **gather([still, part], [0, len(still.vertices)])
    )
    mesh["seam"] = np.r_[np.arange(len(still.vertices)), part.seam + len(still.vertices)]
    table = check_moves(mesh)
    rows, by = table["mouth.a"]
    assert rows.min() >= len(still.vertices) and len(rows) == np.count_nonzero(down)
    moved = posed(mesh, {"mouth.a": 0.5, "mouth.o": 0.25})
    half = 0.5 * part.moves["mouth.a"] + 0.25 * part.moves["mouth.o"]
    assert np.allclose(moved["vertices"][len(still.vertices) :], part.vertices + half)
    assert np.array_equal(posed(mesh, dict(mouth={}))["vertices"], mesh["vertices"])
    with pytest.raises(ValueError, match="does not have the points"):
        frame.part(worked, "skin", "paper", moves={"mouth.a": points[:-1]})
    flat = Piece(np.where(points[:, :1] > 4, points - (10 / 3, 0, 0), points), faces, uv)
    with pytest.raises(ValueError, match="no area"):
        frame.part(flat, "skin", "paper", moves={"mouth.a": points})
    torn = dict(mesh, move_offset=np.random.default_rng(0).normal(size=mesh["move_offset"].shape))
    with pytest.raises(ValueError, match="seam"):
        check_moves(torn)


# ---- The finished example
def test_the_example_reaches_the_glb_the_vrm_and_the_page(doll):
    assert verify(doll)["technical_pass"]
    g, binary = inspect(doll / "model.glb"), (doll / "model.glb").read_bytes()
    base = 28 + struct.unpack_from("<I", binary, 12)[0]

    def view(i, dtype):
        v = g["bufferViews"][i]
        return np.frombuffer(binary[base + v.get("byteOffset", 0) :][: v["byteLength"]], dtype)

    with np.load(doll / "model.npz") as mesh:
        table = check_moves(mesh)
        for i, (m, name) in enumerate(zip(g["meshes"], mesh["part_names"].tolist(), strict=True)):
            assert m["name"] == name
            ids = np.flatnonzero(mesh["part"] == i)
            labels = m.get("extras", {}).get("targetNames", [])
            assert labels == [s for s, (rows, _) in table.items() if np.isin(rows, ids).any()]
            for label, target in zip(labels, m["primitives"][0].get("targets", []), strict=True):
                sparse = g["accessors"][target["POSITION"]]["sparse"]
                kind = {5121: "<u1", 5123: "<u2", 5125: "<u4"}[sparse["indices"]["componentType"]]
                at = view(sparse["indices"]["bufferView"], kind)[: sparse["count"]]
                by = view(sparse["values"]["bufferView"], "<f4").reshape(-1, 3)[: sparse["count"]]
                rows, offset = table[label]
                own = np.isin(rows, ids)
                assert np.array_equal(at + ids[0], rows[own])
                assert np.allclose(by, offset[own] @ BASIS.T, atol=1e-8)
    faces = inspect(doll / "model.vrm")["extensions"]["VRMC_vrm"]["expressions"]
    assert set(faces["preset"]) == {*PRESETS, "aa", "ih", "ou", "ee", "oh", "blink", "blinkLeft", "blinkRight"}
    assert set(faces["custom"]) == {"shy", "sleepy", "wink"}
    page = (doll / "viewer.html").read_text("utf-8")
    assert "function facePlayer" in page and "__FACE_PLAYER__" not in page
    payload = max(re.findall(r"[A-Za-z0-9+/=]{9999,}", page), key=len)
    data = json.loads(base64.b64decode(payload))["expressions"]
    assert data["table"] == read(doll / "faces.json") and data["names"] == list(table)


def test_no_skin_shows_in_the_corner_of_a_closing_eye(doll):
    take, k = stills.Stills(doll), 5  # drawing pixels per pixel of the body
    away, g = np.linspace(33, 45, 49), take.table["gaze"]
    known = np.linspace(*g["ends"], g["samples"])
    rims = {n: [np.interp(away, known, r) for r in np.split(np.array(v), 2)] for n, v in g["rims"]["L"].items()}
    state = stills.reached(take.table, "rest")
    for name, share in (("blink", 0.4), ("blink", 0.6), ("joy", 0.4)):
        mesh, _ = take.state(dict(state, weights=dict(state["weights"], eyeL={name: share})))
        x, back, row = np.array(take.coords.from_xyz(mesh["vertices"])) * [[k], [-k], [k]]
        points, ends = np.stack([x, back, row], axis=1), zip(rims["rest"], rims[name], strict=True)
        top, low = (a + share * (b - a) for a, b in ends)
        low = low + share * (top - low)  # the white leaves with the lashes
        y = top + 0.5 + (low - top - 1) * np.linspace(0, 1, 16)[:, None]
        at = np.broadcast_to(away, y.shape)[:, low - top > 1.1], y[:, low - top > 1.1]
        near = (abs(points[:, 0] - 40) < 40) & (abs(row - 285) < 50) & (back < 0)
        f = mesh["faces"][near[mesh["faces"]].any(axis=1)]
        head = mesh["part"][f[:, 0]] == take.parts.index("head")
        assert at[0].size > 100
        skin, eye = (over(points, f[own], *(v.ravel() for v in at)) for own in (head, ~head))
        assert (eye < skin).all(), (name, share)


def test_still_pictures_show_brows_through_the_hair(doll):
    take = stills.Stills(doll)
    assert set(take.look["lit"]["over"]) == {"brow.L", "brow.R"}
    rest, part = stills.reached(take.table, "rest"), "mouth.bag"  # something that the skin hides
    full, gone = take.look["brow"]["cosines"]
    for view, facing in (("portrait", 1.0), ("oblique", 0.5**0.5)):

        def drawn(alpha, cosines=(full, gone), v=view):
            take.look = dict(brow=dict(alpha=alpha, distance_m=0.14, cosines=cosines), lit=dict(over={part: {}}))
            return np.asarray(take.draw(rest, v).convert("RGB"), float)

        old, all_, some = drawn(0), drawn(1, (0.5, 0.4)), drawn(0.6)
        t = np.clip((facing - gone) / (full - gone), 0, 1)  # brows fade as the head turns away
        assert np.abs(some - (old + 0.6 * t * t * (3 - 2 * t) * (all_ - old))).max() < 2.1
        frame = take.views[view]
        ends = take.mesh["vertices"][take.mesh["part"] == take.parts.index(part)]
        at = take.coords.project(ends, view, frame["origin"], frame["scale"])
        r, c = np.nonzero(np.abs(all_ - old).max(axis=2) > 9)
        assert len(r) > 40 and (np.c_[c, r] >= at.min(0) - 1).all() and (np.c_[c, r] <= at.max(0) + 1).all()


def test_still_pictures_show_every_face(doll, tmp_path):
    take = stills.Stills(doll)
    assert take.names()[0] == "rest" and take.names()[-6:] == ["a", "i", "u", "e", "o", "blink"]
    built = np.asarray(Image.open(doll / "portrait.png").convert("RGBA"), float)
    rest = np.asarray(take.draw(stills.reached(take.table, "rest")).convert("RGBA"), float)
    assert rest.shape == built.shape and np.abs(rest - built).max(axis=2).mean() < 0.5
    joy = np.asarray(take.draw(stills.reached(take.table, "joy")).convert("RGBA"), float)
    assert np.abs(joy - rest).max(axis=2).mean() > 1
    half = stills.reached(take.table, "joy", 0.5)
    assert half["weights"]["eyeL"] == {"joy": 0.5} and half["closed"] == 0.5
    a, b = (take.table["faces"][k]["look"] for k in ("rest", "joy"))
    assert np.allclose(half["look"], np.mean([a, b], axis=0))
    # A moved plate reads the picture of the eye from its new place
    moved, _ = take.state(half)
    own = take.mesh["part"] == take.parts.index("eye.R")
    for axis, k in ((0, 0), (2, 1)):
        line = np.polyfit(take.mesh["vertices"][own, axis], take.mesh["uv"][own, k], 1)
        assert np.abs(moved["vertices"][own, axis] - take.mesh["vertices"][own, axis]).max() > 1e-4
        assert np.allclose(np.polyval(line, moved["vertices"][own, axis]), moved["uv"][own, k], atol=1e-4)
    out = tmp_path / "new" / "board.png"
    stills.main([str(doll), str(out), "--faces", "joy", "blink", "--shares", "0.5", "1", "--view", "oblique", "--box",
                 "200", "240", "360", "360", "--zoom", "0.5"])  # fmt: skip
    assert Image.open(out).size == (2 * 80, 2 * (60 + 18))
    with pytest.raises(ValueError, match="no face"):
        stills.reached(take.table, "jyo")
    with pytest.raises(ValueError, match="no view .portrat."):
        take.draw(half, "portrat")


@pytest.mark.parametrize("skin", [dict(picture="skin"), dict(color="#dcdcdc")])
def test_a_face_may_change_by_its_picture_alone(tmp_path, skin):
    (tmp_path / "ball.py").write_text(
        """
import numpy as np
from daedalus.craft.gaze import Tile
from daedalus.craft.moods import Cast, Mark
from daedalus.craft.pieces import Frame, Piece, quad_uv, quads

def assemble(ctx):
    a, b = np.linspace(0, np.pi, 24)[:, None], np.linspace(-np.pi, np.pi, 41)[None, :-1]
    grid = 30 * np.stack([np.sin(a) * np.sin(b), -np.sin(a) * np.cos(b), 1.7 - np.cos(a) + 0 * b], axis=-1)
    if "picture" in ctx.spec["materials"]["skin"]:
        ctx.picture("skin", np.full((96, 160, 3), 220.0))
    red = Mark("blush", "head", Tile(np.full((8, 8, 3), 90.0), (0.45, 0.6, 0.55, 0.4)))
    ctx.expressions(Cast(marks=[red]).face("shy", marks=dict(blush=1.0)))
    ball = Piece(grid.reshape(-1, 3), quads(24, 40, ring=True), quad_uv(24, 40, ring=True))
    yield Frame(ctx.coords).part(ball, "head", "skin")
    yield Frame(ctx.coords).part(Piece(0.1 * ball.points + (0, 60, 40), ball.faces, ball.uv), "bun", "bun")
""",
        "utf-8",
    )
    spec = dict(read(EXAMPLES / "face_spec.json"), recipe="ball.py", sections={}, vrm=META)
    spec["materials"] = dict(skin=dict(group="face", unlit=True, **skin), bun=dict(group="hair", color="#334455"))
    spec["rig"] = dict(bindings={"*": "Head"})
    write(tmp_path / "spec.json", spec)
    build(tmp_path / "spec.json", tmp_path / "take")
    assert verify(tmp_path / "take")["technical_pass"]
    take = stills.Stills(tmp_path / "take")
    assert "move_names" not in take.mesh and take.names() == ["rest", "shy"]
    assert np.array_equal(posed(take.mesh, dict(mouth={}))["vertices"], take.mesh["vertices"])
    with pytest.raises(ValueError):
        posed(take.mesh, {"mouth.a": 1.0})
    rest, shy = (np.asarray(take.draw(stills.reached(take.table, n)).convert("RGB"), int) for n in take.names())
    # A tenth of the way around and a fifth of the way down, in the middle of the front, and nowhere else
    rows, columns = np.nonzero(np.abs(rest - shy).max(axis=2) > 50)
    ends = columns.min(), columns.max(), rows.min(), rows.max()
    assert np.allclose(ends, (214, 305, 222, 315), atol=6) and len(rows) > 0.95 * 91 * 93
    # A mark is never stronger than its picture, in the viewer and here
    assert np.array_equal(shy, take.draw(stills.reached(take.table, "shy", 1.5)).convert("RGB"))


def test_the_eyes_need_a_picture_of_their_own():
    tile = Tile(np.full((4, 4, 3), 200.0), (0, 0, 9, 9))
    gaze = Gaze((0, 0, 9, 9), tile, tile, centre=(4, 4), radii=(2, 2), pupil=(0, 0, 1, 1), shade=[], ends=(0, 9))
    paint = Atlas(np.zeros((8, 8, 3)), dict(eye=dict(rect=[0, 0, 8, 8])))
    mesh = dict(part_names=np.array(["eye.L", "eye.R"]), materials=np.array(["eye", "eye"]))
    with pytest.raises(ValueError, match="a picture of its own"):
        Cast(gaze=gaze).record(mesh, paint)
