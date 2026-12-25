"""The finish of the viewer: its settings, the gloss, the light mesh and the sums behind shadows and standing pictures."""

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from daedalus.build import build
from daedalus.contract import write
from daedalus.demo import doll
from daedalus.geometry.coarse import LONG, coarse, gap, lighter
from daedalus.look.finish import DUSK, FULL, finish, gloss_sheet, glosses, linear
from daedalus.rig.skinning import LEVELS, blend
from daedalus.verify import verify
from daedalus.viewer import builder

ROOT = Path(builder.__file__).parent


# ---- Settings


def test_nothing_is_on_unless_the_spec_asks():
    assert finish(None) is None
    full = finish("full")
    assert full == finish(FULL) and set(full) == set(FULL)
    assert full["dusk"]["key"] == linear(DUSK["key"]).tolist() and len(full["dusk"]["sun_from"]) == 2
    only = finish({"soft_deg": 8})
    assert only == dict(follow=False, soft_deg=8, samples=1, smooth=False, coarse_from=None)
    mine = finish({"dusk": {"sun": "#ffffff"}})["dusk"]
    assert mine["sun"] == [1, 1, 1] and mine["sky"] == full["dusk"]["sky"]


@pytest.mark.parametrize(
    "given",
    ["on", True, {"glow": 1}, {"follow": 1}, {"soft_deg": 61}, {"samples": 0}, {"samples": 2.5}, {"coarse_from": -1},
     {"dusk": "yes"}, {"dusk": {"moon": "#ffffff"}}, {"dusk": {"sun_from": [200, 0]}}],
)  # fmt: skip
def test_unknown_settings_stop_the_build(given):
    with pytest.raises(ValueError, match="finish"):
        finish(given)


MATERIALS = {
    "cloth": dict(kind="painted", gloss={"material": "silk"}),
    "leg": dict(kind="skin", gloss={"material": "mesh", "how": "multiply", "amount": 0.5}),
    "plain": dict(kind="painted"),
    "silk": dict(kind="matcap", rect=[8, 4, 72, 68]),
    "mesh": dict(kind="matcap", rect=[0, 0, 32, 32], image="mesh.png"),
}


def test_a_gloss_names_a_matcap():
    names = ["leg", "plain", "cloth"]
    assert glosses(names, MATERIALS, {}) == [("mesh", "multiply", 0.5), None, ("silk", "screen", 1.0)]
    assert glosses(["plain"], MATERIALS, None) == [None]
    with pytest.raises(ValueError, match="needs look.finish"):
        glosses(names, MATERIALS, None)
    for change, message in (
        ({"material": "plain"}, "of the kind matcap"),
        ({"material": "silk", "how": "add"}, "screen or multiply"),
        ({"material": "silk", "amount": 2}, "amount"),
        ({"material": "silk", "blur": 1}, "accepts"),
    ):
        with pytest.raises(ValueError, match=message):
            glosses(["cloth"], MATERIALS | {"cloth": dict(kind="painted", gloss=change)}, {})
    with pytest.raises(ValueError, match="over paint or skin"):
        glosses(["silk"], MATERIALS | {"silk": dict(MATERIALS["silk"], gloss={"material": "mesh"})}, {})


def test_the_gloss_sheet_keeps_each_picture(tmp_path):
    y, x = np.mgrid[0:68, 0:72]
    paint = np.stack([x * 3, y * 3, 0 * x + 90], axis=2).astype(np.uint8)
    Image.fromarray(paint).save(tmp_path / "paint.png")
    Image.fromarray(np.full((32, 32, 3), (200, 40, 10), np.uint8)).save(tmp_path / "mesh.png")
    made, places = gloss_sheet([("silk", "screen", 1.0), None, ("mesh", "multiply", 0.5)], tmp_path, MATERIALS)
    pixels = np.asarray(made)
    for name, at, want in (("mesh", (0.5, 0.5), (200, 40, 10)), ("silk", (0.25, 0.75), (24 + 48, 12 + 48, 90))):
        left, low, wide, high = places[name]
        column, row = (left + at[0] * wide) * made.width, (1 - low - at[1] * high) * made.height
        assert np.abs(pixels[int(row), int(column)] - np.array(want)).max() <= 4, name  # v runs up, rows run down
    assert gloss_sheet([None], tmp_path, MATERIALS) == (None, {})


# ---- The light mesh


def ball(rows=48, around=96):
    a, b = np.meshgrid(np.linspace(0, np.pi, rows)[1:-1], 2 * np.pi * np.arange(around) / around, indexing="ij")
    ring = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], axis=2).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(rows - 3), np.arange(around), indexing="ij")
    p, q, r, s = (
        i * around + j,
        i * around + (j + 1) % around,
        (i + 1) * around + j,
        (i + 1) * around + (j + 1) % around,
    )
    k, n = np.arange(around), len(ring)
    caps = [np.stack([0 * k + n, k, (k + 1) % around], 1)]
    caps.append(np.stack([0 * k + n + 1, n - around + (k + 1) % around, n - around + k], 1))
    faces = np.concatenate([np.stack([p, r, q], 2).reshape(-1, 3), np.stack([q, r, s], 2).reshape(-1, 3), *caps])
    return 0.09 * np.concatenate([ring, [(0, 0, 1), (0, 0, -1)]]), faces


def edges_of(faces):
    pairs = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    return np.unique(pairs, axis=0, return_counts=True)


def test_a_light_ball_stays_closed_and_near():
    points, faces = ball()
    light = lighter(points, faces)
    assert len(light) < 0.5 * len(faces)
    assert np.isin(light, faces).all()  # the same points, only fewer
    edges, uses = edges_of(light)
    assert (uses == 2).all() and len(np.unique(light)) - len(edges) + len(light) == 2  # closed, still a ball
    assert np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1).max() <= LONG + 1e-12
    a, b, c = (points[light[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    assert ((normal * (a + b + c)).sum(1) > 0).all()  # no face turned over
    usual, most = gap(points, faces, light)
    assert usual < 0.00055 and most < 0.0016
    assert usual > 1e-6  # the measure sees that it is not the same surface


def test_a_light_sheet_keeps_its_rim():
    n = 61
    x, y = np.meshgrid(np.linspace(0, 0.3, n), np.linspace(0, 0.2, n), indexing="ij")
    points = np.stack([x, y, 0.004 * np.sin(20 * x)], axis=2).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    p = (i * n + j).ravel()
    faces = np.concatenate([np.stack([p, p + n, p + 1], 1), np.stack([p + 1, p + n, p + n + 1], 1)])
    light = coarse(points, faces)
    assert len(light) < 0.3 * len(faces)
    edges, uses = edges_of(light)
    rim = points[np.unique(edges[uses == 1])]
    on = (rim[:, :2] == 0) | (np.abs(rim[:, :2] - [0.3, 0.2]) < 1e-12)
    assert on.any(1).all() and on.all(1).sum() == 4  # it lies on the old rim, with all four corners
    a, b, c = (points[light[:, k], :2] for k in range(3))
    area = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2
    assert (area > 0).all() and abs(area.sum() - 0.06) < 1e-9  # no hole, no fold


def test_a_mesh_that_cannot_be_lighter_stays():
    points, faces = ball(8, 10)
    assert lighter(points, faces) is faces


# ---- The sums of the viewer


def node(code, message=None):
    program = shutil.which("node")
    if program is None:
        pytest.fail("Node is required to check the sums of the viewer")
    code = (ROOT / "finish.js").read_text("utf-8") + code
    out = subprocess.check_output([program, "-e", code], input=json.dumps(message), encoding="utf-8", timeout=20)
    return json.loads(out)


def test_shadow_maps_cover_all_that_the_camera_sees():
    rng = np.random.default_rng(4)
    points = rng.uniform((-0.2, -0.15, 0), (0.2, 0.15, 1.6), (900, 3))
    joints = np.stack(
        [points[:, 2] // 0.4, np.minimum(points[:, 2] // 0.4 + 1, 4), 0 * points[:, 2], 0 * points[:, 2]], 1
    )
    joints = joints.astype(int)
    first = rng.integers(0, LEVELS + 1, 900)
    shares = np.stack([first, LEVELS - first, 0 * first, 0 * first], axis=1)
    poses = np.tile(np.eye(4), (6, 1, 1))  # the last bone carries nothing
    for k in range(5):
        a, b = rng.uniform(-0.6, 0.6, 2)
        turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        turn = turn @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        poses[k, :3, :3], poses[k, :3, 3] = turn, rng.uniform(-0.2, 0.2, 3)
    moved = blend(points, joints, shares / LEVELS, poses)

    angle, tilt = 0.7, 0.2
    eye = np.array([np.sin(angle) * np.cos(tilt), -np.cos(angle) * np.cos(tilt), np.sin(tilt)])
    right = np.array([np.cos(angle), np.sin(angle), 0])
    up = np.cross(eye, right)
    view = dict(center=[0.05, 0.1, 1.2], right=right.tolist(), up=up.tolist(), eye=eye.tolist(), span=[0.3, 0.4])
    suns = [[0.3, -0.7, 0.65], [0, 0, 1], eye.tolist()]
    for camera in (0, 1.2):
        message = dict(points=points.ravel().tolist(), joints=joints.ravel().tolist(), shares=shares.ravel().tolist(),
                       poses=poses.swapaxes(1, 2).ravel().tolist(), view=dict(view, camera=camera), suns=suns)  # fmt: skip
        boxes, depth, maps = node(
            """
const d=JSON.parse(require("fs").readFileSync(0,"utf8")), room=boxes(d.points,d.joints,d.shares,6);
const body=axis=>reach(room,d.poses,axis), corners=seen(d.view,body(d.view.eye));
const maps=d.suns.map(v=>lightBox(unit(v),body,corners,2048,1));
process.stdout.write(JSON.stringify([Array.from(room),body(d.view.eye),maps]));""",
            message,
        )
        assert boxes[-3] is None and None not in boxes[:30]  # NaN: a bone without points
        along = moved @ eye
        assert depth[0] <= along.min() and along.max() <= depth[1]
        away = moved - view["center"]
        near = 1 - away @ eye / camera if camera else np.ones(len(moved))
        inside = (np.abs(away @ right) <= 0.15 * near) & (np.abs(away @ up) <= 0.2 * near) & (near > 0)
        assert 30 < inside.sum() < 700
        for sun, made in zip(suns, maps, strict=True):
            matrix = np.reshape(made["matrix"], (4, 4)).T
            at = np.c_[moved, np.ones(len(moved))] @ matrix.T
            assert np.allclose(at[:, 3], 1)
            assert (np.abs(at[inside, :3]) <= 1 + 1e-6).all()  # all that is seen is on the map
            assert (np.abs(at[:, 2]) <= 1 + 1e-6).all()  # and all that can throw a shadow lies in its depth
            size = 2 / np.linalg.norm(matrix[:2, :3], axis=1)
            sun = np.array(sun) / np.linalg.norm(sun)
            assert np.allclose([np.dot(made["x"], sun), np.dot(made["y"], sun), np.dot(made["x"], made["y"])], 0)
            assert np.allclose(1 / np.array(made["box"][:2]), size) and made["bias"][0] < 0.001
        if not camera:
            assert np.allclose(size, [0.308, 0.408])  # along the view: the picture and a rim of 4 mm, not the body


def test_standing_pictures_move_by_parts_of_a_pixel():
    moves, turned, lines = node(
        """
const moves=Array.from({length:96},(_,i)=>nudge(i));
process.stdout.write(JSON.stringify([moves,around([0,-1,.5],Math.PI/2),[line(1),line(.3),line(.01)]]));"""
    )
    moves = np.array(moves)
    assert (moves[0] == 0).all() and np.abs(moves[:, :2]).max() < 1.1
    assert np.abs(moves[:24, :2].mean(0)).max() < 0.06 and (0.15 < moves[1:, :2].std(0)).all()
    assert len(np.unique(moves[:, 2].round(6))) == 96  # the pattern of the soft shadows turns every time
    assert np.allclose(turned, [1, 0, 0.5])  # a light from the front, seen from the side of the camera
    assert lines[0] == 1 and lines[0] > lines[1] > lines[2] == 0.65


# ---- What the page carries


def data_of(folder):
    page = (folder / "viewer.html").read_text(encoding="utf8")
    (text,) = re.findall(r'<script id="data"[^>]*>([^<]+)</script>', page)
    return json.loads(base64.b64decode(text)), page


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    folder, made = tmp_path_factory.mktemp("finish"), {}
    spec = doll()
    spec["materials"]["silk"] = {"kind": "matcap", "color": "#223344"}
    shiny = json.loads(json.dumps(spec))
    shiny["look"] = {"finish": dict(FULL, coarse_from=100)}
    shiny["materials"]["petrol"]["gloss"] = {"material": "silk", "amount": 0.25}
    for name, data in (("plain", spec), ("shiny", shiny)):
        write(folder / f"{name}.json", data)
        build(folder / f"{name}.json", folder / name)
        assert verify(folder / name, folder / f"{name}.json")["technical_pass"]
        made[name] = folder / name
    return made


def test_a_plain_page_carries_nothing_of_the_finish(pages):
    data, page = data_of(pages["plain"])
    assert not {"finish", "sheen", "gloss", "coarse"} & set(data)
    assert "finish" not in json.loads((pages["plain"] / "look.json").read_text(encoding="utf8"))
    assert "__FINISH__" not in page


def test_a_finished_page_carries_its_settings_gloss_and_light_mesh(pages):
    data, _ = data_of(pages["shiny"])
    with np.load(pages["shiny"] / "model.npz") as m:
        mesh = dict(m)
    assert data["finish"]["samples"] == FULL["samples"] and data["finish"]["levels"] == [2]
    assert [row[0] for row in data["finish"]["middle"]] == [0, data["bones"].index("Head")]
    sheen = np.frombuffer(base64.b64decode(data["sheen"]), "<f4").reshape(-1, 4)
    for name, material, row in zip(mesh["part_names"], mesh["materials"], sheen, strict=True):
        assert row.tolist() == ([1, 0.25, 0, 0] if material == "petrol" else [0] * 4), name
    faces = np.frombuffer(base64.b64decode(data["coarse"]["faces"]), "<u4").reshape(-1, 3)
    assert len(faces) < len(mesh["faces"]) and (mesh["part"][faces] == mesh["part"][faces[:, :1]]).all()
    first, count, _, _ = np.array(data["coarse"]["draws"]).T
    assert (first == np.r_[0, np.cumsum(count)[:-1]]).all() and count.sum() == faces.size
    assert len(data["coarse"]["draws"]) == len(data["draws"])


def test_a_gloss_without_a_finish_stops_the_build(tmp_path):
    spec = doll()
    spec["materials"]["silk"] = {"kind": "matcap", "color": "#223344"}
    spec["materials"]["gold"]["gloss"] = {"material": "silk"}
    write(tmp_path / "spec.json", spec)
    with pytest.raises(ValueError, match="needs look.finish"):
        build(tmp_path / "spec.json", tmp_path / "take")
    assert not (tmp_path / "take").exists()
