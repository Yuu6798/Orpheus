"""斜めの正射影と遠近のあるカメラの視点（view_camera.py）、何枚もの参照画像の投影（texture.project_views）。"""
import math

import numpy as np
import pytest
from m3d_parameters import validator
from model3d import texture, view_camera
from model3d.io import ToolError
from model3d.mesh import Mesh

SIDE = {"azimuth": 40, "elevation": 20, "target": [0, 0, 1.5], "span": .3, "size": [240, 240]}
LENS = {"eye": [.35, -.5, 1.7], "target": [0, 0, 1.5], "fov_deg": 26, "size": [240, 240]}


def ball(k=24, radius=.1):
    """uv 付きの球（真ん中は高さ 1.5）。"""
    theta, phi = np.linspace(0, np.pi, k + 1), np.linspace(0, 2 * np.pi, 2 * k + 1)
    points = np.array([(radius * np.sin(t) * np.sin(p), -radius * np.sin(t) * np.cos(p), 1.5 + radius * np.cos(t)) for t in theta for p in phi])
    uv = np.array([(p / (2 * np.pi), 1 - t / np.pi) for t in theta for p in phi])
    w = 2 * k + 1
    return Mesh(points, [[i * w + j, (i + 1) * w + j, (i + 1) * w + j + 1, i * w + j + 1] for i in range(k) for j in range(2 * k)], uv)


def pattern(size=(256, 512)):
    """なめらかな模様（u の継ぎ目でつながる）。"""
    v, u = np.mgrid[0:size[0], 0:size[1]]
    v, u = (v + .5) / size[0], (u + .5) / size[1] * 2 * np.pi
    return np.stack([128 + 90 * np.sin(2 * u) * np.sin(np.pi * v), 128 + 90 * np.cos(3 * u) * np.sin(np.pi * v), 40 + 170 * v], axis=2)


def same(size):
    """視点の画素と参照画像の画素が同じ位置合わせ。"""
    marks = [[0, 0], [size[0], size[1]]]
    return texture.alignment(marks, marks)


def test_the_level_front_view_is_the_axis_view():
    axis = {"from": "-Y", "center": [0, 1.5], "span": .3, "size": [120, 140]}
    free = {"azimuth": 0, "elevation": 0, "target": [0, 0, 1.5], "span": .3, "size": [120, 140]}
    points = np.random.default_rng(0).normal(size=(50, 3))
    for a, b in zip(texture.project_points(points, axis), texture.project_points(points, free), strict=True):
        assert np.allclose(a, b, atol=1e-9)
    left = texture.project_points([[0, -.05, 1.5]], {**free, "azimuth": 90})[0][0]        # カメラは +X の側。手前（-Y）は画像の左
    assert left[0] == pytest.approx(60 - .05 * 140 / .3)
    top = texture.project_points([[0, -.05, 1.5], [.05, 0, 1.5]], {**free, "elevation": 90})[0]
    assert top[0] == pytest.approx([60, 70 + .05 * 140 / .3]) and top[1] == pytest.approx([60 + .05 * 140 / .3, 70])   # 真上: 前が下、キャラの左が右
    rolled = texture.project_points([[.05, 0, 1.5]], {**free, "roll_deg": 90})[0][0]
    assert abs(rolled[0] - 60) < 1e-9 and rolled[1] > 70                                                             # 時計回り: 右の点は下へ


def test_perspective_matches_a_pinhole_and_refuses_points_behind():
    points = np.array([[.02, 0, 1.52], [0, 0, 1.5]])
    at, depth = texture.project_points(points, LENS)
    cam = texture.camera(LENS)
    assert at[1] == pytest.approx([120, 120])
    away = np.linalg.norm(np.array(LENS["target"]) - LENS["eye"])
    assert view_camera.metres(depth, cam)[1] == pytest.approx(away)
    edge = np.array(LENS["target"]) + cam.up * away * math.tan(math.radians(13))
    assert texture.project_points([edge], LENS)[0][0] == pytest.approx([120, 0], abs=1e-9)
    with pytest.raises(ToolError, match="後ろ"):
        texture.project_points([[.7, -1, 1.9]], LENS)


def test_a_perspective_drawing_keeps_the_texture_straight():
    """奥へ続く床の模様: 画面の上の位置から計算した色と同じ（遠近の補正が無いと、三角形の中でゆがむ）。"""
    floor = Mesh(np.array([[-1, -1, 0], [1, -1, 0], [1, 3, 0], [-1, 3, 0]], float), [[0, 1, 2, 3]], np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float))
    ramp = np.repeat(np.linspace(0, 255, 400)[::-1, None, None], 8, axis=1).repeat(3, axis=2)      # v とともに明るい
    view = {"eye": [0, -2, 1.5], "target": [0, 0, 0], "fov_deg": 40, "size": [100, 100]}
    image, _ = texture.render_view(floor, ramp, view)
    cam = texture.camera(view)
    for row in (20, 50, 80):
        ray = cam.forward + cam.up * (50 - row - .5) / cam.scale
        y = (cam.eye + ray * (-cam.eye[2] / ray[2]))[1]
        assert image[row, 50, 0] == pytest.approx((y + 1) / 4 * 255, abs=.5)


@pytest.mark.parametrize("view", [SIDE, LENS])
def test_a_drawing_projects_back_onto_the_same_texture(view):
    mesh, original = ball(), pattern()
    drawing, _ = texture.render_view(mesh, original, view)
    blank = np.full_like(original, 128.0)
    new, weights, report = texture.project_reference(mesh, blank, drawing, view, *same(view["size"])[:2], min_facing=.35)
    sure = weights > .99
    assert report["painted_texels"] > 10000 and sure.sum() > 6000
    assert np.abs(new - original)[sure].max() < 6 and (new[weights == 0] == 128).all()
    # 向こう側（カメラを向かない面）には写らない
    cam = texture.camera(view)
    front = -cam.forward if cam.eye is None else cam.eye - np.array([0, 0, 1.5])
    v, u = np.nonzero(sure)
    t, p = (v + .5) / 256 * np.pi, (u + .5) / 512 * 2 * np.pi
    normal = np.stack([np.sin(t) * np.sin(p), -np.sin(t) * np.cos(p), np.cos(t)], axis=1)
    assert (normal @ front / np.linalg.norm(front)).min() > .5


@pytest.mark.parametrize("view", [SIDE, LENS])
def test_a_nearer_part_hides_what_is_behind_it(view):
    """手前の小さな板の陰には写らない。部品の地図で渡しても同じ所が隠れる。"""
    mesh = ball()
    cam = texture.camera(view)
    at = np.array([0, 0, 1.5]) - cam.forward * .2
    plate = np.array([at + a * cam.right * .03 + b * cam.up * .03 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    joined = Mesh(np.vstack([mesh.vertices, plate]), mesh.faces + [[mesh.vertex_count + i for i in range(4)]], np.vstack([mesh.uv, np.zeros((4, 2))]))
    red, blank = np.full((240, 240, 3), 200.0), np.zeros((128, 256, 3))
    transform = same(view["size"])[:2]
    alone = texture.project_reference(mesh, blank, red, view, *transform)[1]
    hidden = texture.project_reference(joined, blank, red, view, *transform, faces=range(len(mesh.faces)))[1]
    assert (alone > 0).sum() - (hidden > 0).sum() > 300 and not ((hidden > 0) & (alone == 0)).any()
    triangles = Mesh(plate, [[0, 1, 2, 3]]).triangles()[0]
    owner, depth, _ = texture.view_parts([("ball", mesh.vertices, mesh.triangles()[0]), ("plate", plate, triangles)], view)
    mapped = texture.project_reference(mesh, blank, red, view, *transform, occlusion=(owner, depth, 0, ["ball", "plate"]))[1]
    assert np.mean((mapped > 0) == (hidden > 0)) > .995


def test_views_are_mixed_by_facing_and_differences_are_counted(tmp_path):
    from model3d import executor
    from model3d.io import atomic_json, read_json
    mesh, original = ball(), pattern()
    mesh.save(tmp_path / "ball.json")
    texture.save_image(tmp_path / "base.png", np.full_like(original, 128.0))
    views, inputs = [], {"mesh": {"path": "ball.json"}, "texture": {"path": "base.png"}}
    for k in range(6):
        view = {**SIDE, "azimuth": 60 * k, "elevation": 25 if k % 2 else -25, "size": [400, 400]}
        name = f"sheet{k}"
        texture.save_image(tmp_path / f"{name}.png", texture.render_view(mesh, original, view)[0])
        inputs[name] = {"path": f"{name}.png"}
        views.append({"reference": name, "view": view, "alignment": {"model": [[0, 0], [400, 400]], "reference": [[0, 0], [400, 400]]}})

    def run(folder):
        step = {"id": "all", "operation": "texture.project_views", "inputs": {name: f"$inputs.{name}" for name in inputs}, "parameters": {"views": views},
                "outputs": {"texture": "t.png", "weights": "w.png", "report": "r.json"}}
        atomic_json(tmp_path / "recipe.json", {"schema_version": "model3d-recipe/0.1", "name": "views", "inputs": inputs, "steps": [step]})
        result = executor.run_recipe(tmp_path / "recipe.json", tmp_path / folder)
        assert result["status"] == "succeeded", result
        run_dir = next(path for path in (tmp_path / folder).iterdir() if path.is_dir())
        return texture.load_image(next(run_dir.rglob("t.png"))), read_json(next(run_dir.rglob("r.json")))
    new, report = run("a")
    middle = slice(16, 240)                                                          # 極のごく近くを除く全周
    assert np.abs(new - original)[middle].mean() < 1.5 and np.percentile(np.abs(new - original)[middle], 99) < 8
    assert report["shared_color_difference"]["texels"] > 5000 and report["shared_color_difference"]["p95"] < 8
    views[2]["alignment"]["reference"] = [[30, 0], [430, 400]]                       # 1 枚の目印が 30 画素ずれている
    assert run("b")[1]["shared_color_difference"]["p95"] > 20


@pytest.mark.parametrize("view, message", [
    ({**SIDE, "span": 0}, "span"), ({**SIDE, "elevation": 95}, "elevation"), ({**SIDE, "center": [0, 0]}, "view のキー"),
    ({**LENS, "span": 1}, "view のキー"), ({**LENS, "fov_deg": 180}, "fov_deg"), ({**LENS, "eye": LENS["target"]}, "同じ所"),
    ({**SIDE, "size": [0, 10]}, "size"), ({**SIDE, "target": [0, 1]}, "target"), ({**SIDE, "roll_deg": "x"}, "roll_deg")])
def test_bad_views(view, message):
    with pytest.raises(ToolError, match=message):
        texture.check_view(view)


def test_bad_settings_stop(tmp_path):
    from model3d.ops import get
    ball(4).save(tmp_path / "m.json")
    texture.save_image(tmp_path / "t.png", np.zeros((8, 8, 3)))
    alignment = {"model": [[0, 0], [9, 9]], "reference": [[0, 0], [9, 9]]}
    good = {"reference": "front", "view": SIDE, "alignment": alignment}
    inputs = {"mesh": tmp_path / "m.json", "texture": tmp_path / "t.png", "front": tmp_path / "t.png"}
    for parameters, message in (({}, "views"), ({"views": [{**good, "reference": "mesh"}]}, "reference"), ({"views": [{**good, "wobble": 1}]}, "知らないキー"),
                                ({"views": [good], "sharpness": 0}, "sharpness"), ({"views": [{**good, "alignment": {}}]}, r"views\[0\]")):
        with pytest.raises(ToolError, match=message):
            get("texture.project_views").function(inputs, parameters, {"texture": tmp_path / "o.png"}, None)
    with pytest.raises(ToolError, match="使われていません"):
        get("texture.project_views").function({**inputs, "back": tmp_path / "t.png"}, {"views": [good]}, {"texture": tmp_path / "o.png"}, None)
    with pytest.raises(ToolError, match="two_sided_depth"):
        texture.project_reference(ball(4), np.zeros((8, 8, 3)), np.zeros((9, 9, 3)), LENS, np.eye(2), np.zeros(2), two_sided_depth=0)


def test_schemas_know_the_three_kinds_of_view():
    check = validator("texture.render_view")
    axis = {"from": "-Y", "center": [0, 1], "span": 1, "size": [10, 10]}
    for view in (axis, SIDE, LENS, {**SIDE, "roll_deg": 5}, {**LENS, "roll_deg": 5}):
        check.validate({"view": view})
    for view in ({**axis, "eye": [0, 0, 0]}, {**axis, "roll_deg": 5}, {"size": [10, 10]}, {**SIDE, "fov_deg": 20}, {**LENS, "azimuth": 0}):
        assert not check.is_valid({"view": view}), view
    validator("texture.project_views").validate({"views": [{"reference": "front", "view": LENS, "alignment": {"model": [[0, 0], [1, 1]], "reference": [[0, 0], [1, 1]]},
                                                            "mask": "front_mask", "weight": 2, "prefilter": "auto"}], "sharpness": 2})
