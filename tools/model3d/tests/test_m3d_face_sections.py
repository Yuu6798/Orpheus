"""同じ座標で切る。面の順、顔の手前と奥、開口部、真横での符号、工程の入出力。"""
import runpy
from pathlib import Path

import numpy as np
import pytest
from model3d import executor
from model3d.face_sections import measure
from model3d.io import ToolError, atomic_json, read_json
from model3d.ops import get
from PIL import Image

DEMO = Path(__file__).resolve().parents[3] / "examples" / "model3d_face_sections" / "demo.py"


def _surface(tmp_path, name, strips):
    # 断面の端点を高さ ±10 mm へ押し出す。各小片は独立。
    vertices = []
    triangles = []
    for a, b in strips:
        i = len(vertices)
        vertices.extend([(*a, -10), (*b, -10), (*b, 10), (*a, 10)])
        triangles.extend([[i, i+1, i+2], [i, i+2, i+3]])
    file = tmp_path / (name + ".npz")
    np.savez(file, co=np.array(vertices) / 1000, tris=np.array(triangles))
    return file


def test_intersection_is_not_a_vertex_lookup_and_topology_may_change(tmp_path):
    left = _surface(tmp_path, "left", [((-4, -2), (4, -6))])
    right = _surface(tmp_path, "right", [((4, -4), (0, -3)), ((0, -3), (-4, -2))])
    r = measure(left, right, [2.5], [-2, 0, 3], [0, 45, -45, 90, -90])["sections"][0]
    assert [p["before"] for p in r["front_mm"]] == pytest.approx([3, 4, 5.5])
    assert [p["delta"] for p in r["front_mm"]] == pytest.approx([-.5, -1, -1.75])
    front, oblique, other, side, opposite = r["outline_mm"]
    assert front["right"]["delta"] == 0
    assert oblique["right"]["delta"] == pytest.approx(-np.sqrt(2))
    assert other["left"]["delta"] == pytest.approx(0)
    assert side["right"]["delta"] == pytest.approx(-2)
    assert opposite["left"]["delta"] == pytest.approx(2)


def test_opening_not_bridged_and_nearer_layer_wins(tmp_path):
    a = _surface(tmp_path, "a", [((-6, 0), (6, 0)), ((-6, -7), (6, -7)), ((-3, -5), (-3, -9))])
    b = _surface(tmp_path, "b", [((-6, -7), (-1, -7)), ((1, -7), (6, -7))])
    data = measure(a, b, [0, 50], [-3, 0, 4], [90])
    assert data["missing_pairs"] == 4
    x1, x2, x3 = data["sections"][0]["front_mm"]
    assert x1["before"] == pytest.approx(9)
    assert x2 == {"x": 0, "before": 7, "after": None, "delta": None}
    assert x3["delta"] == pytest.approx(0)
    assert data["sections"][1]["outline_mm"][0]["right"]["after"] is None


def test_coincident_faces_edges_and_vertex_only_touch(tmp_path):
    flat = tmp_path / "flat.npz"
    np.savez(flat, co=np.array([[-2, 0, 0], [2, 0, 0], [0, -4, 0]]) / 1000, tris=[[2, 1, 0]])
    vertical = _surface(tmp_path, "b", [((-4, -5), (4, -5))])
    assert measure(flat, vertical, [0], [0], [0])["sections"][0]["front_mm"][0]["delta"] == pytest.approx(1)
    for z in (-10, 10):
        assert measure(vertical, flat, [z], [0], [0])["sections"][0]["front_mm"][0]["before"] == 5
    np.savez(flat, co=np.array([[-2, 0, 1], [0, -4, 0], [2, 0, 2]]) / 1000, tris=[[1, 2, 0]])
    assert measure(flat, flat, [0], [0], [0])["missing_pairs"] == 1


@pytest.mark.parametrize("params", [
    {}, {"heights_mm": []}, {"heights_mm": [0, 0]}, {"heights_mm": [True]}, {"heights_mm": [np.nan]},
    {"heights_mm": [0], "x_mm": [np.inf]}, {"heights_mm": [0], "angles_deg": [91]},
    {"heights_mm": [0], "unknown": False}, {"heights_mm": [0], "report_only": 1},
])
def test_validation_before_inputs(tmp_path, params):
    with pytest.raises(ToolError, match="設定|有限"):
        get("check.face_sections").function({"before": "", "after": ""}, params, {"report": tmp_path / "r.json"}, None)


@pytest.mark.parametrize("field,invalid", [
    ("co", [[0, 1, np.inf]]), ("co", [[1, 2]]), ("tris", [[0, 1, -1]]),
    ("tris", [[0, 1, 3]]), ("tris", [[0., 1., 2.]]), ("tris", np.array([object()])),
])
def test_bad_geometry(tmp_path, field, invalid):
    args = {"co": np.eye(3), "tris": [[0, 1, 2]], field: invalid}
    np.savez(tmp_path / "bad.npz", **args)
    with pytest.raises(ToolError, match="before"):
        measure(tmp_path / "bad.npz", None, [0], [0], [0])


def test_sample_edit_keeps_front_view_and_back_of_head_and_runs_as_recipe(tmp_path):
    example = runpy.run_path(str(DEMO))
    co, tris = example["synthetic"]()
    case = tmp_path / "case"
    example["build"](case, co, tris, example["DEMO"])
    with np.load(case / "shapes.npz", allow_pickle=False) as keys:
        delta = keys["ProfileStudy"]
    assert np.all(delta[:, [0, 2]] == 0) and np.all(delta[co[:, 1] > 0] == 0)
    assert delta[:, 1].min() < 0 < delta[:, 1].max()
    with np.load(case / "after.npz", allow_pickle=False) as result:
        np.testing.assert_array_equal(result["co"], co + delta)
    path = case / "recipe.json"
    data = executor.run_recipe(path, tmp_path / "runs")
    assert data["status"] == "succeeded"
    files = data["steps"]["sections"]["artifacts"]
    with Image.open(files["sheet"]) as sheet:
        assert sheet.width > 0 and sheet.format == "PNG"
        sheet.verify()
    report = read_json(files["report"])
    assert report["pass"] is None and report["missing_pairs"] == 0
    left, middle, right = report["sections"][1]["front_mm"]
    assert middle["delta"] < 0 < left["delta"] == pytest.approx(right["delta"])
    recipe = read_json(path)
    del recipe["steps"][0]["parameters"]["report_only"]
    del recipe["steps"][0]["outputs"]["sheet"]
    atomic_json(path, recipe)
    assert executor.run_recipe(path, tmp_path / "runs")["status"] == "needs_review"
