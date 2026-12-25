"""Regressions for multi-view design and the external measurement boundary."""

import numpy as np
import pytest
from PIL import Image

from daedalus import measure
from daedalus.build import Assembly, build
from daedalus.contract import Design, read, write
from daedalus.coords import Coords
from daedalus.exporters import model3d
from daedalus.geometry.hair import Dome, Guide, Strand
from daedalus.geometry.loft import surface
from daedalus.parts import waistband
from daedalus.tables import Sections

C = Coords(0.005, 160)
HEAD = Sections([[3, 3, 2, -1], [20, 23, 26, -20], [44, 22, 24, -16], [65, 4, 10, -1]])


def test_anchored_roots_hide_cut_face_and_keep_bezier_shape():
    hair = Dome(C, [0, 5, 37], [30, 35, 34], back_radius_px=31)
    points = [[14, 17, 5], [19, 25, 29], [30, 20, 49], [19, 23, 70], [8, 26, 91], [29, 33, 82], [35, 38, 84]]
    params: dict = dict(interpolation="bezier", section="lens", taper=False, width_px=3, depth_px=1.6)
    first, raw = Strand(points, **params).sweep("outside", C, rows=81)
    recipe = Strand(points, **params, root_blend_px=24)
    anchored, planted = recipe.sweep("fringe", C, rows=81, guide=hair)
    assert not hair.buried(first.vertices[:13]).all()
    assert hair.buried(anchored.vertices[:13]).all()
    assert np.array_equal(raw[0][40:], planted[0][40:])
    assert np.allclose(planted[0][40], C.points(points[3]))
    assert np.all(np.linalg.norm(np.diff(planted[0], axis=0), axis=1) > 0)
    assert not anchored.line_width[:13].any()
    with pytest.raises(ValueError, match="needs a dome"):
        recipe.mesh("orphan", C)
    with pytest.raises(ValueError, match="root too far"):
        Strand(points, **params, root_blend_px=2).mesh("orphan", C, guide=hair)
    with pytest.raises(ValueError, match="Bezier"):
        Strand(points[:-1], **params).mesh("bad", C)


def test_liner_and_dome_fill_only_above_the_hairline():
    hem = [[-180, 54], [-65, 49], [0, 32], [65, 49], [180, 54]]
    scalp = Guide.scalp(C, HEAD, hem, clearance_px=1.8)
    assert scalp.table.start == pytest.approx(HEAD.start - 1.8)
    assert scalp.point(0, 20)[1] == pytest.approx(-(26 + 1.8) * C.px_to_m)
    for guide in (scalp, Dome(C, [0, 6, 33], [27, 30, 31], hem)):
        raw = np.array([0, 80, 0, 0], float)
        result = guide.clear_front([0, 1, 0, 41], raw, np.array([25, 25, 50, 27]), gap_px=1, blend_px=0.5)
        assert result[0] > 25
        assert np.array_equal(result[1:], raw[1:])
        assert not guide.buried(C.to_xyz(0, result[0], 25))
        assert guide.buried(C.to_xyz(0, result[0] - 2, 25))
    with pytest.raises(ValueError):
        Guide.scalp(C, HEAD, hem, clearance_px=0)


def test_flip_is_independent_of_uv_and_waistband_trim():
    x, row = np.meshgrid(np.arange(8), np.arange(3))
    points = C.to_xyz(x, 10 + x * 0.5, row)
    a, b = [surface("flap", points, wrap=False, flip=f, thickness=0.001, uv_layout="shared") for f in (False, True)]
    assert np.array_equal(a.uv, b.uv)
    assert np.array_equal(a.faces, b.faces[:, ::-1])
    assert np.array_equal(a.vertices[:24], b.vertices[:24])
    assert np.allclose(a.normals[:24], -b.normals[:24])
    assert np.allclose(a.vertices[24:48] + b.vertices[24:48], a.vertices[:24] * 2)
    assert np.array_equal(a.uv[:24], a.uv[24:48])
    belt = Sections([[100, 26, 18, -20], [117, 22, 14, -18]])
    parts = waistband(
        "band",
        C,
        belt,
        material="cloth",
        thickness_px=1,
        rows=4,
        sides=12,
        trim_px=0.6,
        trim_material="gold",
        power=2.8,
    )
    assert [p.part_id for p in parts] == ["band", "band.upper", "band.lower"]
    assert [p.material for p in parts] == ["cloth", "gold", "gold"]
    assert np.allclose(np.linalg.norm(parts[0].vertices[:52] - parts[0].vertices[52:104], axis=1), 0.005)


def test_registered_crop_and_preserve_successful_views(tmp_path, monkeypatch):
    img = Image.new("RGBA", (60, 50), "#442211")
    img.save(tmp_path / "paper.png")
    frame = dict(size=[32, 24], origin=[12, 2], scale=2, sheet="paper", crop=[4, 1, 20, 13], resize=True)
    views = {key: frame for key in ("front", "left", "face")}
    spec = tmp_path / "spec.json"
    write(spec, dict(schema_version="daedalus-spec/0.1", views=views, files=dict(paper="paper.png")))
    design = Design.load(spec)
    assert measure.reference(design, frame).size == (32, 24)
    with pytest.raises(ValueError, match="aspect ratio"):
        measure.reference(design, dict(frame, size=[32, 22]))
    with pytest.raises(ValueError, match="resize"):
        measure.reference(design, dict(frame, resize=False))
    with pytest.raises(ValueError, match="blueprint"):
        Assembly(design, C).finish("paper")
    (tmp_path / "renamed.png").write_bytes((tmp_path / "paper.png").read_bytes())
    design.files["renamed.png"] = tmp_path / "renamed.png"
    with pytest.raises(ValueError, match="blueprint"):
        Assembly(design, C).finish("renamed.png")

    def run(exe, work, name, inputs, steps):
        if any(x["id"] == "left" for x in steps):
            raise ValueError("test landmark failure")
        (step,) = steps
        assert step["id"] == "front" and step["operation"] == "check.sheet_match"
        assert step["parameters"]["report_only"]
        report = dict(
            overlap=0.8, distance={"max_px": 7}, worst=[{"at": [8, 12], "distance_px": 7, "outer": "sheet"}]
        )
        write(work / "report.json", report)
        return {"front": {"report": work / "report.json", "overlay": inputs["frontsheet"]["path"]}}

    monkeypatch.setattr(measure, "run", run)
    result = measure.review(design, tmp_path, tmp_path, "model3d")
    assert not result["technical_pass"] and not result["accepted"]
    assert "landmark failure" in result["issues"]["left"] and "eye" in result["issues"]["face"]
    assert read(tmp_path / "notes.json") == result
    assert (tmp_path / "front_over.png").is_file()
    (place,) = result["fix"]
    assert place["priority"] and [place[k] for k in ("across", "row", "outward")] == [-2, 5, 3.5]
    assert result["summary"]["front"]["max_px"] == 3.5  # sheet pixels here as well
    with pytest.raises(ValueError, match="opaque paper needs a mask"):
        measure.review(design, tmp_path, tmp_path)
    design.data["views"] = {"front": dict(frame, model3d={})}  # a sheet that waits for the outer tool
    assert measure.review(design, tmp_path, tmp_path) is None
    write(spec, dict(schema_version="daedalus-spec/0.1", views={"unknown": frame}))
    with pytest.raises(ValueError, match="camera"):
        Design.load(spec)


def test_orthographic_left_and_right_are_mirrors():
    point = C.to_xyz(10, 21, 30)
    assert np.allclose(C.project(point, "left", [60, 4], 2), [18, 64])
    assert np.allclose(C.project(point, "right", [60, 4], 2), [102, 64])
    assert np.allclose(C.project(point, "portrait", [60, 4], 2), [80, 64])


def test_surface_checks_use_posed_samples_and_original_face_ids(tmp_path, monkeypatch):
    pair = dict(mesh=["inner"], collider=["outer"])
    names = ["outer", "inner"]
    assert list(model3d.surface_plan(pair, names, 3)) == [-1, 0, 1, 2]
    for change in (
        dict(frames=[3]),
        dict(frames=[True]),
        dict(frames=[]),
        dict(mesh=["outer"]),
        dict(collider=["missing"]),
        dict(tolerance=-1),
    ):
        with pytest.raises(ValueError, match="surface_checks"):
            model3d.surface_plan(pair | change, names, 3)
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]] * 2, dtype=float)
    np.savez(
        tmp_path / "model.npz",
        vertices=p,
        faces=[[0, 1, 2], [3, 4, 5]],
        seam=np.arange(6),
        part_names=names,
        part=[0, 0, 0, 1, 1, 1],
        joints=np.zeros((6, 4), int),
        weights=np.tile([4095, 0, 0, 0], (6, 1)),
    )
    poses = np.tile(np.eye(4), (2, 1, 1, 1))
    poses[1, 0, 0, 3] = 2.25
    np.savez(tmp_path / "poses.npz", matrices=poses)
    spec = tmp_path / "spec.json"
    write(spec, dict(schema_version="daedalus-spec/0.1", rig=dict(surface_checks=[pair])))
    design = Design.load(spec)
    pending = measure.review(design, tmp_path, tmp_path)
    assert not pending["technical_pass"] and pending["summary"]["surfaces"]["samples"] == 0

    def run(exe, work, name, inputs, steps):
        assert len(steps) == 3 and name == "surfaces"
        results = {}
        for i, step in enumerate(steps):
            assert step["operation"] == "check.penetration" and step["parameters"]["method"] == "surfaces"
            item = step["id"]
            body = read(inputs[item + "mesh"]["path"])
            assert body["parts"] == {"inner": [0]}
            assert body["vertices"][0][0] == (2.25 if i == 2 else 0)
            report = work / f"{i}.json"
            detail = dict(
                worst=[[0, 0, 0.003]] if i == 2 else [],
                face_pairs=int(i == 2),
                sunk_points=0,
                containment="not_checked" if i == 1 else "checked",
                contained_count=0,
                max_depth=0.003 if i == 2 else 0,
            )
            write(report, {"pass": [True, None, False][i], "surfaces": detail})
            results[item] = {"report": report}
        return results

    monkeypatch.setattr(model3d, "run", run)
    report = measure.review(design, tmp_path, tmp_path, "model3d")
    assert not report["technical_pass"] and not report["accepted"]
    assert report["summary"]["surfaces"] == dict(samples=3, failed=1, unresolved=1, complete=True)
    samples = read(tmp_path / "surfaces.json")["samples"]
    assert samples[-1]["worst"] == [[1, 0, 0.003]]
    assert [s["frame"] for s in samples] == [-1, 0, 1]


RECIPE = """
from dataclasses import dataclass
import numpy as np

@dataclass
class Shade:
    light: int = 240

def assemble(ctx):
    canvas = np.zeros((8, 8, 3))
    for name, level in (("pale", Shade().light), ("dark", 30)):
        canvas[:] = level
        ctx.picture(name, canvas)
    coat, belt = ctx.spec["files_of_parts"]
    yield ctx.make(coat)
    yield belt
"""


def test_a_recipe_yields_lists_and_paints_on_one_canvas(tmp_path):
    rim, edges = dict(radius_px=0.6, material="dark"), dict(thickness_px=1, trim_px=0.6)
    coat = dict(type="loft", id="coat", section="bell", material="pale", rim=rim)
    belt = dict(type="waistband", id="belt", section="belt", material="dark", options=edges)
    data = dict(
        schema_version="daedalus-spec/0.1",
        coords=dict(px_to_m=0.004, floor_row=360),
        sections=dict(bell=[[105, 18, 14, -14], [210, 54, 34, -33]], belt=[[150, 34, 24, -23], [158, 36, 25, -24]]),
        materials={name: dict(picture=name) for name in ("pale", "dark")},
        files_of_parts=[coat, belt],
        recipe="build.py",
        rig=dict(bindings={"coat": "Spine", "belt": "Head"}),
    )
    (tmp_path / "build.py").write_text(RECIPE, encoding="utf-8")
    write(tmp_path / "spec.json", data)
    build(tmp_path / "spec.json", tmp_path / "take")
    with np.load(tmp_path / "take/model.npz") as mesh:
        names, first = mesh["part_names"].tolist(), np.unique(mesh["part"], return_index=True)[1]
        bones = [read(tmp_path / "take/skeleton.json")["names"][i] for i in mesh["joints"][first, 0]]
    assert names == ["coat", "coat.rim", "belt", "belt.upper", "belt.lower"]
    assert bones == ["Spine", "Spine", "Head", "Head", "Head"]
    images = {k: v["image"] for k, v in read(tmp_path / "take/materials.json").items()}
    assert [np.asarray(Image.open(tmp_path / "take" / images[k])).max() for k in ("pale", "dark")] == [240, 30]
    rim["end"] = "lower"
    write(tmp_path / "spec.json", data)
    with pytest.raises(ValueError, match="top or the bottom"):
        build(tmp_path / "spec.json", tmp_path / "other")
