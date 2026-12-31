import shutil
from pathlib import Path

import numpy as np
import pytest

from daedalus.build import build
from daedalus.contract import Design, destination, hashes, publish, read, write
from daedalus.coords import Coords, head_displacement, register_head
from daedalus.demo import demo, doll
from daedalus.geometry.loft import loft
from daedalus.look.paint import atlas
from daedalus.tables import Sections, measured_rows
from daedalus.verify import freeze, replay, verify


def test_axes_and_profile():
    c = Coords(0.01, 112)
    xyz = c.to_xyz([4, 8], 6, [100, 112])
    assert np.allclose(xyz, [[0.04, -0.06, 0.12], [0.08, -0.06, 0]])
    assert np.allclose(c.points(np.stack(c.from_xyz(xyz), -1)), xyz)
    params = register_head([100, 72], [76, 136], 100, 116, 6)
    assert np.allclose(c.project(xyz[0], "face", **params), [100, 72])
    with pytest.raises(ValueError):
        Coords(0, 5)


def test_head_camera_uses_pivot_only_and_keeps_sheet_frame():
    c = Coords(0.01, 112)
    anchor = np.array([0.1, -0.2, 0.95])
    offset = np.array([0.21, 0.13, -0.08])
    transform = np.eye(4)
    transform[:2, :2] = [[0, -1], [1, 0]]
    transform[:3, 3] = anchor + offset - transform[:3, :3] @ anchor
    delta = head_displacement(anchor, np.stack([np.eye(4), transform]))
    assert np.allclose(delta, [np.zeros(3), offset])
    key = {"size": [300, 280], "origin": [120, 34], "scale": 3}
    views = dict(front=key, portrait=key, face=key, oblique=dict(key, follow_head=True))
    spec = {"views": views}
    frames = c.cameras(spec, head_delta=delta[1])
    assert frames["front"]["origin"] == [120, 34]
    for view in ("portrait", "face", "oblique"):
        p = c.project(anchor + offset, view, frames[view]["origin"], key["scale"])
        assert np.allclose(p, c.project(anchor, view, key["origin"], key["scale"]))
    views["face"] = dict(key, follow_head=False)
    assert c.cameras(spec, head_delta=offset)["face"]["origin"] == [120, 34]
    assert all(v["origin"] == [120, 34] for v in c.cameras(spec).values())


def test_tables_and_reading():
    t = Sections([[1, 10, 8, -5], [3, 11, 6, -5], [7, 11, 7, -5]])
    half, front, *_ = t(np.linspace(-3, 8, 128))
    assert half.min() >= 10 and half.max() <= 11
    assert front.min() >= 6 and front.max() <= 8
    with pytest.raises(ValueError):
        Sections([[1, 10, 10, -5], [1, 8, 6, -3]])
    rows = measured_rows(
        {
            "body": {
                "views": {
                    "front": {"row": [3, 4], "spans": [[[-2, 4]], [[-1, 3]]]},
                    "left": {"row": [2, 5], "left": [-7, -4], "right": [4, 4]},
                }
            }
        },
        3,
        4,
    )
    assert np.allclose(rows.data, [[3, 3, 6, -4, 6, 1], [4, 2, 5, -4, 5, 1]])


def test_thickness_preserves_surface_and_seam_normals():
    c = Coords(0.005, 100)
    table = Sections([[10, 10, 8, -8], [20, 10, 8, -8]])
    outer = loft("cloth", c, table, caps=False)
    thick = loft("cloth", c, table, thickness_px=0.75)
    n = len(outer.vertices)
    assert np.array_equal(outer.vertices, thick.vertices[:n])
    assert np.allclose(thick.vertices[n : 2 * n], outer.vertices - outer.normals * 0.75 * c.px_to_m)
    assert np.allclose(thick.vertices.min(0), outer.vertices.min(0))
    assert np.allclose(thick.vertices.max(0), outer.vertices.max(0))
    assert np.allclose(thick.normals[:n:33], thick.normals[32:n:33])
    assert np.allclose(thick.normals[2 * n : 2 * n + 66], [0, 0, 1])
    assert np.allclose(thick.normals[-66:], [0, 0, -1])
    assert (np.ptp(thick.uv[thick.faces, 0], axis=1) < 0.1).all()


def test_paint_bleed_and_palette():
    a = atlas({"a": {"color": "#f00"}, "b": {"color": "#00f"}}, size=16, margin=2)
    assert (a.pixels[:20] == [255, 0, 0]).all()
    assert (a.pixels[20:] == [0, 0, 255]).all()
    with pytest.raises(ValueError, match="palette"):
        atlas(a.materials, max_colors=1)


def test_recipe_inputs_and_output_guard(tmp_path):
    spec = tmp_path / "design.json"
    data = doll()
    data["recipe"] = "build.py"
    write(spec, data)
    recipe = tmp_path / "build.py"
    recipe.write_text("def assemble(ctx): return ctx.spec['parts'][:1]", encoding="utf-8")
    take = tmp_path / "work"
    assert build(spec, take)["parts"] == 1
    with pytest.raises(ValueError, match="empty"):
        build(spec, take)
    recipe.write_text("raise RuntimeError('should not run on verify')", encoding="utf-8")
    assert verify(take)["technical_pass"]
    with pytest.raises(ValueError, match="input mismatch"):
        verify(take, spec)
    for name in ("../asset", "a/../../asset", "C:/x", "/x", "a\\b", "a/CON.txt"):
        write(spec, dict(data, files={"bad": name}))
        with pytest.raises(ValueError):
            Design.load(spec)


def test_a_finished_folder_gets_its_name_though_it_is_refused_at_first(tmp_path, monkeypatch):
    real, tries = Path.rename, []

    def rename(self, target):
        tries.append(target)
        if len(tries) < 3:
            raise PermissionError(5, "Access is denied")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr("daedalus.contract.time.sleep", lambda seconds: None)
    with destination(tmp_path / "take") as work:
        (work / "model.npz").write_bytes(b"all of it")
    assert len(tries) == 3
    assert [p.name for p in tmp_path.iterdir()] == ["take"]
    assert (tmp_path / "take/model.npz").read_bytes() == b"all of it"
    # Refused for good, it says so instead of waiting on
    tries.clear()
    with pytest.raises(PermissionError):
        publish(tmp_path / "take", tmp_path / "other", patience=-1)
    assert len(tries) == 1 and (tmp_path / "take/model.npz").is_file()


def test_demo_verify_replay_freeze(tmp_path):
    root = tmp_path / "合成 1"
    assert demo(root)["accepted"] is False
    spec, ref = root / "spec.json", root / "take"
    sealed = hashes(ref)
    second = tmp_path / "again"
    assert replay(spec, ref, second)["identical"]
    assert sealed == hashes(ref) == hashes(second)
    frozen = tmp_path / "frozen"
    assert freeze(spec, ref, frozen)["identical"]
    snapshot = hashes(frozen)
    assert sealed == hashes(ref)
    shutil.move(frozen, tmp_path / "moved")
    ref = tmp_path / "moved/take"
    assert verify(ref)["accepted"] is False
    assert sealed == hashes(ref)
    assert snapshot == hashes(ref.parent)
    moved = ref.parent
    for relative in (".venv/pyvenv.cfg", "src/daedalus/geometry/__pycache__/hot.pyc"):
        runtime = moved / relative
        runtime.parent.mkdir(exist_ok=True)
        runtime.write_bytes(b"local")
    assert verify(moved, spec)["frozen_files"] > len(hashes(ref))
    for name in ("uv.lock", "src/daedalus/coords.py", "take/manifest.json"):
        file = moved / name
        initial = file.read_bytes()
        file.write_bytes(initial + b"x")
        with pytest.raises(ValueError, match=name):
            verify(moved)
        file.write_bytes(initial)
    write(moved / "freeze.json", dict(read(moved / "freeze.json"), accepted=True))
    with pytest.raises(ValueError, match="acceptance"):
        verify(moved)
    (ref / "front.png").write_bytes((ref / "front.png").read_bytes() + b"x")
    with pytest.raises(ValueError, match="front.png"):
        verify(ref)
    (second / "extra").write_text("oops")
    with pytest.raises(ValueError, match="extra"):
        verify(second)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("size", [20, 0]),
        ("origin", [4]),
        ("scale", -1),
        ("crop", [0, 2, 3, 1]),
        ("scale", True),
        ("follow_head", 1),
    ],
)
def test_reject_invalid_camera_before_render(tmp_path, field, bad):
    spec = tmp_path / "spec.json"
    frame = dict(size=[24, 16], origin=[12, 1])
    write(spec, dict(doll(), views={"front": {**frame, field: bad}}))
    with pytest.raises(ValueError, match=field):
        Design.load(spec)


def test_manifest_cannot_accept(tmp_path):
    write(tmp_path / "spec.json", doll())
    ref = tmp_path / "take"
    build(tmp_path / "spec.json", ref)
    manifest = read(ref / "manifest.json")
    write(ref / "manifest.json", dict(manifest, accepted=True))
    with pytest.raises(ValueError, match="acceptance"):
        verify(ref)
