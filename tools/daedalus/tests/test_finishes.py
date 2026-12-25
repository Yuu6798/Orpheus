"""Production inputs are simulated. No private pixels, paths or character parameters."""

import base64
import json
import re
import struct

import numpy as np
import pytest
from PIL import Image

from daedalus.build import Assembly, build
from daedalus.contract import Design, read, write
from daedalus.coords import Coords
from daedalus.demo import doll
from daedalus.exporters.glb import inspect
from daedalus.geometry.face_plate import plate
from daedalus.geometry.hair import Dome, Guide, Strand, strands
from daedalus.geometry.head import Sculpt, front_uv
from daedalus.geometry.loft import loft
from daedalus.geometry.mesh import PartMesh, area_vectors, combine
from daedalus.geometry.sdf import section_field
from daedalus.layers import Layer
from daedalus.look.paint import atlas
from daedalus.render import render
from daedalus.tables import Sections
from daedalus.verify import replay, verify

C = Coords(0.004, 180)
HEAD = Sections([[2, 3, 4, -4], [20, 25, 25, -23], [50, 24, 24, -16], [72, 5, 12, 1]])


def test_authored_texture_is_native_deduplicated_and_replayed(tmp_path):
    data = doll()
    data["parts"] = data["parts"][:3]
    y, x = np.indices((319, 2048))
    pixels = np.stack((x % 256, y % 256, x * y % 256, 255 * ((x + y) % 5 != 0)), axis=-1).astype(np.uint8)
    Image.fromarray(pixels).save(tmp_path / "weave.png")
    data["files"] = dict(weave="weave.png", assembly="make.py")
    data["recipe"] = "assembly"
    (tmp_path / "make.py").write_text("def assemble(ctx): return ctx.spec['parts']", encoding="utf8")
    for name in ("skin", "ivory"):
        data["materials"][name] = dict(texture="weave", alpha_cutoff=0.42)
    spec = tmp_path / "spec.json"
    write(spec, data)
    out = tmp_path / "take"
    build(spec, out)
    assert verify(out, spec)["technical_pass"]
    entry = read(out / "materials.json")["skin"]
    assert entry["rect"] == [0, 0, 2048, 319]
    assert len(list(out.glob("texture-*.png"))) == 1
    with Image.open(out / entry["image"]) as im:
        assert np.array_equal(np.asarray(im), pixels)
    g = inspect(out / "model.glb")
    assert len(g["images"]) == 1
    assert all(m["alphaMode"] == "MASK" and m["alphaCutoff"] == 0.42 for m in g["materials"])
    raw = (out / "model.glb").read_bytes()
    view = g["bufferViews"][g["images"][0]["bufferView"]]
    start = 28 + struct.unpack_from("<I", raw, 12)[0] + view["byteOffset"]
    png = (out / entry["image"]).read_bytes()
    assert raw[start : start + view["byteLength"]] == png
    data_raw = max(re.findall(r"[A-Za-z0-9+/=]{4096,}", (out / "viewer.html").read_text("utf8")), key=len)
    payload = json.loads(base64.b64decode(data_raw))
    assert base64.b64decode(payload["maps"][0]) == png
    assert len(payload["draws"]) == 1 and payload["draws"][0][3] == 0.42
    assert replay(spec, out, tmp_path / "again")["technical_pass"]
    (tmp_path / "weave.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="input mismatch"):
        verify(out, spec)


def test_lace_discards_before_writing_depth(tmp_path):
    img = tmp_path / "holes.png"
    Image.fromarray(np.array([[[255, 0, 0, 0], [255, 0, 0, 255]]], np.uint8)).save(img)
    a = atlas({"back": dict(color="#0000ff"), "lace": dict(texture="t")}, resolve=lambda _: img)

    def patch(name, f):
        return PartMesh(
            name,
            C.to_xyz([0, 0, 10, 10], f, [0, 10, 10, 0]),
            np.array([[0, 1, 2], [0, 2, 3]]),
            np.array([[0, 1], [0, 0], [1, 0], [1, 1]]),
            material=name,
        )

    for pair in ([patch("lace", 1), patch("back", 0)], [patch("back", 0), patch("lace", 1)]):
        result = np.asarray(render(combine(pair, a), a, C, "front", (10, 10), (0, 0)))
        assert (result[:, :5] == [0, 0, 255, 255]).all()
        assert (result[:, 5:] == [255, 0, 0, 255]).all()
    for opts in (dict(alpha_cutoff=0), dict(marks=[{}])):
        with pytest.raises(ValueError):
            atlas({"test": dict(texture="t", **opts)}, resolve=lambda _: img)
    spec = doll()
    spec.update(files=dict(t=img.name), views={"front": {"sheet": "t", "size": [2, 1], "origin": [1, 0]}})
    write(tmp_path / "spec.json", spec)
    with pytest.raises(ValueError, match="blueprint"):
        Assembly(Design.load(tmp_path / "spec.json"), C).finish("t")


def test_analytic_relief_consistent_with_plate_and_volume(tmp_path):
    shape = Sculpt(
        HEAD,
        power=[[2, 2], [37, 2.2], [72, 2]],
        mid_shift_px=-0.5,
        jaw=[47, 72, 0.3],
        bumps=[
            dict(at=[9, 32], radii=[5, 4], offset_px=-2, mirror=True),
            dict(at=[13, 43], radii=[6, 4], offset_px=1.5, mirror=True),
        ],
        ridges=[dict(profile=[[29, 0], [39, 2], [42, 4], [48, 0]], width_px=[[29, 2], [42, 3], [48, 2]])],
    )
    plain = Sculpt(HEAD, power=[[2, 2], [37, 2.2], [72, 2]], mid_shift_px=-0.5)
    assert shape.surface(9, 32) < plain.surface(9, 32) - 1.9
    assert shape.surface(13, 43) > plain.surface(13, 43) + 1.4
    assert shape.surface(0, 42) > plain.surface(0, 42) + 3.9
    assert shape(64)[0] < HEAD(64)[0]
    x = np.linspace(-15, 15, 67)
    for row in (32, 42, 51):
        f = shape.surface(x, row)
        assert np.allclose(f, f[::-1])
        assert np.allclose(section_field(C, shape)(C.to_xyz(x, f, row)), 0, atol=1e-10)
    head = loft("head", C, shape, rows=65, sides=96, cosine_rows=True)
    assert np.max(abs(head.sdf_ref(head.vertices))) < 1e-8
    uv_head = front_uv(head, C, [-30, 0, 30, 75], [0.01, 0.01])
    assert np.allclose(np.linalg.norm(uv_head.normals, axis=1), 1)
    assert (uv_head.uv == 0.01).all(axis=1).any()
    mask = tmp_path / "lid.png"
    Image.fromarray(np.tri(12, 16, dtype=np.uint8) * 255).save(mask)
    layer = Layer.load(mask)
    a, b = (
        plate("lid", C, shape, layer, box, dome_px=0, lift_px=0, mirror_x=m)
        for box, m in (([3, 28, 16, 37], False), ([-16, 28, -3, 37], True))
    )
    assert np.allclose(a.vertices * [-1, 1, 1], b.vertices)
    assert (area_vectors(b.vertices, b.faces)[:, 1] < 0).all()
    assert np.allclose(head.sdf_ref(a.vertices), 0)
    with pytest.raises(ValueError):
        Sculpt(HEAD, jaw=[9, 32, 1.4])


def test_plate_box_paint_preserves_padding_and_gpu_contour(tmp_path):
    # A 45 degree eyelid crosses a series of lattice corners.
    y, x = np.indices((96, 192))
    mask = (x > 24) & (x < 164) & (y > 16) & (y < 74) & (x + y < 181)
    path = tmp_path / "lid.png"
    Image.fromarray(mask.astype("uint8") * 255).save(path)
    layer = Layer.load(path)
    coords = Coords(0.002, 940)
    for mirrored in (False, True):
        args = dict(resolution=128, mirror_x=mirrored)
        p = plate("lid", coords, HEAD, layer, [1, 21, 17, 29], uv_layout="box", **args)
        q = plate("lid", coords, HEAD, layer, [1, 21, 17, 29], **args)
        assert np.array_equal(p.vertices, q.vertices)
        x, _, row = coords.from_xyz(p.vertices)
        u = (x - 1) / 16
        assert np.allclose(p.uv, np.stack([1 - u if mirrored else u, (29 - row) / 8], axis=1))
        assert p.uv.min() > 0.05 and p.uv.max() < 0.95
        assert np.allclose(np.ptp(q.uv, axis=0), [1, 1])
        assert np.array_equal(np.unique(p.faces), np.arange(len(p.vertices)))
        assert (area_vectors(p.vertices.astype("f4"), p.faces)[:, 1] < 0).all()


def test_radial_clearance_keeps_azimuth_and_releases_the_tips():
    cap = Dome(C, [2, 4, 34], [24, 22, 28], back_radius_px=32)
    ax, fwd = cap.clear_radial([14, -10, 2, 2, 2, 31], [4, 4, 14, -16, 4, 3], 34)
    assert np.allclose(ax, [26, -22, 2, 2, 2, 31])
    assert np.allclose(fwd, [4, 4, 26, -28, 4, 3])
    rows = np.array([5, 20, 34, 38, 42, 55])
    x, f = cap.clear_radial(8, -5, rows, release_px=8, gap_px=0.1)
    assert np.allclose((x - 2) / (f - 4), -2 / 3)
    assert np.all(x[[0, 4, 5]] == 8)
    assert x[2] > x[3] > 8
    assert not cap.buried(C.to_xyz(x[1:3], f[1:3], rows[1:3])).any()


def test_smooth_dome_and_free_spline():
    hem = [[-180, 54], [-2, 52], [0, 25], [3, 55], [180, 54]]
    cap = Dome(C, [0, 2, 34], [29, 31, 32], hem)
    for source in (cap, Guide(C, HEAD, hem)):
        shell = source.shell("cap", rows=32, sides=72, thickness_px=0.6)
        exterior = shell.vertices[: 32 * 73].reshape(32, 73, 3)
        assert abs(np.ptp(exterior[:6, :, 2], axis=1)).max() < 1e-12
        assert np.ptp(exterior[-1, :, 2]) > 0.05
        assert np.isclose(shell.vertices[:, 2].max(), C.to_xyz(0, 0, 2)[2])
        assert shell.normals[shell.vertices[:, 2].argmax(), 2] > 0.995
        assert np.allclose(np.linalg.norm(shell.normals, axis=1), 1)
    curve = Strand(
        [[0, 7, 7], [12, 22, 20], [15, 34, 43], [8, 36, 57], [16, 35, 70], [26, 37, 68]],
        [3, 5, 6, 5, 3, 0],
        [1, 2, 3, 2, 1, 0],
        roll_deg=[0, 12, 0, -15, 0, 10],
        back_scale=0.55,
        taper=False,
    )
    p, (center, right, out, _, _) = curve.sweep("curl", C, rows=60, sides=12)
    assert (np.sum(out[1:] * out[:-1], axis=1) > 0.8).all()
    assert np.allclose(np.sum(right * out, axis=1), 0)
    assert np.any(np.diff(center[:, 2]) > 0)
    assert np.all(np.sum(p.normals[6 : 60 * 13 : 13] * out, axis=1) > 0)
    assert np.ptp(p.vertices[25 * 13 : 26 * 13] @ out[25]) > 0.009
    assert not p.line_width[:13].any() and not p.line_width[-26:].any()
    pair = strands("curl", C, [curve, curve], guide=cap, rows=36)
    assert min(pair[0].ao) < 1
    assert not pair[0].line_width[cap.buried(pair[0].vertices)].any()
    with pytest.raises(ValueError):
        Strand([[1, 2, 3], [1, 2, 3]], 1, 1).mesh("bad", C)
