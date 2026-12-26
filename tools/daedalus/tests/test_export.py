import base64
import json
import re
import struct

import numpy as np
import pytest
from PIL import Image

from daedalus.build import build
from daedalus.contract import read, write
from daedalus.demo import doll
from daedalus.exporters.blender import compare_images, review_settings
from daedalus.exporters.glb import BASIS, inspect
from daedalus.look.npr import lighting
from daedalus.verify import verify
from daedalus.viewer.builder import compare_viewer


def test_glb_skin_basis_and_vrm(tmp_path):
    data = doll()
    data["parts"] = data["parts"][:2]
    data["vrm"] = dict(name="Test", authors=["Test author"], licenseUrl="https://vrm.dev/licenses/1.0/")
    write(tmp_path / "spec.json", data)
    folder = tmp_path / "take"
    build(tmp_path / "spec.json", folder)
    assert verify(folder)["technical_pass"]
    g = inspect(folder / "model.glb")
    assert g["buffers"][0].keys() == {"byteLength"}
    assert "extensions" not in g
    binary = (folder / "model.glb").read_bytes()
    base = 28 + struct.unpack_from("<I", binary, 12)[0]

    def read_data(accessor, dtype="<f4"):
        view = g["bufferViews"][g["accessors"][accessor]["bufferView"]]
        start = base + view["byteOffset"]
        return np.frombuffer(binary[start : start + view["byteLength"]], dtype=dtype)

    with np.load(folder / "model.npz") as mesh:
        attrs = g["meshes"][0]["primitives"][0]["attributes"]
        ids = mesh["part"] == 0
        assert np.allclose(read_data(attrs["POSITION"]).reshape(-1, 3), mesh["vertices"][ids] @ BASIS.T)
        assert np.allclose(read_data(attrs["WEIGHTS_0"]).reshape(-1, 4).sum(1), 1)
        assert np.allclose(read_data(attrs["_LINE_WIDTH"]), mesh["line_width"][ids])
        assert np.allclose(1 - read_data(attrs["TEXCOORD_0"])[1::2], mesh["uv"][ids, 1])
    sk = read(folder / "skeleton.json")
    ibm = read_data(g["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4)
    assert np.allclose(-ibm[:, 3, :3], np.array(sk["rest"]) @ BASIS.T)
    vrm = inspect(folder / "model.vrm")["extensions"]["VRMC_vrm"]
    assert vrm["meta"] == data["vrm"]
    assert len(vrm["humanoid"]["humanBones"]) == 52
    for human, joint in (("leftUpperLeg", "Thigh.L"), ("rightThumbMetacarpal", "Thumb1.R"), ("head", "Head")):
        assert g["nodes"][vrm["humanoid"]["humanBones"][human]["node"]]["name"] == joint
    settings = review_settings(folder, tmp_path, False)
    assert settings["size"] == [346, 366]
    assert np.isclose(settings["span_m"], 0.0045 * 366)
    assert settings["frame"] is None
    assert review_settings(folder, tmp_path, False, frame=0)["frame"] == 0
    for bad in (-1, 10000):
        with pytest.raises(ValueError, match="frame"):
            review_settings(folder, tmp_path, False, frame=bad)
    (tmp_path / "eevee.png").write_bytes((folder / "front.png").read_bytes())
    compare_viewer(folder, tmp_path)
    page = (tmp_path / "comparison.html").read_text("utf-8")
    assert "__EEVEE__" not in page and "__FRAME__" not in page and "pose=-1;" in page
    assert "RGB MAE" in page and "connect-src 'none'" in page
    compare_viewer(folder, tmp_path, 37)
    assert "pose=37;" in (tmp_path / "comparison.html").read_text("utf-8")
    assert not re.search(r"(?:fetch\(|https?://|<script [^>]*src=)", page)
    (folder / "model.glb").write_bytes(binary[:-4])
    with pytest.raises(ValueError, match="GLB"):
        inspect(folder / "model.glb")


def test_npr_links_and_angle_limits():
    from types import SimpleNamespace

    parts = [
        SimpleNamespace(material=key, part_id=key, line_width=np.array([1.0])) for key in ["skin", "fringe", "brow"]
    ]
    materials = dict(
        skin=dict(group="face", kind="skin"),
        fringe=dict(group="hair", kind="painted"),
        brow=dict(group="face", kind="over"),
    )
    result = lighting(parts, materials, {"look": {"face_blockers": ["fringe"]}})
    assert result["shadow_masks"] == [14, 15, 0]
    assert result["lit"]["shadow_lights"]["face_sun"]["blockers"] == ["fringe"]
    assert result["lit"]["over"]["brow"]["bone"] == "Head"
    assert result["toon"]["outline"]["width_attribute"] == "line"
    for bad in (dict(face_blockers=["skin"]), dict(turn_deg=[80, 50]), dict(brow_alpha=2)):
        with pytest.raises(ValueError):
            lighting(parts, materials, {"look": bad})


def test_an_outline_may_lie_deeper_than_its_surface(tmp_path):
    """Then it only shows around the whole of a thing, and not between the locks of its hair."""
    data = doll()
    data["parts"] = data["parts"][:2]
    names, used = ([q[key] for q in data["parts"]] for key in ("id", "material"))
    write(tmp_path / "spec.json", data)
    build(tmp_path / "spec.json", tmp_path / "plain")
    assert "sinks" not in read(tmp_path / "plain" / "look.json")["toon"]["outline"]
    data["materials"][used[0]]["sink_mm"] = 6
    data["look"] = dict(data.get("look", {}), outlines={names[1]: dict(sink_mm=2.5)})
    write(tmp_path / "spec.json", data)
    build(tmp_path / "spec.json", tmp_path / "sunk")
    look = read(tmp_path / "sunk" / "look.json")["toon"]["outline"]
    assert look["sinks"][names[0]] == 6 and look["sinks"][names[1]] == 2.5
    page = (tmp_path / "sunk" / "viewer.html").read_text("utf-8")
    (payload,) = re.findall(r'id="data"[^>]*>([^<]+)<', page)
    inks = np.frombuffer(base64.b64decode(json.loads(base64.b64decode(payload))["inks"]), "<f4").reshape(-1, 4)
    assert np.allclose(inks[:, 3], [0.006, 0.0025])
    for bad in (-1, 101, True, "6"):
        data["look"]["outlines"][names[1]]["sink_mm"] = bad
        write(tmp_path / "spec.json", data)
        with pytest.raises(ValueError, match="sink_mm"):
            build(tmp_path / "spec.json", tmp_path / "bad")


def test_pixel_comparison_does_not_rate_art(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    x = Image.new("RGBA", (6, 3), (1, 2, 3, 255))
    x.save(a)
    x.putpixel((0, 0), (1, 2, 3, 0))
    x.putpixel((1, 0), (10, 2, 3, 255))
    x.save(b)
    result = compare_images(a, b, tmp_path)
    assert result["silhouette_iou"] == 17 / 18 and result["rgb_mae"] == 3 / 17 and result["max_rgb"] == 9
    assert "accepted" not in result
    x.resize((12, 3)).save(b)
    with pytest.raises(ValueError):
        compare_images(a, b, tmp_path)
