"""fx-shot/0.6 のカメラ空間法線マップによる局所光変調（assets.normal・light.normal_strength/normal_z）の検証。"""
import json

import jsonschema
import numpy as np
import pytest
from fx_synth import make_project
from PIL import Image

from mv_pipeline import fx
from mv_pipeline.fx import spec as fxspec
from mv_pipeline.io import PipelineError


def _write_rgb(path, rgb):
    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(path, format="PNG")


def _write_l(path, arr):
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path, format="PNG")


def test_schema_v06_normal_gating_and_warnings(tmp_path):
    for ver in (fx.SCHEMA_VERSION, fx.SCHEMA_V06, fx.SCHEMA_V05, fx.SCHEMA_V04, fx.SCHEMA_V03, fx.SCHEMA_V02, fx.SCHEMA_V01):
        jsonschema.Draft202012Validator.check_schema(fxspec.schema(ver))
    assert fx.SCHEMA_VERSION == "fx-shot/0.7"

    raw = {
        "schema_version": fx.SCHEMA_VERSION,
        "output": {"width": 160, "height": 90, "fps": 12},
        "duration_s": 1.0,
        "assets": {"base": "base.png", "normal": "normal.png", "masks": {"m": "m.png"}},
        "lights": [{
            "id": "l1", "position": [0.7, 0.5], "color": [255, 220, 180], "radius": 0.5,
            "intensity": 1.0, "normal_strength": 1.0, "normal_z": 0.2,
            "receivers": [{"mask": "m", "gain": 1.0}],
        }],
    }
    sp = fxspec.parse_spec(raw, tmp_path)
    assert sp.data["assets"]["normal"] == "normal.png"
    assert sp.data["lights"][0]["normal_strength"] == 1.0
    assert sp.data["lights"][0]["normal_z"] == 0.2
    assert fxspec.asset_refs(sp.data)["normal"] == "normal.png"

    # 0.5 以前では assets.normal / normal_strength を拒否
    for old_ver in (fx.SCHEMA_V05, fx.SCHEMA_V04, fx.SCHEMA_V03, fx.SCHEMA_V02, fx.SCHEMA_V01):
        old = json.loads(json.dumps(raw))
        old["schema_version"] = old_ver
        with pytest.raises(PipelineError):
            fxspec.parse_spec(old, tmp_path)

    # assets.normal なしで normal_strength > 0 は警告
    no_n = json.loads(json.dumps(raw))
    del no_n["assets"]["normal"]
    assert any("assets.normal" in w for w in fxspec.parse_spec(no_n, tmp_path).warnings)

    # normal_strength == 0 のまま assets.normal を渡すと警告
    unused = json.loads(json.dumps(raw))
    unused["lights"][0]["normal_strength"] = 0.0
    assert any("normal_strength" in w for w in fxspec.parse_spec(unused, tmp_path).warnings)


def test_v05_and_v06_without_normal_are_byte_identical(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import render

    d5, d6 = tmp_path / "v05", tmp_path / "v06"
    d5.mkdir()
    d6.mkdir()
    ctx5 = render.prepare(fxspec.load_spec(make_project(d5, width=160, height=90, schema_version=fx.SCHEMA_V05)))
    ctx6 = render.prepare(fxspec.load_spec(make_project(d6, width=160, height=90, schema_version=fx.SCHEMA_VERSION)))
    for variant in fx.VARIANTS:
        for t in (0.0, 1.0, 2.0):
            assert np.array_equal(render.frame(ctx5, t, variant), render.frame(ctx6, t, variant))


def test_normal_lighting_modulates_diffuse_by_surface_orientation(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import render

    h, w = 90, 160
    _write_rgb(tmp_path / "base.png", np.full((h, w, 3), [70, 70, 70], dtype=np.uint8))
    _write_l(tmp_path / "mask.png", np.full((h, w), 255, dtype=np.uint8))

    # 上半分は右向き法線 (+1, 0, 0) -> RGB (255, 128, 128)
    # 下半分は左向き法線 (-1, 0, 0) -> RGB (0, 128, 128)
    n_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    n_rgb[:h // 2, :] = [255, 128, 128]
    n_rgb[h // 2:, :] = [0, 128, 128]
    _write_rgb(tmp_path / "normal_lr.png", n_rgb)

    # 右側 (x=0.80, y=0.50) に光源を置く -> 左側 (x=0.40) から見ると光方向 L はほぼ +X 右向き
    raw = {
        "schema_version": fx.SCHEMA_VERSION,
        "output": {"width": w, "height": h, "fps": 12},
        "duration_s": 1.0,
        "assets": {"base": "base.png", "normal": "normal_lr.png", "masks": {"all": "mask.png"}},
        "lights": [{
            "id": "right_lamp",
            "position": [0.80, 0.50],
            "color": [255, 220, 160],
            "radius": 0.7,
            "intensity": 1.0,
            "normal_strength": 1.0,
            "normal_z": 0.05,
            "receivers": [{"mask": "all", "gain": 4.0}],
        }],
    }
    ctx = render.prepare(fxspec.parse_spec(raw, tmp_path))
    lit = render.frame(ctx, 0.0, "light")
    base = render.frame(ctx, 0.0, "base")

    # x=64 (光源の左) で、右向き面 (上半分) は強く照らされ、左向き面 (下半分) は元画像のまま暗い
    top_gain = float(lit[25:40, 56:72].astype(np.float32).mean() - base[25:40, 56:72].astype(np.float32).mean())
    bot_gain = float(lit[50:65, 56:72].astype(np.float32).mean() - base[50:65, 56:72].astype(np.float32).mean())
    assert top_gain > 25.0
    assert bot_gain < 1.0

    # 上向き面 (0, +1, 0) -> RGB (128, 255, 128) が上の光源で照らされ、下の光源では暗いことも確認
    _write_rgb(tmp_path / "normal_up.png", np.full((h, w, 3), [128, 255, 128], dtype=np.uint8))
    raw_up = json.loads(json.dumps(raw))
    raw_up["assets"]["normal"] = "normal_up.png"
    raw_up["lights"][0]["position"] = [0.50, 0.15]       # 上からの光
    f_above = render.frame(render.prepare(fxspec.parse_spec(raw_up, tmp_path)), 0.0, "light")
    raw_up["lights"][0]["position"] = [0.50, 0.85]       # 下からの光
    f_below = render.frame(render.prepare(fxspec.parse_spec(raw_up, tmp_path)), 0.0, "light")
    # 中央帯 (y=40..50) は上からの光の方が圧倒的に明るい
    assert float(f_above[40:50, 70:90].mean()) > float(f_below[40:50, 70:90].mean()) + 20.0


def test_unused_normal_is_skipped_and_used_normal_tracked_in_cache_key(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import assets as fxassets
    from mv_pipeline.fx import render, runs

    _write_rgb(tmp_path / "base.png", np.full((90, 160, 3), 80, dtype=np.uint8))
    _write_l(tmp_path / "mask.png", np.full((90, 160), 255, dtype=np.uint8))

    # normal_strength == 0 のときは missing_normal.png を読み込まず describe にも含めない
    raw_unused = {
        "schema_version": fx.SCHEMA_VERSION,
        "output": {"width": 160, "height": 90, "fps": 12},
        "duration_s": 1.0,
        "assets": {"base": "base.png", "normal": "missing_normal.png", "masks": {"m": "mask.png"}},
        "lights": [{"id": "l1", "position": [0.5, 0.5], "radius": 0.4, "intensity": 1.0, "receivers": [{"mask": "m", "gain": 1.0}]}],
    }
    sp_u = fxspec.parse_spec(raw_unused, tmp_path)
    ctx_u = render.prepare(sp_u)
    assert ctx_u.assets.normal is None
    assert "normal" not in fxassets.describe(sp_u)

    # normal_strength > 0 なら normal の sha256 が describe とキャッシュ key に入る
    _write_rgb(tmp_path / "normal.png", np.full((90, 160, 3), [128, 128, 255], dtype=np.uint8))
    raw_used = json.loads(json.dumps(raw_unused))
    raw_used["assets"]["normal"] = "normal.png"
    raw_used["lights"][0]["normal_strength"] = 0.8
    sp = fxspec.parse_spec(raw_used, tmp_path)
    d1 = fxassets.describe(sp)
    assert "normal" in d1
    k1 = runs.content_key("stills", sp, d1, {"times": [0.0]})

    _write_rgb(tmp_path / "normal.png", np.full((90, 160, 3), [200, 128, 200], dtype=np.uint8))
    d2 = fxassets.describe(sp)
    assert d2["normal"]["sha256"] != d1["normal"]["sha256"]
    assert runs.content_key("stills", sp, d2, {"times": [0.0]}) != k1


def test_cancelled_or_neutral_quantized_normals_face_the_camera(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import render

    raw = json.loads(make_project(tmp_path, width=160, height=90,
                                  schema_version=fx.SCHEMA_VERSION).read_text(encoding="utf-8"))
    raw["assets"]["normal"] = "normal.png"
    raw["lights"][0]["normal_strength"] = 1
    values = np.full((180, 320, 3), [127, 128, 127], dtype=np.uint8)
    values[:, 160::2] = [255, 127, 127]
    values[:, 161::2] = [0, 128, 128]
    _write_rgb(tmp_path / "normal.png", values)
    normals = render.prepare(fxspec.parse_spec(raw, tmp_path)).assets.normal
    assert np.all(normals == np.array([0, 0, 1], dtype=np.float32))


def test_normal_light_height_scales_with_subpixel_radius():
    pytest.importorskip("cv2")
    from mv_pipeline.fx import light

    normals = np.array([[[0, 0, 1]]], dtype=np.float32)
    roi = (0, 1, 0, 1)
    # 画素中心 (0.5, 0.5) より 0.1 px 右、半径 0.5 px の 0.2 倍だけ手前にある光。
    gate = light._normal_gate(normals, roi, 0.6, 0.5, 0.5, 1, 0.2)
    assert gate.item() == pytest.approx(1 / np.sqrt(2), rel=1e-5)
    # 画素の真上にある光は、仮想高さが小さくても +Z を向く。
    assert light._normal_gate(normals, roi, 0.5, 0.5, 0.5, 1, 1e-8).item() == pytest.approx(1)
