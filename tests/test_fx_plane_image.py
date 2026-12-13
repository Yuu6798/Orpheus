"""fx-shot/0.5 の独立透過パーツ plane（layers.planes[].image）の検証。"""
import json

import jsonschema
import numpy as np
import pytest
from fx_synth import make_project, spec_dict
from PIL import Image

from mv_pipeline import fx
from mv_pipeline.fx import spec as fxspec
from mv_pipeline.io import PipelineError


def _write_rgb(path, rgb):
    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(path, format="PNG")


def _write_rgba(path, rgba):
    Image.fromarray(rgba.astype(np.uint8), mode="RGBA").save(path, format="PNG")


def test_schema_v05_plane_image_exclusivity_and_version_gating(tmp_path):
    for ver in (fx.SCHEMA_VERSION, fx.SCHEMA_V05, fx.SCHEMA_V04, fx.SCHEMA_V03, fx.SCHEMA_V02, fx.SCHEMA_V01):
        jsonschema.Draft202012Validator.check_schema(fxspec.schema(ver))
    assert fx.SCHEMA_V05 == "fx-shot/0.5"

    # image のみ指定は 0.5 で有効、asset_refs に plane:<id> が載る
    raw = {
        "schema_version": fx.SCHEMA_VERSION,
        "output": {"width": 160, "height": 90, "fps": 12},
        "duration_s": 2.0,
        "assets": {"base": "base.png"},
        "layers": {
            "background": {"parallax": 0.3, "inpaint_px": 4},
            "planes": [{"id": "part_a", "image": "parts/a.png", "z": 1, "parallax": 0.9}],
            "effects": [],
        },
    }
    sp = fxspec.parse_spec(raw, tmp_path)
    assert sp.data["layers"]["planes"][0]["image"] == "parts/a.png"
    assert "mask" not in sp.data["layers"]["planes"][0]
    assert fxspec.asset_refs(sp.data)["plane:part_a"] == "parts/a.png"

    # mask と image の両方指定・どちらも無しは拒否
    both = json.loads(json.dumps(raw))
    both["assets"]["masks"] = {"m": "m.png"}
    both["layers"]["planes"][0]["mask"] = "m"
    with pytest.raises(PipelineError):
        fxspec.parse_spec(both, tmp_path)

    neither = json.loads(json.dumps(raw))
    del neither["layers"]["planes"][0]["image"]
    with pytest.raises(PipelineError):
        fxspec.parse_spec(neither, tmp_path)

    # 0.4 以前では未知の鍵として拒否
    for old_ver in (fx.SCHEMA_V04, fx.SCHEMA_V03, fx.SCHEMA_V02, fx.SCHEMA_V01):
        old = json.loads(json.dumps(raw))
        old["schema_version"] = old_ver
        with pytest.raises(PipelineError):
            fxspec.parse_spec(old, tmp_path)

    # パス逸脱を拒否
    for bad in ("../evil.png", "/etc/passwd", "a\\b.png", ""):
        esc = json.loads(json.dumps(raw))
        esc["layers"]["planes"][0]["image"] = bad
        with pytest.raises(PipelineError):
            fxspec.parse_spec(esc, tmp_path)


def test_v04_and_v05_without_plane_image_are_byte_identical(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import render

    d4, d5 = tmp_path / "v04", tmp_path / "v05"
    d4.mkdir()
    d5.mkdir()
    sp4 = fxspec.load_spec(make_project(d4, width=160, height=90, schema_version=fx.SCHEMA_V04))
    sp5 = fxspec.load_spec(make_project(d5, width=160, height=90, schema_version=fx.SCHEMA_VERSION))
    ctx4, ctx5 = render.prepare(sp4), render.prepare(sp5)
    for variant in fx.VARIANTS:
        for t in (0.0, 1.0, 2.0):
            assert np.array_equal(render.frame(ctx4, t, variant), render.frame(ctx5, t, variant))


def test_independent_rgba_planes_reveal_occluded_part_and_preserve_pixels_with_lights(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import render

    h, w = 90, 160
    # base は暗い青、後ろパーツ (z=1) は鮮やかな緑、前パーツ (z=2) は赤（t=0 では後ろパーツの右半分を隠す）
    _write_rgb(tmp_path / "base.png", np.full((h, w, 3), [25, 35, 70], dtype=np.uint8))
    _write_rgb(tmp_path / "bg.png", np.full((h, w, 3), [30, 50, 90], dtype=np.uint8))

    back_part = np.zeros((h, w, 4), dtype=np.uint8)
    back_part[25:65, 50:110] = [20, 230, 60, 255]        # 隠れた裏側まで補完済みの緑パーツ
    _write_rgba(tmp_path / "back.png", back_part)

    front_part = np.zeros((h, w, 4), dtype=np.uint8)
    front_part[25:65, 50:110] = [230, 40, 40, 255]       # t=0 では back を完全に覆う赤パーツ
    _write_rgba(tmp_path / "front.png", front_part)

    raw = {
        "schema_version": fx.SCHEMA_VERSION,
        "output": {"width": w, "height": h, "fps": 12},
        "duration_s": 2.0,
        "assets": {"base": "base.png", "background": "bg.png"},
        "camera": {"keys": [{"t": 0.0, "zoom": 1.0, "center": [0.5, 0.5]}]},
        "layers": {
            "background": {"parallax": 0.2, "inpaint_px": 2},
            "planes": [
                {"id": "back", "image": "back.png", "z": 1, "parallax": 1.0, "drift_px": [-180, 0]},
                {"id": "front", "image": "front.png", "z": 2, "parallax": 1.0, "drift_px": [180, 0]},
            ],
            "effects": [],
        },
        "lights": [
            {
                "id": "spark",
                "position": [0.5, 0.5],
                "color": [255, 220, 140],
                "radius": 0.3,
                "intensity": 1.0,
                "emitter": {"size": 0.02, "glow": 0.5, "attach": "front"},
                "receivers": [],
            }
        ],
    }
    ctx = render.prepare(fxspec.parse_spec(raw, tmp_path))
    assert ctx.planes[0].mask_id is None and ctx.planes[1].mask_id is None

    # t=0: front (赤) が back (緑) を覆っている
    f0 = render.frame(ctx, 0.0, "layers")
    assert int(f0[45, 80, 0]) > 200 and int(f0[45, 80, 1]) < 60

    # t=2.0: back が左へ、front が右へ drift して裏の緑パーツが露出する
    f2_layers = render.frame(ctx, 2.0, "layers")
    green_px = (f2_layers[..., 1] > 180) & (f2_layers[..., 0] < 60)
    red_px = (f2_layers[..., 0] > 180) & (f2_layers[..., 1] < 60)
    assert green_px.sum() > 300 and red_px.sum() > 300

    # both 版（lights あり）でも独立 RGBA plane の緑画素が assets.base 側の受光で上書きされない
    f2_both = render.frame(ctx, 2.0, "both")
    green_both = (f2_both[..., 1] > 180) & (f2_both[..., 0] < 60)
    assert green_both.sum() > 300


def test_plane_image_aspect_mismatch_missing_transparent_warning_and_cache_key(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import assets as fxassets
    from mv_pipeline.fx import render, runs

    _write_rgb(tmp_path / "base.png", np.full((90, 160, 3), 60, dtype=np.uint8))
    _write_rgba(tmp_path / "empty.png", np.zeros((90, 160, 4), dtype=np.uint8))
    _write_rgba(tmp_path / "square.png", np.full((90, 90, 4), 255, dtype=np.uint8))

    def make_raw(img_name):
        return {
            "schema_version": fx.SCHEMA_VERSION,
            "output": {"width": 160, "height": 90, "fps": 12},
            "duration_s": 1.0,
            "assets": {"base": "base.png"},
            "layers": {
                "background": {"parallax": 0.4, "inpaint_px": 2},
                "planes": [{"id": "part", "image": img_name, "z": 1, "parallax": 1.0}],
                "effects": [],
            },
        }

    with pytest.raises(PipelineError, match="plane:part"):
        render.prepare(fxspec.parse_spec(make_raw("missing.png"), tmp_path))
    with pytest.raises(PipelineError, match="縦横比"):
        render.prepare(fxspec.parse_spec(make_raw("square.png"), tmp_path))
    with pytest.raises(PipelineError, match="アルファ"):
        render.prepare(fxspec.parse_spec(make_raw("base.png"), tmp_path))

    # 完全に透明な画像では警告が出る
    ctx_empty = render.prepare(fxspec.parse_spec(make_raw("empty.png"), tmp_path))
    assert any("ほぼ透明" in w for w in ctx_empty.warnings)

    # describe とキャッシュ key が plane:part の sha256 を追跡する
    sp = fxspec.parse_spec(make_raw("empty.png"), tmp_path)
    desc1 = fxassets.describe(sp)
    assert "plane:part" in desc1 and desc1["plane:part"]["width"] == 160
    k1 = runs.content_key("stills", sp, desc1, {"times": [0.0]})

    _write_rgba(tmp_path / "empty.png", np.full((90, 160, 4), [10, 200, 30, 255], dtype=np.uint8))
    desc2 = fxassets.describe(sp)
    assert desc2["plane:part"]["sha256"] != desc1["plane:part"]["sha256"]
    assert runs.content_key("stills", sp, desc2, {"times": [0.0]}) != k1


def test_plane_image_keeps_premultiplied_color_within_alpha_when_upscaled(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import render

    raw = spec_dict(schema_version=fx.SCHEMA_VERSION, assets={"base": "base.png"},
                    layers={"planes": [{"id": "part", "image": "part.png"}]}, lights=None)
    _write_rgb(tmp_path / "base.png", np.zeros((90, 160, 3), dtype=np.uint8))
    part = np.zeros((9, 16, 4), dtype=np.uint8)
    part[:, 4:6] = [0, 0, 0, 255]
    part[:, 6:8] = [255, 255, 255, 255]
    _write_rgba(tmp_path / "part.png", part)
    plane = render.prepare(fxspec.parse_spec(raw, tmp_path)).planes[0]
    assert np.all(plane.premult[..., :3] <= plane.alpha[..., None])


def test_emitter_on_opaque_image_plane_uses_the_parts_color(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import render

    raw = spec_dict(schema_version=fx.SCHEMA_VERSION, assets={"base": "base.png"},
                    layers={"planes": [{"id": "part", "image": "part.png"}]},
                    lights=[{"id": "spark", "position": [0.5, 0.5], "radius": 0.3, "intensity": 1,
                             "emitter": {"size": 0.1, "glow": 1, "attach": "part"}}])
    _write_rgba(tmp_path / "part.png", np.full((90, 160, 4), [40, 40, 40, 255], dtype=np.uint8))
    sp = fxspec.parse_spec(raw, tmp_path)

    def center_pixel(base_level):
        _write_rgb(tmp_path / "base.png", np.full((90, 160, 3), base_level, dtype=np.uint8))
        return render.frame(render.prepare(sp), 0, "both")[45, 80]

    on_dark = center_pixel(0)
    assert np.all(on_dark > 40)
    assert np.array_equal(center_pixel(255), on_dark)
