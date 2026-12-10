"""fx-shot/0.4 の外部背景板（assets.background）の検証。

- 0.4 のみ assets.background を受け付け、0.3・0.2・0.1 の spec は未知の鍵として拒否する。
- assets.background 未指定時は 0.3 とバイト単位で同じ描画になる。
- assets.background 指定時は、前景マスクの穴の領域だけ外部板をぼかし合成し、穴の外は元の assets.base をビット単位で残す。
- 視差移動で前景の裏側が露出した画素に外部板が現れ、manifest とキャッシュ key に background の sha256 が記録される。
"""
import copy

import jsonschema
import numpy as np
import pytest
from PIL import Image

from fx_synth import FULL, make_project, spec_dict
from mv_pipeline import fx
from mv_pipeline.fx import spec as fxspec
from mv_pipeline.io import PipelineError


def _write_png(path, rgb):
    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(path)


def test_schema_v04_and_archived_v03_are_valid_draft_2020_12():
    for version in (fx.SCHEMA_VERSION, fx.SCHEMA_V04, fx.SCHEMA_V03, fx.SCHEMA_V02, fx.SCHEMA_V01):
        jsonschema.Draft202012Validator.check_schema(fxspec.schema(version))
    assert fx.SCHEMA_V04 == "fx-shot/0.4"
    assert "background" in fxspec.schema(fx.SCHEMA_V04)["properties"]["assets"]["properties"]
    assert "background" in fxspec.schema(fx.SCHEMA_VERSION)["properties"]["assets"]["properties"]
    assert "background" not in fxspec.schema(fx.SCHEMA_V03)["properties"]["assets"]["properties"]


def test_background_key_allowed_only_in_v04_and_rejects_path_escape(tmp_path):
    raw = spec_dict()
    raw["schema_version"] = fx.SCHEMA_VERSION
    raw["assets"]["background"] = "bg_clean.png"
    parsed = fxspec.parse_spec(raw, tmp_path)
    assert parsed.data["assets"]["background"] == "bg_clean.png"
    assert fxspec.asset_refs(parsed.data)["background"] == "bg_clean.png"

    for old_ver in (fx.SCHEMA_V03, fx.SCHEMA_V02, fx.SCHEMA_V01):
        old_raw = spec_dict()
        old_raw["schema_version"] = old_ver
        old_raw["assets"]["background"] = "bg_clean.png"
        with pytest.raises(PipelineError, match="未知の鍵"):
            fxspec.parse_spec(old_raw, tmp_path)

    for bad in ("../evil.png", "/etc/passwd", "a\\b.png", ""):
        bad_raw = spec_dict()
        bad_raw["schema_version"] = fx.SCHEMA_VERSION
        bad_raw["assets"]["background"] = bad
        with pytest.raises(PipelineError):
            fxspec.parse_spec(bad_raw, tmp_path)


def test_background_without_planes_emits_warning_and_absence_omits_key(tmp_path):
    plain = spec_dict()
    plain["schema_version"] = fx.SCHEMA_VERSION
    assert "background" not in fxspec.parse_spec(plain, tmp_path).data["assets"]

    no_planes = spec_dict(layers=None)
    no_planes["schema_version"] = fx.SCHEMA_VERSION
    no_planes["assets"]["background"] = "bg_clean.png"
    sp = fxspec.parse_spec(no_planes, tmp_path)
    assert any("assets.background" in w and "layers.planes" in w for w in sp.warnings)


@pytest.mark.parametrize("layers", [None, {"effects": FULL["layers"]["effects"]}])
def test_unused_background_needs_no_file_and_preserves_frames_and_cache(tmp_path, layers):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import assets as fxassets, render, runs

    path = make_project(tmp_path, schema_version=fx.SCHEMA_VERSION, layers=layers)
    plain = fxspec.load_spec(path)
    expected_assets = fxassets.describe(plain)
    expected_frame = render.frame(render.prepare(plain), 1.0, "both")
    raw = json_read_and_set_bg(path, "unused.png")
    sp = fxspec.parse_spec(raw, tmp_path)

    def check_unused():
        described = fxassets.describe(sp)
        assert described == expected_assets
        ctx = render.prepare(sp)
        assert ctx.assets.background is None
        assert np.array_equal(render.frame(ctx, 1.0, "both"), expected_frame)
        return runs.content_key("stills", sp, described, {"times": [1.0]})

    key = check_unused()
    _write_png(tmp_path / "unused.png", np.zeros((8, 8, 3), dtype=np.uint8))
    assert check_unused() == key

    raw["assets"]["background"] = "../outside.png"
    with pytest.raises(PipelineError):
        fxspec.parse_spec(raw, tmp_path)


def test_v03_and_v04_without_background_are_byte_identical(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import render

    d3, d4 = tmp_path / "v03", tmp_path / "v04"
    d3.mkdir()
    d4.mkdir()
    sp3_path = make_project(d3, width=160, height=90, schema_version=fx.SCHEMA_V03)
    sp4_path = make_project(d4, width=160, height=90, schema_version=fx.SCHEMA_VERSION)
    ctx3 = render.prepare(fxspec.load_spec(sp3_path))
    ctx4 = render.prepare(fxspec.load_spec(sp4_path))
    assert ctx3.assets.background is None and ctx4.assets.background is None
    for variant in fx.VARIANTS:
        for t in (0.0, 1.0, 2.0):
            assert np.array_equal(render.frame(ctx3, t, variant), render.frame(ctx4, t, variant))


def test_external_background_fills_hole_and_preserves_outside_pixels_bit_exact(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from mv_pipeline.fx import render

    proj = tmp_path / "proj"
    proj.mkdir()
    base_spec_path = make_project(
        proj,
        width=160,
        height=90,
        schema_version=fx.SCHEMA_VERSION,
        lights=None,
        camera={"keys": [{"t": 0.0, "zoom": 1.0, "center": [0.5, 0.5]},
                         {"t": 2.0, "zoom": 1.0, "center": [0.68, 0.5]}]},
        layers={
            "background": {"parallax": 0.2, "inpaint_px": 3},
            "planes": [{"id": "subject", "mask": "subject", "z": 2, "parallax": 1.0}],
            "effects": [],
        },
    )
    # 外部背景板: 全体に鮮やかな緑 (20, 220, 40) を置く（穴の外の色も意図的に元画像と大きく変える）
    bg_rgb = np.full((90, 160, 3), [20, 220, 40], dtype=np.uint8)
    _write_png(proj / "bg_clean.png", bg_rgb)

    raw_telea = copy.deepcopy(fxspec.load_spec(base_spec_path).data)
    raw_ext = json_read_and_set_bg(base_spec_path, "bg_clean.png")

    ctx_telea = render.prepare(fxspec.load_spec(base_spec_path))
    ctx_ext = render.prepare(fxspec.parse_spec(raw_ext, proj))

    assert ctx_ext.assets.background is not None
    # 1. 穴の外 (hole == 0) は元画像の板とビット単位で完全一致（外部板の緑が漏れない）
    outside = ctx_ext.hole == 0
    assert outside.mean() > 0.5
    assert np.array_equal(ctx_ext.background[outside], ctx_ext.assets.plate[outside])

    # 2. 穴の芯 (hole == 1.0) は外部背景板の色 (緑) と一致し、TELEA とは大きく異なる
    core = ctx_ext.hole == 1.0
    assert core.sum() > 200
    assert np.allclose(ctx_ext.background[core], ctx_ext.assets.background[core], atol=1e-6)
    assert float(np.abs(ctx_ext.background[core] - ctx_telea.background[core]).mean()) > 0.2

    # 3. 視差移動で人物の裏が露出した時刻 t=2.0 で、TELEA 版と外部板版で露出した領域の絵が変わる
    frame_telea = render.frame(ctx_telea, 2.0, "layers")
    frame_ext = render.frame(ctx_ext, 2.0, "layers")
    diff = np.abs(frame_ext.astype(int) - frame_telea.astype(int)).max(axis=2)
    assert (diff > 50).sum() > 100
    # 緑チャネルが優位な画素が露出領域に現れる
    revealed = diff > 50
    assert float(frame_ext[revealed, 1].mean()) > float(frame_ext[revealed, 0].mean()) + 60


def test_background_rejects_missing_file_and_aspect_mismatch_and_crops_with_cover(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import render

    proj = tmp_path / "proj"
    proj.mkdir()
    sp_path = make_project(proj, width=160, height=90, schema_version=fx.SCHEMA_VERSION, lights=None)
    raw = json_read_and_set_bg(sp_path, "missing_bg.png")
    with pytest.raises(PipelineError, match="background"):
        render.prepare(fxspec.parse_spec(raw, proj))

    # 縦横比違い（1:1 vs 16:9）は拒否される
    _write_png(proj / "square.png", np.full((90, 90, 3), 128, dtype=np.uint8))
    raw_bad_ar = json_read_and_set_bg(sp_path, "square.png")
    with pytest.raises(PipelineError, match="縦横比"):
        render.prepare(fxspec.parse_spec(raw_bad_ar, proj))

    # cover 切り出し（16:9 素材 → 9:16 縦出力）でも background が同じ寸法へ揃う
    _write_png(proj / "bg_16x9.png", np.full((90, 160, 3), [30, 180, 90], dtype=np.uint8))
    raw_vert = json_read_and_set_bg(sp_path, "bg_16x9.png")
    raw_vert["output"]["width"] = 90
    raw_vert["output"]["height"] = 160
    ctx = render.prepare(fxspec.parse_spec(raw_vert, proj))
    assert ctx.assets.background.shape == ctx.assets.plate.shape == (160, 90, 3)


def test_manifest_and_cache_key_track_external_background_sha256(tmp_path):
    pytest.importorskip("cv2")
    from mv_pipeline.fx import assets as fxassets, runs

    proj = tmp_path / "proj"
    proj.mkdir()
    sp_path = make_project(proj, width=160, height=90, schema_version=fx.SCHEMA_VERSION, lights=None)
    _write_png(proj / "bg_clean.png", np.full((90, 160, 3), [10, 100, 200], dtype=np.uint8))
    raw = json_read_and_set_bg(sp_path, "bg_clean.png")
    sp = fxspec.parse_spec(raw, proj)

    desc1 = fxassets.describe(sp)
    assert "background" in desc1 and desc1["background"]["width"] == 160 and desc1["background"]["height"] == 90
    key1 = runs.content_key("stills", sp, desc1, {"times": [0.0]})

    # 外部背景板を差し替えると sha256 とキャッシュ key が変わる
    _write_png(proj / "bg_clean.png", np.full((90, 160, 3), [200, 50, 10], dtype=np.uint8))
    desc2 = fxassets.describe(sp)
    assert desc2["background"]["sha256"] != desc1["background"]["sha256"]
    key2 = runs.content_key("stills", sp, desc2, {"times": [0.0]})
    assert key2 != key1


def json_read_and_set_bg(spec_path, bg_name):
    import json
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    raw["schema_version"] = fx.SCHEMA_VERSION
    raw["assets"]["background"] = bg_name
    return raw
