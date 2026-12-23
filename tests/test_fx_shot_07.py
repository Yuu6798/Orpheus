"""fx-shot/0.7 で足した項目: 色の仕上げ・描画モード・動く素材・カメラの回転と揺れ・被写界深度・ぶれ・残像・放出する粒・ICC。合成素材だけ。"""
import json
import subprocess

import numpy as np
import pytest

pytest.importorskip("cv2")

from fx_synth import make_scene, spec_dict, write_spec  # noqa: E402
from PIL import Image  # noqa: E402

from mv_pipeline import media  # noqa: E402
from mv_pipeline.encode import write_video  # noqa: E402
from mv_pipeline.fx import assets as fxassets  # noqa: E402
from mv_pipeline.fx import blendmode, camera, color, emitters, grading, mattes, optics, render, retime, runs  # noqa: E402
from mv_pipeline.fx import spec as fxspec  # noqa: E402
from mv_pipeline.io import PipelineError  # noqa: E402


def load(tmp_path, **changes):
    make_scene(tmp_path)
    return fxspec.parse_spec(spec_dict(schema_version="fx-shot/0.7", **changes), tmp_path)


def shot(tmp_path, t=1.0, variant="both", **changes):
    return render.frame(render.prepare(load(tmp_path, **changes)), t, variant)


def assets(**extra):
    return {**spec_dict()["assets"], **extra}


def test_old_specs_keep_their_normal_form_and_pixels(tmp_path):
    """0.6 以前の spec は、版の名前のほかは 0.7 の素の spec と同じ正規形・同じ画素。"""
    make_scene(tmp_path)
    old = fxspec.parse_spec(spec_dict(schema_version="fx-shot/0.6"), tmp_path)
    new = load(tmp_path)
    assert old.data == new.data
    assert not {"features", "motion_blur", "post"} & set(old.data) and "luma" not in json.dumps(old.data)
    with pytest.raises(PipelineError, match="motion_blur"):
        fxspec.parse_spec(spec_dict(schema_version="fx-shot/0.6", motion_blur={}), tmp_path)


# ---- 色の仕上げ ---------------------------------------------------------------

def cube(path, function, size=9, head=""):
    axis = np.linspace(0, 1, size)
    rows = [function(np.array([r, g, b])) for b in axis for g in axis for r in axis]
    path.write_text(f"TITLE \"t\"\n{head}LUT_3D_SIZE {size}\n" + "\n".join(" ".join(f"{v:.6f}" for v in row) for row in rows), encoding="utf-8")


def test_cube_lut_matches_the_function_it_was_made_from(tmp_path):
    cube(tmp_path / "id.cube", lambda c: c)
    cube(tmp_path / "swap.cube", lambda c: np.array([c[1], c[2], 0.5 * c[0]]))
    x = np.random.default_rng(1).random((20, 30, 3)).astype(np.float32)
    np.testing.assert_allclose(grading.load_cube(tmp_path / "id.cube")(x), x, atol=2e-6)
    np.testing.assert_allclose(grading.load_cube(tmp_path / "swap.cube")(x), np.stack([x[..., 1], x[..., 2], 0.5 * x[..., 0]], -1), atol=2e-6)
    (tmp_path / "one.cube").write_text("LUT_1D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n0 0 0\n1 1 1\n", encoding="utf-8")
    np.testing.assert_allclose(grading.load_cube(tmp_path / "one.cube")(x), x / 2, atol=1e-6)
    (tmp_path / "bad.cube").write_text("LUT_3D_SIZE 3\n0 0 0\n", encoding="utf-8")
    with pytest.raises(PipelineError, match="cube"):
        grading.load_cube(tmp_path / "bad.cube")


def run_ops(items, x):
    return grading.apply(grading.prepare(grading.normalize(items), None), x)


def test_cdl_lgg_and_curve_follow_their_formulas():
    x = np.random.default_rng(2).random((8, 9, 3)).astype(np.float32)
    out = run_ops([{"op": "cdl", "slope": [1.1, 1.0, 0.9], "offset": 0.05, "power": [1.0, 1.2, 0.8], "sat": 0.5}], x)
    graded = np.clip(x * [1.1, 1.0, 0.9] + 0.05, 0, 1) ** [1.0, 1.2, 0.8]
    luma = (graded @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    np.testing.assert_allclose(out, np.clip(luma + (graded - luma) * 0.5, 0, 1), atol=1e-5)
    out = run_ops([{"op": "lgg", "lift": 0.1, "gamma": 2.0, "gain": 0.9}], x)
    np.testing.assert_allclose(out, np.clip(0.9 * (x + 0.1 * (1 - x)), 0, 1) ** 0.5, atol=1e-5)
    np.testing.assert_allclose(run_ops([{"op": "curve", "rgb": [[0, 0], [1, 1]]}], x), x, atol=1e-4)
    table = grading.curve_table([[0, 0], [0.2, 0.05], [0.25, 0.7], [1, 0.8]])
    assert (np.diff(table) >= -1e-7).all() and table.max() <= 0.8 + 1e-6              # 行き過ぎない
    red = run_ops([{"op": "curve", "r": [[0, 1], [1, 0]]}], x)
    np.testing.assert_allclose(red[..., 0], 1 - x[..., 0], atol=1e-4)
    np.testing.assert_array_equal(red[..., 1:], x[..., 1:])
    half = run_ops([{"op": "lgg", "gain": 0.0, "amount": 0.5}], x)
    np.testing.assert_allclose(half, x / 2, atol=1e-6)


def test_identity_colour_ops_leave_the_look_alone(tmp_path):
    grade = {"grade": {"keys": [{"t": 0, "sat": 1.3}]}}
    base = shot(tmp_path, look=grade)
    np.testing.assert_array_equal(base, shot(tmp_path, look={**grade, "color": [{"op": "lgg"}]}))
    assert not np.array_equal(base, shot(tmp_path, look={"grade": {**grade["grade"], "luma": "bt709"}}))


def test_lut_is_part_of_the_spec_and_must_exist(tmp_path):
    look = {"color": [{"op": "lut", "path": "a.cube"}]}
    with pytest.raises(PipelineError, match="LUT"):
        load(tmp_path, look=look)
    cube(tmp_path / "a.cube", lambda c: c)
    first = load(tmp_path, look=look)
    assert fxspec.asset_refs(first.data)["lut:0"] == "a.cube"
    cube(tmp_path / "a.cube", lambda c: 1 - c)
    second = load(tmp_path, look=look)
    assert first.data["look"]["color"][0]["sha256"] != second.data["look"]["color"][0]["sha256"]
    assert render.frame(render.prepare(second), 0.5, "base").mean() > 150                  # 反転した


# ---- 描画モード・トラックマット ---------------------------------------------------

def test_blend_modes_follow_the_w3c_formulas():
    b, s = np.float32([[[0.2, 0.5, 0.9]]]), np.float32([[[0.6, 0.3, 0.8]]])
    linear = lambda mode: blendmode.blend(b, s, np.ones((1, 1), np.float32), mode, "linear")[0, 0]  # noqa: E731
    np.testing.assert_allclose(linear("multiply"), b[0, 0] * s[0, 0], atol=1e-6)
    np.testing.assert_allclose(linear("screen"), 1 - (1 - b[0, 0]) * (1 - s[0, 0]), atol=1e-6)
    np.testing.assert_allclose(linear("overlay"), [0.24, 0.3, 0.96], atol=1e-6)
    np.testing.assert_allclose(linear("difference"), [0.4, 0.2, 0.1], atol=1e-6)
    shown = blendmode.blend(b, s, np.ones((1, 1), np.float32), "multiply")[0, 0]            # 表示の値で掛け、線形へ戻す
    np.testing.assert_allclose(shown, color.from_srgb_float(color.to_srgb_float(b[0, 0]) * color.to_srgb_float(s[0, 0])), atol=1e-6)
    for mode in blendmode.MODES:
        np.testing.assert_array_equal(blendmode.blend(b, s, np.zeros((1, 1), np.float32), mode), b)


def layered(**plane):
    return {"background": {"parallax": 0.4}, "planes": [{"id": "subject", "mask": "subject", "z": 2, **plane}]}


def test_plane_blend_and_matte(tmp_path):
    whole = shot(tmp_path, layers=layered(), lights=None)
    dark = shot(tmp_path, layers=layered(blend="multiply"), lights=None)
    assert dark[40, 64].sum() < whole[40, 64].sum()
    split = {"split": {"shape": {"type": "rect", "keys": [{"t": 0, "box": [0, 0, 0.01, 1]}, {"t": 2, "box": [0, 0, 1, 1]}]}}}
    masks = {**assets()["masks"], **split}
    hidden = shot(tmp_path, t=0.0, layers=layered(matte={"mask": "split"}), lights=None, assets=assets(masks=masks), camera=None)
    shown = shot(tmp_path, t=2.0, layers=layered(matte={"mask": "split"}), lights=None, assets=assets(masks=masks), camera=None)
    plain = shot(tmp_path, t=2.0, layers=layered(), lights=None, camera=None)
    np.testing.assert_array_equal(shown, plain)
    assert not np.array_equal(hidden, shown)


# ---- 動く素材 -------------------------------------------------------------------

def clip(path, count=12, size=(160, 90), fps=12):
    frames = []
    for i in range(count):
        frame = np.full((size[1], size[0], 3), 40, np.uint8)
        frame[30:60, 10 + 6 * i:40 + 6 * i] = (200, 120, 60)
        frames.append(frame)
    write_video(path, iter(frames), size, fps, 12, count)
    return frames


def test_video_base_takes_layers_lights_overlays_and_look(tmp_path):
    clip(tmp_path / "base.mp4")
    masks = {"window": {"shape": {"type": "ellipse", "box": [0.2, 0.2, 0.8, 0.8]}}}
    light = [{"id": "lamp", "position": [0.5, 0.5], "receivers": [{"mask": "window", "gain": 3}]}]
    base = {"assets": {"video": "base.mp4", "masks": masks}, "camera": None, "layers": None}
    sp = load(tmp_path, **base, lights=light)
    ctx = render.prepare(sp)
    early, late = render.frame(ctx, 0.0, "base"), render.frame(ctx, 0.5, "base")
    assert early[45, 20, 0] > 150 and late[45, 20, 0] < 80 and late[45, 60, 0] > 150        # 下地が動く
    lit = render.frame(ctx, 0.5, "light")
    assert lit[45, 90].sum() > late[45, 90].sum() + 10 and np.array_equal(lit[2, 2], late[2, 2])  # 光は窓の中だけ
    np.testing.assert_array_equal(render.frame(ctx, 0.5, "light"), lit)                       # 順番によらず同じ
    ctx.close()
    graded = render.prepare(load(tmp_path, **base, lights=None, look={"color": [{"op": "lgg", "gain": 0}]}))
    assert render.frame(graded, 0.5, "base").max() == 0
    graded.close()


def test_video_base_warns_about_times_that_do_not_line_up(tmp_path, monkeypatch):
    from mv_pipeline.fx import clipread
    clip(tmp_path / "base.mp4")
    clip(tmp_path / "mask.mp4")
    plain = {"camera": None, "layers": None, "lights": None}

    def notes(video, mask=None):
        masks = {} if mask is None else {"m": {"video": "mask.mp4", **mask}}
        ctx = render.prepare(load(tmp_path, assets={"video": {"path": "base.mp4", **video}, "masks": masks}, **plain))
        ctx.close()
        return " / ".join(ctx.warnings)
    assert "最後のコマのまま" in notes({}) and "0.92 秒から" in notes({})                       # 1 秒の動画で 2 秒のショット
    assert notes({"loop": True}) == "" and notes({"speed": 0.5}) == ""
    assert "mask" in notes({"speed": 0.5}, {}) and notes({"speed": 0.5}, {"fps": 6}) == ""     # 下地だけ遅いと、マスクがずれる
    monkeypatch.setattr(clipread.VideoFrames, "steady", lambda self: False)
    assert "可変フレームレート" in notes({"loop": True})


@pytest.mark.parametrize("suffix, codec", [(".mxf", ["-c:v", "mpeg2video", "-r", "24", "-s", "160x96"]), (".mpg", ["-c:v", "mpeg2video", "-r", "24"]),
                                           (".ts", ["-c:v", "libx264"]), (".clip", ["-c:v", "libx264", "-f", "mp4"])])
def test_videos_are_told_from_the_spec_not_from_the_extension(tmp_path, suffix, codec):
    clip(tmp_path / "base.mp4", count=24, fps=24)
    name = f"clip{suffix}"
    subprocess.run([media.ffmpeg(), "-v", "error", "-y", "-i", str(tmp_path / "base.mp4"), "-an", *codec, "-q:v", "2", str(tmp_path / name)], check=True)
    make_scene(tmp_path)
    sources = {"video": name, "masks": {"m": {"video": name}}, "depth": {"video": name, "normalize": "none"}}
    write_spec(tmp_path, spec_dict(schema_version="fx-shot/0.7", duration_s=0.5, assets=sources, camera=None, layers=None, lights=None))
    result = runs.render_run(tmp_path / "spec.json", variants="base", grid=False)
    assert result["technical_pass"] and result["variants"]["base"]["frames"] == 6
    listed = fxassets.describe(fxspec.load_spec(tmp_path / "spec.json"))
    assert {role: sorted(item) for role, item in listed.items() if role != "audio"} == dict.fromkeys(("base", "mask:m", "depth"), ["path", "sha256"])


def test_an_unreadable_still_is_named(tmp_path):
    make_scene(tmp_path)
    (tmp_path / "broken.mp4").write_bytes(b"not a picture")
    with pytest.raises(PipelineError, match="base: broken.mp4"):
        fxassets.describe(load(tmp_path, assets=assets(base="broken.mp4")))


def _alpha_video(path, encoder):
    """左の 1/4 だけ見える 6 コマ（コマ 2 は全部透明、コマ 4 は全部見える）。絵の色はどこも白なので、明るさで読むと全面になる。"""
    frames = np.full((6, 48, 64, 4), 255, np.uint8)
    frames[..., 3] = 0
    frames[:, :, :16, 3] = 255
    frames[2, ..., 3], frames[4, ..., 3] = 0, 255
    subprocess.run([media.ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "64x48", "-r", "12", "-i", "pipe:0",
                    *encoder, str(path)], input=frames.tobytes(), check=True)


@pytest.mark.parametrize("name, encoder", [
    ("m.mov", ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"]),
    ("m.webm", ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-lossless", "1", "-auto-alt-ref", "0"])])
def test_a_video_mask_keeps_its_alpha(tmp_path, name, encoder):
    _alpha_video(tmp_path / name, encoder)

    def shares(channel, order=range(6)):
        item = {"video": name, "fps": None, "offset_s": 0.0, "feather_px": 0, **({} if channel is None else {"channel": channel})}
        source = mattes.open_source(item, lambda p: tmp_path / p, 12, "mask:m")
        try:
            return [float(mattes.at(item, source, i / 12, (0, 0, 1, 1), (64, 48), 1).mean()) for i in order]
        finally:
            source.close()
    expected = [0.25, 0.25, 0, 0.25, 1, 0.25]
    assert shares("alpha") == pytest.approx(expected, abs=0.02) and shares("auto") == pytest.approx(expected, abs=0.02)
    assert shares(None, (5, 0, 4, 1)) == pytest.approx([0.25, 0.25, 1, 0.25], abs=0.02)          # 戻って読んでも同じコマ
    assert shares("luma") == pytest.approx([1] * 6, abs=0.03)


def test_an_opaque_video_mask_is_read_by_brightness(tmp_path):
    frames = np.zeros((3, 48, 64, 4), np.uint8)
    frames[..., 3] = 255
    frames[:, :, 32:, :3] = 255
    subprocess.run([media.ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "64x48", "-r", "12", "-i", "pipe:0",
                    "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", str(tmp_path / "m.mov")], input=frames.tobytes(), check=True)
    item = {"video": "m.mov", "fps": None, "offset_s": 0.0, "feather_px": 0, "channel": "auto"}
    source = mattes.open_source(item, lambda p: tmp_path / p, 12, "mask:m")
    assert float(mattes.at(item, source, 0, (0, 0, 1, 1), (64, 48), 1).mean()) == pytest.approx(0.5, abs=0.03)
    source.close()
    clip(tmp_path / "plain.mp4")
    item = {**item, "video": "plain.mp4", "channel": "alpha"}
    with pytest.raises(PipelineError, match="アルファがありません"):
        mattes.open_source(item, lambda p: tmp_path / p, 12, "mask:m")


def test_moving_masks_from_video_and_frames(tmp_path):
    folder = tmp_path / "matte"
    folder.mkdir()
    for i in range(6):
        picture = np.zeros((90, 160), np.uint8)
        picture[:, :20 * (i + 1)] = 255
        Image.fromarray(picture).save(folder / f"m_{i:03d}.png")
    masks = {"sweep": {"frames": "matte"}, "back": {"frames": "matte", "invert": True, "offset_s": 0.25}}
    sp = load(tmp_path, assets=assets(masks=masks), layers={"planes": [{"id": "a", "mask": "sweep"}]}, lights=None, camera=None)
    ctx = render.prepare(sp)
    from mv_pipeline.fx import moving
    widths = [float(moving.moment(ctx, t).assets.masks["sweep"][0].sum()) for t in (0, 1 / 12, 2 / 12, 5)]
    assert widths == [20, 40, 60, 120]                          # 最後のコマで止まる
    assert float(moving.moment(ctx, 0).assets.masks["back"][0].sum()) == 160 - 80
    from mv_pipeline.fx import assets as fxassets
    assert fxassets.describe(sp)["mask:sweep"]["frames"] == 6


def test_shapes_cover_the_expected_area():
    shape = {"type": "rect", "keys": [{"t": 0.0, "box": [0.25, 0.5, 0.75, 1.0], "ease": "linear"}]}
    area = mattes.fill(shape, 0, (0, 0, 1, 1), (80, 40))
    assert area.sum() == pytest.approx(80 * 40 / 4, rel=0.02) and area[30, 40] == 1 and area[5, 40] == 0
    circle = {"type": "ellipse", "keys": [{"t": 0.0, "box": [0, 0, 1, 1], "ease": "linear"}]}
    assert mattes.fill(circle, 0, (0, 0, 1, 1), (100, 100)).sum() == pytest.approx(np.pi * 2500, rel=0.01)
    k = 0.5523 / 2                                             # 円に近いベジェ
    points = [[0.5, 0, -k, 0, k, 0], [1, 0.5, 0, -k, 0, k], [0.5, 1, k, 0, -k, 0], [0, 0.5, 0, k, 0, -k]]
    bezier = {"type": "bezier", "keys": [{"t": 0.0, "points": points, "ease": "linear"}]}
    assert mattes.fill(bezier, 0, (0, 0, 1, 1), (100, 100)).sum() == pytest.approx(np.pi * 2500, rel=0.01)


def test_flow_moves_the_square_instead_of_doubling_it():
    rng = np.random.default_rng(3)
    texture = np.kron(rng.integers(60, 250, (10, 10, 3)), np.ones((4, 4, 1))).astype(np.uint8)
    a, b = (np.full((120, 200, 3), 30, np.uint8) for _ in range(2))
    a[40:80, 60:100], b[40:80, 72:112] = texture, texture
    truth = np.full((120, 200, 3), 30, np.uint8)
    truth[40:80, 66:106] = texture
    error = lambda image: np.abs(image.astype(float) - truth).mean()  # noqa: E731
    middle = retime.between(a, b, 0.5)
    assert error(middle) < 0.5 * error((a.astype(float) + b) / 2)
    np.testing.assert_array_equal(retime.between(a, b, 0.5), middle)


# ---- カメラ・光学 ------------------------------------------------------------------

def test_rotation_turns_about_the_screen_centre(tmp_path):
    keys = {"keys": [{"t": 0, "rotate": 0}, {"t": 2, "rotate": 90}]}
    path = render.prepare(load(tmp_path, camera=keys)).path
    matrix = path.matrix(2.0, 1.0)
    np.testing.assert_allclose(matrix @ [79.5, 44.5, 1], [79.5, 44.5], atol=1e-4)
    np.testing.assert_allclose(matrix @ [99.5, 44.5, 1], [79.5, 64.5], atol=1e-4)               # 右の点は下へ（時計回り）
    np.testing.assert_allclose(camera.invert(matrix) @ [79.5, 64.5, 1], [99.5, 44.5], atol=1e-3)
    assert "はみ出します" in path.out_of_bounds()
    np.testing.assert_array_equal(path.matrix(0.0, 1.0), path.base_matrix(0.0, 1.0))


def test_edge_zoom_keeps_the_view_inside_and_mirror_folds(tmp_path):
    keys = [{"t": 0, "rotate": -4}, {"t": 2, "rotate": 6, "center": [0.45, 0.5]}]
    cam = {"keys": keys, "shake": {"amp_px": 30, "rotate_deg": 1, "hz": 3}}
    assert render.prepare(load(tmp_path, camera=cam)).path.out_of_bounds()
    path = render.prepare(load(tmp_path, camera={**cam, "edge": "zoom"})).path
    assert path.out_of_bounds() is None and 1 < path.fit < 2
    mirrored = render.frame(render.prepare(load(tmp_path, camera={**cam, "edge": "mirror"})), 2.0, "base")
    assert not np.array_equal(mirrored, render.frame(render.prepare(load(tmp_path, camera=cam)), 2.0, "base"))


def test_edge_zoom_holds_between_the_sampled_times_of_a_fast_shake(tmp_path):
    shaken = {"shake": {"amp_px": 200, "rotate_deg": 4, "hz": 11}}
    path = render.prepare(load(tmp_path, camera={**shaken, "edge": "zoom"})).path
    corners = np.concatenate([path.corners(float(t))[0] for t in np.linspace(0, 2, 4001)])
    assert (corners > -0.5 - 0.05).all() and (corners < np.array([159.5, 89.5]) + 0.05).all()         # 板の中（0.05 画素まで）
    assert path.fit < 1.6 and path.out_of_bounds() is None


def test_shake_is_a_function_of_time_and_seed(tmp_path):
    def jolts(**shake):
        path = render.prepare(load(tmp_path, camera={"shake": {"amp_px": 48, **shake}})).path
        return np.array([path.jolt(t) for t in np.linspace(0, 2, 50)])
    first = jolts()
    np.testing.assert_array_equal(first, jolts())
    assert np.abs(first[:, :2]).max() <= 48 * 160 / 1920 and np.abs(first[:, 0]).max() > 1 and not first[:, 2].any()
    assert not np.array_equal(first, jolts(seed=1))
    faded = jolts(level=[{"t": 0, "v": 1}, {"t": 1, "v": 0}])
    assert not faded[30:].any()


def test_defocus_blurs_only_away_from_the_focus():
    noise = np.random.default_rng(4).random((60, 200, 3)).astype(np.float32)
    depth = np.tile(np.linspace(0, 1, 200, dtype=np.float32), (60, 1))
    focus = {"depth": [{"t": 0.0, "v": 1.0}], "range": 0.1, "max_px": 60.0, "shape": "disc"}
    out = optics.defocus(noise, depth, focus, 0, 200)
    np.testing.assert_array_equal(out[:, 185:], noise[:, 185:])
    assert out[:, 10:60].std() < 0.4 * noise[:, 10:60].std()
    np.testing.assert_allclose(optics.defocus(np.full_like(noise, 0.3), depth, focus, 0, 200), 0.3, atol=1e-5)      # 明るさは変わらない


def test_defocus_keeps_a_thin_far_object_from_going_black():
    grey, depth = np.full((41, 400, 3), 0.5, np.float32), np.ones((41, 400), np.float32)
    depth[20, 200] = 0                                     # 周りにピントの合った、1 画素だけの遠い所
    focus = {"depth": [{"t": 0.0, "v": 1.0}], "range": 0.1, "max_px": 100.0, "shape": "disc"}
    np.testing.assert_allclose(optics.defocus(grey, depth, focus, 0, 400), 0.5, atol=1e-4)


def test_focus_needs_depth_and_renders_in_both_paths(tmp_path):
    cam = {"focus": {"depth": [{"t": 0, "v": 0.9}, {"t": 2, "v": 0.2}], "max_px": 60}}
    ctx = render.prepare(load(tmp_path, camera=cam))
    assert ctx.planes[0].depth == pytest.approx(0.45, abs=0.15)
    plain = render.prepare(load(tmp_path, camera=None))
    for variant in ("base", "layers"):
        assert not np.array_equal(render.frame(ctx, 0.0, variant), render.frame(plain, 0.0, variant))
    with pytest.raises(PipelineError, match="focus"):
        load(tmp_path, camera=cam, assets={"base": "base.png", "masks": assets()["masks"]}, lights=None)


def test_motion_blur_is_the_linear_mean_and_static_shots_do_not_change(tmp_path):
    cam = {"keys": [{"t": 0, "center": [0.3, 0.5], "zoom": 1.5}, {"t": 2, "center": [0.7, 0.5], "zoom": 1.5}]}
    sp = load(tmp_path, camera=cam, motion_blur={"shutter_deg": 360, "samples": 4}, layers=None, lights=None)
    ctx = render.prepare(sp)
    times = optics.shutter_times(sp.data["motion_blur"], 1.0, 12)
    assert times == pytest.approx([1 + (i + 0.5) / 48 - 1 / 24 for i in range(4)])
    want = np.mean([render._scene(ctx, t, "base") for t in times], axis=0)
    np.testing.assert_allclose(render._exposed(ctx, 1.0, "base"), want, atol=1e-6)
    still = {"camera": None, "layers": None, "lights": None}
    np.testing.assert_array_equal(shot(tmp_path, motion_blur={}, **still), shot(tmp_path, **still))


def test_echo_and_bloom():
    pictures = {t: np.full((20, 40, 3), v, np.float32) for t, v in ((1.0, 0.1), (0.9, 0.8), (0.8, 0.2))}
    settings = {"count": 5, "step_s": 0.45, "decay": 0.5, "mode": "add"}
    drawn = []
    out = optics.echo(lambda t: drawn.append(round(t, 3)) or np.ones((2, 2, 3), np.float32), np.zeros((2, 2, 3), np.float32), settings, 1.0)
    assert drawn == [0.55, 0.1] and np.allclose(out, 0.75)                                    # 0 秒より前は重ねない
    dark = pictures[1.0]
    assert optics.bloom(dark, {"threshold": 0.7, "radius_px": 40, "strength": 1, "color": [255] * 3}, 40) is dark
    spot = np.zeros((40, 80, 3), np.float32)
    spot[18:22, 38:42] = 1
    glow = optics.bloom(spot, {"threshold": 0.5, "radius_px": 200, "strength": 1, "color": [255, 0, 0]}, 80)
    assert glow[20, 48, 0] > 0 and glow[20, 48, 1] == 0


# ---- 放出する粒 --------------------------------------------------------------------

@pytest.mark.parametrize("preset", sorted(emitters.PRESETS))
def test_presets_draw_and_do_not_depend_on_history(preset):
    item = emitters.Emitter(emitters.normalize({"id": "p", "type": "emitter", "preset": preset}), 3, (320, 180))
    below = np.full((180, 320, 3), 0.1, np.float32)
    first = emitters.draw(below, item, 4.0)
    assert not np.array_equal(first, below) and np.isfinite(first).all()
    emitters.draw(below, item, 1.0)
    np.testing.assert_array_equal(first, emitters.draw(below, item, 4.0))
    assert not np.array_equal(first, emitters.draw(below, item, 4.1))


def test_emitter_motion_lifetime_and_schedule():
    spec = {"id": "p", "type": "emitter", "rate": 200, "lifetime_s": [1, 1], "area": [0.5, 0, 0.5, 0], "velocity": [0.1, 0], "gravity": [0, 0.5],
            "start_s": 1, "end_s": 3, "prewarm": False}
    item = emitters.Emitter(emitters.normalize(spec), 1, (1000, 1000))
    assert emitters.state(item, 0.9) is None and emitters.state(item, 4.2) is None
    found = emitters.state(item, 2.5)
    age = (found["x"] + 0.5) / 1000 - 0.5
    np.testing.assert_allclose((found["y"] + 0.5) / 1000, 0.25 * (age / 0.1) ** 2, atol=1e-9)        # g·a²/2
    assert 180 <= len(age) <= 220 and (age / 0.1).max() < 1
    quiet = emitters.Emitter(emitters.normalize({**spec, "drive": {"audio": "bass", "gain": 1}}), 1, (1000, 1000))
    assert emitters.state(quiet, 2.5, lambda t: {"bass": 0.0}) is None
    half = emitters.state(quiet, 2.5, lambda t: {"bass": 0.5})
    assert 70 <= len(half["x"]) <= 130
    with pytest.raises(PipelineError, match="上限"):
        emitters.normalize({**spec, "rate": 5000, "lifetime_s": [1, 100]})


def test_emitter_layer_in_a_shot(tmp_path):
    rain = {"effects": [{"id": "rain", "type": "emitter", "preset": "rain", "z": 5, "rate": 300}]}
    without = shot(tmp_path, layers=None, lights=None)
    assert not np.array_equal(shot(tmp_path, layers=rain, lights=None), without)


# ---- ICC -------------------------------------------------------------------------

def test_icc_is_warned_about_by_default_and_converted_on_request(tmp_path):
    from PIL import ImageCms
    make_scene(tmp_path)
    swapped = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB"))
    with Image.open(tmp_path / "base.png") as image:
        picture = image.convert("RGB").copy()
    lab = ImageCms.profileToProfile(picture, ImageCms.createProfile("sRGB"), ImageCms.createProfile("LAB"), outputMode="LAB")
    lab.save(tmp_path / "lab.tif", icc_profile=swapped.tobytes())
    plain = {"camera": None, "layers": None, "lights": None}
    sp = fxspec.parse_spec(spec_dict(schema_version="fx-shot/0.7", **plain, assets={"base": "lab.tif", "icc": "convert"}), tmp_path)
    ctx = render.prepare(sp)
    assert any("変換しました" in w for w in ctx.warnings)
    want = render.frame(render.prepare(load(tmp_path, **plain, assets={"base": "base.png"})), 0, "base")
    away = np.abs(render.frame(ctx, 0, "base").astype(int) - want)                 # 8 bit の Lab を往復した分の丸めは残る
    assert away.max() <= 5 and away.mean() < 1
    ignored = render.prepare(fxspec.parse_spec(spec_dict(schema_version="fx-shot/0.7", **plain, assets={"base": "lab.tif"}), tmp_path))
    assert any("ICC プロファイル" in w and "convert" in w for w in ignored.warnings)


def test_the_examples_in_the_document_are_valid(tmp_path):
    """docs/fx-options.md の JSON が、そのまま読める（素材だけ合成のものを置く）。"""
    import re
    from pathlib import Path

    import jsonschema

    from mv_pipeline.fx import mixdown, sequence
    text = (Path(__file__).resolve().parents[1] / "docs" / "fx-options.md").read_text(encoding="utf-8")
    look, clip, effects, mix = re.findall(r"```json\n(.+?)```", text, re.S)
    make_scene(tmp_path)
    (tmp_path / "looks").mkdir()
    cube(tmp_path / "looks" / "film.cube", lambda c: c, size=2)
    timeline = {"schema_version": "fx-timeline/0.3", "output": {"width": 320, "height": 180, "fps": 12}, "duration_s": 2, **json.loads("{" + look + "}"),
                "shots": [{"spec": "spec.json", "start": 0}]}
    (tmp_path / "spec.json").write_text(json.dumps(spec_dict()), encoding="utf-8")
    assert len(sequence.parse_timeline(timeline, tmp_path).data["look"]["color"]) == 4
    errors = jsonschema.Draft202012Validator(sequence.schema()).iter_errors({**timeline, **json.loads("{" + effects + "}")})
    assert not list(errors)
    mixdown.normalize(json.loads(mix))
    assert not list(jsonschema.Draft202012Validator(mixdown.schema()).iter_errors(json.loads(mix)))
    raw = json.loads(clip)
    write_video(tmp_path / "clip.mp4", [np.full((90, 160, 3), 90, np.uint8)] * 12, (160, 90), 12, 12, 12)
    write_video(tmp_path / "face_mask.mp4", [np.full((90, 160, 3), 200, np.uint8)] * 12, (160, 90), 12, 12, 12)
    Image.new("RGBA", (160, 90), (255, 200, 80, 128)).save(tmp_path / "glow.png")
    raw["output"] = {"width": 160, "height": 90, "fps": 12}
    ctx = render.prepare(fxspec.parse_spec(raw, tmp_path))
    try:
        assert render.frame(ctx, 1.0, "both").shape == (90, 160, 3)
    finally:
        ctx.close()
