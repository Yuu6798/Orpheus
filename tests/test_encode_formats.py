"""書き出しの形式（encode_formats）: 既定は従来の経路のまま、選んだ形式は画素の形・色の印・枚数が合い、使えないものは理由つきで止まる。"""
import numpy as np
import pytest

from mv_pipeline import encode, encode_colors, encode_formats
from mv_pipeline.fx import probe
from mv_pipeline.io import PipelineError

SIZE = (256, 144)          # DNxHR は 256x120 以上


def picture(value=None):
    if value is not None:
        return np.full((SIZE[1], SIZE[0], 3), value, np.uint8)
    x = np.linspace(0, 255, SIZE[0], dtype=np.float32)
    return np.stack([np.tile(x, (SIZE[1], 1)), np.tile(x[::-1], (SIZE[1], 1)), np.full((SIZE[1], SIZE[0]), 90, np.float32)], axis=2)


def test_default_settings_keep_the_old_path():
    assert encode_formats.resolve(None) is None
    assert encode_formats.resolve({"format": "h264", "color": "bt709"}) is None
    assert encode_formats.expected(None) is None


@pytest.mark.parametrize("name", ["h264-10", "h264-422-10", "h264-444", "hevc", "hevc-10", "av1-10", "prores-hq", "prores-4444",
                                  "dnxhr-hqx", "dnxhr-444", "vp9-alpha", "ffv1"])
def test_each_format_passes_the_structure_check(tmp_path, name):
    output = encode_formats.resolve({"format": name})
    path = output.target(tmp_path / "movie.mp4")
    encode.write_video(path, [picture()] * 3, SIZE, 24, 18, 3, output=output)
    checks = probe.check_video(path, width=SIZE[0], height=SIZE[1], fps=24, frames=3, audio=False, bt709=False,
                               color=encode_formats.expected(output))
    assert checks["pass"], checks["failures"]


def _decode16(path, count=1):
    reader = probe.RawFrames(path, (SIZE[1], SIZE[0], 6), ["-map", "0:v:0", "-fps_mode", "passthrough"],
                             "scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int", "rgb48le")
    try:
        return [reader.read().reshape(SIZE[1], SIZE[0], 3, 2).copy().view("<u2")[..., 0] for _ in range(count)]
    finally:
        reader.close()


def test_ten_bit_keeps_steps_that_eight_bit_loses(tmp_path):
    ramp = np.repeat(np.tile(np.linspace(60, 64, SIZE[0], dtype=np.float32), (SIZE[1], 1))[..., None], 3, axis=2)
    output = encode_formats.resolve({"format": "h264-444"})
    deep = encode_formats.resolve({"format": "ffv1"})
    levels = []
    for item, image in ((output, ramp.astype(np.uint8)), (deep, ramp)):
        path = item.target(tmp_path / "ramp.mp4")
        encode.write_video(path, [image], SIZE, 24, 1, 1, output=item)
        levels.append(len(np.unique(_decode16(path)[0][SIZE[1] // 2, :, 1])))
    assert levels[1] > 100 > levels[0]


def test_ffv1_is_lossless_at_sixteen_bits(tmp_path):
    image = np.random.default_rng(3).integers(0, 65536, (SIZE[1], SIZE[0], 3), dtype=np.uint16)
    output = encode_formats.resolve({"format": "ffv1"})
    path = output.target(tmp_path / "a.mp4")
    encode.write_video(path, [image], SIZE, 24, 18, 1, output=output)
    assert np.abs(_decode16(path)[0].astype(int) - image).max() <= 1          # float32 を通すので ±1/65535


def test_alpha_survives_prores(tmp_path):
    rgba = np.zeros((SIZE[1], SIZE[0], 4), np.uint8)
    rgba[..., 0], rgba[:, :128, 3], rgba[:, 128:, 3] = 200, 255, 128
    output = encode_formats.resolve({"format": "prores-4444"})
    path = output.target(tmp_path / "a.mp4")
    encode.write_video(path, [rgba], SIZE, 24, 18, 1, output=output)
    reader = probe.RawFrames(path, (SIZE[1], SIZE[0], 4), ["-map", "0:v:0"], "null", "rgba")
    try:
        alpha = reader.read()[..., 3]
    finally:
        reader.close()
    assert abs(int(alpha[40, 20]) - 255) <= 1 and abs(int(alpha[40, 220]) - 128) <= 1


def test_exr_is_a_folder_of_linear_frames(tmp_path):
    output = encode_formats.resolve({"format": "exr"})
    path = output.target(tmp_path / "shot.mp4")
    encode.write_video(path, [picture(188)] * 2, SIZE, 24, 18, 2, output=output)
    assert path == tmp_path / "shot" and [p.name for p in sorted(path.iterdir())] == ["000001.exr", "000002.exr"]
    reader = probe.RawFrames(path / "000001.exr", (SIZE[1], SIZE[0], 12), [], "null", "gbrpf32le")
    try:
        value = float(reader.read().reshape(-1).view("<f4")[0])
    finally:
        reader.close()
    assert value == pytest.approx(((188 / 255 + 0.055) / 1.055) ** 2.4, abs=1e-3)
    with pytest.raises(PipelineError, match="exr"):
        encode.write_video(path, [picture(0)], SIZE, 24, 18, 1, {"path": "x.wav", "start": 0, "duration": 1}, output=output)


def test_hdr_signal_levels_match_the_standards():
    white = np.ones((1, 1, 3), np.float32)
    assert encode_colors.convert(white, "pq")[0, 0] == pytest.approx([0.5807] * 3, abs=1e-3)      # 203 cd/m²（BT.2408）
    assert encode_colors.convert(white, "hlg")[0, 0] == pytest.approx([0.75] * 3, abs=5e-3)
    assert encode_colors.pq(10000) == pytest.approx(1.0) and encode_colors.pq(100) == pytest.approx(0.5081, abs=1e-3)
    gray = encode_colors.convert(np.full((1, 1, 3), 0.5, np.float32), "p3")[0, 0]
    assert gray == pytest.approx([0.5] * 3, abs=1e-4)


@pytest.mark.parametrize("color", ["pq", "hlg", "p3"])
def test_wide_colour_is_tagged(tmp_path, color):
    output = encode_formats.resolve({"format": "hevc-10", "color": color})
    path = output.target(tmp_path / "a.mp4")
    encode.write_video(path, [picture()] * 2, SIZE, 24, 18, 2, output=output)
    checks = probe.check_video(path, width=SIZE[0], height=SIZE[1], fps=24, frames=2, audio=False, bt709=False,
                               color=encode_formats.expected(output))
    assert checks["pass"], checks["failures"]


def test_wrong_combinations_and_missing_hardware_stop_with_a_reason(monkeypatch):
    with pytest.raises(PipelineError, match="hevc-10"):
        encode_formats.resolve({"format": "h264", "color": "pq"})
    with pytest.raises(PipelineError, match="ハードウェア"):
        encode_formats.resolve({"format": "prores-hq", "encoder": "amf"})
    with pytest.raises(PipelineError, match="format"):
        encode_formats.resolve({"format": "gif"})
    monkeypatch.setattr(encode_formats, "trial", lambda codec, pix: "no device" if codec.endswith("nvenc") else None)
    with pytest.raises(PipelineError, match="h264_nvenc.*no device"):
        encode_formats.resolve({"encoder": "nvenc"})
    assert encode_formats.resolve({"encoder": "auto"}).codec == "h264_amf"
    monkeypatch.setattr(encode_formats, "trial", lambda codec, pix: "no device" if "_" in codec else None)
    assert encode_formats.resolve({"encoder": "auto"}) is None                 # 使えるものが無ければ従来の H.264
