"""Fast display paths preserve rounding, transitions and ownership of source pixels."""
from types import SimpleNamespace

import numpy as np
import pytest

from mv_pipeline.fx import color
from mv_pipeline.fx import look as fxlook
from mv_pipeline.fx import sequence_render as render


def _srgb_reference(linear):
    idx = (np.clip(linear, 0.0, 1.0) * np.float32(16384) + np.float32(0.5)).astype(np.int32)
    return color._ENCODE_LUT[idx]


@pytest.mark.parametrize("shape", [(3,), (6, 1, 3), (129, 223, 3), (3, 19_001, 3), (72, 471, 4)])
def test_encode_rgb_is_exact_for_strided_input_and_partial_bands(shape):
    image = np.random.default_rng(34).uniform(-0.25, 1.5, shape).astype(np.float32)[::-1]
    image.setflags(write=False)
    assert np.array_equal(color.to_srgb8(image), _srgb_reference(image))


def test_all_lut_midpoints_and_neighbors():
    middle = (np.arange(16_384, dtype=np.float32) + 0.5) / np.float32(16_384)
    values = np.stack((np.nextafter(middle, np.float32(0)), middle,
                       np.nextafter(middle, np.float32(1))), axis=-1)
    image = np.tile(values.reshape(128, 128, 3), (3, 1, 1))
    original = image.copy()
    assert np.array_equal(color.to_srgb8(image), _srgb_reference(image))
    assert np.array_equal(image, original)


def _context(rgb, look, transition):
    ctx = render.Context.__new__(render.Context)
    ctx.data = {"shots": [{"start": 0.0, "offset_s": 0.0, "transition_in": transition}]}
    ctx.hooks = None
    ctx.image = lambda *args: rgb
    ctx.look = look
    return ctx


@pytest.mark.parametrize("mode", ["plain", "empty", "vignette", "grain", "dim", "flash", "hook"])
def test_single_image_matches_full_float_pipeline(mode):
    # Exercise every integer code, 0 and 1 gain, intermediate gains, and a non-contiguous plate.
    rgb = np.arange(256 * 97 * 3, dtype=np.uint32).astype(np.uint8).reshape(97, 256, 3)[:, ::-1]
    rgb.setflags(write=False)
    gain = np.linspace(0, 1, 97, dtype=np.float32)[:, None, None].repeat(256, axis=1)
    grain = [np.full_like(gain, -2.6)] if mode == "grain" else None
    look = None if mode == "plain" else fxlook.Look(None, None if mode == "empty" else gain, grain, 24, 0)
    transition = {"type": "cut"}
    if mode == "dim":
        transition = {"type": "black", "duration_s": 1}
    if mode == "flash":
        transition = {"type": "flash", "window_s": 1, "rate": 1.5, "strength": .5, "color": [2, 61, 254]}
    ctx = _context(rgb, look, transition)
    if mode == "hook":
        ctx.hooks = SimpleNamespace(has=lambda name: name == "final", final=lambda x, t, ctx: x + 6.25)
    t = .2
    _layers, dim, flash = render.plan_frame(ctx.data, t)
    image = render.blend([(rgb, 1.0)], dim, flash)
    expected = render.finish(image + 6.25 if mode == "hook" else image, look, t)
    result = ctx.frame(t)
    assert result.dtype == np.uint8 and result.flags.writeable and not np.shares_memory(rgb, result)
    assert np.array_equal(result, expected)
