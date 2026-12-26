"""Optional near-white Z16 occlusion, including the unchanged pre-extension path."""

import hashlib
import json

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")

from mv_pipeline.dance import passes
from mv_pipeline.io import PipelineError


def _legacy_case(root):
    root.mkdir(parents=True, exist_ok=True)
    yy, xx = np.indices((12, 16))
    images = {
        "char": np.stack((20 + xx * 11, 255 - yy * 13, xx + yy, (xx * 19 + yy * 17) % 256), axis=-1),
        "room": np.stack((125 + xx, 83 + yy, 240 - xx * 5), axis=-1),
        "shade": np.repeat((xx * 17)[..., None], 3, axis=-1),
    }
    entries = {}
    for name, pixels in images.items():
        path = root / (name + ".png")
        Image.fromarray(pixels.astype("uint8")).save(path)
        entries[name] = {
            "frames": [
                {"T": t, "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for t in [1, 2, 3]
            ]
        }
    manifest = {
        "schema_version": "model3d-passes/0.1",
        "directory": str(root.resolve()),
        "resolution": [16, 12],
        "fps": 30,
        "passes": entries,
    }
    spec = {
        "schema_version": "dance-passes/0.1",
        "passes": "passes.json",
        "figure": {"light": [1.1, 1, 0.8], "shadow": [0.7, 0.8, 1.05]},
        "rim": {"rgb": [251, 117, 59], "strength": 0.3, "kernel": 235, "gradient": None, "blur": 0},
        "room": {"level": 0.85},
        "level": [[0, 1], [0.1, 0.75]],
        "output": {"frames": True},
    }
    (root / "passes.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    data = passes.load_spec(root / "spec.json").data
    plan = passes.load_passes(root / "passes.json")
    return data, plan


def test_legacy_rim_tint_pixels_are_bit_exact(tmp_path):
    # Recorded at 72377eca before enabling depth. Include both the intermediate float and final display bytes.
    data, plan = _legacy_case(tmp_path)
    assert data.get("depth_occlusion") is None
    assert (
        hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        == "1686ef556a1a7418519a8aee1f4f22df62640b3c80b3902ccf0845e0d3550d1e"
    )
    for fn, expected in (
        (passes.layers, "174b2b114affab5f8330c7ec1d131edf8fe0f2c217604d4f4d030bb15f7da5a9"),
        (passes.compose, "450c536f275e39dcfcbfca43f0419ba1630f1016cae2b0dca3534d87f3fa7aad"),
    ):
        frames = b"".join(fn(data, plan, t).tobytes() for t in plan.frames)
        assert hashlib.sha256(frames).hexdigest() == expected
        plan.files["room_depth"] = plan.files["char_depth"] = {1: tmp_path / "not-even-a-file"}
        assert b"".join(fn(data, plan, t).tobytes() for t in plan.frames) == frames


def _spec(tmp_path, value):
    raw = {"schema_version": "dance-passes/0.1", "passes": "passes.json", "depth_occlusion": value}
    return passes.parse_spec(raw, tmp_path).data


def _plan(root):
    layers = {}
    for kind, array in {
        "char": np.full((2, 5, 4), [255, 0, 0, 128], np.uint8),
        "room": np.full((2, 5, 3), [0, 0, 255], np.uint8),
        "char_depth": np.tile(np.arange(32766, 32771, dtype=np.uint16), (2, 1)),
        "room_depth": np.full((2, 5), 32768, np.uint16),
    }.items():
        path = root / f"深度-{kind}.png"
        Image.fromarray(array).save(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        times = [1] if kind == "room_depth" else [1, 2]
        frames = [{"T": t, "file": path.name, "sha256": digest} for t in times]
        layers[kind] = {"frames": frames, "outside": [2] if kind == "room_depth" else []}
    manifest = {
        "schema_version": "model3d-passes/0.1",
        "directory": str(root),
        "fps": 30,
        "resolution": [5, 2],
        "passes": layers,
    }
    path = root / "passes.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return passes.load_passes(path)


def test_one_code_step_ties_and_straight_color(tmp_path):
    plan = _plan(tmp_path)
    near, far = 2, 8
    data = _spec(tmp_path, {"depth_range_m": [near, far], "feather_m": 2 * (far - near) / 65535})
    frame = passes.layers(data, plan, 1)
    expected = np.array([0, 0.15625, 0.5, 0.84375, 1]) * (128 / 255)
    assert frame.dtype == np.float32
    np.testing.assert_allclose(frame[0, :, 0], expected, atol=1e-7)
    np.testing.assert_allclose(frame[0, :, 2], 1 - expected, atol=1e-7)
    assert passes.compose(data, plan, 1)[0, :, 0].tolist() == [0, 20, 64, 108, 128]


def test_default_width_and_missing_frames_skip_both_decoders(tmp_path):
    plan = _plan(tmp_path)
    data = _spec(tmp_path, {"depth_range_m": [0.1, 10]})
    assert data["depth_occlusion"]["feather_m"] == 0.015
    base = _spec(tmp_path, None)
    wanted = passes.layers(base, plan, 1)
    plan.files["char_depth"][2] = tmp_path / "missing"
    assert np.array_equal(passes.layers(data, plan, 2), wanted)
    del plan.files["char_depth"]
    plan.files["room_depth"][1] = tmp_path / "unreadable"
    assert np.array_equal(passes.layers(data, plan, 1), wanted)


@pytest.mark.parametrize(
    "array",
    [
        np.zeros((2, 5), np.uint8),
        np.zeros((2, 5, 3), np.uint8),
        np.zeros((1, 5), np.uint16),
        None,
    ],
)
def test_only_grayscale_16_bit_matching_png_allowed(tmp_path, array):
    plan = _plan(tmp_path)
    data = _spec(tmp_path, {"depth_range_m": [0.5, 15]})
    path = plan.files["room_depth"][1]
    if array is None:
        path.write_bytes(b"broken")
    else:
        Image.fromarray(array).save(path)
    with pytest.raises(PipelineError, match="room_depth"):
        passes.layers(data, plan, 1)


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"depth_range_m": [1]},
        {"depth_range_m": [2, 2]},
        {"depth_range_m": [0, -1]},
        {"depth_range_m": [2, 1]},
        {"depth_range_m": [False, 1]},
        {"depth_range_m": [0, float("inf")]},
        {"depth_range_m": [0, 1], "feather_m": 0},
        {"depth_range_m": [0, 1], "feather_m": float("nan")},
        {"depth_range_m": [0, 1], "feather": 0.1},
    ],
)
def test_reject_invalid_depth_config(tmp_path, value):
    with pytest.raises(PipelineError):
        _spec(tmp_path, value)
