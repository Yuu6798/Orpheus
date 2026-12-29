"""End-to-end offline preview, including shots where only motion is available."""

import hashlib
import json

import numpy as np
import pytest

from aether.keyflow import preview
from aether.keyflow.followers import response
from aether.keyflow.projection import marker_frame, stratified
from aether.keyflow.reserve import reserve


def trial_preview(module, ops, width=45, height=33):
    h, w = height, width
    y, x = np.mgrid[:h, :w]
    rgb = np.stack([x * 13 + y * 3, y * 28 - x * 13, y * 7 + x * 5], axis=-1).astype(np.uint8)
    depth = ((30000 + x * 513 + y * 29) * (np.abs(x - w // 2) < w // 3) * (np.abs(y - h // 2) < h // 3)).astype(
        np.uint16
    )
    rgb[depth == 0] = [8, 12, 0]
    z = 4.0 - depth * (3.0 / 65535.0)
    vertices = np.stack((x + 0.5, y + 0.5, z), axis=-1)[::2, ::2].reshape(-1, 3)
    frame = np.array([vertices + i * np.array([0.71, -0.31, -0.014]) for i in range(8)], np.float32)
    head = np.array([[11, 13], [20, 13], [16, 21], [16, 15], [11, 11], [19, 11]], float)
    marks = np.array([head + i * np.array([0.37, -0.13]) for i in range(8)], np.float64)
    part = (vertices[:, 0] < w / 2).astype(np.int32)
    seen = []

    def draw(i):
        seen.append(i)
        return np.roll(rgb, i, axis=1), np.roll(depth, i, axis=1)

    required = [0, 3, 4, 6, 7]
    render = module.preview(required, draw, frame, marks, part, background=[8, 12, 0], near=1.0, far=4.0, ops=ops)
    result = []
    for index, d in enumerate(render):
        assert d.frame == index
        if index in required:
            np.testing.assert_array_equal(d.rgb, np.roll(rgb, index, axis=1))
            np.testing.assert_array_equal(d.z16, np.roll(depth, index, axis=1))
        else:
            assert d.z16 is None and d.unfilled <= d.gaps
        result.append(d.rgb.copy())
        d.rgb[:] = 0
    assert seen == required and len(result) == 8
    return np.stack(result)


def test_preview_uses_only_reserved_drawings_and_keeps_depth_on_keys():
    a = trial_preview(preview, preview.kernels())
    b = trial_preview(preview, preview.kernels(lambda fn: fn))
    np.testing.assert_array_equal(a, b)
    assert np.ptp(a[1]) > 16
    with pytest.raises(ValueError):
        list(preview.preview([1, 2], lambda i: None, [], [], [], background=[0] * 3, near=0.1, far=1.0))


def test_exposures_are_fixed_before_drawing(tmp_path):
    keys = [0, 2, 10]
    points = np.zeros((11, 2, 3))
    points[..., 2] = 2.0
    points[4:, 0, 0] = 16.0
    wrist = points[:, 1:2].copy()
    wrist[:8, 0, 2] += 0.07
    wrist[8:, 0, 2] -= 0.01
    wrist[8:, 0, 0] = 4.0

    def book(**options):
        return reserve(
            tmp_path / "plan.json",
            keys,
            {"cloth": points},
            width=128,
            focal=120.0,
            fps=30,
            last_turn=2,
            overlap=dict(wrist=wrist),
            targets=dict(head=(points[:, 1], 0.2, 0.1)),
            **options,
        )

    target = tmp_path / "plan.json"
    planned, code = book()
    data = target.read_bytes()
    assert code == hashlib.sha256(data).hexdigest()
    assert book(expected=code) == (planned, code)
    assert set(keys) | {3, 4, 5, 6, 8} <= set(planned)
    events = json.loads(data)["rules"]["events"]
    assert {e["reason"] for e in events} >= {"settling", "fast_run", "depth_inversion"}
    assert any(e["f0"] == 8 and e.get("against") == "head" for e in events)
    points[..., 2] += 0.02
    with pytest.raises(ValueError):
        book()
    with pytest.raises(ValueError):
        book(expected=code)
    assert target.read_bytes() == data
    points[..., 2] = 2.0
    target.write_bytes(data[:-1])
    with pytest.raises(ValueError):
        book(expected=code)
    assert target.read_bytes() == data[:-1]


def test_exposure_replay_is_independent_of_mapping_order(tmp_path):
    fast = np.zeros((11, 1, 3))
    fast[..., 2] = 2.0
    fast[4:, 0, 0] = 16.0
    wrist = np.zeros_like(fast)
    wrist[:8, 0, 2] = 2.07
    wrist[8:, 0, 2] = 1.99
    wrist[8:, 0, 0] = 4.0
    center = np.zeros((11, 3))
    center[:, 2] = 2.0

    def record(file, order, expected=None):
        return reserve(
            file,
            [0, 2, 10],
            {name: fast for name in order},
            width=128,
            focal=120.0,
            fps=30,
            last_turn=2,
            overlap={name + "_wrist": wrist for name in order},
            targets={name + "_face": (center, 0.2, 0.1) for name in order},
            expected=expected,
        )

    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    first = record(left, ["a", "b"])
    assert record(right, ["b", "a"]) == first
    assert left.read_bytes() == right.read_bytes()
    assert record(left, ["b", "a"], first[1]) == first
    events = json.loads(left.read_bytes())["rules"]["events"]
    assert sum(e["reason"] == "depth_inversion" for e in events) == 4
    assert [e["f0"] for e in events] == sorted(e["f0"] for e in events)


def test_world_offsets_before_projection_and_stratification():
    vertices = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    part = np.array([1, 1, 2])
    np.testing.assert_array_equal(stratified(vertices, part), [0, 2])
    joints = np.zeros((3, 1), int)
    weights = np.ones((3, 1), int)
    args = (vertices, joints, weights, 1, np.eye(4)[None], (np.zeros(3), np.eye(3), 80.0, [20, 24]))
    uv = marker_frame(*args, [2], [[0.1, 0.1, -1.0]])
    np.testing.assert_array_equal(uv, [[20, 24, 1], [20, 24, 1], [24, 20, 2]])
    with pytest.raises(ValueError):
        marker_frame(*args, [2], [[0.0, 0.0, 1.0]])
    with pytest.raises(ValueError):
        marker_frame(*args, [2, 2], np.zeros((2, 3)))


def test_followers_hit_keys_and_stop_at_the_shot_boundary():
    view = np.zeros((11, 3, 3))
    keys = [0, 3, 7, 10]
    view[3:, 0, 0] = 2.0
    view[7:, 0, 0] = -1.0
    control = np.arange(3)[:, None]
    args = control, np.ones_like(control), 1
    lag, mix = response(view, keys, 30, [0], [(0, [1, 2])], *args)
    assert not lag[keys].any() and np.any(lag)
    assert mix[0, 0] == 0 and 0 < mix[1, 0] < mix[2, 0]
    with pytest.raises(ValueError):
        response(view, keys, 30, [0], [(0, [1]), (0, [1, 2])], *args)
