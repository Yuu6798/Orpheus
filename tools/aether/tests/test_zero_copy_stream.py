"""Tests for zero-copy in-memory frame streaming and transparent CAS memoization in Aether."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aether import api, render, workers
from aether.demo import _inputs


def test_stream_render_frames_matches_disk_pngs_bit_for_bit_and_memoizes_via_cas(tmp_path: Path):
    scene_dir = tmp_path / "scene"
    scene_dir.mkdir()
    _inputs(scene_dir)

    spec_path = scene_dir / "spec.json"
    # Keep 4 frames and omit ribbon_trail history coupling so single-frame camera edits only touch that frame
    spec_doc = json.loads(spec_path.read_text(encoding="utf-8"))
    spec_doc["fields"] = [f for f in spec_doc.get("fields", []) if f.get("kind") != "ribbon_trail"]
    spec_path.write_text(json.dumps(spec_doc), encoding="utf-8")

    cam_path = scene_dir / "cameras.json"
    cam_doc = json.loads(cam_path.read_text(encoding="utf-8"))
    cam_doc["frames"] = cam_doc["frames"][:4]
    cam_doc["resolution"] = [192, 144]
    for row in cam_doc["frames"]:
        row["focal_px"] = 228
        row["principal_px"] = [96, 72]
    cam_path.write_text(json.dumps(cam_doc), encoding="utf-8")

    api.execute("bake", spec=spec_path, target=scene_dir / "bake")

    disk_out = tmp_path / "disk_render"
    api.run_render(api.RenderRequest(spec=spec_path, target=disk_out))

    cas_dir = tmp_path / "cas_store"
    packets_pass1 = list(api.stream_render_frames(spec_path, cas_dir=cas_dir))
    assert len(packets_pass1) == 4
    assert all(not pkt.reused for pkt in packets_pass1)

    # Every streamed frame must match the PNG written by `aether render` with 0 pixel difference
    for pkt in packets_pass1:
        png_path = disk_out / "frames_beauty" / f"{pkt.T:04d}.png"
        with Image.open(png_path) as im:
            disk_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        assert np.array_equal(pkt.rgb, disk_rgb)

    # Modify only the last camera frame (25%) and re-stream WITHOUT passing --reuse:
    # the first 3 frames (75%) must hit transparent CAS automatically with bit-identical pixels
    cam_doc["frames"][-1]["matrix"][0][3] += 0.15
    cam_path.write_text(json.dumps(cam_doc), encoding="utf-8")

    packets_pass2 = list(api.stream_render_frames(spec_path, cas_dir=cas_dir))
    assert [pkt.reused for pkt in packets_pass2] == [True, True, True, False]
    for p1, p2 in zip(packets_pass1[:-1], packets_pass2[:-1], strict=True):
        assert np.array_equal(p1.rgb, p2.rgb)


def test_stream_hands_off_the_actual_buffers_and_restores_environment_before_yield(
    character, tmp_path, monkeypatch
):
    monkeypatch.delenv(api.CAS_ENV, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    before = {k: os.environ.get(k) for k in workers.VARIABLES}
    files = set(tmp_path.rglob("*"))
    original = render._Session.pixels
    outputs = []

    def capture(*args):
        assert os.environ["OMP_NUM_THREADS"] == "1"
        packet = original(*args)
        outputs.append(packet)
        return packet

    monkeypatch.setattr(render._Session, "pixels", capture)
    stream = api.stream_render_frames(character, include_depth=True)
    first = next(stream)
    assert {k: os.environ.get(k) for k in workers.VARIABLES} == before
    assert len(outputs) == 1 and first.rgb is outputs[0][0] and first.depth is outputs[0][1]
    assert first.rgb.dtype == np.uint8 and first.depth is not None and first.depth.dtype == np.uint16
    assert first.rgb.flags.c_contiguous and first.depth.flags.c_contiguous
    assert first.T == 1 and first.fps == 24 and first.size == (24, 24)
    stream.close()
    assert set(tmp_path.rglob("*")) == files


def test_stream_reuses_verified_render_and_depth_without_redrawing(character, tmp_path, monkeypatch):
    old, cache = tmp_path / "prior", tmp_path / "cache"
    api.run_render(api.RenderRequest(character, old))
    files = set(tmp_path.rglob("*.png"))
    monkeypatch.setenv(api.CAS_ENV, str(cache))
    monkeypatch.setattr(render._Session, "pixels", lambda *_: pytest.fail("unexpected rasterization"))
    previous = list(api.stream_render_frames(character, previous=old, include_depth=True))
    warm = list(api.stream_render_frames(character, include_depth=True))
    assert len(previous) == len(warm) == 2
    assert set(tmp_path.rglob("*.png")) == files
    samples = json.loads((old / "render.json").read_text("utf-8"))["samples"]
    for a, b, row in zip(previous, warm, samples, strict=True):
        assert a.reused and b.reused and a.input_sha256 == b.input_sha256 == row["input_sha256"]
        assert a.depth is not None and b.depth is not None
        with Image.open(old / row["file"]) as image, Image.open(old / row["depth"]) as z:
            assert np.array_equal(a.rgb, np.asarray(image)) and np.array_equal(a.depth, np.asarray(z))
        assert np.array_equal(a.rgb, b.rgb) and np.array_equal(a.depth, b.depth)
    with pytest.raises(ValueError, match="outside reference"):
        list(api.stream_render_frames(character, previous=old, cas_dir=old / "cache"))
    (old / samples[0]["file"]).write_bytes(b"broken")
    with pytest.raises(ValueError):
        list(api.stream_render_frames(character, previous=old))


def test_stream_repairs_same_size_corruption_and_caps_each_cache(character, tmp_path, monkeypatch):
    cache, ignored = tmp_path / "stored", tmp_path / "ignored"
    monkeypatch.setenv(api.CAS_ENV, str(ignored))
    cold = list(api.stream_render_frames(character, cas_dir=cache, include_depth=True))
    assert not ignored.exists() and not any(packet.reused for packet in cold)
    path = next(cache.rglob(cold[0].input_sha256 + ".rgb"))
    damaged = bytearray(path.read_bytes())
    damaged[-1] ^= 255
    path.write_bytes(damaged)
    repaired = list(api.stream_render_frames(character, cas_dir=cache, include_depth=True))
    assert [p.reused for p in repaired] == [False, True]
    assert np.array_equal(repaired[0].rgb, cold[0].rgb)
    assert all(p.reused for p in api.stream_render_frames(character, cas_dir=cache, include_depth=True))

    one = tmp_path / "one"
    list(api.stream_render_frames(character, include_depth=True, cas_dir=one, cas_max_entries=1))
    assert len(list(one.rglob("*.rgb"))) == len(list(one.rglob("*.z16"))) == 1
    unavailable = tmp_path / "file"
    unavailable.write_bytes(b"unrelated")
    plain = list(api.stream_render_frames(character, cas_dir=unavailable))
    assert not any(p.reused for p in plain)
    assert all(p.depth is None for p in plain)
    assert unavailable.read_bytes() == b"unrelated"


def test_stream_and_render_both_reject_camera_gaps(character, tmp_path):
    # A gapped camera sequence must not silently shorten a clip in the streaming path.
    poses = tmp_path / "take/poses.npz"
    with np.load(poses) as data:
        mats = np.repeat(data["matrices"][:1], 3, axis=0)
    np.savez(poses, matrices=mats, fps=[24, 1])
    path = tmp_path / "cameras.json"
    camera = json.loads(path.read_text("utf-8"))
    camera["frames"][-1]["T"] = 3
    path.write_text(json.dumps(camera), "utf-8")
    with pytest.raises(ValueError, match="contiguous camera"):
        list(api.stream_render_frames(character))
    with pytest.raises(ValueError, match="contiguous camera"):
        api.run_render(api.RenderRequest(character, tmp_path / "disk"))
