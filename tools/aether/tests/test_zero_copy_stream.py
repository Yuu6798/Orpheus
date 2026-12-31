"""Tests for zero-copy in-memory frame streaming and transparent CAS memoization in Aether."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from aether import api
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
