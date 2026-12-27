"""Sparse inspection layers must match production renders and survive a move to another directory."""

import shutil
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from aether import cli, contract
from aether.preview import _bounds, _diagnose, _indices, _scaled
from aether.raster import cameras


def test_all_layers_match_production_and_report_coverage(character, tmp_path):
    preview, render, stage = [tmp_path / k for k in ("preview", "render", "stage")]
    cfg = contract.read(character)
    cfg.update(
        lens=dict(shutter_angle_deg=180, aperture_f=2.8),
        look=dict(ink_strength=0.55, highlight_rolloff=0.75),
        fields=[
            dict(
                kind="bokeh_motes",
                count=7,
                radius_m=0.012,
                height_m=0.016,
                sigma_m=0.001,
                keepout_radius_m=0.003,
                face_guard=dict(part="strand", radius_m=0.007),
            )
        ],
    )
    contract.write(character, cfg)
    for operation in (preview, render, stage):
        assert cli.main([operation.name, str(character), str(operation)]) == 0
    doc = contract.read(preview / "preview.json")
    assert doc["schema_version"] == "aether-preview/0.1" and doc["accepted"] is False
    assert doc["sampled_frames"] == [1, 2]
    assert doc["layers"] == ["scene", "materials", "film"]
    for record in doc["samples"]:
        name = f"{record['T']:04d}.png"
        for k, other, folder in (
            ("scene", stage, "room"),
            ("scene_depth", stage, "room_depth"),
            ("film", render, "frames_beauty"),
            ("film_depth", render, "frames_depth"),
        ):
            assert (preview / k / name).read_bytes() == (other / folder / name).read_bytes()
        for k in ("scene_depth", "film_depth"):
            with Image.open(preview / k / name) as im:
                assert np.asarray(im).dtype == np.uint16
        with Image.open(preview / "materials" / name) as im:
            assert im.mode == "RGBA" and record["character_bbox_norm"] == _bounds(np.asarray(im))
        stats = record["culling"]
        assert stats["total"] == sum(
            stats[k] for k in ("near_clipped", "frustum_culled", "visible", "behind_or_transparent")
        )
    with Image.open(preview / doc["sheet"]) as im:
        assert im.mode == "RGB" and im.width > 3 * 24 and im.height > 2 * 24


def test_ordered_overlays_sealed_relocatable_replay_and_freeze(character, tmp_path):
    data = contract.read(character)
    data.update(look=dict(ink_threshold=0.19), fields=[dict(kind="aura_shell")])
    contract.write(character, data)
    original = character.read_bytes()
    edits = [tmp_path / "a/look.json", tmp_path / "b/look.json"]
    for edit in edits:
        edit.parent.mkdir()
    contract.write(edits[0], dict(lens=dict(shutter_angle_deg=270), look=dict(ink_strength=0.2)))
    contract.write(edits[1], dict(look=dict(ink_strength=0.65), fields=[]))
    ref = tmp_path / "prev"
    args = ["preview", str(character), str(ref), "--scale", "0.5", "--layers", "film", "--t", "2", "1"]
    for path in edits:
        args.extend(["--overlay", str(path)])
    assert cli.main(args) == 0
    assert character.read_bytes() == original
    doc = contract.read(ref / "preview.json")
    assert doc["sampled_frames"] == [2, 1] and doc["resolution"] == [12, 12]
    assert doc["overlays"] == ["look.json", "look.json"]
    assert doc["look"] == dict(ink_strength=0.65, ink_threshold=0.19)
    assert doc["lens"]["shutter_angle_deg"] == 270
    assert all("character_bbox_norm" not in rec for rec in doc["samples"])
    assert not (ref / "scene").exists() and not (ref / "materials").exists()
    with Image.open(ref / "film/0001.png") as im:
        assert im.size == (12, 12)
    manifest = contract.read(ref / "manifest.json")
    for i, edit in enumerate(edits, 1):
        assert manifest["inputs"][f"aether-overlays/{i:04d}/look.json"] == contract.digest(edit)
        edit.unlink()
    moved = tmp_path / "other" / "moved"
    shutil.move(ref, moved)
    assert cli.main(["verify", str(moved), "--spec", str(character)]) == 0
    assert cli.main(["replay", str(character), str(moved), str(tmp_path / "replayed")]) == 0
    assert contract.hashes(moved) == contract.hashes(tmp_path / "replayed")
    frozen = tmp_path / "frozen"
    assert cli.main(["freeze", str(moved / "source/spec.json"), str(moved), str(frozen)]) == 0
    assert cli.main(["verify", str(frozen)]) == 0
    contract.write(moved / "source/aether-overlays/0001/look.json", {})
    assert cli.main(["verify", str(moved)]) == 2


def test_preview_resolves_actual_T_not_list_position(character, tmp_path):
    path = tmp_path / "cameras.json"
    record = contract.read(path)
    record["frames"] = record["frames"][1:]
    contract.write(path, record)
    dest = tmp_path / "single"
    assert cli.main(["preview", str(character), str(dest), "--t", "2"]) == 0
    assert (dest / "film/0002.png").is_file()
    assert cli.main(["preview", str(character), str(tmp_path / "missing"), "--t", "1"]) == 2


def test_preview_uses_neighbours_of_selected_frame_and_ordered_layers(character, tmp_path):
    cfg = contract.read(character)
    cfg.update(lens={"shutter_angle_deg": 360})
    contract.write(character, cfg)
    full = tmp_path / "full"
    single = tmp_path / "one"
    assert cli.main(["render", str(character), str(full)]) == 0
    assert cli.main(["preview", str(character), str(single), "--layers", "film", "scene", "--t", "2"]) == 0
    assert (full / "frames_beauty/0002.png").read_bytes() == (single / "film/0002.png").read_bytes()
    assert not (single / "film/0001.png").exists()
    assert contract.read(single / "preview.json")["layers"] == ["film", "scene"]


@pytest.mark.parametrize(
    ("layer", "omitted", "path"), [("scene", "take", "take/model.npz"), ("materials", "stage", "bg.npz")]
)
def test_single_layer_does_not_require_other_sources(character, tmp_path, layer, omitted, path):
    spec = contract.read(character)
    del spec[omitted]
    contract.write(character, spec)
    (tmp_path / path).unlink()
    out = tmp_path / "single"
    assert cli.main(["preview", str(character), str(out), "--layers", layer, "--frames", "1"]) == 0
    assert (out / layer / "0001.png").exists() and not (out / "film").exists()
    assert path not in contract.read(out / "manifest.json")["inputs"]
    assert cli.main(["replay", str(character), str(out), str(tmp_path / "replayed")]) == 0


@pytest.mark.parametrize(
    "args",
    [
        ["--frames", "0"],
        ["--frames", "-1"],
        ["--t", "2", "2"],
        ["--t", "-1"],
        ["--t", "3"],
        ["--scale", "nan"],
        ["--scale", "2"],
        ["--scale", "0"],
        ["--layers", "scene", "scene"],
    ],
)
def test_invalid_preview_never_publishes(character, tmp_path, args):
    assert cli.main(["preview", str(character), str(tmp_path / "bad"), *args]) == 2
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "patch",
    [
        [],
        None,
        {"accepted": True},
        {"stage": "../outside.ply"},
        {"stage": {"file": None}},
        {"stage": {"frames": [{"T": 1, "file": []}]}},
        {"fields": "wrong"},
        {"unknown": True},
        {"cameras": "aether-overlays/0001/edit.json"},
        {"look": {"ink_strength": 3}},
    ],
)
def test_overlay_cannot_bypass_contract(character, tmp_path, patch):
    path = tmp_path / "edit.json"
    contract.write(path, patch)
    assert cli.main(["preview", str(character), str(tmp_path / "bad"), "--overlay", str(path)]) == 2
    assert not (tmp_path / "bad").exists()


def test_diagnostics_are_observations_and_do_not_judge_quality(character):
    camera = cameras(character.parent / "cameras.json")[0]
    record = {"warnings": []}
    depth = np.full((8, 8), 65535, dtype=np.uint16)
    clipped = np.full((8, 8, 4), 255, np.uint8)
    _diagnose(record, camera, clipped[:, :, :3], depth, "film")
    _diagnose(record, camera, clipped, depth, "materials")
    assert record["depth_near_saturation_pct"] == record["highlight_clip_pct"] == 100
    assert record["character_bbox_norm"] == [0, 0, 1, 1] and len(record["warnings"]) == 4
    assert _bounds(clipped * 0) is None
    assert not {"score", "accepted", "pass"} & record.keys()


def test_sparse_indices_and_noncentral_projection(character):
    a = cameras(character.parent / "cameras.json")[0]
    shots = [replace(a, T=8 * n + 3) for n in range(10)]
    assert _indices(shots, dict(frames=4, select_t=None)) == [0, 3, 6, 9]
    reduced = _scaled(replace(a, principal=np.array([5.0, 8.5])), 0.5)
    np.testing.assert_allclose(reduced.principal, [2.5, 4.25])
    assert reduced.size == (12, 12) and reduced.focal == a.focal / 2
