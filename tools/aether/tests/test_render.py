"""Check the shared 3D scene, the portable handoffs, and the embedded lossless preview."""

import json
import shutil
from base64 import b64decode
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from aether import cli, contract, demo
from aether.fields import field, halton
from aether.raster import cameras

KINDS = ("aura_shell", "ribbon_trail", "mist_volume", "bokeh_motes", "falling_petals")


@pytest.mark.parametrize("kind", KINDS)
def test_fields_are_animated_reproducible_and_translated_in_metres(character, kind):
    shots = cameras(character.parent / "cameras.json")
    options = dict(kind=kind, count=13, opacity=0.55, color=[1.0, 0.0, 0.4])
    g = field(options, shots[0], shots)
    assert g.mu.shape == (13, 3)
    assert np.all(np.linalg.eigvalsh(g.cov) > 0)
    assert np.all((0 <= g.opacity) & (g.opacity <= 0.55))
    assert np.all(g.rgb == [1.0, 0.0, 0.4])
    assert not np.array_equal(field(options, shots[1], shots).mu, g.mu)
    again = field(options, shots[0], shots)
    for attr in ("mu", "rgb", "opacity", "cov"):
        np.testing.assert_array_equal(getattr(g, attr), getattr(again, attr))
    shifted = field(dict(options, offset_m=[1, 2, 3]), shots[0], shots)
    np.testing.assert_allclose(shifted.mu, g.mu + [1, 2, 3])
    assert field(dict(options, count=1), shots[0], shots).mu.shape == (1, 3)


@pytest.mark.parametrize("kind", KINDS)
def test_hdr_fields_preserve_color_without_changing_opacity_or_geometry(character, kind):
    shots = cameras(character.parent / "cameras.json")
    settings = dict(kind=kind, count=7)
    normal = field(settings, shots[0], shots)
    bright = field(dict(settings, color=[12.5, 4, 0.25]), shots[0], shots)
    np.testing.assert_array_equal(bright.rgb, np.tile([12.5, 4, 0.25], (7, 1)))
    for key in ("mu", "cov", "opacity"):
        np.testing.assert_array_equal(getattr(bright, key), getattr(normal, key))


def test_halton_sequence_and_moving_ribbon_origin(character):
    np.testing.assert_array_equal(halton(5, 2), [0.5, 0.25, 0.75, 0.125, 0.625])
    np.testing.assert_allclose(halton(5, 3), [1 / 3, 2 / 3, 1 / 9, 4 / 9, 7 / 9])
    a, b = cameras(character.parent / "cameras.json")
    b = replace(b, dancer=a.dancer + [1, 0, 0])
    config = dict(kind="ribbon_trail", count=2, speed=0, radius_m=0.5, trail_s=b.seconds)
    ribbon = field(config, b, [a, b])
    # At quarter/three-quarter age the source was at 75%/25% of its journey.
    np.testing.assert_allclose(ribbon.mu - a.dancer, [[1.25, 0, 0], [0.75, 0, 0]], atol=1e-14)
    assert ribbon.opacity[1] < ribbon.opacity[0]


@pytest.mark.parametrize(
    "config",
    [
        {"kind": "unknown"},
        {"kind": "aura_shell", "count": True},
        {"kind": "mist_volume", "trail_s": 1.0},
        {"kind": "bokeh_motes", "speed": float("inf")},
        {"kind": "ribbon_trail", "radius_m": -1},
        {"kind": "mist_volume", "color": [0, 0, -0.01]},
        {"kind": "bokeh_motes", "color": [0, 0, float("inf")]},
        {"kind": "ribbon_trail", "color": [float("nan"), 1, 2]},
        {"kind": "bokeh_motes", "opacity": 1.01},
        {"kind": "ribbon_trail", "trail_s": 0},
    ],
)
def test_invalid_field_options(character, config):
    shots = cameras(character.parent / "cameras.json")
    with pytest.raises(ValueError):
        field(config, shots[0], shots)


def test_one_depth_order_for_stage_and_character(character, tmp_path):
    # The blue disk moves from in front of the character to behind it. Both cover the centre pixel.
    np.savez(
        tmp_path / "bg.npz",
        positions=[[[0.01, 0.01, 0.05]], [[0.01, 0.01, -0.05]]],
        scales=[[0.08, 0.08, 0.01]],
        opacity=[1.0],
        colors=[[0, 0, 1]],
    )
    path = tmp_path / "cameras.json"
    shot = contract.read(path)
    for row in shot["frames"]:
        row["principal_px"] = [12.5, 12.5]
    contract.write(path, shot)
    target = tmp_path / "one"
    assert cli.main(["render", str(character), str(target)]) == 0
    assert contract.read(target / "render.json")["morph_source"] == "zero"
    with (
        Image.open(target / "frames_beauty/0001.png") as front,
        Image.open(target / "frames_beauty/0002.png") as behind,
    ):
        assert front.getpixel((12, 12)) == (0, 0, 255)
        red, _, blue = np.asarray(behind)[12, 12]
        assert red > blue
    with (
        Image.open(target / "frames_depth/0001.png") as front_z,
        Image.open(target / "frames_depth/0002.png") as behind_z,
    ):
        assert front_z.mode == behind_z.mode == "I;16"
        nearest, farthest = (int(np.asarray(image)[12, 12]) for image in (front_z, behind_z))
        assert nearest == round(0.75 * 65535)
        assert nearest > farthest > round(0.25 * 65535)


def test_inline_bake_and_file_handoff_match_even_after_relocation(character, tmp_path):
    spec = contract.read(character)
    spec["fields"] = [dict(kind=kind, count=4, radius_m=0.012, height_m=0.01, sigma_m=0.002) for kind in KINDS]
    spec["lens"] = dict(aperture_f=2.8)
    contract.write(character, spec)
    np.savez(tmp_path / "take/acting.npz", move_names=["lift", "corner"], morph_track=[[0, 0], [0.5, 0]])
    direct, baked, ref = (tmp_path / name for name in ("direct", "bake", "render"))
    assert cli.main(["render", str(character), str(direct)]) == 0
    assert cli.main(["bake", str(character), str(baked)]) == 0
    contract.write(character, dict(spec, splats_static="bake/splats_static.npz"))
    # A pre-baked render only needs poses, optional acting and the static NPZ from the character.
    for name in ("model.npz", "materials.json", "strand.png"):
        (tmp_path / "take" / name).unlink()
    assert cli.main(["render", str(character), str(ref)]) == 0
    assert contract.verify(ref, character)["technical_pass"]
    data = contract.read(ref / "render.json")
    assert data["fields"] == list(KINDS) and data["morph_source"] == "acting.npz"
    assert all(row["count"] == 22 + 4 * len(KINDS) + 1 for row in data["samples"])
    for name in ("frames.json", "finish.json", "render.json", "aether_viewer.html"):
        assert (direct / name).read_bytes() == (ref / name).read_bytes()
    for layer in ("frames_beauty", "frames_depth"):
        assert contract.hashes(direct / layer) == contract.hashes(ref / layer)
    for name in ("manifest.json", "frames.json", "render.json"):
        assert contract.read(ref / name)["accepted"] is False
    assert contract.read(ref / "finish.json") == dict(schema_version="dance-finish/0.1", frames="frames.json")
    frames = contract.read(ref / "frames.json")
    assert frames["schema_version"] == "model3d-frames/0.1" and frames["directory"] == "."
    html = (ref / "aether_viewer.html").read_text("utf-8")
    assert "__AETHER_FRAMES__" not in html and "https://" not in html and "http://" not in html
    payload = json.loads(html.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    assert payload["accepted"] is False and payload["fps"] == 24 and payload["size"] == [24, 24]
    assert payload["depth_range_m"] == [0, 0.2] and payload["tau_occ"] == 0.5
    assert [entry["T"] for entry in payload["frames"]] == [1, 2]
    for row, sample, entry in zip(frames["frames"], data["samples"], payload["frames"], strict=True):
        assert contract.digest(ref / row["file"]) == row["sha256"]
        assert (ref / row["file"]).stat().st_size == row["bytes"] and row["f"] == row["T"]
        for kind, key in (("beauty", "file"), ("depth", "depth")):
            prefix, body = entry[kind].split(",")
            assert prefix == "data:image/png;base64"
            assert b64decode(body, validate=True) == (ref / sample[key]).read_bytes()
    moved = ref.rename(tmp_path / "別の場所")
    again = tmp_path / "again"
    assert cli.main(["replay", str(moved / "source/spec.json"), str(moved), str(again)]) == 0
    assert contract.hashes(again) == contract.hashes(moved)


@pytest.mark.parametrize("issue", ["rate", "gap", "outside", "weight", "version", "thickness", "bone"])
def test_inconsistent_render_inputs_fail_before_publish(character, tmp_path, issue):
    assert cli.main(["bake", str(character), str(tmp_path / "bake")]) == 0
    static = "bake/splats_static.npz"
    contract.write(character, dict(contract.read(character), splats_static=static))
    path = tmp_path / "cameras.json"
    shots = contract.read(path)
    data = contract.load_npz(tmp_path / static)
    if issue == "rate":
        shots["fps"] = 60
    elif issue == "gap":
        shots["frames"][1]["T"] = 3
    elif issue == "outside":
        shots["frames"] = [dict(shots["frames"][0], T=3)]
    elif issue == "weight":
        data["weights"][0, 0] = 3000
    elif issue == "version":
        data["schema_version"] = "other"
    elif issue == "thickness":
        data["eps_n"] = -1
    else:
        data["gradient_extra"][0, 0] = 99
    contract.write(path, shots)
    np.savez(tmp_path / static, **data)
    assert cli.main(["render", str(character), str(tmp_path / "broken")]) == 2
    assert not (tmp_path / "broken").exists()


def test_demo_runs_all_three_replays_and_emits_straight_character_plates(character, tmp_path, monkeypatch):
    def inputs(folder):
        for name in ("spec.json", "cameras.json", "bg.npz"):
            shutil.copyfile(tmp_path / name, folder / name)
        shutil.copytree(tmp_path / "take", folder / "take")
        contract.write(folder / "spec.json", dict(contract.read(character), splats_static="bake/splats_static.npz"))

    monkeypatch.setattr(demo, "_inputs", inputs)
    directory = tmp_path / "demo"
    assert cli.main(["demo", str(directory)]) == 0
    report = contract.read(directory / "demo.json")
    assert report["accepted"] is False and report["technical_pass"]
    assert set(report["checks"]) == set(contract.COMMANDS)
    assert all(step["identical"] and not step["accepted"] for step in report["checks"].values())
    layers = contract.read(directory / "passes.json")
    assert layers["accepted"] is False and set(layers["passes"]) == {"char", "char_depth", "room", "room_depth"}
    for name, layer in layers["passes"].items():
        assert layer["format"] == "png" and layer["alpha"] == (name == "char") and not layer["missing"]
        for row in layer["frames"]:
            assert contract.digest(directory / row["file"]) == row["sha256"]
    assert contract.read(directory / "dance.json")["depth_occlusion"]["depth_range_m"] == [0, 0.2]
    with Image.open(directory / "char/0001.png") as plate, Image.open(directory / "char_depth/0001.png") as z:
        assert plate.mode == "RGBA" and z.mode == "I;16"
        rgba, depth = np.asarray(plate), np.asarray(z)
        visible = rgba[:, :, 3] > 0
        assert np.any(visible & (rgba[:, :, 3] < 255))
        assert np.all(rgba[visible, :3] == [240, 160, 80])
        assert np.all(depth[visible] == round(0.5 * 65535))
