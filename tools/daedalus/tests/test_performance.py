"""Tiny hand-painted fixtures, independent of the private production drawings."""

import hashlib

import numpy as np
import pytest
from PIL import Image, ImageDraw

from daedalus.contract import hashes, read, write
from daedalus.performance.acting import act, expression
from daedalus.performance.body import guard
from daedalus.performance.direct import Assets, Director, perform, validate
from daedalus.performance.motion import controls, read_beats, solve
from daedalus.performance.plates import bounds, cutout, separate
from daedalus.performance.sleeve import bend
from daedalus.performance.stage import weather
from daedalus.performance.turn import handover, sign_area, unfold


def test_connected_paper_preserves_skin_and_iris():
    image = Image.new("RGB", (80, 92), "white")
    d = ImageDraw.Draw(image)
    d.line((0, 43, 79, 43), fill="#cccccc")
    d.rectangle((24, 2, 54, 91), fill="#45274a")
    d.rectangle((35, 14, 54, 24), fill="#fff3ed")
    d.rectangle((38, 17, 42, 22), fill="white")
    layer = cutout(image)
    alpha = np.asarray(layer)[..., 3]
    assert alpha[20, 40] == 255 and alpha[18, 52] == 255 and not alpha[43, 3]
    assert bounds(layer)[2] == pytest.approx(39.5)
    with pytest.raises(ValueError, match="empty"):
        cutout(Image.new("RGB", (50, 50), "white"))


def test_width_preserving_bend_and_fixed_face():
    pts = np.array([[0.0, 0.0], [0.0, 100.0], [-86.0, 62.0]])
    for u in [0.0, 0.97, 1.0, 1.03, 2.0]:
        p = bend(pts, np.array([u, u]), np.array([-7.0, 7.0]))
        assert np.linalg.norm(p[1] - p[0]) == pytest.approx(14, abs=0.005)
    np.testing.assert_allclose(bend(pts, np.arange(3.0), np.zeros(3)), pts, atol=1e-5)
    leak = guard(np.array([[26, 26], [30, 32], [57, 78]]), {"face": [25, 25, 16, 16]})
    np.testing.assert_array_equal(leak, [0, 0, 1])


def test_moving_lid_deforms_the_eye_and_protects_background():
    image = Image.new("RGBA", (110, 72), "#ffe1cb")
    draw = ImageDraw.Draw(image)
    draw.ellipse((38, 26, 62, 44), fill="white")
    draw.ellipse((43, 27, 57, 43), fill="blue")
    draw.line((36, 26, 64, 26), fill="black", width=2)
    spec = dict(eyes=[[50, 35, 16, 10]], mouth=[50, 53, 6])
    result = act(image, spec, 1, 0)
    assert np.asarray(result)[35, 50, 0] > 100
    assert result.crop((0, 0, 20, 70)).tobytes() == image.crop((0, 0, 20, 70)).tobytes()
    assert expression({"opening": 7, "blinks": [[12, 2]]}, {}, 12) == (1, 0)
    assert expression({"opening": 7}, {}, 0) == (1, 0)


def test_turn_rejects_fold_and_avoids_translucent_duplicates():
    y, x = np.mgrid[:17, :19]
    grid = np.stack((x, y), axis=-1)
    flow = unfold(np.stack((-2 * x, np.sin(y) * 2), axis=-1))
    for t in (0, 0.25, 0.5, 0.75, 1):
        assert np.min(sign_area(grid + t * flow)) > 0
    lhs = np.full((12, 13, 4), 255.0)
    rhs = np.zeros_like(lhs)
    assert np.array_equal(handover(lhs, rhs, 0.48), lhs)
    assert np.array_equal(handover(lhs, rhs, 0.5), rhs)


def test_beat_table_and_full_density_guard(tmp_path):
    score = tmp_path / "beat.csv"
    score.write_text("time_s,type,strength\n# notes,,\n.05,kick,.6\n.05,kick,.7\n4.2,kick,.9\n")
    assert read_beats(score, 30, 10) == {"kick": {2: 0.7}}
    for kind in ("rain", "petals"):
        image = Image.new("RGB", (166, 98), "black")
        assert weather(image, kind, 1.0, True, Image.new("L", image.size, 255)) > 0
        assert not image.getbbox()
    with pytest.raises(ValueError):
        Assets(tmp_path).get("../x")
    with pytest.raises(ValueError):
        controls([dict(frame=2), dict(frame=1)], 3, 30, 3.6)


def score(folder):
    # The front cut has its own registered layers. Rotation and profile
    # are other drawings, with different proportions and a paper background.
    sheet = Image.new("RGB", (64 * 8, 124), "white")
    for i in range(8):
        d = ImageDraw.Draw(sheet)
        x = 64 * i + 32
        d.ellipse((x - 11, 8, x + 11, 29), fill="#d57145")
        d.rectangle((x - 10, 26, x + 10, 88), fill="#245977")
        d.rectangle((x - 7, 79, x + 5, 115), fill="#493b75")
        d.rectangle((x + i - 8, 37, x + 15, 52), fill="#e65366")
    sheet.save(folder / "sheet.png")
    img = Image.new("RGBA", (128, 192))
    d = ImageDraw.Draw(img)
    d.ellipse((46, 5, 82, 43), fill="#d57145")
    d.rectangle((42, 36, 86, 126), fill="#2165a9")
    d.rectangle((47, 118, 83, 179), fill="#5c6766")
    d.line((44, 43, 25, 91), fill="#e65366", width=12)
    d.line((84, 43, 103, 91), fill="#e65366", width=12)
    img.save(folder / "front.png")
    Image.new("RGB", (210, 200), "#1a172d").save(folder / "night.png")
    (folder / "beats.csv").write_text("time_s,type,strength\n0,kick,.8\n")
    shots = [
        dict(start=i, view=k, bg="night.png", height=140, sole_y=147, fx="petals")
        for i, k in enumerate(("front", "side", "spin"))
    ]
    left = [[18, 43], [41, 40], [41, 100], [15, 100]]
    joints = dict(Head=[64, 24], Neck=[64, 34], UpperChest=[64, 41], Chest=[64, 51], Spine=[64, 66], Hips=[64, 80])
    for side, sign in (("R", -1), ("L", 1)):
        for name, x, y in (
            ("UpperArm", 20, 43),
            ("Forearm", 29, 67),
            ("Hand", 39, 91),
            ("Thigh", 9, 87),
            ("Shin", 12, 117),
            ("Foot", 14, 163),
            ("Toe", 15, 177),
        ):
            joints[name + "." + side] = [64 + sign * x, y]
    front = dict(
        file="front.png",
        joints=joints,
        top=5,
        sole=179,
        pivot=64,
        face=[64, 24, 13, 14],
        eyes=[[59, 23, 3, 2], [69, 23, 3, 2]],
        sleeves={"R": left, "L": [[128 - x, y] for x, y in left]},
    )
    side = dict(file="sheet.png", box=[0, 0, 64, 124], face=[32, 20, 10, 10])
    spin = dict(file="sheet.png", boxes=[[i * 64, 0, i * 64 + 64, 124] for i in range(8)])
    return dict(
        schema_version="daedalus-performance/0.1",
        size=[200, 158],
        fps=30,
        frames=5,
        shots=shots,
        front=front,
        side=side,
        spin=spin,
        beats="beats.csv",
        breath_s=0,
        poses=[dict(frame=0), dict(frame=2), dict(frame=4, hips=[45, 0, 0])],
    )


def test_final_hit_is_independent_of_the_kick_label(tmp_path):
    plan = score(tmp_path)
    plan["frames"] = 915
    sheet = tmp_path / plan["beats"]
    sheet.write_text(
        "time_s,type,label,strength\n"
        "29.0,kick,on,0.8\n29.0,final_hit,,0.5\n"
        "29.5,final_hit,,0.7\n"
        "29.9,kick,off,0.5\n29.9,final_hit,,1\n29.9,final_hit,,0.6\n"
        "30.5,final_hit,,1\n",
        encoding="utf-8",
    )
    director = Director(plan, Assets(tmp_path), None)
    assert director.beats["final_hit"] == {870: 0.5, 885: 0.7, 897: 1}
    assert director.beats["kick"] == {870: 0.8, 897: 0.5}
    assert director.accents == {870: 0.8, 885: 0.7, 897: 1}


def test_final_hit_lights_the_picture_without_requiring_a_kick(tmp_path):
    plan = score(tmp_path)
    actor = solve(plan)

    def last_picture(row):
        (tmp_path / plan["beats"]).write_text("time_s,type,strength\n" + row, encoding="utf-8")
        picture, _ = Director(plan, Assets(tmp_path), actor).draw(4)
        return picture.tobytes()

    accent = last_picture("0.133,final_hit,0.9\n")
    assert accent != last_picture("")
    assert accent == last_picture("0.133,kick,0.9\n")
    assert accent == last_picture("0.133,kick,0.4\n0.133,final_hit,0.9\n")
    with pytest.raises(ValueError, match="strength"):
        last_picture("0.133,final_hit,1.1\n")


@pytest.mark.parametrize("count", [901, 915, 916])
def test_long_performance_uses_an_exclusive_stop(tmp_path, count):
    plan = score(tmp_path)
    plan["frames"] = count
    plan["poses"][-1]["frame"] = count - 1
    assert validate(plan) == [0, 1, 2, count]
    keys, data = controls(plan["poses"], count, plan["fps"], 0)
    assert keys[-1] == count - 1
    yaw = data["hips"][0]
    assert len(yaw) == count and yaw[-1] == 45
    sheet = tmp_path / "tail.csv"
    sheet.write_text("time_s,type,strength\n29.900,kick,1\n30.500,kick,1\n", encoding="utf-8")
    pulses = read_beats(sheet, plan["fps"], count)
    assert sorted(pulses["kick"]) == ([897, 915] if count == 916 else [897])
    with pytest.raises(ValueError, match="cover both endpoints"):
        controls(plan["poses"], count - 1, plan["fps"], 0)
    with pytest.raises(ValueError, match="invalid frames"):
        validate(dict(plan, frames=917))


def test_multiview_swing_and_replay(tmp_path):
    plan = score(tmp_path)
    file = tmp_path / "plan.json"
    write(file, plan)
    result = perform(file, tmp_path / "a")
    assert not result["accepted"] and result["cuts"] == [0, 1, 2]
    perform(file, tmp_path / "b")
    assert hashes(tmp_path / "a") == hashes(tmp_path / "b")
    doc = read(tmp_path / "a/performance.json")
    assert doc["physics"]["lookahead"]["ticks_per_frame"] >= 8
    assert doc["beats"] == {"kick": [0]}
    stream = hashlib.sha256()
    for frame, row in enumerate(doc["samples"]):
        assert row["frame"] == frame
        with Image.open(tmp_path / "a" / row["file"]) as im:
            assert im.size == (200, 158)
            stream.update(im.tobytes())
    assert stream.hexdigest() == doc["raw_rgb_sha256"]
    with pytest.raises(ValueError, match="increasing shot"):
        validate(dict(plan, shots=plan["shots"][::-1]))
    with Image.open(tmp_path / "front.png") as img:
        bad = dict(plan["front"], sleeves=dict.fromkeys("RL", plan["front"]["sleeves"]["R"]))
        with pytest.raises(ValueError, match="overlapping"):
            separate(img, bad)
