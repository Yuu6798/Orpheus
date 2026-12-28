"""Sparse drawings, masks, registered mouth corners and deterministic file output."""

import copy
import hashlib
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from daedalus.cli import main
from daedalus.contract import hashes, read, write
from daedalus.drawings.direct import drawings, validate
from daedalus.drawings.layers import Finish, bend, erase, hand_overlay, local_rotation
from daedalus.drawings.motion import Track, pose
from daedalus.drawings.registration import Sheet, join
from daedalus.performance.direct import Assets


def scene(folder):
    rows = []
    for n, shift in [(0, 0), (12, 10), (23, 2)]:

        def move(p, shift=shift):
            return [[x + shift, y] for x, y in p]

        head = move([(56, 40), (97, 40), (76, 53), (68, 62), (84, 62), (76, 74)])
        picture = Image.new("RGB", (160, 120), "#262748")
        brush = ImageDraw.Draw(picture)
        brush.polygon([(76, 74), (12, 119), (145, 119)], "#287173")
        brush.ellipse((40 + shift, 12, 113 + shift, 75), "#f4deb8")
        brush.line(head[3] + head[4], fill="#b13e53", width=2)
        for x, y in head[:2]:
            if n != 23:
                brush.ellipse((x - 4, y - 5, x + 4, y + 5), "#381644")
            else:
                brush.line((x - 6, y, x + 6, y), fill="#381644")
        hanging = move([(115, 30), (117, 48), (116, 70)])
        brush.line([tuple(p) for p in hanging], fill="#e99428", width=4)
        row = dict(
            frame=n,
            image=f"{n}.png",
            head=head,
            body=[[76, 82], [34, 104], [120, 104]],
            outline=move([(39, 6), (124, 6), (124, 120), (16, 120)]),
            strands=[hanging],
            closed=n == 23,
        )
        picture.save(folder / row["image"])
        rows.append(row)
    return dict(
        schema_version="daedalus-drawings/0.1",
        keys=rows,
        last=26,
        fps=24,
        transitions=[[15, 20]],
        strands=[dict(radius_px=44, pendant=True)],
    )


def test_originals_holds_and_complete_file_replay(tmp_path, capsys):
    data = scene(tmp_path)
    path = tmp_path / "keys.json"
    write(path, data)
    a, b = tmp_path / "first", tmp_path / "second"
    assert main(["drawings", str(path), str(a)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["ok"] and not info["accepted"]
    again = drawings(path, b)
    assert again["keys"] == 3 and again["frames"] == 27 and again["resolution"] == [160, 120]
    assert again["max_link_error_px"] < 1e-10 and again["lag_peak_px"] > 0.05
    assert hashes(a) == hashes(b)
    index = read(a / "drawings.json")
    assert index["inputs"].keys() == {"0.png", "12.png", "23.png"}
    assert index["files"] == {k: v for k, v in hashes(a).items() if k != "drawings.json"}
    assert [r["T"] for r in index["samples"] if r["key"]] == [1, 13, 24]
    pixels = []
    for file in sorted((a / "frames").glob("*.png")):
        with Image.open(file) as image:
            assert image.mode == "RGB" and image.getbbox()
            pixels.append(image.tobytes())
    for k in data["keys"]:
        with Image.open(tmp_path / k["image"]) as im:
            assert pixels[k["frame"]] == im.tobytes()
    assert pixels[23] == pixels[24] == pixels[26]
    assert pixels[6] not in (pixels[0], pixels[12])
    assert hashlib.sha256(b"".join(pixels)).hexdigest() == again["raw_rgb_sha256"]
    with np.load(a / "anchors.npz", allow_pickle=False) as z:
        assert z["strand_0"].shape == (24, 3, 2)
        np.testing.assert_array_equal(z["lag"][z["times"]], 0)
        np.testing.assert_array_equal(z["head"][12], data["keys"][1]["head"])
    before = hashes(a)
    assert main(["drawings", str(path), str(a)]) == 2
    assert hashes(a) == before


def test_strand_at_lip_does_not_move_face_or_invert_either_triangle(tmp_path):
    data = scene(tmp_path)
    row = data["keys"][0]
    row["strands"] = [[[85, 25], [87, 44], [86, 62]]]
    origin = pose(row, data)
    sheet = Sheet(Assets(tmp_path).image(row["image"]), row, origin, data["strands"])
    goal = copy.deepcopy(origin)
    goal.head[4] += [1.5, -1.3]
    goal.body += [20, -8]
    before = sheet.project(goal)
    goal.strands[0][1:] += [53, -44]
    sheet.residual = np.stack((np.sin(sheet.xy[:, 0]) * 12, np.cos(sheet.xy[:, 1]) * 10), axis=1)
    after = sheet.project(goal, 0.5)
    for anchor in origin.head[:5]:
        near = np.linalg.norm(sheet.xy - anchor, axis=1) <= 7
        assert near.any()
        np.testing.assert_array_equal(before[near], after[near])
    assert abs(after - before).max() > 1
    a, b, c = after[sheet.surface.faces].transpose(1, 0, 2)
    assert np.min(np.linalg.det(np.stack((b - a, c - a), axis=1))) > 0


@pytest.mark.parametrize("linear", [[[0, 1], [-1, 0]], [[1.5, 0], [0, 1.5]], [[0, -0.5], [0.5, 0]]])
def test_source_grid_residual_follows_rotation_and_zoom(tmp_path, linear):
    data = scene(tmp_path)
    row = data["keys"][0]
    row.pop("outline")
    src = pose(row, data)
    dst = copy.deepcopy(src)
    dst.head = src.head @ linear + [75, 11]
    dst.body = src.body @ linear + [75, 11]
    dst.strands = [points @ linear + [75, 11] for points in src.strands]
    sheet = Sheet(Assets(tmp_path).image(row["image"]), row, src, data["strands"])
    before = sheet.project(dst)
    sheet.residual = np.full_like(sheet.xy, [0.6, -0.2])
    after = sheet.project(dst, 0.5)
    expected = 0.5 * (sheet.residual @ linear)
    free = sheet.guard == 0
    assert free.any()
    np.testing.assert_allclose((after - before)[free], expected[free], atol=1e-11)
    np.testing.assert_array_equal(after[sheet.guard == 1], before[sheet.guard == 1])


def test_registration_local_scale_for_separate_head_and_body(tmp_path):
    data = scene(tmp_path)
    row = data["keys"][0]
    row.pop("outline")
    # Isolate the two similarities from the additional strand displacement.
    row["strands"] = []
    data["strands"] = []
    src = pose(row, data)
    dst = copy.deepcopy(src)
    dst.body = (src.body - [75, 80]) * 1.05 + [75, 80]
    sheet = Sheet(Assets(tmp_path).image(row["image"]), row, src, data["strands"])
    sheet.residual = np.full_like(sheet.xy, [0.3, 0.0])
    before = sheet.project(dst)
    delta = sheet.project(dst, 1) - before
    for y, scale in [(4.5, 1), (116.5, 1.05)]:
        corners = (sheet.xy[:, 1] == y) & (sheet.xy[:, 0] < 12)
        assert corners.any()
        np.testing.assert_allclose(delta[corners, 0], 0.3 * scale, atol=1e-10)


def test_short_intervals_and_uniform_camera_motion(tmp_path):
    data = scene(tmp_path)
    for row in data["keys"]:
        row["body"] = (np.array(row["body"]) + [row["head"][0][0] - 56, 0]).tolist()
    track = Track(data)
    assert np.max(abs(track.lag)) < 1e-10
    for i, row in enumerate(data["keys"]):
        row["body"] = [[4, 3], [65, 120]]
        row["frame"] = i * 4
    np.testing.assert_array_equal(Track(data).lag, 0)


def test_clean_exposure_and_independent_titles(tmp_path):
    target = Image.new("RGB", (41, 40), (45, 80, 100))
    dirty = target.copy()
    dirty.paste((255, 255, 255), (8, 10, 26, 32))
    donor = Image.new("RGB", target.size, (52, 69, 85))
    points = np.array([[5, 5], [26, 30]], float)
    result = erase(dirty, [8, 10, 26, 32], donor, points, points)
    np.testing.assert_array_equal(np.asarray(target), np.asarray(result))
    Image.new("RGBA", (6, 7), (255, 248, 210, 255)).save(tmp_path / "symbol.png")
    spec = dict(
        keys=[dict(frame=5)],
        last=10,
        captions=[dict(image="symbol.png", xy=[3, 4], start=6, rise=2)],
        fade=dict(start=8, stop=10, level=242, power=1.4),
    )
    finish = Finish(Assets(tmp_path), spec)
    assert finish.apply(result, 5).tobytes() == target.tobytes()
    half = np.asarray(finish.apply(result, 6))
    assert 45 < half[5, 4, 0] < 255 and tuple(half[3, 4]) == (45, 80, 100)
    assert finish.apply(result, 7).getpixel((4, 5)) == (255, 248, 210)
    np.testing.assert_array_equal(np.asarray(finish.apply(result, 10)), 242)


def test_register_visible_stripe_with_no_access_to_erased_pixels():
    anchors = np.array([[5, 5], [6, 28]], float)
    shirt = Image.new("RGB", (128, 76), "#ebdccb")
    donor = shirt.copy()
    ImageDraw.Draw(shirt).rectangle((57, 0, 63, 75), fill="#802234")
    ImageDraw.Draw(donor).rectangle((62, 0, 68, 75), fill="#802234")
    for box in ((8, 16, 120, 60), (8, 16, 120, 76)):
        dirty = shirt.copy()
        dirty.paste((30, 190, 255), box)
        result = erase(dirty, box, donor, anchors, anchors)
        second = shirt.copy()
        second.paste((90, 10, 150), box)
        assert result.tobytes() == erase(second, box, donor, anchors, anchors).tobytes()
        target = np.asarray(shirt).astype(float)
        region = np.s_[16:40]
        actual = np.mean(abs(np.asarray(result)[region] - target[region]))
        raw = np.mean(abs(np.asarray(donor)[region] - target[region]))
        assert actual < 0.4 * raw
        np.testing.assert_array_equal(np.asarray(result)[:16], target[:16])


def test_clipped_hand_and_short_finger_arc():
    first = np.array([[12, 34], [12, 26], [12, 20], [20, 28]], float)
    last = np.array([[20, 34], [28, 34], [34, 34], [26, 42]], float)
    middle = bend(first, last, 0.5, [[0, 1, 2]])
    np.testing.assert_allclose(np.linalg.norm(np.diff(middle[:3], axis=0), axis=1), [8, 6])
    np.testing.assert_allclose(local_rotation(first, first, last), last, atol=1e-10)
    left = Image.new("RGBA", (48, 40))
    right = left.copy()
    ImageDraw.Draw(left).rectangle((9, 19, 24, 39), fill="#fde999")
    ImageDraw.Draw(right).rectangle((17, 30, 36, 39), fill="#ffcb99")
    picture = Image.new("RGB", left.size)
    hand_overlay(picture, left, right, 0.5, first, last, [[0, 1, 2]])
    assert np.any(np.asarray(picture)[-1]) and not np.any(np.asarray(picture)[:10])
    entering = Image.new("RGB", left.size)
    hand_overlay(entering, None, left, 0.8)
    bounds = entering.getbbox()
    assert bounds and bounds[1] > 19


def test_missing_edge_and_other_exposure(tmp_path):
    data = scene(tmp_path)
    row = data["keys"][0]
    sheet = Sheet(Assets(tmp_path).image(row["image"]), row, pose(row, data), data["strands"])
    left = np.full((120, 160, 4), 255, np.float32)
    with pytest.raises(ValueError, match="coverage"):
        join(left * 0, left * 0, 0.5)
    right = left.copy()
    left[:, :30] = 0
    right[:, :24] = 0
    right[:, 24:30] = [28, 18, 4, 255]
    combined, missing = join(left, right, 0.3, (sheet, sheet))
    assert missing == 24 * 120
    assert tuple(combined[0, 0]) == (38, 39, 72)
    assert tuple(combined[0, 27]) == (28, 18, 4)
    assert tuple(combined[0, 72]) == (255, 255, 255)


@pytest.mark.parametrize(
    "bad", ["timing", "path", "point", "chain", "hand", "title", "duplicate", "blink", "missing", "nan", "finger"]
)
def test_invalid_plan_has_no_partial_delivery(tmp_path, capsys, bad):
    data = scene(tmp_path)
    row = data["keys"][1]
    if bad == "timing":
        row["frame"] = 0
    if bad == "path":
        row["image"] = "../12.png"
    if bad == "point":
        row["head"][0] = row["head"][1]
    if bad == "chain":
        row["strands"][0].pop()
    if bad == "hand":
        row["hand"] = [[-9, -9], [-10, 0], [-5, -8]]
    if bad == "title":
        data["keys"][0]["erase"] = [3, 4, 9, 10]
    if bad == "blink":
        data["transitions"] = [[11, 14]]
    if bad == "missing":
        del data["keys"]
    if bad == "nan":
        row["body"][0][1] = float("nan")
    if bad == "finger":
        data["fingers"] = [[0, 1]]
    path = tmp_path / "data.json"
    content = json.dumps(data)
    if bad == "duplicate":
        content = '{"fps":3,' + content[1:]
    path.write_text(content, encoding="utf8")
    work = tmp_path / "result"
    assert main(["drawings", str(path), str(work)]) == 2
    assert not json.loads(capsys.readouterr().err)["ok"]
    assert not work.exists()


def test_registration_and_declared_transitions(tmp_path):
    data = scene(tmp_path)
    assert validate(data) == {12: (15, 20)}
    data["transitions"] = [[2, 7]]
    with pytest.raises(ValueError, match="closed"):
        validate(data)
