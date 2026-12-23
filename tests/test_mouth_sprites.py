import json

import pytest
from PIL import Image, ImageDraw

from mv_pipeline import cli
from mv_pipeline.fx import overlay
from mv_pipeline.io import PipelineError, atomic_json, read_json
from mv_pipeline.lipsync import LipSync
from mv_pipeline.mouth_sprites import Sprites
from mv_pipeline.mouth_track import MouthTrack

COLORS = {"A": (255, 0, 0, 255), "I": (0, 255, 0, 255), "M": (0, 0, 255, 255), "rest": (90, 90, 90, 255)}


def _folder(path, shapes=COLORS, size=(40, 20)):
    path.mkdir(parents=True)
    for shape, color in shapes.items():
        Image.new("RGBA", size, color).save(path / f"{shape}.png")
    return path


def _run(capsys, *args):
    code = cli.main(["--response-json", *map(str, args)])
    return code, json.loads(capsys.readouterr().out)


def test_drawn_mouths_replace_the_simple_one_at_the_same_place(tmp_path, capsys):
    folder, timing = _folder(tmp_path / "set"), tmp_path / "t.json"
    atomic_json(timing, [{"mora": [["a", .25, .5], ["mi", .5, 1.0]]}])
    args = ["lipsync", timing, "--fps", 24, "--frames", 36, "--mouth", 80, 60, 40, 30, 20]
    code, reply = _run(capsys, *args, "--sprites", folder, "--out", tmp_path / "out")
    assert code == 0
    summary = reply["result"]["sprites"]
    assert set(summary["frames"]) == {"A", "I", "M", "rest"} and sum(summary["frames"].values()) == 36
    assert summary["substituted"] == {"": ["E", "O", "U"]}
    for index, color in ((0, "rest"), (9, "A"), (18, "I"), (35, "rest")):
        with Image.open(tmp_path / f"out/mouth/{index:06d}.png") as image:
            assert image.getpixel((40, 30)) == COLORS[color]
            left, top, right, bottom = image.getbbox()
            assert abs(left - 30) <= 1 and abs(right - 50) <= 1 and abs(top - 25) <= 1 and abs(bottom - 35) <= 1
    # 重みそのものは絵を使わないときと同じ。
    assert _run(capsys, *args, "--out", tmp_path / "plain")[0] == 0
    assert read_json(tmp_path / "plain/weights.json") == read_json(tmp_path / "out/weights.json")


def test_anchor_width_and_expression_folders(tmp_path):
    folder = _folder(tmp_path / "set")
    smile = _folder(tmp_path / "set/smile", {"A": (1, 2, 3, 255), "rest": (4, 5, 6, 255)}, (10, 10))
    atomic_json(smile / "sprites.json", {"anchor": [2, 3], "width": 5})
    rows = [{"mora": [["a", 0, .5]]}, {"mora": [["a", 1, 1.5]], "expression": "smile"}]
    sprites, voice = Sprites(folder, rows), LipSync([note for row in rows for note in row["mora"]])
    seen = [sprites.pick(voice.weights(i / 24), i / 24) for i in range(36)]
    assert seen[8].width == 40 and (seen[30].x, seen[30].y, seen[30].width) == (2, 3, 5)
    with pytest.raises(PipelineError, match="grin"):
        Sprites(folder, [{**rows[0], "expression": "grin"}])
    with pytest.raises(PipelineError, match="下位フォルダ"):
        Sprites(folder, [{**rows[0], "expression": "../other"}])
    (smile / "A.png").unlink()
    with pytest.raises(PipelineError, match="A.png"):
        Sprites(folder, rows)


def test_hold_stops_flicker_but_never_delays_closed_lips(tmp_path):
    sprites = Sprites(_folder(tmp_path / "set"), [], hold=3)
    zero = dict.fromkeys("AIUEOM", 0.0)
    order = ["A", "I", "A", "I", "M", "A"]
    got = []
    for shape in order:
        cel = sprites.pick({**zero, shape: 1.0}, 0)
        got.append(next(k for k, v in COLORS.items() if cel.image.getpixel((0, 0)) == v))
    assert got == ["A", "A", "A", "I", "M", "M"]


def test_turned_face_squeezes_the_mouth_and_gaps_draw_nothing(tmp_path, capsys):
    data = {"size": [120, 90], "fps": 24, "gaps": [[2, 3]],
            "keys": [[0, 60, 40, 60, 0, 0, 0], [1, 60, 40, 60, 0, 60, 0], [4, 60, 40, 60, 0, 0, 60]]}
    track, timing = tmp_path / "track.json", tmp_path / "t.json"
    atomic_json(track, data)
    atomic_json(timing, [{"mora": [["a", 0, .2]]}])
    code, reply = _run(capsys, "lipsync", timing, "--fps", 24, "--frames", 5, "--mouth-track", track, "--out", tmp_path / "out")
    assert code == 0 and reply["result"]["hidden_frames"] == 2
    boxes = [Image.open(tmp_path / f"out/mouth/{i:06d}.png").getbbox() for i in range(5)]
    assert boxes[2] is None and boxes[3] is None
    assert boxes[1][2] - boxes[1][0] < .65 * (boxes[0][2] - boxes[0][0])
    for bad in ({**data, "gaps": [[1, 2]]}, {**data, "gaps": [[3, 2]]}, {**data, "gaps": [[2, 2]]},
                {**data, "keys": [*data["keys"][:1], [1, 60, 40, 60, 0, 90, 0], data["keys"][2]]}):
        with pytest.raises(ValueError):
            MouthTrack(bad, fps=24, frames=5)


def test_one_part_of_a_duet_drives_the_mouth(tmp_path, capsys):
    timing = tmp_path / "t.json"
    atomic_json(timing, [{"track": "x", "mora": [["a", 0, 1]]}, {"track": "y", "mora": [["u", .2, .8]]}])
    args = ["lipsync", timing, "--fps", 24, "--frames", 24]
    code, reply = _run(capsys, *args, "--out", tmp_path / "both")
    assert code == 1 and "--track" in reply["error"]["message"]
    assert _run(capsys, *args, "--track", "y", "--out", tmp_path / "y")[0] == 0
    frames = read_json(tmp_path / "y/weights.json")["frames"]
    assert frames[12]["U"] > .5 and frames[12]["A"] == 0
    assert _run(capsys, *args, "--track", "z", "--out", tmp_path / "z")[0] == 1


def test_parts_joined_into_one_mouth_and_ignored_strength_are_told(tmp_path, capsys):
    timing = tmp_path / "t.json"
    atomic_json(timing, [{"track": "x", "mora": [["a", 0, .4]]}, {"track": "y", "mora": [["u", .5, .8]]}])
    args = ["lipsync", timing, "--fps", 24, "--frames", 24]
    assert _run(capsys, *args, "--out", tmp_path / "both")[1]["result"]["merged_tracks"] == ["x", "y"]
    assert "merged_tracks" not in _run(capsys, *args, "--track", "x", "--out", tmp_path / "x")[1]["result"]
    code, reply = _run(capsys, *args, "--mouth", 160, 120, 80, 60, 30, "--sprites", _folder(tmp_path / "set"), "--strength", .4,
                       "--out", tmp_path / "weak")
    assert code == 1 and "--strength" in reply["error"]["message"] and not (tmp_path / "weak").exists()


def test_cue_movie_uses_the_drawn_mouth(tmp_path, capsys):
    pytest.importorskip("cv2")
    base, cues = tmp_path / "base.png", tmp_path / "cues.json"
    image = Image.new("RGB", (160, 120), "white")
    ImageDraw.Draw(image).ellipse((40, 20, 120, 110), fill="#ffd8c0")
    image.save(base)
    atomic_json(cues, [{"mora": [["a", 0, .5]]}])
    code, reply = _run(capsys, "cue-movie", cues, "--base", base, "--silent", "--mouth", 80, 80, 30, "--sprites", _folder(tmp_path / "set"),
                       "--out", tmp_path / "out", "--quiet")
    assert code == 0 and reply["result"]["sprites"]["frames"]["A"] > 5


def test_one_row_may_hold_letters_and_an_expression(tmp_path, capsys):
    """発音・文字・表情を 1 行に書いた台本。表情は口の絵だけの指定で、文字の動きには渡さない。"""
    folder = _folder(tmp_path / "set", dict.fromkeys(COLORS, (0, 0, 0, 255)))
    _folder(tmp_path / "set/smile", dict.fromkeys(COLORS, (255, 255, 255, 255)))
    row = {"mora": [["a", .1, .4]], "text": "Hi", "glyphs": [.1, .3], "end": .8, "x": 30, "y": 20, "size": 16, "expression": "smile"}
    timing, base = tmp_path / "cues.json", tmp_path / "base.png"
    atomic_json(timing, [row])
    Image.new("RGB", (120, 90), "#253041").save(base)
    args = ["cue-movie", timing, "--base", base, "--fps", 12, "--mouth", 80, 60, 40, "--sprites", folder, "--silent", "--quiet"]
    code, reply = _run(capsys, *args, "--out", tmp_path / "out")
    assert code == 0, reply
    assert reply["result"]["glyphs"] == 2
    movie = overlay.describe_base(tmp_path / "out/preview.mp4", None)
    assert min(int(frame[60, 80].min()) for frame in overlay._base_frames(movie, movie["frames"])) > 200      # 白い口は smile だけ
    assert read_json(tmp_path / "out/cues.json") == [row]
    # 発音の無い行の表情は使い道が無いので、書き間違いとして断る
    atomic_json(timing, [{key: value for key, value in row.items() if key != "mora"}])
    code, reply = _run(capsys, *args, "--out", tmp_path / "other")
    assert code != 0 and "expression" in json.dumps(reply, ensure_ascii=False)
