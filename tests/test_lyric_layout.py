import json
import random

import pytest
from PIL import Image

from mv_pipeline import cli
from mv_pipeline.io import atomic_json, read_json
from mv_pipeline.lyric_layout import displacement, protected_boxes


def test_same_clock_and_rounding_as_gate_with_projected_eyes_and_offscreen_boxes():
    faces = [{"start": .041667, "end": .125, "box": [.201, .199, .299, .501],
              "role": "other", "estimated": True, "label": "eye"},
             {"start": 0, "end": .1, "box": [.13, .1, .13, .3]}]
    boxes = protected_boxes(faces, (100, 100), 4, 24)
    assert boxes == {1: [(20, 19, 30, 51)], 2: [(20, 19, 30, 51)]}


@pytest.mark.parametrize("bad", [
    None, {}, [None], [{"role": "typo", "start": 0, "end": 1, "box": [0, 0, 1, 1]}],
    [{"start": 0, "end": 0, "box": [0, 0, 1, 1]}],
    [{"start": 0, "end": 1, "box": [0, 0, 0]}],
    [{"start": 0, "end": 1, "box": [False, 0, 1, 1]}],
    [{"start": 0, "end": 1, "box": [0, .5, 1.01, .6]}],
    [{"start": 0, "end": 1, "box": [.5, .5, .4, .6]}],
])
def test_reject_invalid_faces(bad):
    with pytest.raises(ValueError):
        protected_boxes(bad, (100, 90), 3, 24)


def test_sweep_matches_brute_force_for_moving_obstacles():
    rng = random.Random(21)
    for _ in range(150):
        w, h = 17, 13
        padding = rng.randrange(3)
        ink = {t: (t - 1, 4, t + 2, 7) for t in range(3)}
        protected = {}
        for t in range(3):
            x, y = rng.randrange(w - 5), rng.randrange(h - 3)
            protected[t] = [(x, y, x + 5, y + 3)]

        def fits(dx, dy):
            for i, (a, b, c, d) in ink.items():
                if min(a + dx, b + dy, w - c - dx, h - d - dy) < padding:
                    return False
                for l, u, r, v in protected[i]:
                    gaps = (l - c - dx, u - d - dy, a + dx - r, b + dy - v)
                    if max(gaps) < padding:
                        return False
            return True

        valid = [(dx, dy) for dx in range(-w, w + 1) for dy in range(-h, h + 1) if fits(dx, dy)]
        expected = min(valid, default=None, key=lambda p: (sum(k * k for k in p), abs(p[0]), p[1], p[0]))
        assert displacement(ink, protected, (w, h), padding) == expected


def run(tmp_path, capsys, rows, name, faces=None, margin=None):
    timing = tmp_path / f"{name}.json"
    target = tmp_path / name
    atomic_json(timing, rows)
    args = ["--response-json", "lyric-motion", str(timing), "--size", "200", "160",
            "--frames", "15", "--fps", "10", "--out", str(target)]
    if faces is not None:
        path = tmp_path / "faces.json"
        atomic_json(path, faces)
        args.extend(["--avoid-faces", str(path)])
    if margin is not None:
        args.extend(["--face-margin", str(margin)])
    code = cli.main(args)
    result = json.loads(capsys.readouterr().out)
    assert result["exit_code"] == code
    assert read_json(timing) == rows
    return result


ROW = {"text": "AB", "glyphs": [.14, .43], "stop": 1.32, "mode": "echo", "size": [19, 22],
       "mora": [["a", .14, .41], ["bi", .43, .9]], "x": 100, "y": 80, "angle": 4}


def test_active_faces_trails_and_previous_lines_are_avoided_for_whole_phrase(tmp_path, capsys):
    faces = [{"start": 0, "end": .6, "box": [.35, .38, .65, .62]},
             {"start": .6, "end": 1.5, "box": [.42, .32, .79, .65]}]
    result = run(tmp_path, capsys, [ROW, ROW], "lyrics", faces, 4)
    layout = result["result"]["layout"]
    assert len(layout["moves"]) == 2 and layout["protected_frames"] == 15
    rows = read_json(layout["timing"])
    assert rows[0]["y"] != rows[1]["y"] or rows[0]["x"] != rows[1]["x"]
    for row in rows:
        assert all(row[k] == ROW[k] for k in ROW.keys() - {"x", "y", "vertical"})
    assert run(tmp_path, capsys, rows, "again")["ok"]
    assert run(tmp_path, capsys, [rows[0]], "first")["ok"]
    assert run(tmp_path, capsys, [rows[1]], "second")["ok"]
    boxes = protected_boxes(faces, (200, 160), 15, 10)
    visible = 0
    for i in range(15):
        name = f"{i:06d}.png"
        p = tmp_path / "lyrics" / name
        assert p.read_bytes() == (tmp_path / "again" / name).read_bytes()
        with Image.open(p) as img, Image.open(tmp_path / "first" / name) as a, Image.open(tmp_path / "second" / name) as b:
            for x, y, r, s in boxes[i]:
                assert not img.crop((x - 4, y - 4, r + 4, s + 4)).getbbox()
            if img.getbbox():
                visible += 1
                l, t, r, d = img.getbbox()
                assert min(l, t, 200 - r, 160 - d) >= 4
                assert not b.crop(a.getbbox()).getbbox()
    assert visible > 8


def test_fallback_reflows_a_column_only_if_it_will_not_fit(tmp_path, capsys):
    row = dict(ROW, text="ABCD", glyphs=[.2] * 4, vertical=True, size=24, angle=0, trail=False)
    result = run(tmp_path, capsys, [row], "band",
                 [{"start": 0, "end": 2, "box": [0, .3, 1, .7]}], 3)
    assert result["ok"]
    assert read_json(tmp_path / "band/timing.json")[0]["vertical"] is False
    untouched = run(tmp_path, capsys, [row], "unchanged",
                    [{"start": 2, "end": 3, "box": [0, 0, 1, 1]}], 3)
    assert untouched["result"]["layout"]["moves"] == []
    assert read_json(tmp_path / "unchanged/timing.json") == [row]


def test_no_space_and_option_errors_never_publish_frames(tmp_path, capsys):
    blocked = run(tmp_path, capsys, [ROW], "blocked",
                  [{"start": 0, "end": 1.5, "box": [0, 0, 1, 1]}])
    assert not blocked["ok"] and "row 0" in str(blocked)
    assert not (tmp_path / "blocked").exists()
    assert not run(tmp_path, capsys, [ROW], "orphan", margin=8)["ok"]
    assert not run(tmp_path, capsys, [ROW], "negative", [], -1)["ok"]
