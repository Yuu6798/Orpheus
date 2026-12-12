"""Render changes in a new directory. A cache miss can never change the requested input."""
import json
import shutil

import pytest

from mv_pipeline import cli
from mv_pipeline.io import atomic_json, read_json, sha256


def run(capsys, project, *args):
    code = cli.main(["--response-json", "song", str(project), "--quiet", *map(str, args)])
    result = json.loads(capsys.readouterr().out)
    assert code == result["exit_code"]
    return result


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    pytest.importorskip("cv2")
    from mv_pipeline import song
    base = tmp_path_factory.mktemp("example") / "song"
    args = cli.parser().parse_args(["song", str(base), "--demo", "--size", "288x162", "--fps", "12",
                                    "--motion", "impact", "--anchor", "upper"])
    result = song.run(args, lambda _: None)
    assert result["workflow"] == "complete"
    return base


def test_does_not_inherit_review_and_copies_independent_outputs(tmp_path, capsys, demo):
    target = tmp_path / "copy"
    before = (demo / "frames/000006.png").read_bytes()
    reply = run(capsys, target, "--from", demo)
    assert reply["ok"], reply
    result = reply["result"]
    assert result["review"] == "unreviewed" and result["workflow"] == "incomplete"
    assert result["reuse"] == {"background": True, "lyric_frames": 144}
    assert not (target / "confirmed.json").exists()
    assert result["settings"]["motion"] == "impact" and result["settings"]["anchor"] == "upper"
    assert result["size"] == [288, 162] and result["fps"] == 12
    assert result["sha256"] == sha256(demo / "master.mp4")
    copied = target / "frames/000006.png"
    assert copied.read_bytes() == before and not copied.samefile(demo / "frames/000006.png")
    copied.write_bytes(b"manual edit")
    assert (demo / "frames/000006.png").read_bytes() == before


def test_change_one_line_and_recheck_it(tmp_path, capsys, demo):
    timings = read_json(demo / "timings.json")
    timings["lyrics"][1]["text"] = "Evening"
    timings["lyrics"][1]["start_s"] += 1 / 12
    source = tmp_path / "new.json"
    atomic_json(source, timings)
    result = run(capsys, tmp_path / "edited", "--from", demo, "--lyrics", source, "--reviewed")["result"]
    assert result["workflow"] == "complete" and result["review"] == "user_confirmed"
    assert result["reuse"] == {"background": True, "lyric_frames": 106}
    assert result["sha256"] != sha256(demo / "master.mp4")
    lines = read_json(tmp_path / "edited/lyric-timeline.json")["lyrics"]
    assert lines[1]["text"] == "Evening" and round(lines[1]["start"] * 12) == 55


def test_rebuild_damaged_data_and_leave_input_untouched(tmp_path, capsys, demo):
    broken = tmp_path / "broken"
    shutil.copytree(demo, broken)
    deleted = broken / "frames/000006.png"
    modified = broken / "frames/000008.png"
    deleted.rename(broken / "removed-by-user.png")
    modified.write_bytes(b"manual edit")
    video = next((broken / "fx_runs").glob("*/timeline.mp4"))
    video.write_bytes(b"broken")
    reply = run(capsys, tmp_path / "fixed", "--from", broken, "--reviewed")
    assert reply["ok"], reply
    result = reply["result"]
    assert result["reuse"] == {"background": False, "lyric_frames": 142}
    assert result["sha256"] == sha256(demo / "master.mp4")
    assert video.read_bytes() == b"broken" and not deleted.exists() and modified.read_bytes() == b"manual edit"


def test_new_layout_and_dimensions_force_fresh_frames(tmp_path, capsys, demo):
    result = run(capsys, tmp_path / "variant", "--from", demo, "--motion", "still", "--anchor", "center",
                 "--size", "180x320", "--fps", "15")["result"]
    assert result["reuse"] == {"background": False, "lyric_frames": 0}
    assert result["size"] == [180, 320] and result["fps"] == 15 and result["frames"] == 180


def test_source_and_destination_are_distinct(tmp_path, capsys, demo):
    digest = sha256(demo / "result.json")
    assert not run(capsys, demo, "--from", demo)["ok"]
    assert sha256(demo / "result.json") == digest
    for args in [("--from", tmp_path), ("--from", demo, "--audio", demo / "demo/song.wav"), ("--from", demo, "--demo")]:
        assert not run(capsys, tmp_path / "new", *args)["ok"]
    assert not (tmp_path / "new").exists()


def test_motion_and_measurement_are_both_part_of_the_lyric_cache(tmp_path, demo):
    from mv_pipeline.song_revision import FrameCache

    result = read_json(demo / "result.json")
    props = read_json(demo / "props.json")
    options = result["settings"]
    frame = (demo / "frames/000013.png").read_bytes()
    assert FrameCache(demo, props, options, None)(13) == frame
    assert FrameCache(demo, props, dict(options, motion="still"), None)(13) is None
    new = tmp_path / "edits"
    shutil.copytree(demo, new)
    atomic_json(new / "lyric-timeline.json", {})
    assert FrameCache(new, props, options, None)(13) is None
