"""Registered clips as shots: measurement, ranges, thumbnails, draft copies and fx timelines."""

import subprocess
import wave

import numpy as np
import pytest

pytest.importorskip("cv2")
from PIL import Image

from mv_pipeline import media
from mv_pipeline.encode import write_video
from mv_pipeline.fx.sequence_render import VideoFrames, VideoShot
from mv_pipeline.fx.sequence_spec import load_timeline
from mv_pipeline.io import PipelineError, atomic_json, sha256
from mv_pipeline.story import boards, clips, compiler, delivery, music, replan, world
from mv_pipeline.story.common import load, seal

SIZE = (64, 36)
FRAMES = 40


def level(index):
    return 20 + index * 5


def movie(path, frames=FRAMES, fps=30):
    images = (np.full((SIZE[1], SIZE[0], 3), level(i), np.uint8) for i in range(frames))
    write_video(path, images, SIZE, fps, 4, frames)


def index_of(image):
    return (float(np.mean(image)) - 20) / 5


def read(path, count):
    source = VideoFrames(path)
    try:
        return [index_of(source.get(i)) for i in range(min(count, source.count))], source.count
    finally:
        source.close()


def timing(path, seconds=4, fps=30):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(48000)
        out.writeframes(bytes(2 * 48000 * seconds))
    clock = music.clock(48000 * seconds, 48000, fps)
    n = clock["frames"]
    empty: dict = {"beat_source": "unavailable", "grid": None, "beat_frames": [], "downbeat_frames": []}
    return seal({"schema": music.SCHEMA, "audio_sha256": sha256(path), "channels": 1, **clock, **empty,
                 "onset": [0.0] * n, "rms": [0.0] * n})


def asset(key, kind, path, **extra):
    return {"id": key, "kind": kind, "path": path, "source": "合成", "subjects": ["m"], "eras": ["now"],
            "verified": True, **extra}


def entity():
    return {"id": "m", "kind": "item", "name": "灯", "source": "合成", "description": "灯", "status": "confirmed"}


@pytest.fixture
def setup(tmp_path):
    movie(tmp_path / "a.mp4")
    Image.new("RGB", SIZE, "navy").save(tmp_path / "still.png")
    data = {"id": "w", "title": "合成", "source": "合成", "rules": [], "entities": [entity()],
            "assets": [asset("still", "image", "still.png"), asset("take", "clip", "a.mp4")]}
    atomic_json(tmp_path / "world.json", data)
    root = tmp_path / "ledger"
    world.propose(root, tmp_path / "world.json", "登録", measure_clips=True)
    world.decide(root, 1, "accept", "確認")
    return world.Ledger(root), timing(tmp_path / "audio.wav"), tmp_path


def story(**extra):
    def panel(key, start, picture):
        return {"id": key, "intent": key, "era": "now", "subjects": ["m"], "assets": [picture], "start": start}

    panels = [panel("A", 0, "take"), panel("B", 30, "still"), panel("C", 60, "take")]
    return {"id": "s", "title": "合成", "world_id": "w", "size": [64, 36], "cadence_s": 120, "panels": panels, **extra}


def plan(setup, name, **extra):
    ledger, analysis, tmp = setup
    data = story(**{"clips": {"take": {"fit": "hold"}}, **extra})
    boards.plan(ledger, data, analysis, tmp / name)
    board = boards.read_board(tmp / name)
    assert [(s["start"], s["end"]) for s in board["shots"]] == [(0, 30), (30, 60), (60, 120)]
    return board


def findings(setup, board):
    return {(f["shot"], f["code"]): f for f in boards.check(setup[0], board)["findings"] if "shot" in f}


def test_measurement_is_opt_in_and_reverified(setup, tmp_path):
    ledger, _, tmp = setup
    recorded = next(a for a in ledger.world()["assets"] if a["id"] == "take")["media"]
    assert recorded["frames"] == FRAMES and recorded["fps"] == 30 and recorded["size"] == list(SIZE)
    assert recorded["constant_rate"] is True
    world.propose(tmp / "plain", tmp / "world.json", "登録")
    plain = world.Ledger(tmp / "plain").entries[0]["world"]
    assert "media" not in next(a for a in plain["assets"] if a["id"] == "take")
    with pytest.raises(PipelineError, match="変更がありません"):
        world.propose(ledger.root, tmp / "world.json", "同じ内容")
    data = load(tmp / "world.json")
    data["assets"][1]["media"] = {**recorded, "frames": 41}
    atomic_json(tmp / "bad.json", data)
    for root in ("fresh", "ledger"):
        with pytest.raises(PipelineError, match="計測値"):
            world.propose(tmp / root, tmp / "bad.json", "偽の値")
    (tmp / "a.mp4").write_bytes(b"not a video")
    with pytest.raises(PipelineError, match="動画を読めません"):
        world.propose(tmp / "broken", tmp / "world.json", "壊れた動画", measure_clips=True)


def test_unmeasured_clip_cannot_be_a_shot(setup):
    _, analysis, tmp = setup
    world.propose(tmp / "plain", tmp / "world.json", "登録")
    world.decide(tmp / "plain", 1, "accept", "確認")
    with pytest.raises(PipelineError, match="measure-clips"):
        boards.plan(world.Ledger(tmp / "plain"), story(), analysis, tmp / "p")


def test_variable_frame_rate_is_an_error(setup):
    _, analysis, tmp = setup
    argv = [media.ffmpeg(), "-v", "error", "-y", "-i", str(tmp / "a.mp4"), "-vf", "setpts='if(gt(N,20),PTS+0.4/TB,PTS)'",
            "-fps_mode", "passthrough", str(tmp / "vfr.mkv")]
    subprocess.run(argv, check=True)
    assert clips.measure(tmp / "vfr.mkv", "x")["constant_rate"] is False
    plain = [media.ffmpeg(), "-v", "error", "-y", "-i", str(tmp / "a.mp4"), "-c", "copy", str(tmp / "ms.mkv")]
    subprocess.run(plain, check=True)
    assert clips.measure(tmp / "ms.mkv", "x")["constant_rate"] is True
    data = load(tmp / "world.json")
    data["assets"][1]["path"] = "vfr.mkv"
    atomic_json(tmp / "vfr.json", data)
    world.propose(tmp / "v", tmp / "vfr.json", "登録", measure_clips=True)
    world.decide(tmp / "v", 1, "accept", "確認")
    ledger = world.Ledger(tmp / "v")
    boards.plan(ledger, story(clips={"take": {"fit": "hold"}}), analysis, tmp / "p")
    codes = {f["code"] for f in boards.check(ledger, boards.read_board(tmp / "p"))["findings"] if f["status"] == "error"}
    assert codes == {"clip_variable_rate"}


def test_length_is_checked_and_can_be_overridden_per_shot(setup):
    ledger, analysis, tmp = setup
    board = plan(setup, "strict", clips={"take": {"start": 4}})
    found = findings(setup, board)
    first, last = board["shots"][0]["id"], board["shots"][2]["id"]
    assert found[first, "clip_range"]["expected"] == 33
    # 60 frames from frame 4 need frame 63. The file ends at 39.
    assert found[last, "clip_too_short"]["expected"] == 63 and found[last, "clip_too_short"]["actual"] == 39
    edit = {"base": board["digest"], "changes": [{"id": last, "clip": {"start": 0, "speed": 0.5}}]}
    assert boards.revise(ledger, board, edit, tmp / "fixed", "半分の速さ")["errors"] == 0
    child = boards.read_board(tmp / "fixed")
    row = findings(setup, child)[last, "clip_range"]
    assert row["expected"] == 29.5 and row["step"] == 0.5
    undo = {"base": child["digest"], "changes": [{"id": last, "clip": None}]}
    assert boards.revise(ledger, child, undo, tmp / "undo", "元へ戻す")["errors"] == 1
    assert "clip" not in boards.read_board(tmp / "undo")["shots"][2]
    with pytest.raises(PipelineError, match="動画のカット専用"):
        boards.revise(ledger, board, {"base": board["digest"], "changes": [{"id": board["shots"][1]["id"], "clip": {"start": 1}}]},
                      tmp / "no", "静止画には付けられない")


@pytest.mark.parametrize("row,message", [
    ({"start": 10, "end": 10}, "使う範囲"), ({"end": 41}, "使う範囲"), ({"speed": 0}, "speed"), ({"fit": "stretch"}, "fit"),
    ({"fit": "loop", "end": 4, "crossfade_frames": 3}, "loop"), ({"fit": "loop", "play": "continue"}, "併用"), ({"rate": 1}, "未知"),
])
def test_bad_ranges_are_refused_before_planning(setup, row, message):
    ledger, analysis, tmp = setup
    with pytest.raises(PipelineError, match=message):
        boards.plan(ledger, story(clips={"take": row}), analysis, tmp / "x")


def test_continue_resumes_and_protects_accepted_shots(setup):
    ledger, analysis, tmp = setup
    board = plan(setup, "c", clips={"take": {"play": "continue", "speed": 0.2}})
    rows = clips.plan(board, {a["id"]: a for a in ledger.world()["assets"]})
    first, last = board["shots"][0]["id"], board["shots"][2]["id"]
    assert rows[first]["start"] == 0 and rows[last]["start"] == 6
    edit = {"base": board["digest"], "changes": [{"id": last, "status": "accepted", "take": "t1"}]}
    assert boards.revise(ledger, board, edit, tmp / "kept", "採用")["errors"] == 0
    kept = boards.read_board(tmp / "kept")
    faster = {"base": kept["digest"], "changes": [{"id": first, "clip": {"speed": 0.8}}]}
    result = boards.revise(ledger, kept, faster, tmp / "moved", "前のカットだけ速く")
    assert result["deferred"] == {last: ["clip_range_moved"]} and not result["errors"]
    moved = boards.read_board(tmp / "moved")
    assert clips.plan(moved, {a["id"]: a for a in ledger.world()["assets"]})[last]["start"] == 24
    assert moved["shots"][2]["status"] == "proposed"
    again = {"base": moved["digest"], "changes": [{"id": last, "status": "accepted", "take": "t2"}]}
    boards.revise(ledger, moved, again, tmp / "moved2", "採用")
    # Replanning would drop the manual speed of the first shot and shift the accepted source frames back.
    with pytest.raises(PipelineError, match="採用済みのカットが使う動画"):
        boards.prepare(ledger, moved["brief"], analysis, keep=tmp / "moved2")
    replan.prepare(ledger, kept, kept["brief"], 30, 60, "中央だけ")


def test_a_continued_clip_keeps_holding_after_the_source_ran_out(setup):
    """前のカットで動画を使い切っていても、hold なら最後のコマを見せ続ける。strict は足りないままにする。"""
    ledger, _, _ = setup
    assets = {a["id"]: a for a in ledger.world()["assets"]}
    board = plan(setup, "used-up", clips={"take": {"play": "continue", "fit": "hold", "end": 20}})
    last = board["shots"][2]["id"]
    row = clips.plan(board, assets)[last]
    assert (row["start"], row["last"] > 19, row["held_frames"]) == (19, True, row["drawn_frames"] - 1) and "missing_frames" not in row
    assert boards.check(ledger, board)["errors"] == 0
    _, timeline, out = compiled(setup, board, "used-up-out")
    got, count = read(out / timeline["shots"][2]["video"]["path"], 60)
    assert count == row["drawn_frames"] and got == pytest.approx([19] * count, abs=0.6)
    whole = plan(setup, "whole", clips={"take": {"play": "continue", "fit": "hold", "start": 20}})   # 動画そのものの終わりまで使う
    _, timeline, out = compiled(setup, whole, "whole-out")
    end = assets["take"]["media"]["frames"] - 1
    assert clips.plan(whole, assets)[last]["start"] == end
    shown = VideoShot(load_timeline(out / "timeline.json"), 2, SIZE)
    try:
        assert [index_of(shown.frame(t)) for t in (0, 1, 1.9)] == pytest.approx([end] * 3, abs=0.6)
    finally:
        shown.close()
    board["brief"]["clips"]["take"]["fit"] = "strict"
    assert clips.plan(board, assets)[last]["missing_frames"]


def test_thumbnail_uses_the_first_source_frame(setup):
    import base64
    import io
    import json
    import re

    _, _, tmp = setup
    plan(setup, "thumb", clips={"take": {"start": 20, "fit": "hold"}})
    page = (tmp / "thumb/index.html").read_text("utf-8")
    data = json.loads(re.search(r'type="application/json"[^>]*>(.*?)</script>', page, re.S)[1])
    assert data["audio_sha256"] == sha256(tmp / "audio.wav") and "PAGE_TOOLS" not in page and "function player(" in page
    entry = next(a for a in data["assets"] if a["id"] == "take")
    image = Image.open(io.BytesIO(base64.b64decode(entry["thumbnail"].partition(",")[2])))
    assert index_of(np.asarray(image)) == pytest.approx(20, abs=0.6)
    assert data["clips"][data["shots"][0]["id"]]["start"] == 20 and "media" not in next(a for a in data["assets"] if a["id"] == "still")


def compiled(setup, board, name, **options):
    ledger, _, tmp = setup
    result = compiler.compile_board(ledger, board, tmp / "audio.wav", tmp / name, provisional=True, **options)
    return result, load(tmp / name / "timeline.json"), tmp / name


def test_timeline_reads_the_original_with_protected_faces(setup):
    faces = {"take": {"faces": [[0.2, 0.2, 0.4, 0.5]], "source_avoid": [[0, 0, 0.1, 0.1]]}}
    board = plan(setup, "t", geometry=faces, clips={"take": {"start": 6, "speed": 0.5}})
    result, timeline, out = compiled(setup, board, "out")
    shots = timeline["shots"]
    assert result["round_trip"] and [("video" in s) for s in shots] == [True, False, True]
    assert shots[0]["video"]["offset_s"] == pytest.approx(0.2) and shots[0]["faces"][0]["box"] == faces["take"]["faces"][0]
    assert sha256(out / shots[0]["video"]["path"]) == sha256(setup[2] / "a.mp4")
    assert load(out / "material/cuts.json")["cuts"][0]["source_avoid"] == [[0, 0, 0.1, 0.1], [0.2, 0.2, 0.4, 0.5]]
    parsed = load_timeline(out / "timeline.json")
    shot = VideoShot(parsed, 0, SIZE)
    assert index_of(shot.frame(0)) == pytest.approx(6, abs=0.6)
    assert index_of(shot.frame(20 / 30)) == pytest.approx(16, abs=0.6)
    with pytest.raises(PipelineError, match="mouth は画像専用"):
        plan(setup, "m", geometry={"take": {"mouth": [0.5, 0.5, 0.1, 0]}})


def test_draft_copy_contains_exactly_the_requested_frames(setup):
    ledger, _, tmp = setup
    lyrics = [{"id": "a", "start_s": 0.2, "end_s": 1.0, "text": "Light"}]
    board = plan(setup, "d", lyrics=lyrics, clips={"take": {"start": 9, "speed": 0.5}})
    from PIL import ImageFont

    face = ImageFont.load_default(12)
    if not hasattr(face, "font_bytes"):
        pytest.skip("FreeType のない Pillow")
    font = tmp / "test.ttf"
    font.write_bytes(face.font_bytes)
    delivery.draft(ledger, board, tmp / "audio.wav", tmp / "draft", font, True)
    rows = load(tmp / "draft/clips.json")["shots"]
    first, last = board["shots"][0]["id"], board["shots"][2]["id"]
    got, count = read(tmp / "draft" / rows[first]["draft"], 30)
    assert count == 30 and np.allclose(got, [9 + i / 2 for i in range(30)], atol=0.6)
    got, count = read(tmp / "draft" / rows[last]["draft"], 60)
    assert count == 60 and got[-1] == pytest.approx(38.5, abs=0.6)
    assert not list((tmp / "draft/assets").glob("*.mp4"))
    result, timeline, out = compiled(setup, board, "both", font=font)
    assert result["draft"] and sha256(out / timeline["shots"][0]["video"]["path"]) == sha256(tmp / "a.mp4")


def test_loop_hold_and_overlap_tails(setup):
    ledger, _, tmp = setup
    board = plan(setup, "loop", clips={"take": {"start": 5, "end": 15, "fit": "loop"}})
    _, timeline, _ = compiled(setup, board, "loop-out")
    assert timeline["shots"][0]["video"]["loop"] == {"frames": [5, 15], "crossfade_frames": 0}
    board = plan(setup, "hold", clips={"take": {"start": 5, "end": 15, "fit": "hold"}})
    _, timeline, out = compiled(setup, board, "hold-out")
    got, count = read(out / timeline["shots"][0]["video"]["path"], 30)
    # The file continues after frame 14, so the hold is written into a prepared clip.
    assert count == 30 and got[9:] == pytest.approx([14] * 21, abs=0.6)
    exact = plan(setup, "exact", clips={"take": {"start": 9, "speed": 0.5}})
    assert boards.check(ledger, exact)["errors"] == 0
    compiled(setup, exact, "cut")
    edit = {"base": exact["digest"], "changes": [{"id": exact["shots"][0]["id"], "clip": {"start": 10, "end": 40, "speed": 1}}]}
    boards.revise(ledger, exact, edit, tmp / "edge", "末尾まで使う")
    edge = boards.read_board(tmp / "edge")
    assert boards.check(ledger, edge)["errors"] == 0
    with pytest.raises(PipelineError, match="4 コマ足りません"):
        compiled(setup, edge, "tail", xfade_frames=4)


def test_still_range_holds_one_frame(setup):
    still = [{"id": "q", "kind": "still", "start": 60, "end": 120, "panel": "C", "intent": "止める"}]
    board = plan(setup, "still", ranges=still, clips={"take": {"start": 25, "fit": "hold"}})
    assert boards.check(setup[0], board)["errors"] == 0
    _, timeline, out = compiled(setup, board, "still-out")
    spec = load(out / timeline["shots"][2]["spec"])
    with Image.open(out / spec["assets"]["base"]) as image:
        assert index_of(np.asarray(image)) == pytest.approx(25, abs=0.6)


# Source frames of the first shot (30 frames from the start) for each setting.
DRAWN = {
    "hold": ({"start": 5, "end": 15, "fit": "hold"}, lambda i: min(5 + i, 14)),
    "slow": ({"start": 5, "speed": 0.5, "fit": "hold"}, lambda i: 5 + i / 2),
    "slow-hold": ({"start": 5, "end": 15, "speed": 0.5, "fit": "hold"}, lambda i: min(5 + i / 2, 14)),
    "fast-hold": ({"start": 5, "end": 15, "speed": 2, "fit": "hold"}, lambda i: min(5 + i * 2, 14)),
    "loop": ({"start": 5, "end": 15, "fit": "loop"}, lambda i: 5 + i % 10),
    "slow-loop": ({"start": 5, "end": 15, "speed": 0.5, "fit": "loop"}, lambda i: 5 + (i / 2) % 10),
    "whole": ({"fit": "hold"}, lambda i: i),
}


@pytest.mark.parametrize("name", DRAWN)
@pytest.mark.parametrize("lyrics", [False, True])
def test_rendered_frames_are_the_chosen_source_frames(setup, name, lyrics):
    from pathlib import Path

    from PIL import ImageFont

    from mv_pipeline.fx import sequence

    row, expected = DRAWN[name]
    tmp = setup[2]
    board = plan(setup, name, clips={"take": row},
                 lyrics=[{"id": "a", "start_s": 0.2, "end_s": 1.0, "text": "Light"}])
    options = {}
    if lyrics:
        face = ImageFont.load_default(12)
        if not hasattr(face, "font_bytes"):
            pytest.skip("Pillow に内蔵の書体がありません")
        (tmp / "test.ttf").write_bytes(face.font_bytes)
        options["font"] = tmp / "test.ttf"
    _, _, out = compiled(setup, board, "out", **options)
    run = Path(sequence.render_run(out / "timeline.json", tmp / "render")["run_dir"])
    found, _ = read(next(run.glob("*.mp4")), 30)
    assert found == pytest.approx([expected(i) for i in range(30)], abs=0.8)


@pytest.mark.parametrize("lyrics", [False, True])
def test_burn_tail_needs_real_frames_with_and_without_a_font(setup, lyrics):
    """strict の動画がカットの境目で終わると、焼き込みの間に描くコマが無い。"""
    ledger, analysis, tmp = setup
    options = {}
    if lyrics:
        from PIL import ImageFont

        face = ImageFont.load_default(12)
        if not hasattr(face, "font_bytes"):
            pytest.skip("FreeType のない Pillow")
        (tmp / "test.ttf").write_bytes(face.font_bytes)
        options["font"] = tmp / "test.ttf"

    def board(name, start):
        data = story(
            clips={"take": {"start": start}},
            effects={"burnt": {"transition": {"type": "burn", "duration_s": 0.1}}},
            lyrics=[{"id": "a", "start_s": 0.2, "end_s": 0.9, "text": "Light"}],
        )
        data["panels"][1]["fx"] = "burnt"
        data["panels"][2]["assets"] = ["still"]
        boards.plan(ledger, data, analysis, tmp / name)
        return boards.read_board(tmp / name)

    edge = board("edge", 10)
    assert boards.check(ledger, edge)["errors"] == 0
    with pytest.raises(PipelineError, match="3 コマ足りません"):
        compiled(setup, edge, "edge-out", **options)
    assert not (tmp / "edge-out").exists()
    _, timeline, _ = compiled(setup, board("room", 7), "room-out", **options)
    assert timeline["shots"][1]["transition_in"]["type"] == "burn"
