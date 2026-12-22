"""Fixed expectations at file boundaries. Run both consumers, not just their serializers."""

import json
import math
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest
from PIL import Image
from test_story import build, scene

from mv_pipeline import cli
from mv_pipeline.audio import grid
from mv_pipeline.io import PipelineError, atomic_json, sha256
from mv_pipeline.story import delivery, music, score, world
from mv_pipeline.story.common import load
from mv_pipeline.story.compiler import compile_board

pytest_plugins = ("test_story",)


def _grid(tmp_path, times, down, **attrs):
    path = tmp_path / "grid.json"
    atomic_json(path, dict(schema_version=grid.SCHEMA, audio={"sha256": sha256(tmp_path / "song.wav")},
                           beats_s=times, downbeats=down, **attrs))
    return path


def test_audio_seconds_markers_and_containing_frames_are_distinct():
    # At 8 fps both exact ties round to an even marker. Events belong to the containing frame.
    at = [0, 0.1875, 0.3125, math.nextafter(0.5, 0), 0.5, 0.999]
    assert music.beat_frames(at, {"frames": 8, "fps": 8}) == [0, 2, 4]
    assert [score._frame(t, 8) for t in at] == [0, 1, 2, 3, 4, 7]
    for t, expected in ((2.05, [61, 62, 62]), (4.15, [124, 124, 125])):
        near = (math.nextafter(t, 0), t, math.nextafter(t, math.inf))
        assert [music.beat_frame(x, 30) for x in near] == expected
        assert [score._frame(x, 30) for x in near] == [expected[0]] * 3


def test_dance_accents_keep_one_sealed_marker_clock():
    beats = [0.05, 0.55, 1.05, 1.55, 2.05, 2.55, 3.05, 3.55]
    record = dict(schema_version=grid.SCHEMA, audio={"sha256": "song"}, bpm=120, beats_s=beats, downbeats=beats[::4])
    timing = dict(fps=30, frames=120, samples=32000, rate=8000, audio_sha256="song", grid=record, onset=[0] * 120)
    timing["onset"][62] = 0.99
    assert music.beat_frames(beats, timing) == [2, 16, 32, 46, 62, 76, 92, 106]
    for marker, accent in ((62, 0.99), (61, 0.75)):
        timing["beat_frames"] = [2, 16, 32, 46, marker, 76, 92, 106]
        timing["downbeat_frames"] = [2, marker]
        board = {"music": timing, "shots": [{"id": "A", "start": 0, "end": 120}]}
        bound, sync = score.bind(board)
        assert sync["events"]["beats"][4]["frame"] == 61
        job, _ = score.dance_job(timing, bound, sync["events"], [])
        assert job["score"]["accents"][8] == accent
        timing["downbeat_frames"] = [2, 61 if marker == 62 else 62]
        with pytest.raises(PipelineError, match="downbeat_frames"):
            score.bind(board)


@pytest.mark.parametrize("bpm,phase,n,fps,length,expected", [
    # BPM, first beat in seconds, annotated beats, fps, edit length, (offset, take frames, generated beats).
    (72, 0, 8, 24, 160, (0, 160, 8)),
    (72, Fraction(5, 24), 8, 60, 413, (188, 650, 13)),
    (144, Fraction(5, 48), 8, 30, 104, (47, 162, 13)),
    (220, Fraction(3, 44), 13, 24, 87, (25, 118, 18)),
    (40, Fraction(3, 8), 8, 24, 297, (135, 432, 12)),
])
def test_constant_clock_survives_serialization_and_sparse_bars(bpm, phase, n, fps, length, expected):
    beats = [float(phase + i * Fraction(60, bpm)) for i in range(n)]
    timing = {"fps": fps, "frames": length, "onset": [0] * length}
    for head in (0, 4):
        for metadata in ({}, {"bpm": bpm}):
            notes = []
            data = {"beats_s": beats, "downbeats": beats[head::4], **metadata}
            job, take = score.dance_job(timing, data, {"beats": [{"shot": "A"}] * n}, notes)
            start, end = take["take_frames"]
            assert job["score"]["bpm"] == bpm
            assert (start, take["frames"], job["score"]["beats"]) == expected
            assert end - start == length and end <= take["frames"]
            assert bool(notes) == bool(head)


def test_beat_to_frame_matrix_against_exact_rational_clock():
    # 3,264 inputs, including non-terminating periods. The oracle has no serialized floats.
    tempi = (40, 60, 72, 73.882, 90, 96, 97, 110, 120, 128, 144, 150, 176, 179, 180, 210, 220)
    for bpm, n, fps in product(tempi, (8, 13, 16, 61), (24, 25, 30, 60)):
        period = 60 / Fraction(str(bpm))
        for phase in (0, period / 4, period / 2):
            beats = [float(phase + i * period) for i in range(n)]
            length = math.ceil((phase + n * period) * fps)
            offset = round((4 * period - phase) * fps) if phase else 0
            count = math.ceil((offset + length) / (period * fps))
            expected = ([offset, offset + length], round(count * period * fps), count)
            timing = {"fps": fps, "frames": length, "onset": [0] * length}
            for head, metadata in product((0, 4), ({}, {"bpm": bpm})):
                grid_data = {"beats_s": beats, "downbeats": beats[head::4], "beats_per_bar": 4,
                             "downbeat_phase": 0, "period_s": float(period), "phase_s": float(phase), **metadata}
                job, take = score.dance_job(timing, grid_data, {"beats": [{"shot": "A"}] * n}, [])
                actual = take["take_frames"], take["frames"], job["score"]["beats"]
                assert actual == expected, (bpm, phase, n, fps, head, metadata)


@pytest.mark.parametrize("bpm", [39.99999, 220.00001])
def test_dance_bpm_just_beyond_limit_is_still_rejected(bpm):
    beats = [i * 60 / bpm for i in range(4)]
    for metadata in ({}, {"bpm": bpm}):
        with pytest.raises(PipelineError, match="40〜220"):
            score.dance_job({"fps": 24}, {"beats_s": beats, "downbeats": [0], **metadata}, {}, [])


def test_fractional_beat_period_keeps_half_frame_limit_and_beat_number():
    # 180 BPM at 25 fps is 25/3 frames per beat. Keep the test independent of float accumulation.
    beats = [i / 3 for i in range(60)]
    data = dict(bpm=180, beats_s=beats, downbeats=beats[::4])
    timing = dict(fps=25, frames=500, onset=[0] * 500)
    events = {"beats": [{"shot": "A"}] * len(beats)}
    beats[22] = 22 / 3 + 0.5 / 25
    _, take = score.dance_job(timing, data, events, [])
    assert take == {"frames": 500, "take_frames": [0, 500], "max_beat_error_frames": 0.5}
    beats[22] = 22 / 3 + 0.500002 / 25
    with pytest.raises(PipelineError, match="第23拍.*0.500002コマ"):
        score.dance_job(timing, data, events, [])


def test_dance_clock_reports_first_broken_beat_before_copying_material(rehearsal, ledger, tmp_path, monkeypatch):
    board = build(ledger, tmp_path / "board", analysis=load(tmp_path / "track.json"))
    wav, out = tmp_path / "song.wav", tmp_path / "pkg"
    beats = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.51, 7.04, 7.6]
    g = _grid(tmp_path, beats, beats[::4], bpm=120)
    owner = next(s["id"] for s in board["shots"] if s["start"] <= 211 < s["end"])

    def forbidden(*args, **kwargs):
        pytest.fail("rejected dance clock must not copy materials")

    with monkeypatch.context() as patch:
        patch.setattr(delivery, "write_cuts", forbidden)
        with pytest.raises(PipelineError, match="半コマ.*第15拍.*7.040000秒.*1.200000コマ.*第16拍.*3.000000コマ") as exc:
            compile_board(ledger, board, wav, out, provisional=True, dance=True, grid_path=g)
        assert owner in str(exc.value)
        assert not out.exists()
    assert compile_board(ledger, board, wav, out, provisional=True, grid_path=g)["dance"] is None
    assert not (out / "job.json").exists()
    assert load(out / "beats.json")["beats_s"] == beats


MEASURED = [0.25, 0.75, 1.25, 1.75, 2.25, 2.7, 3.12, 3.52, 3.9, 4.28, 4.68, 5.12, 5.6, 6.12, 6.7, 7.35]


def test_measured_beats_are_passed_as_seconds_and_keep_the_bar(rehearsal, ledger, tmp_path):
    """一定の時計では止まる曲（途中で速まり、終わりで遅くなる）を、測った拍の秒のまま渡すこと。"""
    board = build(ledger, tmp_path / "board", analysis=load(tmp_path / "track.json"))
    wav, out = tmp_path / "song.wav", tmp_path / "pkg"
    g = _grid(tmp_path, MEASURED, MEASURED[::4], beats_per_bar=4)
    with pytest.raises(PipelineError, match="半コマ.*--dance-tempo measured"):
        compile_board(ledger, board, wav, out, provisional=True, dance=True, grid_path=g)
    with pytest.raises(PipelineError, match="--dance か --dance-target"):
        compile_board(ledger, board, wav, out, provisional=True, dance_tempo="measured", grid_path=g)
    result = compile_board(ledger, board, wav, out, provisional=True, dance=True, dance_tempo="measured", grid_path=g)
    job, take = load(out / "job.json"), load(out / "sync.json")["dance"]
    # The separate Terpsichore suite executes this exact contract.
    assert job == load(Path(__file__).resolve().parents[1] / "tools/terpsichore/tests/data/story_job_measured.json")
    offset, stop = take["take_frames"]
    before, after = take["tempo"]["extended_beats"]
    fps, times = job["fps"][0], job["score"]["beat_times"]
    assert "bpm" not in job["score"] and len(times) == job["score"]["beats"] + 1 == before + len(MEASURED) + after
    assert before == 4 and times[0] >= 0 and offset == math.ceil(1.75 * fps)          # 1 小節前の頭から始める
    assert times[before:before + 16] == pytest.approx([t + offset / fps for t in MEASURED], abs=1e-12)
    assert stop - offset == load(out / "sync.json")["frames"] and stop <= take["frames"] and take["max_beat_error_frames"] == 0
    assert [i for i, v in enumerate(job["score"]["accents"]) if v >= 0.75][:2] == [4, 8]    # 小節頭の強さは測った拍に付く
    assert any("前 4 拍・後 " in note for note in result["dance_notes"])


def test_measured_beats_reject_gaps_and_report_suspicious_ones():
    def make(beats, down=(), fps=30, length=120, **more):
        notes = []
        timing = {"fps": fps, "frames": length, "onset": [0] * length}
        data = {"beats_s": beats, "downbeats": list(down), **more}
        return *score.measured_dance_job(timing, data, {"beats": [{"shot": "A"}] * len(beats)}, notes), notes
    with pytest.raises(PipelineError, match="第3拍（1.000000秒、A）.*1.600000秒"):
        make([0, 0.5, 1, 2.6])
    with pytest.raises(PipelineError, match="2 拍以上"):
        make([0.5])
    with pytest.raises(PipelineError, match="小節の途中"):
        make([0, 0.5, 1, 1.5, 2, 2.5], down=[0, 1.5])
    _, _, notes = make([0, 0.5, 1, 2, 2.5])
    assert "第3・4拍" in notes[0]
    for bpm, fps, phase in product((40, 97, 143.7, 220), (24, 25, 30, 60), (0, 0.11, 0.3)):  # 端の丸めで足りない・余ることがない
        beats = [phase + i * 60 / bpm for i in range(9)]
        length = math.ceil((beats[-1] + 0.2) * fps)
        job, take, _ = make(beats, beats[::4], fps, length)
        times = job["score"]["beat_times"]
        assert take["frames"] == round(Fraction(str(times[-1])) * fps) >= take["take_frames"][1] == take["take_frames"][0] + length
        assert take["tempo"]["extended_beats"][0] == (4 if phase else 0) and times[0] < 1 / fps
        assert round(Fraction(str(times[-2])) * fps) < take["take_frames"][1]


def test_meter_change_and_incomplete_evidence(rehearsal, ledger, tmp_path):
    board = build(ledger, tmp_path / "board", analysis=load(tmp_path / "track.json"))
    wav, out = tmp_path / "song.wav", tmp_path / "mixed"
    beats = [i / 2 for i in range(16)]
    g = _grid(tmp_path, beats, [0, 2, 3.5, 5.5], bpm=120, beats_per_bar=4)
    with pytest.raises(PipelineError, match="小節頭.*4拍子.*第8拍.*3.500000秒"):
        compile_board(ledger, board, wav, out, provisional=True, grid_path=g, dance=True)
    assert not out.exists()
    for i, heads in enumerate(([], [0, 4], beats[::3])):
        pkg = tmp_path / f"p{i}"
        g = _grid(tmp_path, beats, heads, estimated=True, beats_per_bar=3 if i == 2 else 4)
        result = compile_board(ledger, board, wav, pkg, provisional=True, grid_path=g, dance=True)
        assert result["dance_notes"] == load(pkg / "compile.json")["warnings"]
        assert "テンポ変化は未確認" in result["dance_notes"][0]
        assert any("拍子" in x for x in result["dance_notes"]) == (i < 2)
        assert load(pkg / "job.json")["score"]["bpm"] == 120


@pytest.mark.parametrize("key,bad", [
    ("period_s", 500), ("phase_s", 250), ("downbeat_phase", 1),
    ("downbeat_phase", True), ("period_s", 0), ("phase_s", -0.001),
])
def test_reject_inconsistent_optional_grid_units_only_for_dance(rehearsal, ledger, tmp_path, key, bad):
    board = build(ledger, tmp_path / "board", analysis=load(tmp_path / "track.json"))
    wav, out = tmp_path / "song.wav", tmp_path / "pkg"
    times = [0.25 + i / 2 for i in range(16)]
    fields = dict(bpm=120, period_s=0.5, phase_s=0.25, beats_per_bar=4, downbeat_phase=0)
    fields[key] = bad
    g = _grid(tmp_path, times, times[::4], **fields)
    with pytest.raises(PipelineError, match=key):
        compile_board(ledger, board, wav, out, provisional=True, dance=True, grid_path=g)
    assert not out.exists()
    assert compile_board(ledger, board, wav, out, provisional=True, grid_path=g)["dance"] is None


@pytest.mark.parametrize("down", [[False], [1, 0], [0, 0], [0.51], [None], [[]]])
def test_downbeats_are_strictly_ordered_members_of_the_beat_clock(down):
    data = dict(schema_version=grid.SCHEMA, audio={"sha256": "test"}, beats_s=[0, 0.5, 1], downbeats=down)
    with pytest.raises(PipelineError, match="小節頭"):
        music._beats(data, "test", 2)


@pytest.mark.parametrize("move,initial,last", [
    ("hold", (1, 0, 0), (1, 0, 0)),
    ("push_in", (1, 0, 0), (1.07, 0, 0)), ("pull_out", (1.07, 0, 0), (1, 0, 0)),
    ("pan_right", (20 / 19, 1 / 38, 0), (20 / 19, -1 / 38, 0)),
    ("pan_left", (20 / 19, -1 / 38, 0), (20 / 19, 1 / 38, 0)),
    ("pan_down", (20 / 19, 0, 1 / 38), (20 / 19, 0, -1 / 38)),
    ("pan_up", (20 / 19, 0, -1 / 38), (20 / 19, 0, 1 / 38)),
])
def test_exif_to_placement_timeline_bindings_and_mouth(rehearsal, tmp_path, move, initial, last):
    from mv_pipeline.fx import camera, draft_input, spec
    from mv_pipeline.fx.draft_captions import effective_avoid_boxes
    from mv_pipeline.mouth_track import MouthTrack

    image = Image.new("RGB", (90, 160), (0, 0, 0))
    image.putpixel((0, 0), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6
    image.save(tmp_path / "past.png", exif=exif)
    root = tmp_path / "rotated"
    world.propose(root, tmp_path / "world.json", "登録")
    world.decide(root, 1, "accept", "確認")
    ledger = world.Ledger(root)
    data = scene()
    data["panels"] = data["panels"][:1]
    data["anchors"] = []
    data["ranges"] = []
    data["panels"][0].update(move=move)
    face = [0.25, 0.2, 0.5, 0.8]
    data["geometry"] = {"past": {"faces": [face], "mouth": [0.375, 0.5, 0.125, 15]}}
    for line in data["lyrics"]:
        line["section"] = "verse"
    board = build(ledger, tmp_path / "shots", data, load(tmp_path / "track.json"))
    out = tmp_path / "pkg"
    result = compile_board(ledger, board, tmp_path / "song.wav", out, provisional=True, font=tmp_path / "font.ttf",
                           auto_place=True, caption_rescue="fit-panel", panel_section=True)
    plan = draft_input.prepare(out / "material", layout=out / result["auto_placement"]["layout"])
    assert plan.cuts[0].source_size == (160, 90)
    assert plan.cuts[0].move == move
    assert all(line.section == "verse" for line in plan.lines)
    assert load(out / "placement.json")["panel_grouping"]["mode"] == "section"
    opened = spec.load_spec(out / "shot-0001.json").data
    with Image.open(out / opened["assets"]["base"]) as plate:
        assert plate.size == (160, 90) and plate.getpixel((159, 0)) == (255, 0, 0)
    view = camera.CameraPath(opened["camera"], opened["duration_s"], (320, 180), plate=(160, 90))
    assert opened["faces"][0]["box"] == face
    bindings = load(out / result["bindings"])
    assert bindings["board"] == board["digest"]
    assert bindings["mouth"]["track"] == "mouth-track.json"
    assert bindings["shots"][plan.cuts[0].id]["asset"] == "past"
    track = MouthTrack(load(out / result["mouth_track"]), fps=30, frames=240)
    # Reference geometry uses normalized edges. The mouth instead names a pixel centre.
    stop = plan.cuts[0].end - 1
    for i in (0, stop // 3, stop):
        p = i / stop
        zoom, dx, dy = (a * (1 - p) + b * p for a, b in zip(initial, last, strict=True))
        expected = [0.5 + (u - 0.5) * zoom + shift for u, shift in zip(face, [dx, dy] * 2, strict=True)]
        assert camera.screen_box(view, i / 30, face) == pytest.approx(expected, abs=1e-6)
        line = draft_input.Line("one", "Test", i / 30, (i + 1) / 30, i, i + 1, False)
        assert effective_avoid_boxes(plan, 0, line)[0][0] == pytest.approx(expected, abs=1e-6)
        sample = track.sample(i)
        assert (sample.x, sample.y, sample.width, sample.angle) == pytest.approx(
            (119.5 + 320 * dx - 40 * (zoom - 1), 89.5 + 180 * dy, 40 * zoom, 15)
        )


def test_prepare_keeps_one_editable_layout_and_separate_measurements(rehearsal, tmp_path, capsys):
    from mv_pipeline.fx.draft_input import prepare

    assert cli.main(rehearsal("quick", "--analysis", tmp_path / "track.json", "--provisional", "--auto-place",
                              "--caption-rescue", "panel", "--panel-gap-s", "0.5")) == 0
    out = tmp_path / "quick"
    choice = json.loads(capsys.readouterr().out)["result"]["auto_placement"]
    assert choice["panel_grouping"]["gap_s"] == 0.5
    assert choice == load(out / "sheet.json")["auto_placement"]
    assert choice["layout"] == "layout.json" and choice["report"] == "sheet/placement.json"
    assert (out / choice["report"]).is_file() and not (out / "sheet/auto-layout.json").exists()
    assert len(prepare(out / "material", layout=out / choice["layout"]).lines) == 2
