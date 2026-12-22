"""Local director, cast references, source geometry and executable handoffs."""

import json
from pathlib import Path

import pytest
from PIL import Image
from test_story import build, detailed, reseal, scene, timing

from mv_pipeline import cli
from mv_pipeline.audio import grid
from mv_pipeline.io import PipelineError, atomic_json, sha256
from mv_pipeline.mouth_track import MouthTrack
from mv_pipeline.story import boards, changes, direction, refine, score, world
from mv_pipeline.story.common import load
from mv_pipeline.story.compiler import compile_board

pytest_plugins = ("test_story",)


def single():
    data = scene()
    data["anchors"] = [{"id": "middle", "intent": "境", "frame": 120}]
    data["ranges"] = []
    data["panels"] = data["panels"][:1]
    data["panels"][0].update(assets=["past", "crop"])
    return data


def test_static_limits_recompute_energy_and_keep_user_intent(ledger, tmp_path):
    data = single()
    data["director"] = {"eras": {"past": {"hooks": [], "moves": ["hold"]}}}
    track = reseal(timing(), rms=[0.1] * 120 + [0.95] * 120, onset=[1] * 240)
    board = build(ledger, tmp_path / "board", data, track)
    report = boards.check(ledger, board)
    assert not report["errors"] and "directions" not in boards.summary(report)
    scoped = changes.excerpt(board, report, 0, 1)
    assert set(scoped["directions"]) == {board["shots"][0]["id"]}
    assert {r["band"] for r in report["directions"].values()} == {"low", "peak"}
    child, _ = refine.prepare(ledger, board)
    assert all(s["move"] == "hold" for s in child["shots"])
    shot = board["shots"][0]
    assert shot["fx"] == "none"
    shot.update(fx="accent", level_mean=1)
    tampered = boards.check(ledger, reseal(board))
    assert any(f["code"] == "director_limit" and f["band"] == "low" for f in tampered["findings"])
    data["panels"][0].update(move="push_in", hooks=["fire"])
    explicit = boards.prepare(ledger, data, track)
    assert explicit["shots"][0]["move"] == "push_in"
    errors = [v for v in boards.check(ledger, explicit)["findings"] if v["code"] == "director_limit"]
    assert {r["field"] for r in errors} == {"moves", "hooks"}
    assert all(r["status"] == "error" for r in errors)
    data["director"]["bands"] = {"low": {"hooks": ["fire"]}}
    with pytest.raises(PipelineError, match="許可範囲"):
        boards.prepare(ledger, data, track)


@pytest.mark.parametrize(("value", "band"), [(0.19, "low"), (0.2, "mid"), (0.55, "high"), (0.85, "peak")])
def test_director_edges(value, band):
    assert direction.limits({}, "past", [value] * 2, 0, 2)["band"] == band


@pytest.mark.parametrize("mode", ("rotate", "fixed", "section", "seeded"))
def test_cast_reproducible_and_preserved_by_refinement(mode, ledger, tmp_path):
    data = single()
    panel = data["panels"][0]
    panel["cast"] = {"mode": mode, "references": "all", "refs": {"past": ["sheet"], "crop": ["sheet"]}}
    if mode == "seeded":
        panel["cast"]["seed"] = 7
    music = detailed()
    music["structure"]["sections"] = [
        {"start": 0, "end": 120, "strength": 0.5},
        {"start": 120, "end": 240, "strength": 0.5},
    ]
    music = reseal(music)
    board = build(ledger, tmp_path / "board", data, music)
    assert boards.prepare(ledger, data, music)["digest"] == board["digest"]
    child, report = refine.prepare(ledger, board)
    assets = [s["asset"] for s in board["shots"]]
    assert [s["asset"] for s in child["shots"]] == assets
    assert not report["errors"] and all("sheet" in deps for deps in report["dependencies"].values())
    if mode == "rotate":
        assert assets == [["past", "crop"][i % 2] for i in range(len(assets))]
    if mode == "fixed":
        assert set(assets) == {"past"}
    if mode == "section":
        assert assets == ["past" if s["start"] < 120 else "crop" for s in board["shots"]]
        with pytest.raises(PipelineError, match="structure"):
            boards.prepare(ledger, data, timing())
    board["shots"][0]["asset"] = "untested"
    assert any(i["code"] == "cast_binding" for i in boards.check(ledger, reseal(board))["findings"])


def test_cast_requires_reference_and_preserves_pins(ledger):
    data = single()
    panel = data["panels"][0]
    panel["cast"] = {"mode": "fixed", "references": "all"}
    with pytest.raises(PipelineError, match="参照画像"):
        boards.prepare(ledger, data, timing())
    panel["refs"] = ["sheet"]
    data["anchors"][0]["asset"] = "crop"
    board = boards.prepare(ledger, data, timing())
    pinned = next(s for s in board["shots"] if s["start"] == 120)
    assert pinned["asset"] == "crop"
    assert not boards.check(ledger, board)["errors"]
    data["anchors"][0]["asset"] = "untested"
    assert boards.check(ledger, boards.prepare(ledger, data, timing()))["errors"]


def test_all_cast_members_need_a_matching_reference():
    panel = {
        "id": "p",
        "subjects": ["a", "b"],
        "assets": ["duet"],
        "cast": {"mode": "fixed", "references": "all", "refs": {"duet": ["first"]}},
    }
    assets = {
        "duet": {"subjects": ["a", "b"], "kind": "image"},
        "first": {"subjects": ["a"], "kind": "sheet"},
        "second": {"subjects": ["b"], "kind": "sheet"},
    }
    with pytest.raises(PipelineError, match="参照画像"):
        direction.validate_panel(panel, {}, assets, {}, {"a", "b"})
    panel["refs"] = ["second"]
    direction.validate_panel(panel, {}, assets, {}, {"a", "b"})


def test_geometry_projects_source_to_output_and_refuses_partial_tracks(rehearsal, ledger, tmp_path):
    from mv_pipeline.fx import draft_input

    data = single()
    data["panels"][0].update(move="pan_right", cast={"mode": "rotate"}, refs=["sheet"])
    data["geometry"] = {
        k: {"faces": [[0.1, 0.2, 0.5, 0.6]], "mouth": [x, 0.5, 0.1, 15]} for k, x in (("past", 0.3), ("crop", 0.7))
    }
    wav, font = tmp_path / "song.wav", tmp_path / "font.ttf"
    board = build(ledger, tmp_path / "board", data, load(tmp_path / "track.json"))
    out = tmp_path / "export"
    result = compile_board(ledger, board, wav, out, font=font, provisional=True)
    plan = draft_input.prepare(out / "material")
    assert all(c.source_avoid for c in plan.cuts)
    assert load(out / "shot-0001.json")["faces"] == [{"box": [0.1, 0.2, 0.5, 0.6], "estimated": True}]
    track = MouthTrack(load(out / result["mouth_track"]), fps=30, frames=240)
    assert track.sample(0).x > track.sample(plan.cuts[0].end - 1).x
    assert track.sample(plan.cuts[1].start).x > track.sample(0).x
    assert track.sample(239).angle == 15
    records = load(out / result["bindings"])
    assert all("sheet" in s["dependencies"] for s in records["shots"].values())
    data["geometry"].pop("crop")
    partial = boards.prepare(ledger, data, load(tmp_path / "track.json"))
    other = tmp_path / "partial"
    result = compile_board(ledger, partial, wav, other, provisional=True)
    assert result["mouth_track"] is None
    mouth = load(other / result["bindings"])["mouth"]
    assert mouth["track"] is None and mouth["review"][0]["reason"] == "missing"
    rest = MouthTrack(load(other / "material" / mouth["partial"]), fps=30, frames=240)
    shown = [rest.sample(i) is not None for i in range(240)]
    for shot in partial["shots"]:
        assert set(shown[shot["start"] : shot["end"]]) == {shot["asset"] == "past"}
    data["geometry"]["past"]["sha256"] = "1" * 64
    with pytest.raises(PipelineError, match="SHA-256"):
        boards.prepare(ledger, data, timing())


def test_section_prepare_requests_structure_only_for_new_analysis(rehearsal, tmp_path, capsys):
    pytest.importorskip("soundfile")
    data = single()
    data["panels"][0]["cast"] = {"mode": "section"}
    atomic_json(tmp_path / "brief.json", data)
    assert cli.main(rehearsal("fresh", "--provisional", "--auto-place")) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["auto_placement"]["review"] == 2
    assert load(tmp_path / "fresh/music.json")["structure"]["sections"]
    assert cli.main(rehearsal("reuse", "--analysis", tmp_path / "track.json", "--provisional")) != 0
    assert not (tmp_path / "reuse").exists()


def test_timeline_stages_exif_and_alpha_without_altering_originals(rehearsal, tmp_path):
    from mv_pipeline.fx import draft_input

    src = tmp_path / "past.png"
    image = Image.new("RGBA", (90, 160), (255, 0, 0, 0))
    image.putpixel((0, 0), (255, 255, 255, 128))
    exif = Image.Exif()
    exif[0x0112] = 6
    image.save(src, exif=exif)
    root = tmp_path / "reoriented"
    world.propose(root, tmp_path / "world.json", "登録")
    world.decide(root, 1, "accept", "確認")
    ledger = world.Ledger(root)
    data = single()
    data["panels"][0]["cast"] = {"mode": "fixed"}
    board = boards.prepare(ledger, data, load(tmp_path / "track.json"))
    out = tmp_path / "compiled"
    compile_board(ledger, board, tmp_path / "song.wav", out, provisional=True, font=tmp_path / "font.ttf")
    original = draft_input.prepare(out / "material").cuts[0].image
    assert sha256(original) == sha256(src) and len(list(out.glob("plate-*.png"))) == 1
    with Image.open(out / load(out / "shot-0001.json")["assets"]["base"]) as staged:
        assert staged.size == (160, 90)
        assert staged.getpixel((0, 0)) == (0, 0, 0)
        assert staged.getpixel((159, 0)) == (128, 128, 128)


def test_compile_replays_boundaries_clocks_and_assets(rehearsal, ledger, tmp_path, capsys):
    from mv_pipeline.fx import draft_input, sequence_spec

    wav, font = tmp_path / "song.wav", tmp_path / "font.ttf"
    track = load(tmp_path / "track.json")
    b = build(ledger, tmp_path / "plan", analysis=track)
    g, h = tmp_path / "grid.json", tmp_path / "hits.json"
    beats = [0.25 + i / 2 for i in range(16)]
    provenance = {"sha256": sha256(wav)}
    atomic_json(
        g,
        {"schema_version": grid.SCHEMA, "audio": provenance, "beats_s": beats, "downbeats": beats[::4], "bpm": 120},
    )
    atomic_json(
        h,
        {
            "schema_version": "audio-hits/0.1",
            "audio": provenance,
            "grid": {"sha256": sha256(g)},
            "strong": [{"t": 0.75, "strength": 1.2}],
            "settings": {"onsets": {"shift_ms": 18.7}},
            "onsets": [{"t": 3.999, "strength": 0.6}, {"t": 4, "strength": 0.6}, {"t": 8.004, "strength": 1}],
        },
    )
    out = tmp_path / "pkg"
    args = [
        ledger.root,
        tmp_path / "plan",
        wav,
        out,
        "--font",
        font,
        "--grid",
        g,
        "--hits",
        h,
        "--dance",
        "--provisional",
        "--xfade-frames",
        "5",
    ]
    assert cli.main(["--response-json", "story", "compile", *map(str, args)]) == 0
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["round_trip"] and result["provisional"] and result["dance"] == "job.json"
    receipt = load(out / "compile.json")
    assert receipt["board"] == b["digest"] and not receipt["suggested_fx_applied"]
    assert all(sha256(out / p) == h for p, h in receipt["files"].items())
    sync = load(out / "sync.json")
    # The first beat at 0.25 s belongs to frame 7, with nearest marker 8. Generation
    # backfills a whole bar, then trims [52,292) out of a 20-beat, 300-frame take.
    assert sync["dance"] == {"frames": 300, "take_frames": [52, 292], "max_beat_error_frames": 0.5}
    assert sync["events"]["beats"][0] == {"t": 0.25, "frame": 7, "shot": b["shots"][0]["id"]}
    assert load(out / "beats.json") == {"beats_s": beats, "downbeats": beats[::4]}
    job = load(out / result["dance"])
    assert job["fps"] == [30, 1] and job["score"]["beats"] == len(job["score"]["accents"]) == 20
    assert job["score"]["bpm"] == 120
    assert [x["frame"] for x in sync["events"]["onsets"]] == [119, 120]
    assert result["excluded_hits"] == 1 and sync["excluded"][0]["reason"] == "shift_past_end"
    assert sync["events"]["onsets"][0]["shot"] != sync["events"]["onsets"][1]["shot"]
    assert load(out / "job.json")["score"]["accents"][5] == 1
    spec = sequence_spec.load_timeline(out / "timeline.json")
    cuts = draft_input.prepare(out / "material").cuts
    assert not spec.warnings and spec.data["beats"]["beats"] == beats
    assert any(s["xfade_frames"] == 5 for s in sync["shots"])
    for shot, row, cut in zip(b["shots"], spec.data["shots"], cuts, strict=True):
        assert shot["start"] == round(row["start"] * 30) == cut.start
        assert shot["end"] == round(row["end"] * 30) == cut.end
        if shot["start"] in (90, 120):
            assert row["transition_in"]["type"] == "cut"
    lighter = tmp_path / "other"
    compile_board(ledger, b, wav, lighter, provisional=True, render_seed=1)
    assert not (lighter / "material/lyrics.json").exists()
    assert load(lighter / "shot-0001.json")["seed"] != load(out / "shot-0001.json")["seed"]
    assert load(lighter / "sync.json")["events"] == {}
    with pytest.raises(PipelineError, match="新しい"):
        compile_board(ledger, b, wav, out, provisional=True)


def test_frame_assignment_and_pulses_do_not_cross_cuts_or_fades():
    assert all(score._frame(f / 30, 30) == f for f in range(3600))
    assert score._frame(2.0 - 1e-10, 30) == 59
    shot = {"id": "s", "asset": "a", "fx": "accent", "move": "push_in", "ranges": [], "start": 60, "end": 90}
    board = {"brief": {"panels": []}, "music": {"fps": 30}, "shots": [shot]}
    events = {"beats": [{"shot": "s", "t": 2.08}, {"shot": "s", "t": 2.95}]}
    events["strong"] = [{"t": 1.99, "strength": 1}, {"t": 3.0, "strength": 1}]
    assert not score.pulse_sections(board, events, {}, 0.01)
    events["strong"] = [{"t": 2.01, "strength": 1}]
    assert not score.pulse_sections(board, events, {"s": 2}, 0.01)
    assert score.pulse_sections(board, events, {}, 0.01)[0]["start"] == 63


def test_pulse_requires_intent_and_active_beats(rehearsal, ledger, tmp_path):
    from mv_pipeline.fx.sequence_spec import load_timeline

    wav, music = tmp_path / "song.wav", load(tmp_path / "track.json")
    music = reseal(music, rms=[0.9] * 240)
    data = single()
    data["director"] = {}
    board = boards.prepare(ledger, data, music)
    board["shots"][0]["fx"] = "accent"
    board = reseal(board)
    g, h = tmp_path / "grid.json", tmp_path / "hits.json"
    audio = {"sha256": sha256(wav)}
    atomic_json(g, {"schema_version": grid.SCHEMA, "audio": audio, "beats_s": [0, 0.5, 1], "downbeats": [0]})
    atomic_json(
        h,
        {
            "schema_version": "audio-hits/0.1",
            "audio": audio,
            "strong": [{"t": 0.55, "strength": 0.9}],
            "onsets": [],
        },
    )
    out = tmp_path / "animation"
    res = compile_board(ledger, board, wav, out, provisional=True, grid_path=g, hits_path=h, accent_pulse=0.01)
    assert res["pulse_beats"] == 1 and res["suggested_fx_applied"]
    assert load_timeline(out / "timeline.json").data["pulse"]["sections"] == [[16 / 30, 31 / 30]]
    board["brief"]["director"] = {"eras": {"past": {"moves": ["hold"]}}}
    blocked = compile_board(
        ledger, reseal(board), wav, tmp_path / "blocked", provisional=True, grid_path=g, accent_pulse=0.01
    )
    assert blocked["warnings"] and not blocked["suggested_fx_applied"]


def test_compile_refuses_mismatched_inputs_and_partial_outputs(rehearsal, ledger, tmp_path):

    wav = tmp_path / "song.wav"
    b = build(ledger, tmp_path / "p", analysis=load(tmp_path / "track.json"))
    g, h, out = tmp_path / "g", tmp_path / "h", tmp_path / "out"
    provenance = {"sha256": sha256(wav)}
    atomic_json(
        g,
        {
            "schema_version": grid.SCHEMA,
            "audio": provenance,
            "beats_s": [0, 0.5, 1.1],
            "downbeats": [0],
            "bpm": 120,
        },
    )
    atomic_json(
        h,
        {
            "schema_version": "audio-hits/0.1",
            "audio": provenance,
            "strong": [{"t": 8, "strength": 0.5}],
            "onsets": [],
        },
    )
    for message, opts in [
        ("provisional", {"provisional": False}),
        ("半コマ", {"dance": True, "grid_path": g}),
        ("grid", {"dance": True}),
        ("時刻", {"hits_path": h}),
        ("xfade", {"xfade_frames": 1000}),
        ("seed", {"render_seed": -1}),
    ]:
        with pytest.raises(PipelineError, match=message):
            compile_board(ledger, b, wav, out, **{"provisional": True, **opts})
        assert not out.exists()
    atomic_json(h, {**load(h), "grid": {"sha256": "0" * 64}})
    with pytest.raises(PipelineError, match="--grid"):
        compile_board(ledger, b, wav, out, provisional=True, hits_path=h, grid_path=g)
    assert not out.exists()


def _local_target(tmp_path):
    import numpy as np

    folder = tmp_path / "target_rig"
    folder.mkdir()
    limbs = "Clavicle UpperArm Forearm Hand Thigh Shin Foot Toe".split()
    fingers = [f"{digit}{n}" for digit in "Thumb Index Middle Ring Little".split() for n in (1, 2)]
    names = ["Root", "Hips", "Spine", "Chest", "Neck", "Head"]
    names.extend(f"{part}.{side}" for side in ("R", "L") for part in [*limbs, *fingers])
    names.extend(["Cloth.00", "Ribbon"])
    sole = np.array([[0, -0.1, 0], [-0.11, -0.1, 1]])
    bind = dict(names=np.array(names), rest=np.arange(len(names) * 3).reshape(-1, 3) / 100, L=sole, R=sole)
    profile = dict(
        wrist_alignment="camera", clavicle_limit_deg=9, arm_clearance={"hand_radius_m": 0.02},
        panels=["Cloth.00"], followers={"Ribbon": 1},
    )
    np.savez_compressed(folder / "body.npz", **bind)
    atomic_json(folder / "tune.json", profile)
    spec = dict(bind="body.npz", profile="tune.json", pixels=[320, 180], camera=[300, 1, 89.5, 159.5, 2.8])
    source = folder / "target.json"
    atomic_json(source, spec)
    return source, spec, bind, profile


def test_story_compile_stages_a_relocatable_dance_target_or_nothing(rehearsal, ledger, tmp_path, capsys):
    import shutil

    wav, g = tmp_path / "song.wav", tmp_path / "grid.json"
    board, out = tmp_path / "board", tmp_path / "out"
    build(ledger, board, analysis=load(tmp_path / "track.json"))
    beats = [0.25 + i / 2 for i in range(16)]
    atomic_json(g, {"schema_version": grid.SCHEMA, "audio": {"sha256": sha256(wav)}, "beats_s": beats,
                    "downbeats": beats[::4], "bpm": 120})
    spec, target, _, _ = _local_target(tmp_path)
    settings = {k: sha256(spec.parent / target[k]) for k in ("bind", "profile")}
    target.update({f"{k}_sha256": v for k, v in settings.items()})
    args = ["--response-json", "story", "compile", *map(str, (ledger.root, board, wav, out)),
            "--provisional", "--grid", str(g), "--dance-target", str(spec)]
    for broken in [
        {"profile": "../brief.json"}, {"bind": "tune.json"}, {"profile_sha256": None},
        {"bind_sha256": "0" * 64}, {"camera": [1, 1, 1, 1, False]}, {"camera": [0, 1, 1, 1, 1]},
        {"camera": [10**400, 1, 1, 1, 1]}, {"pixels": [180, 320]}, {"pixels": [320.0, 180]}, {"send": 1},
        {"framing": None}, {"framing": {"margin_px": 90}}, {"framing": {"margin_px": -1}},
        {"framing": {"margin_px": 4, "threshold_px": False}}, {"framing": {"margin": 0.1}},
    ]:
        atomic_json(spec, {**target, **broken})
        assert cli.main(args) == 1
        assert not out.exists()
        capsys.readouterr()
    atomic_json(spec, target)
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["result"]["dance"] == "job.json"
    copy = tmp_path / "moved"
    shutil.copytree(out, copy)
    job, sync = load(copy / "job.json"), load(copy / "sync.json")["dance"]
    assert job["camera"] == target["camera"] and job["pixels"] == [320, 180]
    assert job["inputs"] == {"bind": "target/bind.npz", "profile": "target/profile.json"}
    assert sync["target"] == {
        "inputs_sha256": settings,
        "settings_sha256": sha256(spec),
        "wrist_alignment": "camera",
        "clavicle_limit_deg": 9,
        "executed": False,
        "joints": 44,
    }
    receipt = load(copy / "compile.json")
    for key, name in job["inputs"].items():
        assert settings[key] == sha256(copy / name) == receipt["files"][name]
    assert str(tmp_path) not in str(job)
    assert "framing" not in job

    # One job with trim and shot durations, without a second cut list or an extra sidecar.
    atomic_json(spec, {**target, "framing": {"margin_px": 8}})
    hinted = tmp_path / "hinted"
    compile_board(ledger, boards.read_board(board), wav, hinted, grid_path=g, dance_target=spec, provisional=True)
    updated = load(hinted / "job.json")
    # The separate Terpsichore suite executes this exact contract with a synthetic bind.
    golden = Path(__file__).resolve().parents[1] / "tools/terpsichore/tests/data/story_job.json"
    assert updated == load(golden)
    framing = updated.pop("framing")
    assert updated == job
    assert framing["offset_frames"] == 52 and framing["threshold_px"] == 0 and framing["margin_px"] == 8
    assert [v["id"] for v in framing["shots"]] == [s["id"] for s in load(copy / "sync.json")["shots"]]
    assert [v["frames"] for v in framing["shots"][:2]] == [90, 30]
    cursor = framing["offset_frames"]
    for piece, cut in zip(framing["shots"], load(copy / "sync.json")["shots"], strict=True):
        assert cursor == 52 + cut["start"]
        cursor += piece["frames"]
        assert cursor == 52 + cut["end"]
    assert cursor == 292
    assert load(hinted / "sync.json")["dance"]["take_frames"] == [52, 292]
    assert load(hinted / "compile.json")["files"].keys() == receipt["files"].keys()


@pytest.mark.parametrize(
    "case",
    ["object", "duplicate", "shape", "nan", "missing", "collapsed", "bad_sole", "unknown", "unused",
     "bad_pivot", "edits", "guide", "guard_off", "repeat", "bad_follow", "zero_arm", "bad_ids", "bad_zip"],
)
def test_target_rejects_incompatible_bind_and_profiles(tmp_path, case):
    import numpy as np

    from mv_pipeline.story.dance_target import attach

    source, _, bind, profile = _local_target(tmp_path)
    if case == "object":
        bind["extra"] = np.array([None])
    if case == "duplicate":
        bind["names"][0] = bind["names"][1]
    if case == "shape":
        bind["rest"] = bind["rest"][:-1]
    if case == "nan":
        bind["rest"][2, 0] = np.nan
    if case == "missing":
        del bind["names"]
    if case == "collapsed":
        bind["rest"][7] = bind["rest"][6]
    if case == "zero_arm":
        bind["rest"][8] = bind["rest"][7]
    if case == "bad_sole":
        bind["L"][0, 2] = -1
    if case == "bad_ids":
        bind["pelvis_edits"] = np.array([[81, 0, 0, 0]])
    if case == "unknown":
        profile["extra"] = True
    if case == "unused":
        profile["panels"] = []
    if case == "bad_pivot":
        profile["pivot"] = {"L": {"frames": [0, 100]}}
    if case == "edits":
        profile["arm_edits"] = [{"axis": "x", "bone": "Head", "angle": 0, "frames": [1, 2, 4, 7]}]
    if case == "guide":
        profile["arm_clearance"] = {"chest_spheres": [[0, 0, 1, -0.1]]}
    if case == "guard_off":
        profile["clavicle_limit_deg"] = 0
    if case == "repeat":
        profile["panels"] = ["Cloth.00", "Cloth.00"]
    if case == "bad_follow":
        profile["followers"] = {"Ribbon": 99}
    np.savez(source.parent / "body.npz", **bind)
    if case == "bad_zip":
        (source.parent / "body.npz").write_bytes(b"not a zip")
    atomic_json(source.parent / "tune.json", profile)
    with pytest.raises(PipelineError):
        attach({}, source, [320, 180], tmp_path, 80)
