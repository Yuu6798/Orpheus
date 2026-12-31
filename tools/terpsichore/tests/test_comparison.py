"""Public tests use geometric examples and generated motion only."""

import csv
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from terpsichore.cli import main
from terpsichore.comparison import MATCH, TABLES, match_job, verify_match
from terpsichore.jobs import Job, read, write
from terpsichore.match_metrics import event_time
from terpsichore.match_points import HEADER, Sync, read_points
from terpsichore.motion import arrays, sha256
from terpsichore.pipeline import run
from terpsichore.priors import manual_visibility, observations


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def example(folder):
    # Translation and 2x resolution must cancel. A late local 3-4-5 movement must survive.
    for model, path in enumerate(("ref.csv", "render.csv")):
        with (folder / path).open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
            for i in range(10):
                y = [1, 0, 2, 7, 9, 10, 10, 10, 10, 10][max(0, i - model)]
                pts = {
                    "eye": (80, 20),
                    "ankle.L": (90, 120),
                    "ankle.R": (70, 120),
                    "hip.L": (70, 85),
                    "knee.L": (90, 85),
                    "knee.R": (70, 85),
                    "hip.R": (70, 65),
                    "wrist.L": (90 + (3 if i == 5 + model else 0), 66 + (4 if i == 5 + model else 0)),
                    "sole.L": (None, 120 + y),
                    "elbow.R": (50, 63),
                }
                if i == 7 and model:
                    pts["hip.L"] = (90, 65)
                if i == 8:
                    pts["hip.R"] = pts["knee.R"]  # undefined projected joint angle
                for k, (x, y) in pts.items():
                    method = "projected" if model else "visible"
                    if k == "sole.L":
                        method = "proxy"
                    if not model:
                        if k == "elbow.R":
                            method = "inferred"
                        if k == "knee.R" and i == 6:
                            method = "occluded"
                        if k == "eye" and i == 2:
                            method = "missing"
                            x = y = None
                    else:
                        x = 2 * x + 6 if x is not None else None
                        y = 2 * y + 12
                    writer.writerow([3 + 2 * i if model else 20 + i, k, method, x, y, ""])
    return {
        "schema_version": MATCH,
        "inputs": {"reference": "ref.csv", "model": "render.csv"},
        "source": {"fps": [24000, 1001], "pixels": [160, 180], "window": [20, 30], "url": "local:<private>"},
        "model": {"fps": [48000, 1001], "first_frame": 3, "pixels": [320, 360]},
        "calibration": [20, 23],
        "events": [
            {"id": "arm", "kind": "max", "signal": "wrist.L.x", "window": [23, 29], "tolerance": 1},
            {"id": "step", "kind": "return", "signal": "sole.L.y", "window": [20, 30], "min_excursion_px": 6},
            {"id": "hidden", "kind": "min", "signal": "knee.R", "window": [25, 28], "tolerance": 2},
        ],
    }


def test_documented_reference_match_example(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples" / "reference_match.py"
    folder = tmp_path / "match-example"
    runpy.run_path(str(script))["example"](folder)
    assert {file.name for file in folder.iterdir()} == {"marks.npz", "match.json"}
    review = folder / "review"
    match_job(folder / "match.json", review)
    expected = verify_match(review)["comparison_sha256"]
    again = folder / "recalculated"
    match_job(review / "recompare.json", again)
    assert verify_match(again)["comparison_sha256"] == expected


def test_fixed_scale_mixed_clocks_and_sparse_measures(tmp_path, capsys):
    path, out = tmp_path / "job.json", tmp_path / "checked"
    write(path, example(tmp_path))
    assert main(["match", str(path), str(out)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["accepted"] is False and result["movie"] is None
    assert result["comparison_sha256"] == verify_match(out)["comparison_sha256"]
    assert main(["verify", str(out)]) == 0
    report = read(out / "metrics.json")
    assert report["calibration"]["used"] == [20, 21]
    assert report["calibration"]["reference"] == {"origin_px": [80, 120], "body_px": 100}
    assert report["calibration"]["model"] == {"origin_px": [166, 252], "body_px": 200}
    assert report["positions_pct"]["eye"]["maximum"] == 0
    assert report["positions_pct"]["elbow.R"]["median"] is None
    assert report["angles_deg"]["knee.L"]["maximum"] == pytest.approx(90)
    assert report["angles_deg"]["knee.R"]["n"] == 8
    positions = [r for r in rows(out / "positions.csv") if r["landmark"] == "wrist.L"]
    assert [float(r["distance_pct"]) for r in positions] == [0] * 5 + [5, 5, 0, 0, 0]
    assert (positions[6]["source_frame"], positions[6]["model_frame"]) == ("26", "15")
    angles = [r for r in rows(out / "angles.csv") if r["angle"] == "knee.R"]
    assert angles[6]["paired"] == "0" and angles[6]["delta_deg"] == angles[8]["delta_deg"] == ""
    assert float(rows(out / "sync.csv")[1]["local_s"]) == pytest.approx(1001 / 24000)
    peak, step, hidden = report["events"]
    assert peak["delta_frames"] == step["delta_frames"] == 1
    assert peak["delta_ms"] == pytest.approx(1001 / 24)
    assert step["reference"]["frame"] == 24
    assert hidden["delta_ms"] is None and hidden["reference"]["reason"] == "incomplete_window"
    html = (out / "comparison.html").read_text(encoding="utf8")
    assert "local:<private>" not in html and "__COMPARISON__" not in html
    assert not list(out.glob("*.mp4"))
    with pytest.raises(ValueError, match="empty"):
        match_job(path, out)
    replay = tmp_path / "replay"
    match_job(out / "recompare.json", replay)
    assert all(sha256(out / key) == sha256(replay / key) for key in TABLES)
    (out / "reference.csv").write_text("altered")
    with pytest.raises(ValueError, match="modified comparison"):
        verify_match(out)
    with pytest.raises(ValueError, match="inputs changed"):
        match_job(out / "recompare.json", tmp_path / "changed")


def test_beats_and_clock_validation():
    src = {"pixels": [256, 512], "fps": [25, 1], "beats": {"first": 6, "count": 3, "start_s": 0.1, "bpm": 120}}
    sync = Sync.parse(src, {"fps": [75, 1]})
    assert sync.bounds == (3, 40)
    assert sync.model_frames[1] == 3 and sync.model_frames[-1] == 108
    for bad in (
        {"window": [1, 7]},
        {"fps": [0, 1]},
        {"fps": [True, 1]},
        {"pixels": [20, -1]},
        {"beats": {**src["beats"], "bpm": 0}},
        {"beats": {**src["beats"], "count": -4}},
    ):
        with pytest.raises(ValueError):
            Sync.parse({**src, **bad}, {})
    with pytest.raises(ValueError, match="exact integer"):
        Sync.parse(src, {"fps": [30000, 1001]})
    with pytest.raises(ValueError, match="invalid frame range"):
        sync.window([2, 40])


def test_temporal_evidence_and_threshold_ambiguity():
    step = {"kind": "return", "min_excursion_px": 10}
    assert event_time(np.array([0, 0, 9, 9, 9]), step, 10)["reason"] == "small_excursion"
    assert event_time(np.array([0, 10, 1, 10]), step, 10)["reason"] == "no_sustained_return"
    result = event_time(np.array([0, 7, 8, 9, 10, 10, 10]), step, 10)
    assert result["frame"] == 12 and result["band"] == [11, 13]
    peak = {"kind": "min", "tolerance": 1}
    assert event_time(np.array([1, 1, 1]), peak, 0)["reason"] == "flat"
    assert event_time(np.array([5, 1, 0, 0, 3, 0]), peak, 12) == {
        "frame": 14,
        "band": [13, 15],
        "at_boundary": False,
    }


@pytest.mark.parametrize(
    "bad",
    [
        "16,knee.L,visible,20,44,",
        "2,knee.L,visible,2,4,\n2,knee.L,visible,2,4,",
        "2,wrist.R,visible,nan,1,",
        "2,hip.L,visible,,,",
        "2,toe.R,visible,200,3,",
        "2,shin.L,visible,1,2,",
        "0,wrist.R,unknown,1,2,",
        "0,eye,visible,1,2,=formula",
    ],
)
def test_bad_points(tmp_path, bad):
    f = tmp_path / "bad.csv"
    f.write_text(",".join(HEADER) + "\n" + bad + "\n")
    with pytest.raises(ValueError):
        read_points(f, range(4), (160, 120))


def test_require_common_calibration_and_known_signals(tmp_path):
    spec = example(tmp_path)
    for i, (replace, error) in enumerate(
        [
            ({"calibration": [21, 23]}, "common frames"),
            ({"events": [spec["events"][0]] * 2}, "unique"),
            ({"events": [{**spec["events"][0], "signal": "bad.x"}]}, "unknown timing"),
            ({"events": [{**spec["events"][1], "signal": "ankle.R.x"}]}, "vertical"),
            ({"stage": "target"}, "capture settings"),
            ({"inputs": {**spec["inputs"], "secret": "ref.csv"}}, "unknown fields"),
        ]
    ):
        job = tmp_path / f"bad{i}.json"
        write(job, {**spec, **replace})
        out = tmp_path / f"bad{i}"
        with pytest.raises(ValueError, match=error):
            match_job(job, out)
        assert not (out / "match.json").exists()


def test_capture_from_corrected_marks_and_exclusions(fitted, tmp_path):
    original = arrays(tmp_path / "marks.npz")
    n = 18
    marks = {k: a[:, :n] if k == "full" else a[:n] for k, a in original.items()}
    marks["net_conf"] = np.ones((n, 17))
    marks["net_conf"][4, 10] = 0
    marks["quality"][2, 15] = 0.01
    np.savez(tmp_path / "raw.npz", **marks)
    digest = sha256(tmp_path / "raw.npz")
    edits = tmp_path / "edits.csv"
    edits.write_text(",".join(HEADER) + "\n14,wrist.R,visible,165,245,review\n15,knee.L,occluded,,,\n")
    job, out = tmp_path / "job.json", tmp_path / "corrected"
    spec = {
        "schema_version": MATCH,
        "source": {"window": [10, 10 + n], "fps": [30, 1], "pixels": [360, 640]},
        "inputs": {"marks": "raw.npz"},
        "camera": read(fitted)["camera"],
        "calibration": [10, 16],
    }
    write(job, spec)
    match_job(job, out, edits=edits)
    assert verify_match(out)["stage"] == "actor" and (out / "take/motion.bvh").is_file()
    assert sha256(tmp_path / "raw.npz") == digest
    corrected = arrays(out / "marks.npz")
    np.testing.assert_equal(corrected["xy"][4, 10], [165, 245])
    assert corrected["quality"][5, 13] == 0
    assert corrected["manual_visibility"][5, 13] == -1 and corrected["manual_visibility"][4, 10] == 1
    np.testing.assert_equal(arrays(out / "uncorrected.npz")["xy"], marks["xy"])
    report = read(out / "metrics.json")
    assert report["positions_pct"]["knee.L"]["n"] == n - 1
    assert report["positions_pct"]["wrist.R"]["n"] == n
    assert report["calibration"]["used"] == [10, 11, 13, 14, 15]
    assert report["methods"]["reference"]["weak"] == 1
    match_job(out / "recompare.json", tmp_path / "again")
    # A saved human correction still wins over low detector confidence when the take is reused.
    existing = tmp_path / "existing.json"
    write(
        existing,
        {
            "schema_version": MATCH,
            "source": spec["source"],
            "calibration": spec["calibration"],
            "inputs": {"marks": "corrected/marks.npz", "take": "corrected/take/run.json"},
        },
    )
    match_job(existing, tmp_path / "reused")
    for name in ("positions.csv", "angles.csv"):
        assert sha256(tmp_path / "reused" / name) == sha256(out / name)
    with (out / "take/motion.bvh").open("a") as f:
        f.write("extra")
    with pytest.raises(ValueError, match="modified artifact"):
        verify_match(out)


def test_verified_take_and_target_with_other_proportions(fitted, tmp_path):
    take = tmp_path / "take"
    run(Job(fitted), take)
    n = read(take / "run.json")["frames"]
    spec = {
        "schema_version": MATCH,
        "source": {"window": [0, n], "fps": [30, 1], "pixels": [360, 640]},
        "inputs": {"marks": "marks.npz", "take": "take/run.json"},
        "calibration": [0, 5],
    }
    for stage in ("actor", "target"):
        job, out = tmp_path / f"{stage}.json", tmp_path / stage
        write(job, {**spec, "stage": stage})
        match_job(job, out)
        assert verify_match(out)["stage"] == stage
        assert not (out / "take").exists()
        assert read(out / "match.json")["capture"]["fit_uses_reference"] is True
    assert sha256(tmp_path / "actor/model.csv") != sha256(tmp_path / "target/model.csv")
    with (tmp_path / "marks.npz").open("ab") as stream:
        stream.write(b"drift")
    with pytest.raises(ValueError, match="exact marks"):
        match_job(tmp_path / "actor.json", tmp_path / "different")


def test_manual_occlusion_overrides_smooth_flow_only_at_the_reviewed_sample():
    xy = np.zeros((11, 17, 2))
    xy[5, 9:11, 0] = 2
    quality = np.ones((11, 17))
    quality[5, 9:11] = 0
    auto, weights = observations(xy, quality, 1, 30, mode="discontinuity")
    assert auto[5, 9, 0] == 2 and weights[5, 9] == 1
    state = np.zeros_like(quality, dtype=np.int8)
    state[5, 9] = -1
    masked, weak = observations(xy, quality, 1, 30, mode="discontinuity", visibility=state)
    assert masked[5, 9, 0] == 0 and weak[5, 9] < 1
    np.testing.assert_array_equal(auto[state == 0], masked[state == 0])
    np.testing.assert_array_equal(weights[state == 0], weak[state == 0])
    state[3, 10] = -1
    with pytest.raises(ValueError, match="manual_visibility"):
        manual_visibility({"manual_visibility": state}, quality)


def test_annotation_sensitivity_is_replayable_and_masks_stay_fixed(tmp_path):
    job, out = tmp_path / "sensitivity.json", tmp_path / "test"
    spec = example(tmp_path)
    spec["sensitivity"] = {"jitter_px": 3, "seed": 22, "trials": 64, "landmarks": ["wrist.L"]}
    write(job, spec)
    match_job(job, out)
    metrics = read(out / "metrics.json")
    ranges = metrics["sensitivity"]["median_p05_p50_p95"]
    assert ranges["positions_pct"]["ankle.L"] == [0, 0, 0]
    assert ranges["positions_pct"]["wrist.L"][2] > ranges["positions_pct"]["wrist.L"][0] > 0
    assert "elbow.R" not in ranges["positions_pct"]
    assert ranges["angles_deg"]["knee.R"] == [0, 0, 0]
    assert metrics["angles_deg"]["knee.R"]["n"] == 8
    assert (
        match_job(out / "recompare.json", tmp_path / "again")["comparison_sha256"]
        == verify_match(out)["comparison_sha256"]
    )
    spec["sensitivity"]["landmarks"] = ["unknown"]
    write(tmp_path / "bad.json", spec)
    with pytest.raises(ValueError, match="sensitivity"):
        match_job(tmp_path / "bad.json", tmp_path / "bad")


def test_inconsistent_frame_metadata_rejected(tmp_path):
    job = tmp_path / "pair.json"
    write(job, example(tmp_path))
    out = tmp_path / "out"
    match_job(job, out)
    file = out / "match.json"
    record = read(file)
    for change in [{"stop_s": 300.0}, {"frames": 0}, {"accepted": True}, {"garment_status": "clear"}]:
        file.write_text(json.dumps({**record, **change}), encoding="utf8")
        with pytest.raises(ValueError):
            verify_match(out)


def test_unobserved_event_is_not_filled_or_inferred(tmp_path):
    spec = example(tmp_path)
    spec["events"].extend(
        [
            {"id": "sole", "signal": "sole.R.y", "kind": "return", "min_excursion_px": 1, "window": [20, 29]},
            {"id": "arm_angle", "signal": "elbow.L", "kind": "max", "tolerance": 2, "window": [20, 25]},
        ]
    )
    job, out = tmp_path / "match.json", tmp_path / "out"
    write(job, spec)
    match_job(job, out)
    events = rows(out / "events.csv")
    assert events[0]["delta_frames"] == "1"
    for r in events[-2:]:
        assert not r["delta_ms"] and not r["reference_frame"] and not r["model_frame"]
        assert r["reference_reason"] == r["model_reason"] == "no_visible_signal"
