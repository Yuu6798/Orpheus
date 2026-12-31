"""A signed two-shot ledger and tracking points in absolute camera frames."""

import json
from fractions import Fraction

import numpy as np
import pytest

from terpsichore.cli import main
from terpsichore.jobs import read, write
from terpsichore.motion import sha256
from terpsichore.sway import TRACK, sway


def inputs(root, **options):
    ledger = root / "ledger"
    ledger.mkdir()
    anchors = ledger / "key_anchors.npz"
    np.savez(anchors, frame=[15, 36, 119], shot_id=[1, 2, 2], pose_id=["a", "b", "c"])
    source = dict(
        creator_signature="example",
        category="licensed_reference",
        total_frames=120,
        fps=30000 / 1001,
        source_sha256="a" * 64,
    )
    shots = [
        dict(shot_id=1, frame_range=[0, 34], key_anchors=[dict(frame=15, pose_id="a")]),
        dict(
            shot_id=2,
            frame_range=[35, 119],
            key_anchors=[dict(frame=36, pose_id="b"), dict(frame=119, pose_id="c")],
        ),
    ]
    data = dict(
        schema_version="orpheus-video-ledger/0.1",
        accepted=False,
        source_provenance=source,
        shots=shots,
        anchors_sha256=sha256(anchors),
    )
    write(ledger / "video_ledger.json", data)
    track = root / "track.json"
    points = dict(
        schema_version=TRACK,
        source_sha256="a" * 64,
        shot_id=2,
        observations=[[35, 1, 0], [72, 1, 0.1]],
        limit_m=0.2,
    )
    write(track, points | options)
    return ledger, track


def test_camera_frame_to_tick_and_projected_relative_tracking(tmp_path, capsys):
    ledger, track = inputs(
        tmp_path,
        projection=dict(axis_xy=[0.6, 0.8], metres_per_pixel=0.001),
        observations=[[35, 1, 203, 154, 200, 150], [72, 1, 97, 16, 100, 20]],
        pins=[[119, 7, 50, 60, 50, 40]],
        observed_until=72,
        check=[[40, 1, 12, 10, 12, 10], [85, 2, 65, 90, 64, 90]],
        frequencies_hz=[1.15],
        pin_tolerance_mm=5.0,
        wall=dict(links=[4, 5, 6, 7], lower_m=[[0, -0.22], [681, -0.21]]),
    )
    dest = tmp_path / "new"
    assert main(["sway", str(ledger), str(track), str(dest)]) == 0
    report = json.loads(capsys.readouterr().out)
    path = dest / "plan.json"
    plan = read(path)
    assert report["ok"] and report["accepted"] is False and report["command"] == "sway"
    assert report["plan_sha256"] == sha256(path)
    assert report["track_sha256"] == sha256(track)
    assert report["ledger_sha256"] == sha256(ledger / "video_ledger.json")
    assert report["anchors_sha256"] == sha256(ledger / "key_anchors.npz")
    assert report["fps"] == [30000, 1001] and report["frame_range"] == [35, 119]
    assert plan["frames"] == 681 and plan["observed_frames"] == round(Fraction(38 * 240 * 1001, 30000))
    assert plan["units"] == "m" and plan["rate"] == 240
    assert plan["observations"] == [[0, 1, 0.005], [296, 1, -0.005]]
    assert plan["pins"] == [[673, 7, 0.016]]
    assert plan["check"][0] == [40, 1, 0.0] and plan["check"][1][0] == 400
    assert plan["wall"] == read(track)["wall"]
    assert plan["frequencies_hz"] == [1.15] and plan["pin_tolerance_mm"] == 5
    with pytest.raises(ValueError, match="empty"):
        sway(ledger, track, dest)


def test_only_sparse_original_pins_no_extra_observations(tmp_path):
    ledger, track = inputs(tmp_path, observations=[], pins=[[40, -1, -0.002], [54, 1, 0.004]])
    dest = tmp_path / "new"
    sway(ledger, track, dest)
    plan = read(dest / "plan.json")
    assert plan["observations"] == [] and plan["pins"] == [[40, -1, -0.002], [152, 1, 0.004]]


def test_input_change_during_write_discards_the_staged_plan(tmp_path, monkeypatch):
    ledger, track = inputs(tmp_path)
    dest = tmp_path / "converted"
    dest.mkdir()

    def change_source(path, data):
        write(path, data)
        assert not list(dest.iterdir())
        track.write_text("{}", encoding="utf8")

    monkeypatch.setattr("terpsichore.sway.write", change_source)
    with pytest.raises(ValueError, match="changed"):
        sway(ledger, track, dest)
    assert not list(dest.iterdir())


@pytest.mark.parametrize(
    "overrides",
    [
        {"shot_id": True},
        {"shot_id": 3},
        {"source_sha256": "f" * 64},
        {"override": False},
        {"observed_until": 71},
        {"observed_until": 120},
        {"pins": [[34, 0, 0.0]]},
        {"pins": [[120, 7, 0]]},
        {"pins": [[35, 1, 0.01]]},
        {"check": [[35, 0, 0.0]]},
        {"check": [[74, 1, 0.0]]},
        {"check": [[41, 2, 0.2]]},
        {"observations": [[36, 2, 0.2]]},
        {"pins": [[36, 8, 1]]},
        {"projection": None},
        {"projection": {"axis_xy": [1, 1], "metres_per_pixel": 1}},
        {"projection": {"axis_xy": [0, 1], "metres_per_pixel": 1}},
        {"pin_tolerance_mm": -1},
        {"frequencies_hz": [0.1, 0.1]},
        {"frequencies_hz": [1.001]},
        {"wall": {"links": [3, 3], "lower_m": -0.1}},
        {"wall": {"links": [1], "lower_m": [[1, -1.0], [681, -1.0]]}},
        {"wall": {"links": [1], "lower_m": [[0, -1.0], [680, -1.0]]}},
    ],
)
def test_no_output_on_bad_track(tmp_path, overrides):
    ledger, track = inputs(tmp_path, **overrides)
    with pytest.raises(ValueError):
        sway(ledger, track, tmp_path / "new")
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("field", ["source", "anchors", "shots", "keys", "camera", "signature", "accepted"])
def test_reject_an_inconsistent_ledger(tmp_path, field):
    ledger, track = inputs(tmp_path)
    path = ledger / "video_ledger.json"
    data = read(path)
    if field == "source":
        data["source_provenance"]["category"] = "unknown"
    elif field == "anchors":
        (ledger / "key_anchors.npz").write_bytes(b"modified")
    elif field == "shots":
        data["shots"][1]["frame_range"][0] = 36
    elif field == "keys":
        data["shots"][1]["key_anchors"][0]["pose_id"] = "a"
    elif field == "camera":
        data["cameras_sha256"] = "f" * 64
        write(ledger / "cameras.json", {})
    elif field == "signature":
        data["source_provenance"]["creator_signature"] = "  "
    else:
        data["accepted"] = True
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError):
        sway(ledger, track, tmp_path / "new")
    assert not (tmp_path / "new").exists()
