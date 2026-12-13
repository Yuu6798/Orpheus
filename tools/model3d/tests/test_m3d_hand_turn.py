"""手の向きとカメラの回り込みを別々に変える。すべて合成した点列。"""
from pathlib import Path

import numpy as np
import pytest

from model3d import executor, ops
from model3d.hand_turn import measure
from model3d.io import ToolError, atomic_json, read_json

DEMO = Path(__file__).resolve().parents[3] / "examples" / "model3d_hand_turn"


@pytest.fixture
def setup():
    return (read_json(DEMO / "path.json"), read_json(DEMO / "cameras.json"),
            read_json(DEMO / "recipe.json")["steps"][0]["parameters"])


def test_offline_example_and_repeated_motion_frame(tmp_path):
    recipe = DEMO / "recipe.json"
    plan = ops.plan_recipe(recipe)
    assert plan["steps"][0]["parameters"] == {"source": "schema", "checked": True, "issues": []}
    assert plan["network_review"] == plan["external_process_review"] == []
    result = executor.run_recipe(recipe, tmp_path / "runs")
    assert result["status"] == "succeeded"
    report = read_json(result["steps"]["turn"]["artifacts"]["report"])
    assert report["pass"] is None
    assert (report["output_fps"], report["motion_fps"]) == (24, 12)
    assert [r["f"] for r in report["rows"]] == [1, 1.5, 2, 2]
    assert [r["hands"]["right"]["view"] for r in report["rows"]] == ["back", "edge", "palm", "back"]
    assert report["hands"]["right"]["turns"] == 1   # 最後は別カット
    turn, = report["turns"]
    assert (turn["from_T"], turn["to_T"], turn["from_f"], turn["to_f"]) == (1, 3, 1, 2)
    assert turn["normal_change_deg"] == pytest.approx(180)
    assert turn["ray_change_deg"] == pytest.approx(0)
    assert report["hands"]["right"]["peak_bend"]["deg"] == 0


def test_two_hands_are_mirrored_and_bend_uses_the_chosen_axis(setup):
    path, cameras, settings = setup
    points = path["points"]
    for name in ("index", "little"):
        points["l_" + name] = [[-x, y, z] for x, y, z in points[name]]
    points["axis"] = [[0, 0.1, -1], [0.1, 0.1, -1], [0.1, 0, -1]]
    settings["hands"]["left"] = dict(settings["hands"]["right"], index_base="l_index", little_base="l_little", forward="axis")
    settings["gaps"] = {"span": ["index", "l_index"]}
    cameras["frames"].reverse()
    report = measure(path, cameras, settings)
    assert [r["T"] for r in report["rows"]] == [1, 2, 3, 4]
    assert [r["hands"]["left"]["bend_deg"] for r in report["rows"]] == pytest.approx([0, 45, 90, 90])
    assert report["hands"]["left"]["peak_bend"] == {"T": 3, "f": 2, "deg": 90}
    assert [r["gaps_m"]["span"] for r in report["rows"]] == pytest.approx([0.06, 0, 0.06, 0.06])
    for row in report["rows"]:
        assert row["hands"]["left"]["palm_dot"] == pytest.approx(row["hands"]["right"]["palm_dot"])
    assert {t["hand"] for t in report["turns"]} == {"left", "right"}


def test_camera_circles_a_stationary_hand(setup):
    path, cameras, settings = setup
    settings["cuts"] = []
    cameras["frames"] = cameras["frames"][2:]
    turn, = measure(path, cameras, settings)["turns"]
    assert (turn["from_view"], turn["to_view"]) == ("palm", "back")
    assert turn["normal_change_deg"] == pytest.approx(0)
    assert turn["ray_change_deg"] > 170


def test_oblique_view_uses_ray_towards_eye_not_camera_axis(setup):
    path, cameras, settings = setup
    cameras["frames"][1]["matrix"][0][3] = -0.3
    def sample():
        return measure(path, cameras, settings)["rows"][1]["hands"]["right"]
    assert sample()["view"] == "palm"
    assert sample()["palm_dot"] == pytest.approx(0.3 / np.linalg.norm([0.3, 0.06, 1]))
    settings["edge_deg"] = 25
    assert sample()["view"] == "edge"


@pytest.mark.parametrize("break_at", ["cut", "gap", "flat", "behind"])
def test_no_turn_across_discontinuities_or_unobservable_samples(setup, break_at):
    path, cameras, settings = setup
    if break_at == "cut":
        settings["cuts"].append(2)
    elif break_at == "gap":
        del cameras["frames"][1]
    elif break_at == "flat":
        path["points"]["index"][1] = path["points"]["little"][1]
    else:
        cameras["frames"][1]["matrix"][2][3] = -2
    report = measure(path, cameras, settings)
    assert report["turns"] == []
    if break_at in ("flat", "behind"):
        sample = report["rows"][1]["hands"]["right"]
        assert sample["view"] == ("undefined" if break_at == "flat" else "behind")
        assert sample["palm_dot"] is None
        assert sample["bend_deg"] is not None


def test_missing_axis_does_not_become_a_straight_wrist(setup):
    path, cameras, settings = setup
    path["bones"]["forearm"] = path["bones"]["hand"]
    report = measure(path, cameras, settings)
    assert report["hands"]["right"]["missing_bend"] == 4
    assert report["hands"]["right"]["peak_bend"] is None
    assert report["rows"][0]["hands"]["right"]["bend_deg"] is None
    assert len(report["turns"]) == 1


@pytest.mark.parametrize("bad,match", [
    ("missing_f", "T=2"), ("other_f", "T=2"), ("repeated_f", "frames"), ("repeated_T", "重複"),
    ("bad_cut", "cuts"), ("missing_point", "little"), ("short_column", "frames"), ("matrix", "カメラ"),
])
def test_input_must_match_the_recorded_samples(setup, bad, match):
    path, cameras, settings = setup
    frame = cameras["frames"][1]
    if bad == "missing_f":
        del frame["f"]
    elif bad == "other_f":
        frame["f"] = 1.50001  # 近いコマを黙って使わない
    elif bad == "repeated_f":
        path["frames"][1] = 1
    elif bad == "repeated_T":
        frame["T"] = 3
    elif bad == "bad_cut":
        settings["cuts"] = [8]
    elif bad == "missing_point":
        del path["points"]["little"]
    elif bad == "short_column":
        path["bones"]["hand"].pop()
    else:
        frame["matrix"][2][2] = 0
    with pytest.raises(ToolError, match=match):
        measure(path, cameras, settings)


@pytest.mark.parametrize("bad", [
    {"hands": {}}, {"hands": {"left": {"elbow": "x"}}}, {"edge_deg": True}, {"edge_deg": 90},
    {"gaps": {"fingers": ["tip", "tip"]}}, {"cuts": [1.5]}, {"wrong": True},
])
def test_settings_are_checked_before_loading_inputs(tmp_path, setup, bad):
    op = ops.get("check.hand_turn")
    with pytest.raises(ToolError, match="check.hand_turn"):
        op.function({"path": "missing", "cameras": "missing"}, {**setup[2], **bad}, {"report": tmp_path / "report"}, None)
    assert not (tmp_path / "report").exists()


def test_measurement_is_not_an_acceptance_decision(tmp_path, setup):
    path, cameras, _ = setup
    recipe = read_json(DEMO / "recipe.json")
    del recipe["steps"][0]["parameters"]["report_only"]
    atomic_json(tmp_path / "path.json", path)
    atomic_json(tmp_path / "cameras.json", cameras)
    atomic_json(tmp_path / "recipe.json", recipe)
    result = executor.run_recipe(tmp_path / "recipe.json", tmp_path / "out")
    assert result["status"] == "needs_review"
    assert result["steps"]["turn"]["observations"][0]["pass"] is None
