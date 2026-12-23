"""Depth, light, layers, look and named effects from a brief into fx shots."""

import numpy as np
import pytest

pytest.importorskip("cv2")
from PIL import Image
from test_story_clips import SIZE, asset, compiled, entity, story, timing

from mv_pipeline.fx import spec as fxspec
from mv_pipeline.io import PipelineError, atomic_json, sha256
from mv_pipeline.story import boards, staging, world
from mv_pipeline.story.common import load

LIGHT = {"id": "lamp", "position": [0.5, 0.4], "radius": 0.4, "receivers": [{"mask": "hero", "gain": 1}]}
STAGE = {
    "assets": {"depth": {"asset": "near", "normalize": "none"}, "masks": {"hero": "cut"}},
    "layers": {"planes": [{"id": "p", "mask": "hero", "parallax": 1.2}],
               "effects": [{"id": "dust", "type": "particles", "count": 5}]},
    "lights": [LIGHT],
    "camera": {"depth_shift": [[0, 0], [12, 0]], "pivot": 0.35},
}


@pytest.fixture
def stage_setup(tmp_path):
    Image.new("RGB", SIZE, "navy").save(tmp_path / "still.png")
    ramp = np.tile(np.linspace(0, 255, SIZE[0], dtype=np.uint8), (SIZE[1], 1))
    Image.fromarray(ramp).save(tmp_path / "depth.png")
    mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    mask[8:28, 20:44] = 255
    Image.fromarray(mask).save(tmp_path / "mask.png")
    Image.new("RGB", SIZE, (128, 128, 255)).save(tmp_path / "normal.png")
    Image.new("L", (40, 40)).save(tmp_path / "square.png")
    rows = [asset("take", "image", "still.png"), asset("still", "image", "still.png"), asset("near", "depth", "depth.png"),
            asset("cut", "mask", "mask.png"), asset("face", "normal", "normal.png"), asset("bad", "mask", "square.png")]
    data = {"id": "w", "title": "合成", "source": "合成", "rules": [], "entities": [entity()], "assets": rows}
    atomic_json(tmp_path / "world.json", data)
    world.propose(tmp_path / "ledger", tmp_path / "world.json", "登録")
    world.decide(tmp_path / "ledger", 1, "accept", "確認")
    return world.Ledger(tmp_path / "ledger"), timing(tmp_path / "audio.wav"), tmp_path


def make(setup, name, change=None, **extra):
    ledger, analysis, tmp = setup
    data = story(**extra)
    if change:
        change(data["panels"])
    boards.plan(ledger, data, analysis, tmp / name)
    board = boards.read_board(tmp / name)
    assert not boards.check(ledger, board)["errors"]
    return board


def spec(out, timeline, index):
    return load(out / timeline["shots"][index]["spec"])


def test_defaults_stay_and_versions_are_explicit(stage_setup):
    board = make(stage_setup, "p")
    result, timeline, out = compiled(stage_setup, board, "old")
    assert spec(out, timeline, 0)["schema_version"] == "fx-shot/0.3" and timeline["output"]["crf"] == 18
    assert "effects" not in result and "effects" not in load(out / "compile.json") and not (out / "stage").exists()
    _, timeline, out = compiled(stage_setup, board, "new", fx_version="0.6", crf=12)
    assert spec(out, timeline, 0)["schema_version"] == "fx-shot/0.6"
    assert timeline["output"]["crf"] == spec(out, timeline, 0)["output"]["crf"] == 12
    for bad in ({"fx_version": "0.2"}, {"fx_version": "9"}, {"crf": 52}, {"crf": True}):
        with pytest.raises(PipelineError):
            compiled(stage_setup, board, "bad", **bad)
    assert staging.versions()[0] == "0.3" and len(staging.versions()) == len(fxspec._SCHEMAS) - 2


def test_registered_maps_become_a_stage_and_render(stage_setup):
    from mv_pipeline.fx import render

    ledger, _, tmp = stage_setup
    board = make(stage_setup, "p", stage={"take": STAGE}, look={"vignette": {"amount": 0.2}})
    used = boards.check(ledger, board)["dependencies"]
    first = board["shots"][0]["id"]
    assert used[first] == ["take", "near", "cut"] and used[board["shots"][1]["id"]] == ["still"]
    result, timeline, out = compiled(stage_setup, board, "out")
    raw = spec(out, timeline, 0)
    assert raw["schema_version"] == "fx-shot/0.3" and "frame" not in raw["camera"]
    assert raw["camera"]["keys"][-1]["depth_shift"] == [12, 0] and raw["camera"]["pivot"] == 0.35
    assert sha256(out / raw["assets"]["depth"]["path"]) == sha256(tmp / "depth.png")
    assert timeline["look"] == {"vignette": {"amount": 0.2}}
    files = load(out / "compile.json")["files"]
    assert raw["assets"]["depth"]["path"] in files and raw["assets"]["masks"]["hero"]["path"] in files
    ready = render.prepare(fxspec.load_spec(out / timeline["shots"][0]["spec"]))
    assert ready is not None and result["effects"] == {"applied": 0, "not_applied": 0}
    assert load(out / "sync.json")["shots"][0]["frame"] == "cover"


def test_normal_map_needs_a_newer_version(stage_setup):
    lamp = {**LIGHT, "normal_strength": 0.8}
    board = make(stage_setup, "p", stage={"take": {**STAGE, "assets": {**STAGE["assets"], "normal": "face"}, "lights": [lamp]}})
    with pytest.raises(PipelineError, match="--fx-version 0.6"):
        compiled(stage_setup, board, "old")
    _, timeline, out = compiled(stage_setup, board, "auto", fx_version="auto")
    assert [spec(out, timeline, i)["schema_version"][-3:] for i in range(3)] == ["0.6", "0.3", "0.6"]


@pytest.mark.parametrize("stage,message", [
    ({"assets": {"depth": "missing"}}, "台帳にない"), ({"assets": {"depth": {"path": "x.png"}}}, "asset に書いて"),
    ({"lights": [{"id": "x", "position": [0.5, 0.5], "receivers": [{"mask": "none"}]}]}, "none"),
    ({"camera": {"zoom": 2}}, "未知"), ({"camera": {"dolly": 0.2}}, "始め"), ({"look": {"grain": {"sigma": -1}}}, "sigma"),
])
def test_bad_stage_is_refused_with_the_brief(stage_setup, stage, message):
    with pytest.raises(PipelineError, match=message):
        make(stage_setup, "x", stage={"take": stage})


def test_shape_is_checked_when_files_are_read(stage_setup):
    board = make(stage_setup, "p", stage={"take": {"assets": {"depth": "bad"}}})
    with pytest.raises(PipelineError, match="縦横比"):
        compiled(stage_setup, board, "out")


EFFECTS = {
    "accent": {"punch": {"amount": 0.08, "duration_s": 0.3}},
    "strike": {"transition": {"type": "flash", "strength": 0.5}},
    "burnt": {"transition": {"type": "burn", "duration_s": 0.4}},
    "lamp": {"lights": [{"id": "l", "position": [0.5, 0.5]}]},
}


def test_named_effects_report_what_is_drawn(stage_setup):
    def change(panels):
        panels[0]["fx"], panels[1]["fx"], panels[2]["fx"] = "burnt", "lamp", "burnt"

    board = make(stage_setup, "p", change, effects=EFFECTS)
    result, timeline, out = compiled(stage_setup, board, "out")
    first, second, third = [s["id"] for s in board["shots"]]
    effects = load(out / "compile.json")["effects"]
    assert effects["applied"] == [{"shot": second, "fx": "lamp", "applied": ["lights"]},
                                  {"shot": third, "fx": "burnt", "applied": ["transition"]}]
    assert effects["not_applied"] == [{"shot": first, "fx": "burnt", "reason": {"transition": "first_shot"}}]
    assert result["suggested_fx_applied"] is True
    assert timeline["shots"][2]["transition_in"]["type"] == "burn" and timeline["shots"][0]["transition_in"] == {"type": "cut"}
    # The previous shot keeps drawing below the burn.
    assert spec(out, timeline, 1)["duration_s"] == pytest.approx((30 + 12) / 30)
    faded, timeline, _ = compiled(stage_setup, board, "faded", xfade_frames=3)
    assert timeline["shots"][2]["transition_in"]["type"] == "xfade" and faded["effects"] == {"applied": 1, "not_applied": 2}


def test_a_picture_with_a_mouth_moves_only_with_the_shot(stage_setup):
    """口の座標はカットのカメラだけを写す。押し込みや視差が残ると、絵の口だけがずれる。"""
    camera = {"depth_shift": [[0, 0], [12, 0]], "pivot": 0.35, "punch": {"amount": 0.05, "duration_s": 0.3}, "curve": "smooth"}
    mouth = {"take": {"mouth": [0.5, 0.5, 0.1, 0]}}

    def change(panels):
        panels[0]["fx"] = "accent"

    planes = [{"id": "p", "mask": "hero", "parallax": 1.2}, {"id": "q", "mask": "hero", "parallax": 1, "drift_px": [8, 0]}]
    stage = {**STAGE, "camera": camera, "layers": {"planes": planes, "effects": [{"id": "dust", "type": "particles", "count": 5}]}}
    board = make(stage_setup, "p", change, effects=EFFECTS, stage={"take": stage}, geometry=mouth)
    _, timeline, out = compiled(stage_setup, board, "out")
    first = board["shots"][0]
    assert first["asset"] == "take"
    drawn = spec(out, timeline, 0)["camera"]
    assert "punch" not in drawn and drawn["curve"] == "ease" and drawn["pivot"] == 0.35 and all(not set(k) & {"depth_shift", "dolly"} for k in drawn["keys"])
    row = next(r for r in load(out / "compile.json")["effects"]["not_applied"] if r["shot"] == first["id"])
    assert row["reason"] == {**{f"stage.camera.{name}": "mouth_track" for name in ("depth_shift", "punch", "curve")}, "punch": "mouth_track",
                             "stage.layers.planes.p.parallax": "mouth_track", "stage.layers.planes.q.drift_px": "mouth_track"}
    layers = spec(out, timeline, 0)["layers"]
    assert all(plane.get("parallax", 1) == 1 and "drift_px" not in plane for plane in layers["planes"]) and layers["effects"]
    assert spec(out, timeline, 0)["lights"]                                  # 光は残す


def test_anchor_effect_and_still_range(stage_setup):
    anchors = [{"id": "hit", "frame": 30, "intent": "打つ", "fx": "strike"}]
    still = [{"id": "q", "kind": "still", "start": 60, "end": 120, "panel": "C", "intent": "止める"}]

    def change(panels):
        panels[2]["fx"] = "accent"

    board = make(stage_setup, "p", change, effects=EFFECTS, anchors=anchors, ranges=still, stage={"take": STAGE})
    assert [s["fx"] for s in board["shots"]] == ["none", "strike", "none"]
    _, timeline, out = compiled(stage_setup, board, "out")
    assert timeline["shots"][1]["transition_in"]["type"] == "flash"
    held = spec(out, timeline, 2)
    assert "effects" not in held["layers"] and held["lights"] and all("depth_shift" not in k for k in held["camera"]["keys"])
    with pytest.raises(PipelineError, match="fx は"):
        make(stage_setup, "u", lambda p: p[0].update(fx="unknown"))


MOVING_LOOK = {"grade": {"keys": [[0, 1, [1, 1, 1], 0], [1, 0.2, [1.4, 1, 0.6], 0.5]], "blend_s": 0.8, "time_offset_s": 0.5},
               "grain": {"sigma": 12, "size_px": 1}, "vignette": {"amount": 0.2}}


def test_a_look_stands_still_in_a_still_range(stage_setup):
    from mv_pipeline.fx import render
    from mv_pipeline.fx.spec import load_spec

    ranges = [{"id": "q", "kind": "still", "start": 60, "end": 120, "panel": "C", "intent": "止める"}]
    board = make(stage_setup, "p", ranges=ranges, stage={"take": {"look": MOVING_LOOK}})
    _, timeline, out = compiled(stage_setup, board, "out")
    first, last = (spec(out, timeline, i)["look"] for i in (0, 2))      # 2 つめのカットは別の画像
    assert first == MOVING_LOOK and last["grain"] == {**MOVING_LOOK["grain"], "frames": 1}
    assert last["vignette"] == MOVING_LOOK["vignette"] and len(last["grade"]["keys"]) == 1

    def frames(index):
        context = render.prepare(load_spec(out / timeline["shots"][index]["spec"]))
        return [render.frame(context, t / 30, "base") for t in (0, 7, 14)]

    moving, held = frames(0), frames(2)
    assert abs(moving[0].mean() - held[0].mean()) < 1.5 < abs(moving[0].mean() - moving[2].mean())      # 色は、始めの色のまま
    assert np.array_equal(held[0], held[1]) and np.array_equal(held[0], held[2])


def test_the_whole_look_must_not_move_in_a_still_range(stage_setup):
    ranges = [{"id": "q", "kind": "still", "start": 60, "end": 120, "panel": "C", "intent": "止める"}]
    keys = [[0, 1, [1, 1, 1], 0], [2, 0.2, [1, 1, 1], 0]]      # 2 秒（60 コマ）までに変わり終える
    for name, look, moves in (("a", {"grain": {}}, "grain"), ("b", {"grade": {"keys": keys, "time_offset_s": -1}}, "grade")):
        with pytest.raises(PipelineError, match=f"look の {moves} が動きます"):
            compiled(stage_setup, make(stage_setup, name, ranges=ranges, look=look), name + "-out")
    calm = {"grade": {"keys": keys}, "grain": {"frames": 1}}
    _, timeline, _ = compiled(stage_setup, make(stage_setup, "c", ranges=ranges, look=calm), "c-out")
    assert timeline["look"] == calm


def test_director_limits_apply_to_named_effects(stage_setup):
    ledger, analysis, tmp = stage_setup
    data = story(effects=EFFECTS, director={"bands": {"high": {"fx": ["none", "strike"]}}})
    data["panels"][0]["fx"] = "strike"
    boards.plan(ledger, data, analysis, tmp / "quiet")
    codes = [f["code"] for f in boards.check(ledger, boards.read_board(tmp / "quiet"))["findings"] if f["status"] == "error"]
    assert codes == ["director_limit"]
    with pytest.raises(PipelineError, match="許可範囲"):
        boards.plan(ledger, {**data, "director": {"bands": {"low": {"fx": ["none", "strike"]}}}}, analysis, tmp / "x")


def test_automatic_pans_are_opt_in(stage_setup):
    from mv_pipeline.story.common import seal

    ledger, analysis, tmp = stage_setup
    loud = seal({**{k: v for k, v in analysis.items() if k != "digest"}, "rms": [0.6] * analysis["frames"]})
    boards.plan(ledger, story(), loud, tmp / "old")
    assert {s["move"] for s in boards.read_board(tmp / "old")["shots"]} == {"hold"}
    boards.plan(ledger, story(auto_moves=["hold", "pan_left", "pan_right"]), loud, tmp / "new")
    shots = boards.read_board(tmp / "new")["shots"]
    assert all(s["move"].startswith("pan_") and s["camera_reason"] == "steady_pan" for s in shots)


def test_pan_with_light_stays_inside_the_crop(stage_setup):
    wide = Image.new("RGB", (128, 36), "teal")
    ledger, analysis, tmp = stage_setup
    wide.save(tmp / "wide.png")
    data = load(tmp / "world.json")
    data["assets"].append(asset("wide", "image", "wide.png"))
    atomic_json(tmp / "w2.json", data)
    world.propose(ledger.root, tmp / "w2.json", "横長")
    world.decide(ledger.root, 3, "accept", "確認")
    setup = (world.Ledger(ledger.root), analysis, tmp)

    def change(panels):
        panels[0].update(assets=["wide"], move="pan_right")

    board = make(setup, "p", change, stage={"wide": {"lights": [{"id": "l", "position": [0.5, 0.5]}]}})
    _, timeline, out = compiled(setup, board, "out")
    keys = spec(out, timeline, 0)["camera"]["keys"]
    # The 16:9 crop is half of the source width. At the edge the view just touches the crop.
    left, right = keys[0]["center"][0], keys[1]["center"][0]
    half = 0.25 / keys[0]["zoom"]
    assert left - half == pytest.approx(0.25, abs=1e-6) and right + half == pytest.approx(0.75, abs=1e-6)


def test_documented_brief_example_is_accepted(stage_setup, tmp_path):
    import json
    import re
    from pathlib import Path

    page = (Path(__file__).parents[1] / "docs/story.md").read_text("utf-8")
    example = next(json.loads(m) for m in re.findall(r"```json\n(.*?)```", page, re.S) if '"stage"' in m)
    text = json.dumps(example, ensure_ascii=False).replace("a_coat", "take").replace("a_depth", "near").replace("a_cutout", "cut")
    board = make(stage_setup, "p", lambda panels: panels[1].update(fx="strike"), **json.loads(text))
    _, timeline, out = compiled(stage_setup, board, "out")
    assert timeline["shots"][1]["transition_in"]["type"] == "flash" and spec(out, timeline, 0)["lights"]


def test_kept_shots_refuse_a_changed_look(stage_setup):
    """採用したカットの見た目を決める設定だけを比べる。欄の無い台本と空の欄は同じ。"""
    ledger, analysis, tmp = stage_setup

    def data(change=None, **extra):
        rows = story(**{"effects": EFFECTS, "stage": {"take": STAGE}, **extra})
        rows["panels"][0].update(fx="lamp", stage={"look": {"grain": {"sigma": 2}}})
        if change:
            change(rows["panels"])
        return rows

    def accept(name, brief):
        boards.plan(ledger, brief, analysis, tmp / name)
        board = boards.read_board(tmp / name)
        edit = {"id": board["shots"][0]["id"], "status": "accepted", "take": "t"}
        boards.revise(ledger, board, {"base": board["digest"], "changes": [edit]}, tmp / f"{name}-kept", "採用")
        return tmp / f"{name}-kept"

    kept = accept("a", data())
    vignette = {"vignette": {"amount": 0.9}}
    lamp = {**EFFECTS, "lamp": {"lights": [{"id": "l", "position": [0.2, 0.5]}]}}
    for changed in (
        data(look=vignette),
        data(stage={"take": {**STAGE, "camera": {"depth_shift": [[0, 0], [30, 0]]}}}),
        data(stage={}),
        data(effects=lamp),
    ):
        with pytest.raises(PipelineError, match="採用済みの演出指定"):
            boards.prepare(ledger, changed, analysis, keep=kept)
    for same in (
        data(),
        data(look={}),
        # The panel's own look wins, so this one is never drawn in the accepted shot.
        data(stage={"take": {**STAGE, "look": vignette}}),
        data(lambda panels: panels[1].update(stage={"look": vignette})),
        data(stage={"take": STAGE, "still": {"look": vignette}}),
        data(effects={**EFFECTS, "accent": {"punch": {"amount": 0.05, "duration_s": 0.3}}}),
    ):
        assert boards.prepare(ledger, same, analysis, keep=kept)["shots"][0]["status"] == "accepted"
    # A board from before these fields existed.
    old = accept("old", story())
    for same in (story(), story(stage={}, effects={}, look={}), story(effects=EFFECTS, stage={"still": STAGE})):
        assert boards.prepare(ledger, same, analysis, keep=old)["shots"][0]["status"] == "accepted"
    with pytest.raises(PipelineError, match="採用済みの演出指定"):
        boards.prepare(ledger, story(stage={"take": STAGE}), analysis, keep=old)
