"""鎖のばね（motion.spring_bones・motion.ribbon_bones）の、鎖どうしの重なりを避ける指定（self_gap_mm）と、途中のコマからの再開（state・resume）。"""
import numpy as np
import pytest
from m3d_parameters import validator
from model3d.blender_adapter import spring_bones as sb


def curtain(chains=4, count=6, frames=60, spacing=.03, swing=.18):
    """横に並んで垂れる鎖。親が前後左右に振れる。"""
    nodes = np.zeros((chains, count, 3))
    nodes[..., 0] = np.arange(chains)[:, None] * spacing
    nodes[..., 2] = 1.5 - np.arange(count)[None, :] * .08
    t = np.arange(frames) / 30
    shift = np.stack([swing * np.sin(5 * t), .6 * swing * np.cos(7 * t), 0 * t], 1)
    # 鎖ごとに違う向きへ引いて、ぶつかる動きにする
    lean = np.linspace(1, -1, chains)[None, :, None] * np.linspace(0, .10, count)[None, None, :] * np.sin(6 * t)[:, None, None]
    targets = nodes[None] + shift[:, None, None]
    targets[..., 0] += lean
    return nodes, targets


def lowest(sim, nodes):
    pairs = sb.SelfGap(nodes, 1.0)
    return min(pairs.measure(x)[0].min() for x in sim)


def test_segments_are_measured_like_a_dense_sampling():
    rng = np.random.default_rng(1)
    p, q = rng.normal(size=(200, 2, 3)), rng.normal(size=(200, 2, 3))
    s, t = sb.closest_segments(p[:, 0], p[:, 1] - p[:, 0], q[:, 0], q[:, 1] - q[:, 0])
    ours = np.linalg.norm(p[:, 0] + s[:, None] * (p[:, 1] - p[:, 0]) - q[:, 0] - t[:, None] * (q[:, 1] - q[:, 0]), axis=1)
    u = np.linspace(0, 1, 101)[None, :, None]
    a, b = p[:, :1] + u * (p[:, 1:] - p[:, :1]), q[:, :1] + u * (q[:, 1:] - q[:, :1])
    dense = np.linalg.norm(a[:, :, None] - b[:, None], axis=-1).min(axis=(1, 2))
    assert (dense - ours).min() > -1e-9 and (dense - ours).max() < .02


def test_neighbouring_chains_stay_apart_only_when_asked():
    nodes, targets = curtain()
    free, _ = sb.simulate(nodes, targets)
    same, _ = sb.simulate(nodes, targets, self_gap=0.0)
    assert np.array_equal(free, same)                                              # 0 は前と同じ結果
    kept, hits = sb.simulate(nodes, targets, self_gap=.02)
    assert lowest(free, nodes) < .006 and lowest(kept, nodes) > .016 and hits > 0  # 直す前は 6 mm 未満まで近づく
    assert np.array_equal(kept[:, :, 0], targets[:, :, 0]) or np.allclose(kept[:, :, 0], targets[:, :, 0], atol=1e-12)
    report = sb.gap_report(kept, nodes, 0.0)
    assert report["rest_mm"] == pytest.approx(30, abs=.1) and report["min_mm"] > 16


def test_chains_already_closer_at_rest_are_left_alone():
    nodes, _ = curtain(spacing=.01)
    still = np.repeat(nodes[None], 10, 0)
    sim, hits = sb.simulate(nodes, still, self_gap=.03)
    assert hits == 0 and np.allclose(sim, still, atol=1e-9)


def test_resuming_gives_the_same_frames_as_one_run():
    nodes, targets = curtain()
    whole, state = {}, {}
    full, _ = sb.simulate(nodes, targets, self_gap=.02, record=whole)
    sb.simulate(nodes, targets[:26], self_gap=.02, record=state)
    rest, _ = sb.simulate(nodes, targets[25:], self_gap=.02, start={"x": state["x"][25], "v": state["v"][25]})
    assert np.array_equal(rest, full[25:]) and np.array_equal(state["x"], whole["x"][:26])


def test_resuming_a_ribbon_gives_the_same_frames_as_one_run():
    nodes, targets = curtain(chains=1)
    hips = sb.hip_axes(np.repeat(np.eye(3)[None], len(targets), 0))
    record = {}
    full = sb.simulate_ribbon(nodes, targets, [], hips, record=record)
    late = sb.simulate_ribbon(nodes, targets[30:], [], {k: v[30:] for k, v in hips.items()}, start={"x": record["x"][30], "v": record["v"][30]})
    assert np.array_equal(late, full[30:])


def test_the_state_file_is_checked_before_it_is_used(tmp_path):
    chains, frames = [["a", "b"], ["c", "d"]], [5, 6, 7]
    records = [{key: np.arange(27.).reshape(3, 3, 3) + 100 * i + n / 10 for n, key in enumerate(("x", "v"))} for i in range(2)]
    path = tmp_path / "state.npz"
    sb.save_state(path, "hair", chains, frames, 30.0, 8, records)
    back = sb.load_state(path, "hair", chains, [5, 6, 7, 8], 30.0, 8, 6)
    assert np.array_equal(back[1]["v"], records[1]["v"][:2]) and sb.load_state(None, "hair", chains, frames, 30.0, 8) is None
    assert len(sb.load_state(path, "hair", chains, [5, 6, 7, 8, 9], 30.0, 8)[0]["x"]) == 3      # 省けば、残した最後のコマから
    for arguments in (("ribbon", chains, frames, 30.0, 8), ("hair", [["a", "b"]], frames, 30.0, 8), ("hair", chains, frames, 24.0, 8),
                      ("hair", chains, frames, 30.0, 4), ("hair", chains, [4, 5, 6], 30.0, 8)):
        with pytest.raises(SystemExit, match="違います"):
            sb.load_state(path, *arguments)
    with pytest.raises(SystemExit, match="コマ 9"):
        sb.load_state(path, "hair", chains, [5, 6, 7, 8, 9], 30.0, 8, 9)
    joined = sb.with_past(back[0], {key: records[0][key][1:] for key in ("x", "v")})
    assert np.array_equal(joined["x"], records[0]["x"])


def test_the_schema_accepts_the_new_parameters():
    validator("motion.spring_bones").validate({"chains": ["a"], "resume_from": 10, "self_gap_mm": 5})
    validator("motion.ribbon_bones").validate({"chains": ["a"], "resume_from": 10})


def test_resume_from_needs_the_state(tmp_path):
    from m3d_helpers import stand_in_executable
    from model3d.contracts import ToolError
    from model3d.ops import get

    class Context:
        tools, step_dir, recipe_dir = {}, tmp_path, tmp_path
    (tmp_path / "in.blend").write_bytes(b"x")
    blender = str(stand_in_executable(tmp_path, "blender", "raise SystemExit(3)"))
    with pytest.raises(ToolError, match="resume_from"):
        get("motion.spring_bones").function({"blend": tmp_path / "in.blend"}, {"blender": blender, "chains": ["a"], "resume_from": 3},
                                            {"blend": tmp_path / "o.blend", "report": tmp_path / "r.json"}, Context())


def test_vrm_spring_state_round_trips_and_is_checked(tmp_path):
    from model3d.blender_adapter.vrm_bake_springs import SpringState

    def filled():
        state = SpringState(["h0", "h1"], ["h0", "h1", "h1"], 1, 30, 60)
        for frame in range(3, 7):
            state.add(frame, 2 * (frame - 3), 3, [[1, 0, 0, frame / 7]] * 2, [[[frame, 0, .1], [0, frame, .2]]] * 3, [False, True, True], [[1.0, frame / 9]])
        return state
    path = tmp_path / "state.npz"
    filled().save(path)
    back = SpringState(["h0", "h1"], ["h0", "h1", "h1"], 1, 30, 60)
    assert back.load(path, 3, 5) == 5 and back.frames == [3, 4, 5] and back.steps[-1] == 4 and back.base[-1] == 3
    assert back.turns[-1] == [[1, 0, 0, 5 / 7]] * 2 and back.places[-1][2][1] == [0, 5, .2] and back.known[-1] == [False, True, True]
    assert back.loose[-1] == [[1.0, 5 / 9]] and back.load(path, 3) == 6
    for other, first in ((SpringState(["h0"], ["h0", "h1", "h1"], 1, 30, 60), 3), (SpringState(["h0", "h1"], ["h0", "h1", "h1"], 1, 30, 120), 3), (back, 1)):
        with pytest.raises(ValueError, match="違います"):
            other.load(path, first)
    with pytest.raises(ValueError, match="コマ 9"):
        back.load(path, 3, 9)


def matrices(frames, bones, seed=0):
    rng = np.random.default_rng(seed)
    out = np.tile(np.eye(4), (frames, bones, 1, 1))
    out[..., :3, 3] = rng.normal(size=(frames, bones, 3))
    return out


def test_vrm_state_is_refused_for_another_motion_character_or_setting(tmp_path):
    """同じ名前の揺れものでも、始めるコマまでの体の動き・体の骨・揺れの設定が違えば続けない。後ろのコマの動きは違ってよい。"""
    from model3d.blender_adapter.vrm_bake_springs import SpringState
    conditions = {"stiffness": 1.0, "cuts": [4, 9], "carry": [], "carry_bone": "hips", "cut_settle_s": 2.0}
    motion = matrices(6, 2)

    def state(conditions=conditions, body=("hips", "head")):
        return SpringState(["h0"], ["h0"], 0, 30, 60, conditions, body)
    first = state()
    for index in range(6):
        first.add(index + 3, 0, 3, [[1, 0, 0, 0]], [[[0, 0, 0]] * 2], [True], [], motion[index])
    first.save(tmp_path / "s.npz")

    def resume(other, motion, begin=5):
        return other.load(tmp_path / "s.npz", 3, begin, lambda count: motion[:count])
    late = motion.copy()
    late[4:] += 1                                                                  # 直したいのは後ろのコマ
    assert resume(state(), late) == 5 and len(state().motion) == 0
    assert resume(state({**conditions, "cuts": [4, 7], "carry_bone": "spine"}), motion) == 5     # 後ろの切り替えと、使っていない運ぶ骨
    early = motion.copy()
    early[1] += .001
    for other, moves in ((state(), early), (state(body=("hips", "neck")), motion), (state({**conditions, "stiffness": 1.1}), motion),
                         (state({**conditions, "cuts": [5]}), motion)):
        with pytest.raises(ValueError, match="使えません"):
            resume(other, moves)


def test_an_old_state_without_the_record_is_refused(tmp_path):
    from model3d.blender_adapter import resume_key
    assert "前の版" in resume_key.differs({}, {}, [], np.zeros((1, 0, 4, 4)))


def test_chain_state_is_refused_for_another_motion_or_setting(tmp_path):
    chains, frames, path = [["a", "b"]], [5, 6, 7], tmp_path / "state.npz"
    key = {"conditions": {"f_root_hz": 2}, "names": ["hips"], "motion": matrices(3, 1)}
    sb.save_state(path, "hair", chains, frames, 30.0, 8, [{name: np.zeros((3, 3, 3)) for name in ("x", "v")}], key)
    late = {**key, "motion": key["motion"] + np.array([0, 0, 1.0]).reshape(3, 1, 1, 1)}
    assert len(sb.load_state(path, "hair", chains, frames, 30.0, 8, 6, late)[0]["x"]) == 2
    for other, begin in ((late, 7), ({**key, "conditions": {"f_root_hz": 3}}, 6)):
        with pytest.raises(SystemExit, match="使えません"):
            sb.load_state(path, "hair", chains, frames, 30.0, 8, begin, other)
