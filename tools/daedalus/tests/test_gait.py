import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull

from daedalus.coords import Coords
from daedalus.craft import gait
from daedalus.craft.gait import AIR, MAIN, G, Gait, Road, Way, lifts, push, ridden, tones, walking
from daedalus.craft.steps import Rim, Step
from daedalus.physics.pose import contacts
from daedalus.rig import quaternion as Q
from daedalus.rig.skeleton import humanoid

ORDER = ["stand", "start", "walk", "walk", "stop", "stand"]


def figure(scale=1.0, **config):
    return humanoid(Coords(0.005 * scale, 346), config)


@pytest.fixture(scope="module")
def walker():
    return Gait(figure(), None, (30, 1))


@pytest.fixture(scope="module")
def ways(walker):
    """Every piece in fine steps. The slowing down is not tuned here, and `faster` below is."""
    out = {name: walker.solve(name) for name in ("walk", "run", "start", "stop")}
    a, b = walker.loop("run"), walker.loop("walk")
    road = Road(a, b, walker.figure, walker.clock, walker.tables["slower"])
    m = road.count
    done = ridden(road, np.r_[np.ones(3 * m), np.zeros(m)], 3)[0]
    out["slower"] = Way(**vars(done), first=road.first, last=road.last, flow=-done.centre[:, 1])
    return out


def turning(matrices):
    """Degrees that each bone turns from one frame to the next."""
    r = matrices[:, :, :3, :3]
    return np.degrees(np.arccos(np.clip((np.einsum("fbij,fbij->fb", r[1:], r[:-1]) - 1) / 2, -1, 1)))


def test_the_push_of_a_step_has_the_area_one_and_its_integrals_are_exact():
    s = np.linspace(0, 1, 20001)
    for style in (gait.WALK, gait.RUN):
        f = push(s, style["push"])
        assert np.trapezoid(f, s) == pytest.approx(1, abs=1e-7) and abs(f[[0, -1]]).max() < 1e-12
        t = np.linspace(-0.2, 1.4, 160001)
        step = Step.__new__(Step)
        step.lands, step.leaves = 0.1234, 0.7777
        long = step.leaves - step.lands
        inside = np.where((t >= step.lands) & (t <= step.leaves), push((t - step.lands) / long, style["push"]), 0)
        speed = np.concatenate([[0], np.cumsum((inside[1:] + inside[:-1]) / 2)]) * (t[1] - t[0])
        high = np.concatenate([[0], np.cumsum((speed[1:] + speed[:-1]) / 2)]) * (t[1] - t[0])
        exact = [v @ tones(style["push"]) for v in lifts(t, step)]
        assert np.abs(exact[0] - high).max() < 1e-7 and np.abs(exact[1] - speed).max() < 1e-7


def outside(figure, way):
    """How far the push acts outside of the soles that stand, metres. It is worked out from nothing but where the
    parts of the body are: the pull that moves them and the momentum around their centre."""
    at, dt = figure.spots(way.world, way.place), way.t[1] - way.t[0]
    speed = np.gradient(at, dt, axis=0)
    c, v = ((figure.share[None, :, None] * x).sum(1) for x in (at, speed))
    pull = np.gradient(v, dt, axis=0) + [0, 0, G]
    turn = (figure.share[None, :, None] * np.cross(at - c[:, None], speed - v[:, None])).sum(1)
    turn = gaussian_filter1d(np.gradient(turn, dt, axis=0), 0.012 / dt, axis=0)  # as in `swept`
    place = c[:, :2] - (c[:, 2:] * pull[:, :2] + turn[:, 1::-1] * [1, -1]) / pull[:, 2:]
    first, last = getattr(way, "first", 0), getattr(way, "last", len(way.t) - 1)
    far = []
    for i in range(first + 4, last - 4, 6):
        if pull[i, 2] < 0.3 * G:
            continue
        points = []
        for s, shoe in figure.shoes.items():
            for bone, spot in shoe.corners(0.04) if way.touch[s][i] >= 0 else ():
                k = MAIN.index(bone)
                p = way.place[i, k] + Q.rotate(way.world[i, k], spot - figure.poser.rest[k])
                points += [p[:2]] if p[2] < 0.012 else []
        hull = ConvexHull(np.array(points), qhull_options="QJ")
        far.append((hull.equations[:, :2] @ place[i] + hull.equations[:, 2]).max())
    return np.array(far)


def test_the_floor_carries_the_body_and_pushes_under_the_soles(walker, ways):
    for name, most in dict(walk=0, run=0.03, start=0.07, stop=0.07).items():
        assert outside(walker.figure, ways[name]).max() < most, name
        assert ways[name].miss < 1e-5


def test_soles_neither_slip_nor_sink_in_and_knees_bend_one_way(walker, ways):
    walker.pieces.clear()
    for name, way in ways.items():
        look = walker.sampled(name, way).report
        assert look["sole_mm"] > -0.01 and look["slip_mm"] < 0.5, (name, look)
        assert 0.9 < look["knee_deg"][0] and look["knee_deg"][1] < 125, (name, look)
        assert look["push"] == pytest.approx({"walk": 1.21, "run": 2.2}.get(name, look["push"]), abs=0.05)
    speeds = [walker.sampled(name, ways[name]).report["speed_m_s"] for name in ("walk", "run")]
    assert speeds == pytest.approx(np.array([1.16, 2.7]) * np.sqrt(walker.figure.size), abs=1e-3)


def test_pieces_join_without_a_jump_and_begin_and_end_at_rest(walker):
    take = walker.play(ORDER)
    m, turned = take.matrices, turning(take.matrices)
    assert np.abs(m[0] - np.eye(4)).max() < 1e-6 and np.abs(m[-1] - np.eye(4)).max() < 1e-3
    joints = np.cumsum([walker.piece(name).report["frames"] for name in ORDER])[:-1]
    # the change from frame to frame changes no more where two pieces meet than elsewhere
    jerk = np.abs(np.diff(turned, axis=0)).max(1)
    usual = np.delete(jerk, np.unique(np.concatenate([joints - 2, joints - 1])))
    assert jerk[np.r_[joints - 2, joints - 1]].max() < usual.max()
    n = [walker.piece(name).report["frames"] for name in ("stand", "start", "walk")]
    a, b = (slice(sum(n[:2]) + k * n[2], sum(n[:2]) + (k + 1) * n[2]) for k in (0, 1))
    assert np.array_equal(m[a], m[b])


def test_the_body_walks_away_or_the_floor_runs_back_and_the_air_with_it(walker):
    here, away = walker.play(ORDER), walker.play(ORDER, travel=True)
    way = here.report["way_m"]
    hips = [
        take.matrices[:, 0, :3, 3] + (take.matrices[:, 0, :3, :3] @ walker.skeleton.rest[0])
        for take in (here, away)
    ]
    gone = hips[0][:, 1] - hips[1][:, 1]
    assert way > 2.5 and gone[-1] == pytest.approx(way, abs=1e-3) and (np.diff(gone) > -1e-3).all()
    assert np.abs(hips[0][:, 1] - hips[0][0, 1]).max() < 0.12  # on the spot
    assert not here.way.any() and np.allclose(away.way[:, 1], -gone, atol=1e-9)
    # hair and cloth feel the same share of the speed in both
    assert np.array_equal(here.air, away.air) and not here.air[:, 0].any()
    speed = walker.piece("walk").report["speed_m_s"]
    assert here.air[len(gone) // 2, 1] == pytest.approx(AIR * speed, abs=0.05)


def test_a_smaller_body_takes_the_same_angles_and_quicker_steps():
    small, big = (Gait(figure(k), None, (fps, 1), stand=1 / 30 / 48 * fps) for k, fps in ((0.25, 48), (1.0, 24)))
    a, b = (g.play(["start", "walk"]) for g in (small, big))
    assert small.figure.size == pytest.approx(big.figure.size / 4)
    assert np.allclose(a.matrices[:, :, :3, :3], b.matrices[:, :, :3, :3], rtol=0, atol=1e-9)
    assert np.allclose(4 * a.matrices[:, :, :3, 3], b.matrices[:, :, :3, 3], rtol=0, atol=1e-9)
    x, y = (g.piece("walk").report for g in (small, big))
    assert y["speed_m_s"] == pytest.approx(2 * x["speed_m_s"], abs=1e-2)
    assert x["steps_per_minute"] == pytest.approx(2 * y["steps_per_minute"], abs=1e-2)


def test_a_change_of_gait_meets_both_cycles_and_is_found_from_the_middle_of_the_search():
    g = Gait(figure(), None, (24, 1))
    take = g.play(["walk", "faster", "run"])
    look = take.report["pieces"]["faster"]
    assert look["sole_mm"] > -0.01 and look["slip_mm"] < 0.5 and look["knee_deg"][0] > 0.9 and look["push"] < 3.2
    turned = turning(take.matrices)
    joints = np.cumsum([g.piece(name).report["frames"] for name in ("walk", "faster")])
    jerk = np.abs(np.diff(turned, axis=0)).max(1)
    assert jerk[np.r_[joints - 2, joints - 1]].max() < np.delete(jerk, np.r_[joints - 2, joints - 1]).max()


def test_values_of_a_gait_can_be_changed_and_mistakes_are_told():
    slow = Gait(figure(), None, (30, 1), walk={"speed": 0.58, "arm": {"swing": 5.0}})
    assert slow.tables["walk"]["period"] == pytest.approx(gait.WALK["period"] * np.sqrt(2))
    assert slow.tables["walk"]["arm"] == {**gait.WALK["arm"], "swing": 5.0} and gait.WALK["arm"]["swing"] != 5.0
    assert slow.play(["walk"]).report["pieces"]["walk"]["speed_m_s"] == pytest.approx(
        0.58 * np.sqrt(slow.figure.size), abs=1e-3
    )
    with pytest.raises(ValueError, match="walk has no"):
        Gait(figure(), walk={"sped": 1.0})
    with pytest.raises(ValueError, match="unknown part"):
        Gait(figure(), jump={})
    for wrong in (dict(walk={"speed": 0}), dict(run={"period": -1.0}), dict(run={"contact": 1.2})):
        with pytest.raises(ValueError, match="above 0"):
            Gait(figure(), **wrong)
    with pytest.raises(ValueError, match="list of pieces"):
        walking(figure(), None, "walk", (30, 1))
    with pytest.raises(ValueError, match="cannot follow"):
        slow.play(["stand", "walk"])
    with pytest.raises(ValueError, match="unknown piece"):
        slow.play(["hop"])
    with pytest.raises(ValueError, match="at least one"):
        slow.play([])
    take = walking(figure(), None, ["stand"], (30, 1))
    assert len(take.matrices) == 15 and not take.air.any()
    take = walking(figure(), None, dict(order=["stand"], stand=1.0, travel=True), (30, 1))
    assert len(take.matrices) == 30 and take.report["travel"]


def test_the_sole_is_measured_from_the_shoe():
    sk = figure()
    ankle = sk.rest[sk.index("Foot.L")]
    x, y, z = np.meshgrid([-0.04, 0.04], np.linspace(-0.19, 0.07, 27), [0.0, 0.03, 0.08])
    v = np.stack([x, y, z], -1).reshape(-1, 3) + [ankle[0], ankle[1], 0]
    ids = np.zeros((len(v), 4), int)
    ids[:, 0] = sk.index("Foot.L")
    mesh = dict(vertices=v, joints=ids, weights=np.tile([4095, 0, 0, 0], (len(v), 1)))
    assert gait.sole(sk, mesh, "L")[:2] == pytest.approx((-0.07, 0.19), abs=1e-6)
    body = Gait(sk, mesh).figure
    assert body.shoes["L"].front * body.size == pytest.approx(0.19, abs=1e-6)


def shoes(sk, *ends):
    """Two shoes with soles 7 cm wide that are round at both ends."""
    v, ids = [], []
    for s in "LR":
        ankle, ball = (sk.rest[sk.index(f"{bone}.{s}")] for bone in ("Foot", "Toe"))
        ahead = (ball - ankle) * [1, 1, 0]
        toes = np.linalg.norm(ahead)
        for a, h in [*ends, *((x, 0.0) for x in np.linspace(-0.03, 0.15, 37))]:
            for side in (-0.035, 0.035):
                v.append(
                    ankle * [1, 1, 0] + ahead / toes * a + np.cross(ahead / toes, [0, 0, 1]) * side + [0, 0, h]
                )
                ids.append([sk.index(f"{'Toe' if a > toes else 'Foot'}.{s}"), 0, 0, 0])
    return dict(vertices=np.array(v), joints=np.array(ids), weights=np.tile([4095, 0, 0, 0], (len(v), 1)))


def test_a_round_shoe_rolls_over_its_ends_and_does_not_sink_in(monkeypatch):
    sk, real = figure(), gait.sole
    mesh = shoes(sk, (-0.05, 0.006), (-0.06, 0.02), (0.17, 0.005), (0.19, 0.016), (0.20, 0.035))

    def lowest(measure):
        monkeypatch.setattr(gait, "sole", measure)
        take = walking(sk, mesh, ["stand", "start", "stop"], (24, 1))
        assert take.report["pieces"]["start"]["slip_mm"] < 0.5
        return min(foot["min_mm"] for foot in contacts(sk, mesh, take.matrices).values())

    front = Gait(sk, mesh).figure.shoes["L"].before
    assert len(front.turns) == 3 and (np.diff(front.turns) > 0).all()
    assert lowest(real) > -0.01
    assert lowest(lambda *a: (*real(*a)[:2], None, None)) < -5  # as if it had an edge there
    with pytest.raises(ValueError, match="curve up"):
        Rim([(0.10, 0), (0.12, 0.02), (0.16, 0.021)], np.array([0, -1.0, 0]), np.zeros(3))
