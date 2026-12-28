"""Wind-driven world-space petals. A hit must be a forward sample, never a snapped anchor."""

from dataclasses import replace

import numpy as np
import pytest

from aether import cli, contract
from aether.fields import Petals, field
from aether.raster import cameras
from aether.wind import WindField

BASE = dict(schema_version="wind-field/0.1", base_mps=[0, 0, 0])
FIRST_TARGET = dict(T=2, position_m=[0.01, 0.01, 0.025])
PETAL = dict(kind="falling_petals", targets=[FIRST_TARGET])


def pulse(peak=2.5, width=0.012):
    gust = dict(
        origin_m=[0, 0, 0], direction=[1, 0, 0], start_s=0.5, duration_s=width, propagation_mps=6, peak_mps=peak
    )
    return dict(BASE, gusts=[gust])


def test_check_spawn_against_analytic_gust_and_refine_only_failed_particles():
    # At x=-90 mm a 240 Hz round trip misses by merely 0.026 mm, but its
    # release position misses the analytic solution by more than 0.081 mm.
    wind = WindField.parse(pulse())
    xyz = [[6.3, 0, 1], [-0.082, 0, 1], [-0.09, 0, 1]]
    cfg = dict(fall_mps=0.3, targets=[dict(T=31, position_m=row) for row in xyz])
    plan = Petals(cfg, wind, 30)
    pos, vis = plan.at(31)
    assert [r["hz"] for r in plan.report] == [120, 240, 480]
    # During a full raised cosine pulse s=t-start-x/c, ds/dt=1-W(s)/c.
    # Transit time is D/sqrt(1-peak/c). The pulse never reaches target 0.
    movement = 6 * 0.012 * (1 / np.sqrt(1 - 2.5 / 6) - 1)
    for i, r in enumerate(plan.report):
        assert r["particle"] == i and r["spawn_s"] == 0
        assert r["check_hz"] > 480
        assert r["error_mm"] <= 0.05 and r["check_error_mm"] <= 0.05
        exact = r["spawn_m"][0] + (movement if i else 0)
        assert abs(exact - xyz[i][0]) * 1000 <= 0.05
        assert np.linalg.norm(pos[i] - xyz[i]) * 1000 <= 0.05
        assert vis[i] == 1
        np.testing.assert_array_equal(pos[i], r["arrival_m"])
    assert pos[1, 0] != xyz[1][0]
    assert plan.at(1)[1].max() == plan.at(61)[1].max() == 0


def test_missed_anchor_cannot_publish_even_with_reuse(character, tmp_path):
    base = tmp_path / "old"
    cli.dispatch("render", spec=character, target=base)
    contract.write(tmp_path / "wind.json", pulse(5.5, 0.0045))
    cfg = dict(kind="falling_petals", fall_mps=0.3, targets=[dict(T=25, position_m=[-0.09, 0, 1])])
    contract.write(character, dict(contract.read(character), wind="wind.json", fields=[cfg]))
    target = tmp_path / "bad"
    with pytest.raises(ValueError, match="0.05 mm at 480 Hz"):
        cli.dispatch("render", spec=character, target=target, reuse=base)
    assert not target.exists()
    with pytest.raises(ValueError, match="0.05 mm at 480 Hz"):
        cli.dispatch("preview", spec=character, target=target, select_t=[1], layers=["film"])
    assert not target.exists()
    assert contract.verify(base)["technical_pass"]


def test_fractional_rate_and_ambient_lifetimes_do_not_depend_on_seeks(character, tmp_path):
    wind = WindField.parse(dict(BASE, base_mps=[0.2, -0.1, 0.04]))
    fps = 30000 / 1001
    cfg = dict(
        PETAL,
        count=11,
        wind_coupling=1.5,
        fall_mps=0.46,
        offset_m=[-1, 4, 3],
        targets=[dict(T=120, position_m=[0.145, -0.4, 1.24])],
    )
    plan = Petals(cfg, wind, fps)
    shot = cameras(tmp_path / "cameras.json")[0]
    before = {}
    for T in (1, 59, 60, 61, 107, 120, 121, 170):
        c = replace(shot, T=T, fps=fps, dancer=np.array([1.0, 2.0, 3.0]))
        fx = field(cfg, c, [c], wind=wind, petals=plan)
        before[T] = fx
        assert len(plan.cycles) <= 2
        if 100 <= T <= 121:
            expected = np.array([0.145, -0.4, 1.24]) + np.array([0.3, -0.15, -0.4]) * (T - 120) / fps
            np.testing.assert_allclose(fx.mu[0], expected, rtol=0, atol=1e-13)
            assert fx.opacity[0] > 0
        else:
            assert fx.opacity[0] == 0
    for T in (121, 1, 60, 170, 120):
        c = replace(shot, T=T, fps=fps)
        fx = field(cfg, c, [c], wind=wind, petals=plan)
        for attr in ("mu", "cov", "opacity"):
            assert getattr(fx, attr).tobytes() == getattr(before[T], attr).tobytes()
    assert not np.array_equal(before[120].cov, before[121].cov)
    assert plan.report[0]["check_hz"] == 0


def test_target_surfaces_rotate_about_the_solved_centers_and_guard_every_sample(character, tmp_path):
    camera = replace(cameras(tmp_path / "cameras.json")[0], T=2)
    cfg = dict(PETAL, count=5, targets=[FIRST_TARGET, dict(T=2, position_m=[0.25, 0.1, 0.01])])
    plan = Petals(cfg, None, camera.fps)
    guarded = dict(cfg, face_guard=dict(part="head", radius_m=0.1))
    static = dict(part_names=np.array(["head"]), part=np.array([0]), feather=np.array([0]))
    fx = field(guarded, camera, [camera], static=static, positions=np.zeros((1, 3)), petals=plan)
    n = (len(fx.mu) - 3) // 2
    assert n > 1 and fx.guards[0].start == 0 and fx.guards[0].stop == len(fx.mu)
    np.testing.assert_array_equal(fx.mu[[0, n, -3, -2, -1]], plan.at(2)[0])
    assert np.all(np.linalg.eigvalsh(fx.cov) > 0)
    assert np.linalg.matrix_rank(fx.mu[:n] - fx.mu[0]) == 3
    later = field(cfg, replace(camera, T=3), [camera], petals=plan)
    before = fx.mu[:n] - fx.mu[0]
    after = later.mu[:n] - later.mu[0]
    assert not np.allclose(before, after)
    np.testing.assert_allclose(np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1), atol=1e-14)


def test_guard_preserves_the_character_and_reuse_carries_the_solve(character, tmp_path):
    original = contract.read(character)
    raw, lit, guarded, reused, again = [tmp_path / x for x in ("none", "petal", "guard", "reuse", "again")]
    cli.dispatch("render", spec=character, target=raw)
    single = dict(PETAL, fall_mps=0.01, sigma_m=0.003, color=[2, 0.2, 0.4])
    contract.write(character, dict(original, fields=[single]))
    cli.dispatch("render", spec=character, target=lit)
    protected = dict(single, face_guard=dict(part="strand", radius_m=0.1, fade_m=0.005))
    contract.write(character, dict(original, fields=[protected]))
    assert cli.dispatch("render", spec=character, target=guarded, reuse=lit)["reused"] == 0
    assert contract.hashes(lit / "frames_beauty") != contract.hashes(raw / "frames_beauty")
    for layer in ("frames_beauty", "frames_depth"):
        assert contract.hashes(guarded / layer) == contract.hashes(raw / layer)
    assert cli.dispatch("render", spec=character, target=reused, reuse=guarded)["reused"] == 2
    assert contract.hashes(reused) == contract.hashes(guarded)
    assert cli.main(["replay", str(character), str(reused), str(again)]) == 0
    assert contract.hashes(reused) == contract.hashes(again)
    (row,) = contract.read(again / "render.json")["petal_targets"]
    assert row["T"] == 2 and row["particle"] == row["field"] == 0
    assert row["error_mm"] < 1e-10


@pytest.mark.parametrize(
    "change",
    [
        dict(targets=None),
        dict(targets=[None]),
        dict(targets=[dict(T=True, position_m=[0, 0, 1])]),
        dict(targets=[dict(T=0, position_m=[0, 1, 2])]),
        dict(targets=[dict(T=1, position_m=[0, 1])]),
        dict(targets=[dict(T=1, position_m=[0, 1, 2], phase=0)]),
        dict(count=0),
        dict(count=1, targets=2 * PETAL["targets"]),
        dict(fall_mps=-0.5),
        dict(wind_coupling=1),
        dict(kind="mist_volume"),
        dict(kind="aura_shell", targets=[], fall_mps=0.25),
    ],
)
def test_invalid_petals(character, tmp_path, change):
    shots = cameras(tmp_path / "cameras.json")
    with pytest.raises(ValueError):
        field(dict(PETAL, **change), shots[0], shots)


def test_keepout_fades_a_whole_petal_without_moving_the_target(character, tmp_path):
    cam = cameras(tmp_path / "cameras.json")[1]
    plan = Petals(PETAL, None, cam.fps)
    original = field(PETAL, cam, [cam], petals=plan)
    cfg = dict(PETAL, keepout_radius_m=0.05)
    kept = field(cfg, cam, [cam], petals=plan)
    assert kept.guards[0].stop == len(original.mu)
    np.testing.assert_array_equal(kept.mu[0], plan.report[0]["arrival_m"])
    np.testing.assert_array_equal(kept.mu, original.mu)
    np.testing.assert_array_equal(kept.cov, original.cov)
    np.testing.assert_allclose(kept.opacity, original.opacity * 0.25, rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="keepout_offset_m"):
        field(dict(PETAL, keepout_offset_m=[0, 0, 0]), cam, [cam], petals=plan)


def test_linear_exposure_does_not_connect_separate_flights(character, tmp_path):
    from aether.shutter import Exposure

    cam = cameras(tmp_path / "cameras.json")[0]
    shots = [replace(cam, T=i) for i in (7, 8, 9)]
    a, b, c = shots
    cfg = dict(
        kind="falling_petals", count=1, height_m=0.01, radius_m=0.01, fall_mps=0.03, offset_m=[0.01, 0.01, 0]
    )
    plan = Petals(cfg, None, cam.fps)
    assert a.seconds < plan.phase[0] < b.seconds
    fx = field(cfg, b, shots, petals=plan)
    assert fx.opacity[0] > 0
    old = field(cfg, a, shots, petals=plan)
    before = field(cfg, a, shots, petals=plan, reference=b.T)
    after = field(cfg, c, shots, petals=plan)
    assert np.linalg.norm(old.mu - fx.mu) > 0.04
    assert np.linalg.norm(before.mu - fx.mu) < 0.001
    shutter = Exposure(dict(shutter_angle_deg=180), b, a, c, old.mu, after.mu)
    output = shutter.effect(fx, cfg, shots, petals=plan)
    np.testing.assert_array_equal(output.cov, shutter.blur(fx, before.mu, after.mu).cov)
    assert not np.array_equal(output.cov, shutter.blur(fx, old.mu, after.mu).cov)


@pytest.mark.parametrize("mode", ["lens", "motion_blur"])
def test_overlay_preview_includes_the_same_petals_as_the_render(character, tmp_path, mode):
    doc = contract.read(tmp_path / "cameras.json")
    doc["frames"] = [dict(doc["frames"][0], T=t) for t in range(1, 4)]
    contract.write(tmp_path / "cameras.json", doc)
    np.savez(tmp_path / "take/poses.npz", matrices=np.tile(np.eye(4), (3, 3, 1, 1)), fps=[24, 1])
    contract.write(tmp_path / "wind.json", dict(BASE, base_mps=[0.13, 0.03, 0]))
    petals = dict(
        PETAL,
        count=4,
        radius_m=0.04,
        height_m=0.07,
        sigma_m=0.007,
        keepout_radius_m=0.01,
        face_guard=dict(part="strand", radius_m=0.002),
    )
    overlay = tmp_path / "petals.json"
    config = {"wind": "wind.json", "fields": [petals], mode: {"shutter_angle_deg": 210}}
    contract.write(overlay, config)
    preview, film = tmp_path / "preview", tmp_path / "film"
    cli.dispatch("preview", spec=character, target=preview, select_t=[3, 2, 1], layers=["film"], overlays=[overlay])
    contract.write(character, dict(contract.read(character), **config))
    cli.dispatch("render", spec=character, target=film)
    for p, f in (("film", "frames_beauty"), ("film_depth", "frames_depth")):
        assert contract.hashes(preview / p) == contract.hashes(film / f)
    target = contract.read(film / "render.json")["petal_targets"]
    assert target == contract.read(preview / "preview.json")["petal_targets"]
    assert len(target) == 1 and target[0]["T"] == 2
    assert target[0]["error_mm"] <= 0.05
    assert contract.verify(preview)["technical_pass"]


def test_unbounded_verification_cost_is_refused():
    with pytest.raises(ValueError, match="too fast"):
        Petals(PETAL, WindField.parse(pulse(width=1e-8)), 24)
