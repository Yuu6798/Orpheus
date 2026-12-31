"""Synthetic spin, real Sway and camera-plane footprint, without any imported character."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from daedalus.coords import Coords
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import LONG_HAIR, Sway, body_of
from daedalus.look.npr import chiaroscuro_rim, lighting, rim_settings
from daedalus.physics.hair import GOLDEN_ANGLE, HairWave, hull_area
from daedalus.physics.lookahead import Correction, Rollout
from daedalus.rig.skeleton import frames, humanoid

WIND = dict(
    schema_version="wind-field/0.1",
    base_mps=[0.2, 0, 0],
    waves=[dict(k_rad_m=[0.1, 0.5, 3], direction=[1, 0.2, 0], frequency_hz=0.92, amplitude_mps=1.5)],
)


def spin(count=15, number=3, *, active=True):
    coords = Coords(0.005, 346)
    names = [f"lock{i}" for i in range(number)]
    wave = dict(chains=names, spin_ranges=[[0, count - 1]], w_spread=1)
    sway = Sway(
        Frame(coords),
        rate=240,
        settle=0,
        rounds=2,
        lookahead=dict(hair_wave=wave) if active else {},
        wind_field=WIND,
    )
    sway.bar("body", "Chest", [0, 0, 100], [0, 0, 177], 17)
    for i, name in enumerate(names):
        x = (i - (number - 1) * 0.5) * 16
        sway.chain(
            name,
            [[x, 43, 46], [x * 1.05, 52, 74], [x * 1.2, 58, 105], [x * 1.3, 60, 142], [x * 1.45, 61, 177]],
            "Head",
            LONG_HAIR,
            avoid=("body",),
            gap=2,
        )
    sk = sway.grow(humanoid(coords, {}))
    rotations = Rotation.from_euler("z", np.linspace(-0.62, 0.66, count)[:, None]).as_matrix()
    base = frames(sk, np.tile(sk.rest[0], (count, 1)), {"Hips": rotations})
    return sway, sk, base


def test_spread_on_spin_and_replay():
    sway, sk, base = spin()
    keep = base.copy()
    wave = sway.lookahead.hair_wave
    phase, mask = wave.bind(sway, len(base))
    assert mask.all() and np.allclose(phase[::4], np.arange(3) * GOLDEN_ANGLE)
    assert phase[3] == pytest.approx(np.pi * 2)
    work, report = sway.run(sk, base, (30, 1))
    repeat, again = sway.run(sk, base, (30, 1))
    assert work.tobytes() == repeat.tobytes() and report == again
    assert base.tobytes() == keep.tobytes()
    result = report["lookahead"]
    assert not result["accepted"] and result["after_mm"] == 0
    (turn,) = result["hair_wave"]["turns"]
    assert turn["candidates"] == 9 and turn["area_after_m2"] >= turn["area_before_m2"] > 0
    quiet, sk2, m = spin(active=False)
    direct, report2 = quiet.run(sk2, m, (30, 1))
    assert not np.array_equal(direct, work)
    assert "hair_wave" not in report2["lookahead"]


def test_grazing_projection_and_unselected_locks():
    assert hull_area([(0, 1), (0, 1), (0, 2), (0, 3)]) == 0
    assert hull_area([(0, 1), (1, 0), (0, 0), (1, 1), (0.5, 0.5)]) == 1
    sway, _, _ = spin()
    wave = HairWave.parse({"chains": ["lock1"]})
    phase, mask = wave.bind(sway, 15)
    assert mask.sum() == 4 and not phase[~mask].any()
    wind = sway.wind_field
    x = np.array([b["tail"] for b in sway.bones])
    assert np.array_equal(wind.velocity(x, 0.2)[~mask], wind.velocity(x, 0.2, response_phase=phase)[~mask])
    for bad in (
        {"chains": []},
        {"chains": ["a", "a"]},
        {"chains": ["a"], "spin_ranges": [[0, 5], [4, 6]]},
        {"chains": ["a"], "travel_rad": float("nan")},
    ):
        with pytest.raises(ValueError):
            HairWave.parse(bad)
    with pytest.raises(ValueError):
        HairWave.parse({"chains": ["missing"]}).bind(sway, 15)


def test_continuous_spin_replays_the_wind_and_checks_each_lap():
    from daedalus.physics.lookahead import Options

    sway, sk, base = spin(9)
    sway.laps = 2
    wave = dict(chains=list(sway.chains), spin_ranges=[[0, 8]])
    sway.lookahead = Options.parse(dict(solver="shooting", hair_wave=wave), sway.laps)
    out, report = sway.run(sk, base, (30, 1))
    audit = report["lookahead"]
    (turn,) = audit["hair_wave"]["turns"]
    assert turn["area_after_m2"] >= turn["area_before_m2"] > 0 and turn["candidates"] == 9
    assert audit["after_mm"] <= audit["before_mm"] and audit["warmup_s"] == 0
    sway.lookahead = Options.parse(dict(solver="shooting", hair_wave={**wave, "w_spread": 0}), sway.laps)
    quiet, report = sway.run(sk, base, (30, 1))
    assert report["lookahead"]["hair_wave"]["turns"] == []
    if turn["correction"] is None:
        np.testing.assert_array_equal(out, quiet)


def test_turn_gain_is_local_to_the_selected_chains():
    from dataclasses import replace

    sway, sk, base = spin()
    wave = HairWave.parse({"chains": ["lock1"]})
    sway.lookahead = replace(sway.lookahead, hair_wave=wave)
    track = Rollout(sway, sk, (30, 1), *body_of(sk, base), np.zeros((len(base), 2)), 240)
    drive = track.drive(7, [Correction(0, 15, (0.13, 0.72, 1.0), hair_only=True)])
    drive(1)
    for old, new in ((track.default[0], track.solver.stiff), (track.default[2], track.solver.damp)):
        assert np.array_equal(old[~track.lock_mask], new[~track.lock_mask])
        assert not np.array_equal(old[track.lock_mask], new[track.lock_mask])


def test_only_visible_irises_emit_and_rim_is_grazing():
    rgb = np.broadcast_to([0.2, 0.1, 0.05], (4, 3))
    out = chiaroscuro_rim(rgb, [0.1, 0.1, 0.1, 0.95], [1, 1, 0, 1], [0, 1, 0, 0], {})
    assert np.allclose(out[0], rgb[0] * 0.012)
    assert np.allclose(out[1], rgb[1] * 3.5)
    assert out[2, 0] > 2 and np.allclose(out[3], rgb[3])
    parts = [SimpleNamespace(material="m", part_id="gold", line_width=np.ones(1))]
    materials = {"m": dict(group="face", kind="skin")}
    assert "chiaroscuro_rim" not in lighting(parts, materials, {})
    row = lighting(parts, materials, {"look": {"chiaroscuro_rim": {"iris_parts": ["gold"]}}})
    assert row["chiaroscuro_rim"] == rim_settings(dict(iris_parts=["gold"]))
    for bad in ({"iris_parts": ["missing"]}, {"rim_intensity": False}, {"shadow_fill_threshold": 1.1}, {"x": True}):
        with pytest.raises(ValueError):
            lighting(parts, materials, {"look": {"chiaroscuro_rim": bad}})
