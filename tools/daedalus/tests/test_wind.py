import numpy as np
import pytest

from daedalus import contract
from daedalus.build import Assembly
from daedalus.coords import Coords
from daedalus.craft.pieces import Frame
from daedalus.craft.sway import LONG_HAIR, Sway
from daedalus.physics.wind import WindField
from daedalus.rig.skeleton import humanoid

GUST = dict(
    origin_m=[-0.6, -0.8, 1.3], direction=[3, 4, 0.4], start_s=0.12, duration_s=1.2, propagation_mps=6, peak_mps=1.7
)
WAVE = dict(k_rad_m=[1.5, -1, 0.3], direction=[-1, 2, 1], frequency_hz=0.36, phase_rad=0.23, amplitude_mps=0.1)
SPEC = dict(
    schema_version="wind-field/0.1",
    accepted=False,
    base_mps=[0.12, -0.025, 0.02],
    gusts=[GUST],
    waves=[
        WAVE,
        dict(k_rad_m=[3, 1.3, -1.1], direction=[1, 1, 0.1], frequency_hz=0.72, amplitude_mps=0.08),
        dict(k_rad_m=[1.3, 5, 4], direction=[0, 0, 1], frequency_hz=1.44, phase_rad=1.7, amplitude_mps=0.06),
    ],
)
SAMPLES = np.array([[0.1, 0.23, 1.2], [0.0, 0.0, 0.0], [1.2, -1.1, 1.4]])


def test_shared_world_velocity_and_delay():
    # Independent packages check the same reference samples, in metres per second.
    field = WindField.parse(SPEC)
    expected = np.array(
        [
            [0.7553086508508624, 0.7012347269864945, 0.12266238110610998],
            [0.8652705999376632, 0.8437338969429541, 0.1277095117000489],
            [0.7797454084028546, 0.987389875700409, 0.1148715701743093],
        ]
    )
    np.testing.assert_allclose(field.velocity(SAMPLES, 0.65), expected, rtol=0, atol=2e-15)
    field = WindField.parse(
        dict(
            SPEC,
            base_mps=[0, 0, 0],
            waves=[],
            gusts=[dict(GUST, direction=[2, 0, 0], origin_m=[0, 0, 0], start_s=0, duration_s=1, peak_mps=2)],
        )
    )
    np.testing.assert_allclose(
        field.velocity([[0, 0, 0], [3, 0, 0], [6, 0, 0]], 0.5), [[2, 0, 0], [0, 0, 0], [0, 0, 0]]
    )
    np.testing.assert_array_equal(
        field.velocity([[0, 0, 0], [3, 0, 0]], np.array([0.5, 1.0])), [[2, 0, 0], [2, 0, 0]]
    )


@pytest.mark.parametrize(
    "override",
    [
        dict(schema_version="wind-field/2"),
        dict(accepted=True),
        dict(speed=3),
        dict(base_mps=[0, 1]),
        dict(gestures=[]),
        dict(gusts=[dict(GUST, direction=[0, 0, 0])]),
        dict(gusts=[dict(GUST, propagation_mps=0)]),
        dict(gusts=[dict(GUST, duration_s=0)]),
        dict(waves=[dict(WAVE, amplitude_mps=True)]),
        dict(waves=[WAVE] * 4),
    ],
)
def test_reject_ambiguous_or_invalid_fields(override):
    with pytest.raises(ValueError, match="wind-field"):
        WindField.parse(dict(SPEC, **override))


def rig(**opts):
    c = Coords(0.005, 346)
    s = Sway(Frame(c), settle=0.1, rate=240, **opts)
    s.chain("lock", [[0, 30, 25], [0, 32, 60], [0, 36, 100]], "Head", LONG_HAIR)
    return s, s.grow(humanoid(c, {}))


def test_recipe_reads_only_declared_wind_file(tmp_path):
    path = tmp_path / "spec.json"
    weather = tmp_path / "weather.json"
    contract.write(weather, SPEC)
    contract.write(path, dict(schema_version=contract.SPEC, files=dict(air="weather.json")))
    design = contract.Design.load(path)
    c = Coords(0.005, 346)
    s = Assembly(design, c).sway(Frame(c), wind_field="air")
    assert design.inputs()["weather.json"] == contract.digest(weather)
    np.testing.assert_array_equal(s.wind_field.velocity(SAMPLES, 0.7), WindField.parse(SPEC).velocity(SAMPLES, 0.7))
    with pytest.raises(KeyError):
        Assembly(design, c).sway(Frame(c), wind_field="undeclared.json")


def test_ordinary_and_forked_replay_use_absolute_time_and_world_position(monkeypatch):
    fps = (30, 1)
    plain, sk = rig(wind_field=SPEC)
    ahead, _ = rig(wind_field=SPEC, lookahead={})
    n = 14
    body = np.tile(np.eye(4), (n, len(sk.names), 1, 1))
    travel = np.repeat(np.array([[1.2, -0.7, 0.2]]), n, axis=0)
    body[:, :, :3, 3] = travel[:, None, :]
    calls = []
    original = WindField.velocity

    def watch(self, x, t):
        calls.append((x.copy(), t))
        return original(self, x, t)

    monkeypatch.setattr(WindField, "velocity", watch)
    full = plain.run(sk, body, fps, way=travel)[0]
    assert len(calls) == (n + 3) * 8
    assert calls[31][1] == 0
    assert calls[-1][1] == pytest.approx((n - 1) / 30)
    assert np.all(calls[0][0][:, 0] > 1)
    clip, report = ahead.run(sk, body, fps, way=travel)
    assert not report["lookahead"]["events"]
    assert full.tobytes() == clip.tobytes() == ahead.run(sk, body, fps, way=travel)[0].tobytes()
    other, _ = rig()
    assert not np.allclose(full, other.run(sk, body, fps, way=travel)[0])


def test_warmups_keep_the_absolute_clock_and_do_not_read_past_their_reset(monkeypatch):
    s, sk = rig(wind_field=SPEC, lookahead=dict(warmup_s=0.2))
    calls = []
    original = WindField.velocity

    def watch(self, x, t):
        calls.append(t)
        return original(self, x, t)

    monkeypatch.setattr(WindField, "velocity", watch)
    n = 35
    body = np.tile(np.eye(4), (n, len(sk.names), 1, 1))
    travel = np.zeros((n, 3))
    a, _ = s.run(sk, body, (30, 1), way=travel)
    assert calls[-40 - 6 * 8] == pytest.approx(23 / 30 + 1 / 240)
    assert calls[-1] == pytest.approx(34 / 30)
    travel[23, 0] = 0.6
    body[23, :, 0, 3] = 0.6
    b, _ = s.run(sk, body, (30, 1), way=travel)
    assert a[30:].tobytes() == b[30:].tobytes()


def test_zero_field_is_neutral_and_vertical_gust_is_not_lost():
    s, sk = rig()
    data = np.tile(np.eye(4), (10, len(sk.names), 1, 1))
    data[:, 0, 0, 3] = np.linspace(0, 0.1, len(data))

    def run(base):
        t, _ = rig(wind_field=dict(SPEC, base_mps=base, gusts=[], waves=[]))
        return t.run(sk, data, (30, 1))[0]

    rest = s.run(sk, data, (30, 1))[0]
    assert run([0, 0, 0]).tobytes() == rest.tobytes()
    assert np.max(abs(run([0, 0, 1.7]) - rest)) > 1e-5
