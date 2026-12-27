import numpy as np
import pytest
from scipy.integrate import quad_vec

from aether import cli, contract
from aether.fields import field
from aether.raster import cameras
from aether.wind import WindField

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


def test_fixed_sample_displacement_including_zero_frequency_and_partial_gust():
    wind = WindField.parse(dict(SPEC, waves=[WAVE, dict(WAVE, frequency_hz=0)]))
    # Split quadrature at each leading and trailing edge of the compact gust.
    direction = np.asarray(GUST["direction"], float)
    direction /= np.linalg.norm(direction)
    arrival = GUST["start_s"] + (SAMPLES - GUST["origin_m"]) @ direction / GUST["propagation_mps"]
    edges = np.r_[arrival, arrival + GUST["duration_s"]]
    for t in (0.0, 0.79, 1.78, 4.2):
        integral, _ = quad_vec(
            lambda time: wind.velocity(SAMPLES, time), 0, t, points=edges.tolist(), epsabs=1e-13, epsrel=1e-13
        )
        np.testing.assert_allclose(wind.displacement(SAMPLES, t), integral, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kind", ["mist_volume", "bokeh_motes", "aura_shell", "ribbon_trail"])
def test_sample_flow_is_world_relative_and_opt_out_is_exact(kind, character, tmp_path):
    shots = cameras(tmp_path / "cameras.json")
    cfg = dict(kind=kind, count=13)
    base = field(cfg, shots[1], shots)
    wind = WindField.parse(SPEC)
    result = field(dict(cfg, wind_coupling=1.25), shots[1], shots, wind=wind)
    np.testing.assert_array_equal(result.mu, base.mu + 1.25 * wind.displacement(base.mu, 1 / 24))
    assert not np.array_equal(result.mu, base.mu)
    assert field(dict(cfg, wind_coupling=0), shots[1], shots, wind=wind).mu.tobytes() == base.mu.tobytes()
    with pytest.raises(ValueError, match="requires wind"):
        field(dict(cfg, wind_coupling=1), shots[1], shots)


def test_wind_is_sealed_and_invalidates_reuse_even_under_same_filename(character, tmp_path):
    path = tmp_path / "weather.json"
    contract.write(path, SPEC)
    config = dict(
        contract.read(character),
        wind="weather.json",
        fields=[dict(kind="mist_volume", count=16, height_m=0.01, radius_m=0.015, sigma_m=0.007, opacity=0.7)],
    )
    contract.write(character, config)
    a, b, c = [tmp_path / p for p in ("before", "reuse", "fresh")]
    cli.dispatch("render", spec=character, target=a)
    assert (a / "source/weather.json").read_bytes() == path.read_bytes()
    contract.write(path, dict(SPEC, base_mps=[1.5, 0, 0]))
    assert cli.dispatch("render", spec=character, target=b, reuse=a)["reused"] == 0
    cli.dispatch("render", spec=character, target=c)
    assert contract.hashes(b) == contract.hashes(c)
    assert contract.digest(a / "frames_beauty/0001.png") == contract.digest(b / "frames_beauty/0001.png")
    assert contract.digest(a / "frames_beauty/0002.png") != contract.digest(b / "frames_beauty/0002.png")
    assert contract.verify(a)["technical_pass"]
    with pytest.raises(ValueError, match="input mismatch"):
        contract.verify(a, character)


def test_wind_precedes_keepout_and_linear_shutter_samples_displaced_positions(character, tmp_path):
    from aether.shutter import Exposure

    a, b = shots = cameras(tmp_path / "cameras.json")
    wind = WindField.parse(SPEC)
    cfg = dict(kind="mist_volume", count=23, height_m=0.01, radius_m=0.01, wind_coupling=0.75)
    at_b = field(cfg, b, shots, wind=wind)
    keep = 0.025
    kept = field(dict(cfg, keepout_radius_m=keep), b, shots, wind=wind)
    delta = at_b.mu - b.dancer
    np.testing.assert_allclose(kept.mu, b.dancer + keep * delta / np.linalg.norm(delta, axis=1)[:, None])
    assert np.all(kept.opacity < at_b.opacity)

    at_a = field(cfg, a, shots, wind=wind)
    shutter = Exposure(dict(shutter_angle_deg=240), a, a, b, at_a.mu, at_b.mu)
    expected = shutter.blur(at_a, at_a.mu, at_b.mu)
    result = shutter.effect(at_a, cfg, shots, wind=wind)
    np.testing.assert_array_equal(result.cov, expected.cov)
    np.testing.assert_array_equal(result.opacity, expected.opacity)
    assert not np.array_equal(at_a.cov, result.cov)


def test_wind_in_preview_overlay_matches_film_and_is_sealed_only_when_needed(character, tmp_path):
    path = tmp_path / "weather.json"
    contract.write(path, SPEC)
    addition = dict(
        wind=path.name,
        lens=dict(shutter_angle_deg=180, aperture_f=1.6),
        fields=[dict(kind="mist_volume", count=20, radius_m=0.02, sigma_m=0.002, height_m=0.02)],
    )
    overlay = tmp_path / "air.json"
    contract.write(overlay, addition)
    preview, full = tmp_path / "preview", tmp_path / "full"
    cli.dispatch("preview", spec=character, target=preview, layers=["film"], overlays=[overlay])
    assert (preview / "source/weather.json").read_bytes() == path.read_bytes()
    contract.write(character, dict(contract.read(character), **addition))
    cli.dispatch("render", spec=character, target=full)
    for a, b in (("film", "frames_beauty"), ("film_depth", "frames_depth")):
        assert contract.hashes(preview / a) == contract.hashes(full / b)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        cli.dispatch("preview", spec=character, target=tmp_path / "bad", layers=["film"])
    for layer in (["scene"], ["materials"], ["scene", "materials"]):
        clean = tmp_path / "-".join(layer)
        cli.dispatch("preview", spec=character, target=clean, layers=layer)
        assert not (clean / "source/weather.json").exists()
        assert contract.verify(clean)["technical_pass"]
