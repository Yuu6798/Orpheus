import wave
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from terpsichore.biomechanics import balance
from terpsichore.camera import Camera
from terpsichore.cli import main
from terpsichore.generation import generate
from terpsichore.jobs import JOB, LEGACY_JOB, Job, read, write
from terpsichore.motion import arrays, state_hash
from terpsichore.phrasing import arm_path, pcm_samples, wav_accents
from terpsichore.pipeline import freeze, run, solve
from terpsichore.priors import observations, prepare
from terpsichore.skeleton import Body
from terpsichore.validation import anchors


@pytest.mark.parametrize("fps,old_count", [(30, 4), (60, 8), (120, 15), (240, 33)])
def test_grounded_transfer(fps, old_count):
    for legacy, pattern, count in [(True, "study", old_count), (False, "study", 0), (False, "phrase", 0)]:
        m = generate(Body(), Fraction(fps), bpm=130, beats=16, arrangement=pattern, legacy=legacy)
        d = balance(m.points, m.rotations, m.names, fps, 60)
        assert (d.force[:, 2] < 0).sum() == count
        assert np.all((m.support > 0).any(axis=1))
        assert max(a["max_ankle_drift_mm"] for a in anchors(m, m.points, m.names)) < 1e-8


@pytest.mark.parametrize(
    "body",
    [
        Body(thigh=0.355, shank=0.38, hip_radius=0.084, forearm=0.21),
        Body(thigh=0.48, shank=0.46, hip_radius=0.11, upper_arm=0.31, forearm=0.26),
    ],
)
@pytest.mark.parametrize("bpm,travel,reach", [(85, 0, 0.55), (165, 0.105, 0.96), (220, 0.22, 1.1)])
def test_accented_phrases_at_different_proportions(body, bpm, travel, reach):
    fps = Fraction(60000, 1001)
    m = generate(body, fps, bpm=bpm, beats=16, travel_m=travel, reach=reach, accents=[1, 0.4, 0, 0.7] * 4)
    d = balance(m.points, m.rotations, m.names, float(fps), 60)
    assert d.force[:, 2].min() > 0
    assert max(a["max_ankle_drift_mm"] for a in anchors(m, m.points, m.names)) < 1e-8


def test_response_changes_arms_and_swing_foot_but_preserves_downbeats():
    m = generate(Body(), Fraction(60), beats=16)
    study = generate(Body(), Fraction(60), beats=16, arrangement="study")
    np.testing.assert_allclose(study.points[:240], study.points[240:], atol=1e-12)
    for part in ("Foot", "Hand"):
        for side in ("L", "R"):
            p = m.point(part + "." + side)
            assert np.max(abs(p[:240] - p[240:])) > 0.1
    assert np.array_equal(m.support, study.support)
    assert np.ptp(arm_path(np.linspace(4, 6, 30), -1), axis=0).max() == 0
    assert np.ptp(arm_path(np.linspace(4, 6, 30), 1), axis=0).max() > 1


def test_legacy_demo_and_negative_vertical_report(tmp_path):
    path = tmp_path / "old.json"
    write(
        path,
        {
            "schema_version": LEGACY_JOB,
            "mode": "generate",
            "fps": [60, 1],
            "score": {"bpm": 130, "beats": 16},
            "mass_kg": 60,
        },
    )
    job = Job(path)
    result = run(job, tmp_path / "out")
    m = generate(Body(), Fraction(60), bpm=130, beats=16, legacy=True)
    assert result["state_sha256"]["actor"] == state_hash(m.data)
    report = read(tmp_path / "out/report.json")["dynamics"]
    assert report["negative_supported_frames"] == [122, 123, 178, 179, 344, 345, 399, 400]
    assert report["min_vertical_N"] == pytest.approx(-644.68524, abs=0.01)


def test_pcm24_and_fractional_last_sample(tmp_path):
    path = tmp_path / "audio.wav"
    raw = bytes.fromhex("000080 ffffff 000000 ffff7f")
    np.testing.assert_array_equal(pcm_samples(raw, 3), [-8388608, -1, 0, 8388607])
    n = int(Fraction(44100 * 60 * 16, 130))
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 3, 44100, 0, "NONE", "none"))
        stream.writeframes(bytes(3 * n))
    assert wav_accents(path, 130, 16) == [0] * 16
    path.write_bytes(path.read_bytes()[:-3])
    with pytest.raises(ValueError, match="truncated"):
        wav_accents(path, 130, 16)


def test_audio_drives_motion_and_freezes_without_wav(tmp_path):
    path = tmp_path / "hits.wav"
    samples = np.zeros((4, 4000, 2), dtype="<i2")
    samples[:, :400, 0] = np.array([5000, 0, 10000, 2500])[:, None]
    samples[..., 1] = -samples[..., 0]
    with wave.open(str(path), "wb") as stream:
        stream.setparams((2, 2, 8000, 0, "NONE", "none"))
        stream.writeframes(samples.tobytes())
    with pytest.raises(ValueError, match="shorter"):
        wav_accents(path, 120, 5)
    folder = tmp_path / "demo"
    assert main(["demo", str(folder), "--beats", "4", "--audio", str(path)]) == 0
    job = Job(folder / "job.json")
    assert job.spec["schema_version"] == JOB
    assert job.score["accents"] == [0.5, 0, 1, 0.25]
    assert "audio" in read(folder / "recipe.json")["inputs"]
    p = arrays(folder / "take/motion.npz")["points"]
    plain = generate(Body(), Fraction(60), beats=4)
    assert np.allclose(p[30], plain.points[30])
    assert abs(p[60, 0, 2] - plain.points[60, 0, 2]) > 0.005
    path.unlink()
    new = freeze(job, folder / "take", tmp_path / "portable")
    assert run(new, tmp_path / "rebuilt")["reference_matches"] == ["actor"]


@pytest.mark.parametrize("bad", [[0], [0, 1.01], [True, 1], [-0.01, 0], "ab"])
def test_invalid_accents(bad):
    with pytest.raises(ValueError, match="accent"):
        generate(Body(), Fraction(60), beats=2, accents=bad)


@pytest.mark.parametrize("value", [None, -0.1, 1.1, True])
def test_validate_quality_weight_before_loading_inputs(tmp_path, value):
    path = tmp_path / "solve.json"
    write(path, {"schema_version": JOB, "mode": "solve", "fps": [30, 1], "quality_weight": value})
    with pytest.raises(ValueError, match="quality_weight"):
        Job(path)


def test_legacy_jobs_reject_new_settings(tmp_path):
    path = tmp_path / "old.json"
    write(path, {"schema_version": LEGACY_JOB, "mode": "generate", "fps": [30, 1], "score": {"accents": [1]}})
    with pytest.raises(ValueError, match="score"):
        Job(path)


def test_weak_quality_respects_sides_and_manual_sigma():
    xy = np.zeros((13, 17, 2))
    xy[:, 9] = 40
    q = np.ones((13, 17))
    q[3, [5, 7, 9, 16]] = 0
    q[1:12, 10] = 0
    xy[3, [9, 10]] = 70
    cleaned, precision = observations(xy, q, 1, Fraction(30))
    assert cleaned[3, 9, 0] == 40 and xy[3, 9, 0] == 70
    assert cleaned[3, 10, 0] == 70  # no invented trajectory over a long gap
    cam = Camera(390.0, 0.85, 319.0, 179.5, 2.0, (360, 640))
    manual = np.full((13, 2), 4.0)
    config = prepare(cleaned, Body(), cam, Fraction(30), {"wrist_sigma": manual}, precision=precision)
    np.testing.assert_array_equal(config["wrist_sigma"], manual)
    assert config["elbow_sigma"][3, 1] > config["elbow_sigma"][3, 0]
    assert config["image_sigma"][3, 6] > config["image_sigma"][3, 7]
    assert config["arm_shoulder_sigma"][3, 1] > config["arm_shoulder_sigma"][3, 0]
    with pytest.raises(ValueError, match="quality"):
        observations(xy, q + 1, 1, Fraction(30))


def test_wrist_outlier_has_less_influence_on_same_synthetic_track():
    cam = Camera(390.0, 0.85, 319.0, 179.5, 2.0, (360, 640))
    body, fps = Body(), Fraction(30)
    m = generate(body, fps, beats=3, legacy=True)
    xy = cam.landmarks(m)
    quality = np.ones((m.count, 17))
    quality[17:23, 9] = 0

    def estimate(delta, weight):
        marks = dict(xy=xy.copy(), quality=quality, full=np.zeros((1, m.count, 133, 4)))
        marks["xy"][17:23, 9, 0] += delta
        job = SimpleNamespace(body=body, camera=cam, fps=fps, files={}, quality_weight=weight)
        result, info = solve(job, marks)
        assert info["weak_landmarks"] == 6
        return result["arms"]["W"]

    clean = estimate(0, 0)
    previous = np.linalg.norm(estimate(85, 0) - clean, axis=-1)
    adjusted = np.linalg.norm(estimate(85, 1) - clean, axis=-1)
    assert adjusted.max() < previous.max()
