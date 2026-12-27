"""A cut is a change between neighbours, not a grouping by ID."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from aether import contract
from aether.fields import field
from aether.raster import cameras
from aether.shutter import exposure


@pytest.mark.parametrize("value", [True, False, None, 1.0, [], {}])
def test_invalid_shot_id(character, tmp_path, value):
    path = tmp_path / "cameras.json"
    doc = contract.read(path)
    doc["frames"][1]["shot_id"] = value
    contract.write(path, doc)
    with pytest.raises(ValueError, match="shot_id"):
        cameras(path)


@pytest.mark.parametrize("row", [{"x_shot_id": False}, {"x_shot_id": 1, "shot_id": 1}])
def test_invalid_extension_or_ambiguous_shot_id(character, tmp_path, row):
    path = tmp_path / "cameras.json"
    doc = contract.read(path)
    doc["frames"][1].update(row)
    contract.write(path, doc)
    with pytest.raises(ValueError, match="shot_id"):
        cameras(path)


def test_exposure_never_samples_across_cuts(character, tmp_path):
    base = cameras(tmp_path / "cameras.json")[0]
    shots = [replace(base, T=i, shot_id=k) for i, k in enumerate([1, 1, "1", 1, 1, 1], 1)]
    samples = [SimpleNamespace(mu=np.full((1, 3), c.T)) for c in shots]
    reads = []

    def at(t):
        reads.append(t)
        return samples[t - 1]

    source = SimpleNamespace(at=at)
    for i, pair in enumerate([(1, 2), (1, 2), None, (4, 5), (4, 6), (5, 6)]):
        reads.clear()
        shutter = exposure({"lens": {"shutter_angle_deg": 180}}, shots, i, source, samples[i])
        if pair is None:
            assert shutter is None and not reads
        else:
            assert shutter is not None
            assert (shutter.before.T, shutter.after.T) == pair
            assert reads == [t for t in pair if t != i + 1]
            assert shutter.previous_stage is samples[pair[0] - 1].mu
            assert shutter.next_stage is samples[pair[1] - 1].mu


def test_trail_is_clamped_at_each_cut_even_when_an_id_recurs(character, tmp_path):
    path = tmp_path / "cameras.json"
    doc = contract.read(path)
    base = doc["frames"][0]
    rows = []
    for i, who in enumerate([1, "1", 1, 1, None, None]):
        row: dict = dict(base, T=i + 11, dancer=[0.1 * i, 0, 0])
        if who is not None:
            row["shot_id"] = who
        rows.append(row)
    doc["frames"] = rows[::-1]
    contract.write(path, doc)
    shots = cameras(path)
    assert [c.shot_id for c in shots] == [1, "1", 1, 1, None, None]
    config = dict(kind="ribbon_trail", count=20, trail_s=0.3)
    for i, start in enumerate([0, 1, 2, 2, 4, 4]):
        c = shots[i]
        full = field(config, c, shots)
        isolated = field(config, c, shots[start : i + 1])
        for name in ("mu", "cov", "opacity"):
            np.testing.assert_array_equal(getattr(full, name), getattr(isolated, name))
        if i > start:
            assert not np.array_equal(full.mu, field(config, c, [c]).mu)
    uncut = [replace(c, shot_id=None) for c in shots]
    assert not np.array_equal(field(config, uncut[2], uncut).mu, field(config, shots[2], shots).mu)
