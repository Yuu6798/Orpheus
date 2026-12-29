"""The close-up layers are additive and tied to named parts of the same model."""

from dataclasses import replace

import numpy as np
import pytest

from aether import contract, render
from aether.deform import deform
from aether.portrait import Binding, Details, Landmarks
from aether.raster import Gaussians


def test_jewels_follow_actual_connected_mesh_and_keep_base_cloud(character):
    data = contract.read(character)
    data["bake"]["feather_steps"] = 0
    contract.write(character, data)
    design = contract.Design.load(character, "render")
    static, track, shots = render.inputs(design)
    model = contract.load_npz(design.files["take/model.npz"])
    marks = Landmarks(0.0, 0.0, 3.0, 10.0, 11.0, 14.0, 0.0, 9.0, 4.0, 1.0, 3.0, 2.0, 8.0, 7.0)
    bindings = Binding(model, static, {"stone": ["strand"]}, marks)
    for i in (1, 2):
        posed = deform(static, *track.at(i))
        base = Gaussians(posed.mu, posed.cov, static["rgb"], static["opacity"])
        transform = track.poses[i - 1]
        details = Details(bindings, transform, shots[i - 1])
        assert details.apply(posed, base, layers=()) is base
        n = len(base.mu)
        visible = details.apply(posed, base, layers=("gem",))
        assert len(visible.mu) == n + 36 * len(model["faces"])
        assert np.isfinite(visible.rgb).all()
        assert not np.any(visible.opacity[:n])
        assert np.all(base.opacity > 0) and np.all(visible.opacity[n:] > 0)
        assert np.all(np.linalg.eigvalsh(visible.cov) > 0)
        unchanged = details.apply(posed, base, layers=("skin", "hair", "trim", "contour"))
        np.testing.assert_array_equal(unchanged.rgb, base.rgb)
        np.testing.assert_array_equal(unchanged.opacity, base.opacity)
        with pytest.raises(ValueError):
            details.apply(posed, base, layers=("cloth",))
        with pytest.raises(ValueError):
            details.apply(posed, replace(base, mu=base.mu + 0.1))
    with pytest.raises(ValueError):
        replace(marks, mouth_z=30.0)
    for bad in ({"ear": ["missing"]}, {"face": ["strand"], "ear": ["strand"]}):
        with pytest.raises(ValueError):
            Binding(model, static, bad, marks)
