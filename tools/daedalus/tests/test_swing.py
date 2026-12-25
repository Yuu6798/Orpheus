import json
import shutil
import subprocess

import numpy as np
import pytest

from daedalus.physics.swing import simulate
from daedalus.viewer.builder import ROOT


@pytest.mark.parametrize("fps", [[30, 1], [60000, 1001]])
def test_two_language_capsule_collision_and_clock(fps):
    node = shutil.which("node")
    if node is None:
        pytest.fail("Node is required for the bilingual physics regression")
    count = 245
    x = np.sin(np.arange(count) * 0.078) * 0.06
    points = np.array([[[v, 0, 0.36], [v, 0, 0.24], [v, 0, 0.12]] for v in x])
    clips = [[[[-0.1, 0.018, 0.08], [0.1, 0.018, 0.17], 0.04]] for _ in x]
    driver = dict(
        fps=fps,
        targets=points.tolist(),
        capsules=clips,
        lengths=[0.12, 0.12],
        drag=7.5,
        stiffness=75.0,
        acceleration=[0.07, 0.32, -0.23],
    )
    expected = np.asarray(simulate(driver))
    # The last link starts inside a capsule. It must move to the outer side.
    a, b, r = clips[0][0]
    d = np.asarray(b) - a
    offset = expected[1:, 2] - a
    axial = np.clip(offset @ d / (d @ d), 0, 1)
    gap = np.linalg.norm(offset - axial[:, None] * d, axis=1) - r
    assert gap.min() >= -1e-10 and gap.min() < 1e-9
    # The root stays at its bone, also in a frame between two ticks, and the links keep their length up to the capsule
    assert np.allclose(expected[:, 0], points[:, 0], atol=1e-12)
    assert abs(np.linalg.norm(expected[:, 1] - expected[:, 0], axis=1) - 0.12).max() < 1e-6
    code = (ROOT / "swing.js").read_text(
        "utf-8"
    ) + "\nprocess.stdout.write(JSON.stringify(simulate(JSON.parse(require('fs').readFileSync(0,'utf8')))))"
    other = json.loads(
        subprocess.check_output([node, "-e", code], input=json.dumps(driver), encoding="utf-8", timeout=20)
    )
    delta = np.linalg.norm(np.array(other) - expected, axis=-1).max() * 1000
    print(f"{fps}: maximum position difference {delta:.12g} mm")
    assert delta < 0.00002
