"""A small painted, two-triangle take. No dependency on a character builder or its working tree."""

import numpy as np
import pytest
from PIL import Image

from aether.contract import SPEC, write


@pytest.fixture
def character(tmp_path):
    take = tmp_path / "take"
    take.mkdir()
    mesh: dict = dict(
        vertices=np.array([[0, 0, 0], [0.02, 0, 0], [0.02, 0.02, 0], [0, 0.02, 0]]),
        faces=np.array([[0, 1, 2], [0, 2, 3]], np.int32),
        normals=np.tile([0.0, 0.0, 1.0], (4, 1)),
        tangent=np.tile([1.0, 0.0, 0.0], (4, 1)),
        uv=np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        line_width=np.ones(4),
        part=np.zeros(4, np.int32),
        part_names=np.array(["strand"]),
        materials=np.array(["paint"]),
        joints=np.tile(np.array([0, 1, 0, 0], np.uint16), (4, 1)),
        weights=np.array([[4095, 0, 0, 0], [0, 4095, 0, 0], [0, 4095, 0, 0], [4095, 0, 0, 0]], np.uint16),
        aU=np.tile([-50.0, 50.0, 0, 0], (4, 1)),
        aV=np.tile([-25.0, 0, 0, 0], (4, 1)),
        gradient_extra=np.tile([2.0, 0, 25.0], (4, 1)),
        gradient_range=np.column_stack([np.arange(4), np.ones(4, dtype=int)]).astype(np.int32),
        move_names=np.array(["lift", "corner"]),
        move_index=np.array([0, 4, 5], np.int32),
        move_vertex=np.array([0, 1, 2, 3, 0], np.int32),
        move_offset=np.array([[0, 0, 0.01]] * 4 + [[0.03, 0, 0]]),
    )
    np.savez(take / "model.npz", **mesh)
    poses = np.tile(np.eye(4), (2, 3, 1, 1))
    poses[1, 1, 2, 3], poses[1, 2, 2, 3] = 0.01, 0.02
    np.savez(take / "poses.npz", matrices=poses, fps=[24, 1])
    write(take / "materials.json", {"paint": {"group": "hair", "image": "strand.png", "alpha_cutoff": 0.25}})
    Image.new("RGBA", (2, 2), (240, 160, 80, 255)).save(take / "strand.png")
    spec = dict(
        schema_version=SPEC,
        take="take",
        stage="bg.npz",
        cameras="cameras.json",
        depth_range_m=[0, 0.2],
        bake=dict(density_per_cm2={"strand": 1.0}, feather_steps=2, feather_step_m=0.001),
    )
    np.savez(
        tmp_path / "bg.npz",
        positions=[[0, 0, -0.05]],
        scales=[[0.08, 0.04, 0.01]],
        colors=[[0.2, 0.5, 0.9]],
        opacity=[1.0],
    )
    m = np.eye(4)
    m[:3, 3] = [0.01, 0.01, 0.1]
    camera = dict(matrix=m.tolist(), focal_px=60, principal_px=[12, 12], distance_m=0.1, dancer=[0.01, 0.01, 0])
    write(
        tmp_path / "cameras.json",
        dict(
            schema_version="model3d-cameras/0.1",
            resolution=[24, 24],
            fps=24,
            frames=[dict(T=1, **camera), dict(T=2, **camera)],
        ),
    )
    path = tmp_path / "spec.json"
    write(path, spec)
    return path
