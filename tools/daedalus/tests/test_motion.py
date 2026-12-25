import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from daedalus import __file__ as package_file
from daedalus.contract import Design, read, write
from daedalus.coords import Coords
from daedalus.demo import doll
from daedalus.exporters.glb import BASIS
from daedalus.exporters.model3d import recipe
from daedalus.exporters.terpsichore import TARGET
from daedalus.physics.motion import ACTOR, rate, read_bvh, read_npz
from daedalus.physics.pose import check_pose, contacts
from daedalus.rig.skeleton import humanoid
from daedalus.rig.skinning import LEVELS

C = Coords(0.005, 346)


def test_crown_offset_and_contact_probe():
    sk = humanoid(C, {})
    raised = humanoid(Coords(0.005, 446), {"crown_row": 100})
    assert np.allclose(sk.rest, raised.rest)
    assert raised.record()["weight_levels"] == 4095
    with pytest.raises(ValueError):
        humanoid(C, {"crown_row": 346})
    i = sk.index("Foot.L")
    mesh = dict(
        vertices=np.array([[*sk.rest[i, :2], 0]]),
        joints=np.array([[i, 0, 0, 0]]),
        weights=np.array([[LEVELS, 0, 0, 0]], dtype=np.uint16),
    )
    feet = contacts(sk, mesh, check_pose(sk, step=True))
    assert feet["R"] is None
    assert abs(feet["L"]["min_mm"]) < 1e-8
    assert feet["L"]["max_mm"] > 20


def test_npz_and_bvh_share_clock_and_axes(tmp_path):
    sk = humanoid(C, {})
    names = np.array(ACTOR)
    n = len(names)
    rest = np.array([sk.rest[sk.index(k)] for k in names])
    parents = np.r_[-1, np.zeros(n - 1, dtype=int)]
    root = np.array([[0, 0, 1], [0.12, -0.1, 1.1], [0.05, -0.2, 1.0]])
    zxy = np.array([[0.0, 0.0, 0.0], [20.0, 12.0, 25.0], [12.0, -2.0, -9.0]])
    rotations = BASIS.T @ Rotation.from_euler("ZXY", zxy, degrees=True).as_matrix() @ BASIS
    points = np.einsum("tij,nj->tni", rotations, rest - rest[0]) + root[:, None]
    q = np.broadcast_to(rotations[:, None], (3, n, 3, 3)).copy()
    path = tmp_path / "motion.npz"
    data: dict = dict(fps=[30, 1], names=names, rest=rest, parent=parents, points=points, rotations=q)
    np.savez(path, **data)
    expected, fps, _ = read_npz(sk, path)
    assert fps == (30, 1)
    with pytest.raises(ValueError, match="clock"):
        read_npz(sk, path, [60, 1])
    bones = " ".join(
        f"JOINT {name} {{ OFFSET 0 1 0 CHANNELS 3 Zrotation Xrotation Yrotation End Site {{ OFFSET 0 1 0 }} }}"
        for name in names[1:]
    )
    bvh = tmp_path / "motion.bvh"
    channels = np.column_stack([100 * root @ BASIS.T, zxy, np.zeros((3, (n - 1) * 3))])
    lines = [
        "HIERARCHY",
        "ROOT Hips { OFFSET 0 0 0 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation "
        + bones
        + " }",
        "MOTION",
        "Frames: 3",
        "Frame Time: 0.033333333333",
        *[" ".join(map(str, v)) for v in channels],
    ]
    bvh.write_text("\n".join(lines), encoding="ascii")
    observed, clock, source = read_bvh(sk, bvh)
    assert source == "bvh" and clock == fps
    assert np.allclose(observed, expected, atol=1e-12)
    bvh.write_text("\n".join(lines).replace("Zrotation", "Xrotation"), encoding="ascii")
    with pytest.raises(ValueError):
        read_bvh(sk, bvh)
    points[0, 2, 0] += 0.1
    np.savez(path, **data)
    with pytest.raises(ValueError, match="positions"):
        read_npz(sk, path)
    for bad in ([0, 1], [24, 0], [59.94, 1], [250, 1]):
        with pytest.raises(ValueError):
            rate(bad)


def test_target_requires_the_same_bind_and_clock(tmp_path):
    sk = humanoid(C, {})
    path = tmp_path / "target.npz"
    rest = np.vstack([np.zeros(3), [sk.rest[sk.index(n)] for n in TARGET[1:]]])
    points = np.broadcast_to(rest, (4, *rest.shape)).copy()
    mat = np.broadcast_to(np.eye(4), (4, len(TARGET), 4, 4)).copy()
    mat[:, :, 0, 3] = np.arange(4)[:, None] * 0.01
    points[:, :, 0] += mat[:, :, 0, 3]
    np.savez(path, names=np.asarray(TARGET), points=points, mat=mat)
    with pytest.raises(ValueError, match="clock"):
        read_npz(sk, path)
    matrices, clock, kind = read_npz(sk, path, [60000, 1001])
    assert kind == "target" and clock == (60000, 1001)
    assert np.allclose(matrices[:, :, 0, 3], np.arange(4)[:, None] * 0.01)
    with pytest.raises(ValueError, match="bind mismatch"):
        read_npz(humanoid(Coords(0.006, 346), {}), path, [60, 1])


def test_cli_bridges_only_and_pinned_inputs(tmp_path):
    root = Path(package_file).parent
    forbidden = {"terpsichore", "mv_pipeline", "model3d", "orpheus_catalog"}
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.Import):
                assert not {a.name.split(".")[0] for a in node.names} & forbidden
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                assert node.module and node.module.split(".")[0] not in forbidden
    data = doll()
    (tmp_path / "map.png").write_bytes(b"declared bytes")
    data["materials"]["skin"]["texture"] = "map.png"
    data["vrm"] = dict(name="sample", authors=["test"], licenseUrl="https://vrm.dev/licenses/1.0/")
    spec, out = tmp_path / "spec.json", tmp_path / "recipe.json"
    write(spec, data)
    recipe(spec, out)
    doc = read(out)
    assert [s["operation"] for s in doc["steps"]] == ["external.run", "check.vrm"]
    ctx = Design.load(spec)
    assert {i["sha256"] for i in doc["inputs"].values()} == set(ctx.inputs().values())
    step = doc["steps"][0]
    assert ctx.context() in step["parameters"]["config"]["argv"]
    assert step["outputs"]["texture_0"].endswith(".png")
    with pytest.raises(FileExistsError):
        recipe(spec, out)
