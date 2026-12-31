"""Use an existing humanoid armature (a VRM opened in Blender, for example) as the retarget target.

``probe`` reads the rest pose and writes a joint map and a bind for the ordinary retarget job.
``apply`` keys the resulting target onto a copy of the file. The original is never written.
"""

import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ._staging import staging
from .blender import background
from .contract import DIGITS, HANDS, LIMB, SIDES, TARGET
from .garment import record_surfaces
from .jobs import new_output, read, write
from .kinematics import fraction, unit
from .motion import arrays, mv, number, sha256
from .pipeline import verify
from .skeleton import Body

MAP = "terpsichore-rig-map/0.1"
REPORT = "terpsichore-rig/0.1"
OPTIONAL = {*(f"{name}.{s}" for s in SIDES for name in ("Toe", *HANDS)), *(f"{d}3.{s}" for s in SIDES for d in DIGITS)}
REQUIRED = [name for name in TARGET if name != "Root" and name not in OPTIONAL]
KNOWN = {*REQUIRED, *OPTIONAL}
ALIASES = {
    "Hips": ("hips", "pelvis"),
    "Spine": ("spine",),
    "Chest": ("chest", "spine1"),
    "Neck": ("neck",),
    "Head": ("head",),
    "Clavicle": ("shoulder", "clavicle"),
    "UpperArm": ("upperarm", "arm"),
    "Forearm": ("lowerarm", "forearm"),
    "Hand": ("hand",),
    "Thigh": ("upperleg", "thigh", "upleg"),
    "Shin": ("lowerleg", "shin", "calf", "leg"),
    "Foot": ("foot",),
    "Toe": ("toes", "toebase", "toe", "ball"),
}
FINGERS = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "little": "Little", "pinky": "Little"}
PHALANGES = ("metacarpal", "proximal", "intermediate", "distal")
REST_TOLERANCE_M = 0.002


def spoken(name):
    """(side or None, bare lower-case word) of a bone name in the VRM, VRoid or Mixamo style."""
    word = re.sub(r"^J_Bip_C_", "", name.rsplit(":", 1)[-1])
    side = None
    for pattern in (r"^J_Bip_([LR])_", r"^(Left|Right)(?=[A-Z_ ])", r"^(left|right)(?=[A-Z_ ])",
                    r"[._ -]([LRlr])$", r"[._ -]?([Ll]eft|[Rr]ight)$"):  # fmt: skip
        if found := re.search(pattern, word):
            side = found[1][0].upper()
            word = word[: found.start()] + word[found.end() :]
            break
    word = re.sub(r"[^a-z0-9]", "", word.lower())
    return side, word.removeprefix("hand") if word.startswith("hand") and len(word) > 4 else word


def guess(names):
    """Joint -> bone for names in a known style. Anything ambiguous is left out."""
    table = {}
    for name in names:
        table.setdefault(spoken(name), []).append(name)

    def only(side, words):
        for word in words:
            found = table.get((side, word), [])
            if len(found) == 1:
                return found[0]
        return None

    result = {}
    for joint, words in ALIASES.items():
        for side in SIDES if joint in LIMB else (None,):
            if bone := only(side, words):
                result[joint if side is None else f"{joint}.{side}"] = bone
    for side in SIDES:
        for word, finger in FINGERS.items():
            chain = [b for p in PHALANGES if (b := only(side, (word + p,)))]
            chain = chain or [b for i in (1, 2, 3) if (b := only(side, (f"{word}{i}",)))]
            for i, bone in enumerate(chain[:3], 1):
                result.setdefault(f"{finger}{i}.{side}", bone)
    return result


def check_map(data, names):
    if not isinstance(data, dict) or data.get("schema_version") != MAP or not isinstance(data.get("joints"), dict):
        raise ValueError(f"expected a joint map in schema {MAP}")
    joints = {k: v for k, v in data["joints"].items() if v is not None}
    if unknown := sorted(set(joints) - KNOWN):
        raise ValueError(f"unknown joints in the map: {unknown}")
    if missing := [name for name in REQUIRED if name not in joints]:
        raise ValueError(f"fill in these joints of the map: {missing}")
    if absent := sorted(str(v) for v in joints.values() if v not in names):
        raise ValueError(f"the armature has no bone {absent}")
    if len(set(joints.values())) != len(joints):
        raise ValueError("two joints share one bone")
    for side in SIDES:
        for finger in DIGITS:
            have = [f"{finger}{i}.{side}" in joints for i in (1, 2, 3)]
            if have not in ([False] * 3, [True, False, False], [True, True, False], [True] * 3):
                raise ValueError(f"map {finger}.{side} from the palm outwards without gaps")
    return joints


def carriers(joints, names, parent):
    """Index of the nearest mapped ancestor of each joint's bone, -1 for none."""
    order = list(joints)
    bones = {names.index(bone): i for i, bone in enumerate(joints.values())}
    result = []
    for joint in order:
        i = int(parent[names.index(joints[joint])])
        while i >= 0 and i not in bones:
            i = int(parent[i])
        result.append(bones[i] if i >= 0 else -1)
    if [joint for joint, p in zip(order, result, strict=True) if p < 0] != ["Hips"]:
        raise ValueError("every mapped bone must descend from the mapped hips")
    return np.array(result)


def to_local(world, rest, parent):
    """Bind-relative world rotations -> rotation of each bone in its own rest axes.

    A pose bone rotates by L = (Qp R)^-1 Q R, where R is its rest orientation and Qp the rotation that
    the nearest keyed ancestor carries. Bones in between keep their rest pose and pass Qp on unchanged.
    """
    carried = np.where((parent >= 0)[None, :, None, None], world[:, parent], np.eye(3))
    return (carried @ rest).swapaxes(-1, -2) @ world @ rest


def to_world(local, rest, parent):
    """The inverse of ``to_local``, parents first. Used to verify the conversion."""
    world = np.empty_like(local)
    done = set()
    while len(done) < len(parent):
        for i, p in enumerate(parent):
            if i not in done and (p < 0 or p in done):
                carried = np.eye(3) if p < 0 else world[:, p]
                world[:, i] = carried @ rest[i] @ local[:, i] @ rest[i].T
                done.add(i)
    return world


def stance(points):
    """The retarget assumes a character that stands upright on Z and faces -Y, its left at +X."""
    left, right = points["Thigh.L"], points["Thigh.R"]
    if points["Head"][2] <= points["Hips"][2] or left[0] <= right[0]:
        raise ValueError("the armature must stand on Z with its left side at +X, facing -Y")
    height = points["Head"][2] - min(points[f"Foot.{s}"][2] for s in SIDES)
    if not 0.3 <= height <= 4:
        raise ValueError(f"the armature measures {height:.3g} m from ankle to head, check its unit scale")


def soles(probe, joints, points, side):
    """Lowest skinned points of a foot: forward and height from the ankle, and the share of the toe bone."""
    names = probe["names"].tolist()

    def family(root):
        chosen = {names.index(root)}
        for i, p in enumerate(probe["parent"].tolist()):
            if p in chosen:
                chosen.add(i)
        return chosen

    foot = family(joints[f"Foot.{side}"])
    toe = family(joints[f"Toe.{side}"]) if f"Toe.{side}" in joints else set()
    weights, ids = probe["skin_weights"], probe["skin_bones"]
    share = (weights * np.isin(ids, sorted(foot))).sum(axis=1)
    keep = share > 0.5
    if not keep.any():
        return None
    offset = probe["skin_points"][keep] - points[f"Foot.{side}"]
    forward = (weights * np.isin(ids, sorted(toe)))[keep].sum(axis=1) / share[keep]
    rows = np.column_stack((offset[:, 1:], np.clip(forward, 0, 1)))
    # Only the underside can touch the floor. Keep the lowest point of each 4 mm slice.
    slices = np.round(rows[:, 0] / 0.004).astype(int)
    order = np.lexsort((rows[:, 1], slices))
    first = np.r_[True, np.diff(slices[order]) != 0]
    return rows[order][first]


def flat_sole(points, side):
    """A substitute for a rig without foot geometry: heel and ball on the level of the lowest ankle."""
    drop = -points[f"Foot.{side}"][2]
    ball = points[f"Toe.{side}"][1] - points[f"Foot.{side}"][1]
    return np.array([[0.045, drop, 0.0], [ball, drop, 1.0]])


def bind_from(probe, joints):
    """Rest points of the 42 joints. Toes or fingers that the rig lacks get neutral proportions."""
    names = probe["names"].tolist()
    points = {joint: probe["rest"][names.index(bone), :3, 3] for joint, bone in joints.items()}
    stance(points)
    neutral = {}
    for name, parent, offset, _ in Body().bones():
        neutral[name] = offset + (neutral[parent] if parent else 0)
    filled = []
    for side in SIDES:
        scale = np.linalg.norm(points[f"Hand.{side}"] - points[f"Forearm.{side}"]) / Body().forearm
        turn = Rotation.align_vectors(
            [unit(points[f"Hand.{side}"] - points[f"Forearm.{side}"])],
            [unit(neutral[f"Hand.{side}"] - neutral[f"Forearm.{side}"])],
        )[0]
        for joint in (f"Toe.{side}", *(f"{name}.{side}" for name in HANDS)):
            if joint in points:
                continue
            base = "Foot" if joint.startswith("Toe") else "Hand"
            offset = neutral[joint] - neutral[f"{base}.{side}"]
            if base == "Hand":
                offset = turn.apply(offset) * scale
            else:
                offset = offset * points[f"Foot.{side}"][2] / Body().ankle_height
            points[joint] = points[f"{base}.{side}"] + offset
            filled.append(joint)
    points["Root"] = np.zeros(3)
    sole, basis = {}, {}
    for side in SIDES:
        rows = soles(probe, joints, points, side)
        sole[side] = flat_sole(points, side) if rows is None else rows
        basis[side] = "flat_substitute" if rows is None else "skinned_vertices"
    rest = np.array([points[name] for name in TARGET])
    return dict(names=np.array(TARGET), rest=rest, **sole), {"filled_joints": filled, "soles": basis}


def probe(blend: Path, out: Path, executable: Path, *, armature=None, joint_map: Path | None = None):
    with new_output(out, direct=True) as directory:
        return _probe(blend, directory, executable, armature, joint_map)


def _probe(blend, out, executable, armature, joint_map):
    blend = blend.resolve(strict=True)
    digest = sha256(blend)
    out.mkdir(parents=True, exist_ok=True)
    request = {"mode": "probe", "blend": str(blend), "sha256": digest, "armature": armature}
    background(executable, "_rig_worker.py", request, out)
    data = arrays(out / "rig.npz")
    scene = read(out / "scene.json")
    names = data["names"].tolist()
    table: dict
    if joint_map is None:
        found = guess(names)
        table = {"schema_version": MAP, "joints": {k: found.get(k) for k in (*REQUIRED, *sorted(OPTIONAL))}}
    else:
        table = read(joint_map)
    write(out / "map.json", table)
    missing = [name for name in REQUIRED if not table.get("joints", {}).get(name)]
    result = {
        "schema_version": REPORT,
        "mode": "probe",
        "blend_sha256": digest,
        "armature": scene["armature"],
        "blender": scene["blender"],
        "bones": len(names),
        "missing_joints": missing,
    }
    if not missing:
        joints = check_map(table, names)
        carriers(joints, names, data["parent"])
        bind, info = bind_from(data, joints)
        np.savez(out / "bind.npz", **bind)
        result.update(mapped=len(joints), **info, bind_sha256=sha256(out / "bind.npz"))
    write(out / "rig.json", result)
    return {
        "map": str(out / "map.json"),
        "bind": None if missing else str(out / "bind.npz"),
        "missing_joints": missing,
        **{k: result[k] for k in ("filled_joints", "soles") if k in result},
    }


def rest_of(target):
    """A target stores p = Q rest + t. Recover the bind that it was made with."""
    q, t = target["mat"][0, :, :3, :3].astype(float), target["mat"][0, :, :3, 3].astype(float)
    return mv(q.swapaxes(-1, -2), target["points"][0].astype(float) - t)


def apply(take: Path, blend: Path, joint_map: Path, out: Path, executable: Path, *, armature=None, distal=0.0,
          mute_constraints=False):  # fmt: skip
    """Key a retargeted take onto a copy of the armature and read every frame back from the saved file."""
    if not 0 <= distal <= 1:
        raise ValueError("distal is the share of the middle bend that the last phalanx adds, from 0 to 1")
    # The saved Blender request includes absolute paths to the keys in this folder.
    with new_output(out, direct=True) as directory:
        return _apply(take, blend, joint_map, directory, executable, armature, distal, mute_constraints)


def _apply(take, blend, joint_map, out, executable, armature, distal, mute_constraints):
    receipt = verify(take)
    if "target" not in receipt["outputs"]:
        raise ValueError("run the job with the bind from `rig probe` first")
    target = arrays(take / "target.npz")
    blend = blend.resolve(strict=True)
    digest = sha256(blend)
    out.mkdir(parents=True, exist_ok=True)
    table = read(joint_map)
    request = {"mode": "probe", "blend": str(blend), "sha256": digest, "armature": armature}
    first = out / "probe"
    first.mkdir()
    background(executable, "_rig_worker.py", request, first)
    rig = arrays(first / "rig.npz")
    names = rig["names"].tolist()
    joints = check_map(table, names)
    parent = carriers(joints, names, rig["parent"])
    index = {name: i for i, name in enumerate(target["names"].tolist())}
    frames = len(target["points"])
    rest = np.array([rig["rest"][names.index(b), :3, :3] for b in joints.values()])
    heads = np.array([rig["rest"][names.index(b), :3, 3] for b in joints.values()])
    known = [i for i, joint in enumerate(joints) if joint in index]
    bind = rest_of(target)
    gap = np.linalg.norm(heads[known] - bind[[index[k] for k in joints if k in index]], axis=1)
    if gap.max() > REST_TOLERANCE_M:
        worst = list(joints)[known[int(gap.argmax())]]
        raise ValueError(f"the take was made for another bind ({worst} differs by {gap.max() * 1000:.1f} mm)")
    world = np.empty((frames, len(joints), 3, 3))
    for i, joint in enumerate(joints):
        if joint in index:
            world[:, i] = target["mat"][:, index[joint], :3, :3]
    for i, joint in enumerate(joints):
        if joint not in index:
            finger, side = joint[:-3], joint[-1]
            one, two = (target["mat"][:, index[f"{finger}{k}.{side}"], :3, :3].astype(float) for k in (1, 2))
            world[:, i] = fraction(two @ one.swapaxes(-1, -2), distal) @ two
    local = to_local(world, rest, parent)
    closure = np.abs(to_world(local, rest, parent) - world).max()
    if closure > 1e-5:
        raise ValueError(f"the local rotations do not reproduce the target ({closure:.3g})")
    hips = list(joints).index("Hips")
    np.savez(
        out / "keys.npz",
        bones=np.array(list(joints.values())),
        quaternions=Rotation.from_matrix(local.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(*local.shape[:2], 4),
        hips=target["points"][:, index["Hips"]].astype(float) - heads[hips],
        fps=np.array(receipt["fps"]),
    )
    request.update(mode="apply", keys=str(out / "keys.npz"), hips=joints["Hips"], mute=bool(mute_constraints),
                   armature=read(first / "scene.json")["armature"])  # fmt: skip
    background(executable, "_rig_worker.py", request, out)
    if sha256(blend) != digest:
        raise ValueError("the original file changed while it was read")
    found = arrays(out / "evaluated.npz")
    turned = found["matrices"][..., :3, :3] @ rest.swapaxes(-1, -2)
    angles = np.degrees(Rotation.from_matrix((turned @ world.swapaxes(-1, -2)).reshape(-1, 3, 3)).magnitude())
    distance = np.linalg.norm(
        found["matrices"][..., :3, 3][:, known] - target["points"][:, [index[k] for k in joints if k in index]], axis=-1
    )
    worst = np.unravel_index(int(distance.argmax()), distance.shape)
    errors = {
        "max_rotation_deg": float(angles.max()),
        "max_joint_mm": float(distance.max() * 1000),
        "worst_joint": list(joints)[known[int(worst[1])]],
    }
    if errors["max_rotation_deg"] > 0.02 or errors["max_joint_mm"] > 0.5:
        hint = " (constraints, drivers or bones that ignore their parent can cause this)"
        raise ValueError(f"the saved armature does not follow the target: {errors}{hint}")
    scene = read(out / "scene.json")
    report = {
        "schema_version": REPORT,
        "mode": "apply",
        "scope": "local_review",
        "accepted": False,
        "blend_sha256": digest,
        "run_sha256": sha256(take / "run.json"),
        "map_sha256": sha256(joint_map),
        "frames": frames,
        "fps": receipt["fps"],
        "mapped": len(joints),
        "distal_share": distal,
        "conversion_error": float(closure),
        **scene,
        **errors,
        "output_sha256": {name: sha256(out / name) for name in ("actor.blend", "keys.npz", "evaluated.npz")},
    }
    write(out / "applied.json", report)
    return {"blend": str(out / "actor.blend"), "report": str(out / "applied.json"), "frames": frames, **errors}


def check_parts(parts):
    if not isinstance(parts, dict) or not parts:
        raise ValueError("list the surfaces arm_L, arm_R and cloth_*")
    for name, part in parts.items():
        if not isinstance(part, dict) or not {"object"} <= set(part) <= {"object", "bones", "min_weight"}:
            raise ValueError(f"{name}: expected object and optional bones and min_weight")
        if not isinstance(part["object"], str):
            raise ValueError(f"{name}: object is the name of a mesh")
        if "bones" in part and (
            not isinstance(part["bones"], list) or not part["bones"] or not all(isinstance(b, str) for b in part["bones"])
        ):
            raise ValueError(f"{name}: bones is a list of vertex group names")
        if "min_weight" in part:
            number(part["min_weight"], "min_weight", 0.01, 1)
    return parts


def surfaces(take: Path, applied: Path, movie: Path, parts: Path, meshes: Path, executable: Path):
    """Hand the evaluated arms and clothes of an applied armature to the garment check."""
    receipt = verify(take)
    report = read(applied / "applied.json")
    blend = applied / "actor.blend"
    if report.get("schema_version") != REPORT or report["run_sha256"] != sha256(take / "run.json"):
        raise ValueError("the armature was not made from this take")
    if meshes.exists():
        raise ValueError("choose a new folder for the surfaces")
    # The clothes may have been simulated or corrected after `apply`. Read the file as it is now.
    request = {"mode": "surfaces", "blend": str(blend.resolve(strict=True)), "sha256": sha256(blend),
               "parts": check_parts(read(parts))}  # fmt: skip
    with (
        new_output(meshes, allow_empty=False, invalid="choose a new folder for the surfaces") as output,
        staging(output.parent, ".terpsichore-") as work,
    ):
        background(executable, "_rig_worker.py", request, work)
        scene = read(work / "scene.json")
        points = np.load(work / "vertices.npy", mmap_mode="r", allow_pickle=False)
        try:
            if len(points) != receipt["frames"]:
                raise ValueError(f"the file plays {len(points)} frames, the take has {receipt['frames']}")
            output.rmdir()  # record_surfaces creates the take itself.
            record_surfaces(take, movie, output, arrays(work / "parts.npz"), enumerate(points, 1))
        finally:
            points._mmap.close()
    return {
        "surfaces": str(meshes / "surfaces.json"),
        "frames": receipt["frames"],
        "edited_after_apply": request["sha256"] != report["output_sha256"]["actor.blend"],
        **{k: scene[k] for k in ("triangles", "vertices", "matched_to_render")},
    }
