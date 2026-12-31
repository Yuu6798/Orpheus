"""Joint names and limits of a retarget target, shared with the story compiler.

Standard library only. ``src/mv_pipeline/story/terpsichore_contract.py`` is a byte-for-byte copy, because
the two packages are installed separately. Change this file first, then copy it (a test compares them).
"""

import re

SIDES = ("R", "L")
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
BODY = ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head")
LIMB = ("Clavicle", "UpperArm", "Forearm", "Hand", "Thigh", "Shin", "Foot", "Toe")
HANDS = tuple(f"{finger}{i}" for finger in DIGITS for i in (1, 2))
# A target has a world root and a single chest joint. Its 42 names never include UpperChest.
TARGET = (
    "Root",
    *(name for name in BODY if name != "UpperChest"),
    *(f"{part}.{side}" for side in SIDES for part in (*LIMB, *HANDS)),
)

MAX_ARRAYS = 128
MAX_BYTES = 768 * 1024**2
MAX_JOINTS = 256
ARRAY_FILE = re.compile(r"[A-Za-z_]\w*\.npy")
JOINT_NAME = re.compile(r"[a-zA-Z_][a-zA-Z_0-9.-]{0,95}")

PROFILE = (
    "followers", "panels", "pivot", "arm_edits", "pelvis_lift_m", "clearance_m", "wrist_alignment",
    "clavicle_limit_deg", "arm_clearance", "motion_limits",
)  # fmt: skip
MOTION_LIMITS = {"max_deg_s": 2160.0, "max_energy": 50.0, "safety": 0.98}
PIVOT = ("frames", "y_m")
ARM_EDIT = ("bone", "axis", "angle", "frames")
CLEARANCE = ("chest_spheres", "upper_start", "hand_radius_m")
EDITABLE = tuple(f"{part}.{side}" for side in SIDES for part in ("UpperArm", "Forearm"))
ALIGNMENTS = ("none", "world", "camera")
MAX_SPHERES = 16
MIN_CLAVICLE_LIMIT = 0.01
RANGES = {
    "pelvis_lift_m": (-0.2, 0.2),
    "clearance_m": (0, 0.05),
    "clavicle_limit_deg": (0, 15),
    "pivot.y_m": (-0.2, 0.2),
    "arm_edits.angle": (-180, 180),
    "arm_clearance.hand_radius_m": (0, 0.2),
    "arm_clearance.upper_start": (0, 1),
    "chest_spheres.centre": (-2, 2),
    "chest_spheres.radius": (0.0001, 1),
}


class ContractError(ValueError):
    """``code`` names the failed group, ``str(error)`` explains it."""

    def __init__(self, code, message, unknown=()):
        self.code = code
        self.unknown = unknown
        super().__init__(message)


def expect(condition, code, message):
    if not condition:
        raise ContractError(code, message)


def within(value, key):
    low, high = RANGES[key]
    return type(value) in (float, int) and low <= value <= high


def frame_keys(value, count):
    return isinstance(value, list) and len(value) == count and all(type(v) is int for v in value)


def known(data, allowed, code):
    expect(isinstance(data, dict), code, f"{code} must be a mapping")
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ContractError(code, f"unknown {code} keys: {unknown}", unknown)


def check_joints(names, profile):
    """Names of a bind: the 42 joints plus exactly the declared followers and panels."""
    expect(
        1 <= len(names) <= MAX_JOINTS and all(JOINT_NAME.fullmatch(n) for n in names),
        "names", "joint names must be ASCII identifiers",
    )
    declared = [*TARGET, *profile.get("followers", {}), *profile.get("panels", [])]
    expect(
        len(names) == len(set(names)) == len(declared) and set(names) == set(declared),
        "joints", "bind must contain the required body and only the declared followers and panels",
    )


def check_clearance(data):
    known(data, CLEARANCE, "arm_clearance")
    rows = data.get("chest_spheres", [])
    radius = data.get("hand_radius_m", 0)
    expect(
        isinstance(rows, list) and len(rows) <= MAX_SPHERES
        and within(radius, "arm_clearance.hand_radius_m") and (rows or radius),
        "arm_clearance", "expected up to sixteen chest spheres or a hand radius",
    )
    expect(
        within(data.get("upper_start", 0), "arm_clearance.upper_start") and (rows or "upper_start" not in data),
        "upper_start", "upper_start needs chest spheres and a fraction in [0, 1]",
    )
    for row in rows:
        expect(
            isinstance(row, list) and len(row) == 4
            and all(within(v, "chest_spheres.centre") for v in row[:3]) and within(row[3], "chest_spheres.radius"),
            "chest_spheres", "a chest sphere is [x, y, z, radius] in metres",
        )


def check_motion_limits(data):
    """An explicit object opts in. Omitted fields use the Daedalus limits with a safety margin."""
    known(data, MOTION_LIMITS, "motion_limits")
    for key, value in data.items():
        expect(
            type(value) in (float, int) and 0 < value < float("inf")
            and (key != "safety" or 0.1 <= value <= 1),
            "motion_limits", f"invalid motion_limits.{key}",
        )


def check_profile(profile, frames):
    """Everything about a profile that does not need the bind or the motion. Returns (alignment, limit)."""
    known(profile, PROFILE, "profile")
    if "motion_limits" in profile:
        check_motion_limits(profile["motion_limits"])
    followers = profile.get("followers", {})
    expect(
        isinstance(followers, dict) and all(type(v) is int and 0 <= v < frames for v in followers.values()),
        "followers", "a follower delay is an integer frame count inside the motion",
    )
    panels = profile.get("panels", [])
    expect(
        isinstance(panels, list) and all(isinstance(v, str) and v.strip() for v in panels),
        "panels", "panels is a list of joint names",
    )
    expect(
        within(profile.get("pelvis_lift_m", 0), "pelvis_lift_m") and within(profile.get("clearance_m", 0), "clearance_m"),
        "offsets", "pelvis_lift_m or clearance_m out of range",
    )
    pivot = profile.get("pivot", {})
    known(pivot, SIDES, "pivot")
    for item in pivot.values():
        known(item, PIVOT, "pivot")
        span = item.get("frames")
        expect(
            frame_keys(span, 2) and 0 <= span[0] < span[1] < frames and within(item.get("y_m", 0), "pivot.y_m"),
            "pivot_values", "forefoot pivot outside motion",
        )
    edits = profile.get("arm_edits", [])
    expect(isinstance(edits, list), "arm_edits", "arm_edits is a list")
    for edit in edits:
        known(edit, ARM_EDIT, "arm_edits")
        span = edit.get("frames")
        expect(
            edit.get("bone") in EDITABLE and edit.get("axis") in ("x", "y", "z")
            and within(edit.get("angle"), "arm_edits.angle") and frame_keys(span, 4)
            and 0 <= span[0] < span[1] <= span[2] < span[3],
            "arm_edits_values", "unsupported arm correction",
        )
    alignment = profile.get("wrist_alignment", "none")
    expect(alignment in ALIGNMENTS, "wrist_alignment", "wrist_alignment must be none, world or camera")
    limit = profile.get("clavicle_limit_deg", 0)
    expect(
        within(limit, "clavicle_limit_deg")
        and (limit == 0 or (limit >= MIN_CLAVICLE_LIMIT and alignment != "none")),
        "clavicle_limit_deg", "clavicle_limit_deg requires wrist_alignment and a limit of at least 0.01 degrees",
    )
    if "arm_clearance" in profile:
        expect(limit > 0, "clearance_limit", "arm_clearance requires a positive clavicle_limit_deg")
        check_clearance(profile["arm_clearance"])
    return alignment, limit
