"""File-only retarget → numerical cloth → optical handoff."""

from pathlib import Path

import numpy as np

from ..contract import destination, digest, hashes, read, write
from ..coords import Coords
from ..inbetween.bridge import sealed
from ..physics.motion import read_npz
from .portrait import act, layers
from .rig import skeleton
from .solve import Cast, sole_check


def handoff(take, ledger, motion, profile):
    files = [ledger / "video_ledger.json", take / "manifest.json", profile, motion / "motion.npz"]
    before = [digest(path) for path in files]
    report = read(motion / "retarget.json")
    expected = [report[k] for k in ("source_ledger_sha256", "take_sha256", "profile_sha256", "motion_sha256")]
    if report["accepted"] is not False or before != expected:
        raise ValueError("retarget inputs do not match the supplied files")
    table = read(files[0])
    if (
        table["accepted"] is not False
        or table["schema_version"] != "orpheus-video-ledger/0.1"
        or digest(ledger / "cameras.json") != table["cameras_sha256"]
        or digest(ledger / "key_anchors.npz") != table["anchors_sha256"]
    ):
        raise ValueError("ledger identity mismatch")
    profile_data = read(profile)
    if profile_data["schema_version"] != "orpheus-recast/0.1":
        raise ValueError("invalid recast plan")
    return table, report, profile_data


def schedule(ledger, motion, rig, table, report):
    frames, fps, _ = read_npz(rig, motion / "motion.npz")
    source = table["source_provenance"]
    cameras = read(ledger / "cameras.json")
    with np.load(motion / "motion.npz", allow_pickle=False) as data:
        support = data["support"]
        names = data["names"].tolist()
        target = rig.rest[[rig.index(n) for n in names]]
        if not np.array_equal(target, data["rest"]):
            raise ValueError("motion is incompatible with this rest pose")
        cuts = np.concatenate(
            [np.full(s["frame_range"][1] - s["frame_range"][0] + 1, s["shot_id"]) for s in table["shots"]]
        )
        if not np.array_equal(data["shot_id"], cuts):
            raise ValueError("motion and shot boundaries disagree")
    count = len(frames)
    if (
        not source["total_frames"] == len(cameras["frames"]) == report["frames"] == count == len(cuts)
        or support.shape != (count, 2)
        or not np.isclose(fps[0] / fps[1], source["fps"], rtol=1e-7)
    ):
        raise ValueError("inconsistent motion length, contacts or fps")
    ratio = report["height_ratio"]
    if type(ratio) not in (float, int) or not 0 < ratio <= 20:
        raise ValueError("invalid height ratio")
    for i, cam in enumerate(cameras["frames"]):
        if cam["T"] != i + 1 or cam["x_shot_id"] != cuts[i]:
            raise ValueError("camera shot mismatch")
        for row in cam["matrix"][:3]:
            row[3] *= ratio
        cam["distance_m"] *= ratio
        cam["dancer"] = [float(x * ratio) for x in cam["dancer"]]
    return frames, fps, support, cameras


def film(actor, base, shots, cameras, folder):
    frames = base.copy()
    physical = base.copy()
    reports = []
    cursor = 0
    for shot in shots:
        first, last = shot["frame_range"]
        if not cursor == first <= last < len(base):
            raise ValueError("invalid frame range")
        cursor = last + 1
        section = slice(first, cursor)
        a, b, report = actor.solve(shot, cameras["frames"][section], base[section])
        physical[section], frames[section] = a, b
        if shot["render_mode"] == "closeup_25d":
            track, angles = act(shot, actor.fps[0] / actor.fps[1])
            file = f"acting-{shot['shot_id']:04}.npz"
            np.savez(folder / file, fps=actor.fps, move_names=["blink", "smile", "mouth_open"], morph_track=track)
            report.update(acting=file, angles=angles)
        reports.append(report)
    if cursor != len(base):
        raise ValueError("incomplete frame range")
    np.savez(folder / "physical.npz", matrices=physical, fps=actor.fps)
    np.savez(folder / "poses.npz", matrices=frames, fps=actor.fps)
    write(folder / "cameras.json", cameras)
    return reports


def recast(take, ledger, motion, profile, target):
    take, ledger, motion, profile = map(Path, (take, ledger, motion, profile))
    table, report, plan = handoff(take, ledger, motion, profile)
    mesh, model, atlas = sealed(take)
    sk = skeleton(model)
    base, fps, support, cameras = schedule(ledger, motion, sk, table, report)
    actor = Cast(take, model, sk, mesh, plan, fps)
    contacts = sole_check(sk, mesh, base, support)
    with destination(target) as folder:
        if any(s["render_mode"] == "closeup_25d" for s in table["shots"]):
            coords = Coords(**read(take / "source" / "spec.json")["coords"])
            layers(folder / "portrait", mesh, atlas, coords, plan["portrait"])
        reports = film(actor, base, table["shots"], cameras, folder)
        summary = dict(
            accepted=False,
            frames=len(base),
            fps=fps,
            shots=len(reports),
            **contacts,
            before_mesh_mm=max(s["before_mesh_mm"] for s in reports),
            max_mesh_inside_mm=max(s["max_mesh_inside_mm"] for s in reports),
        )
        if handoff(take, ledger, motion, profile) != (table, report, plan):
            raise ValueError("recast inputs changed")
        write(folder / "recast.json", dict(summary, files=hashes(folder), cuts=reports))
    return summary
