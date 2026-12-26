"""Fail-closed, full-frame garment contact check for a rendered, retargeted take."""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .intersections import Patch
from .jobs import read, write
from .motion import arrays, rate, sha256
from .pipeline import verify
from .video import check_clock, find_ffmpeg

SCHEMA = "terpsichore-surfaces/0.1"
ARMS = ("arm_L", "arm_R")
REPORT = "terpsichore-garment-check/0.1"
DECLARED = "terpsichore-contacts/0.1"
KINDS = ("surface", "containment")
MAX_BETWEEN = 8


class GarmentContact(ValueError):
    """A completed scan with findings, distinct from missing or unusable evidence."""

    def __init__(self, result, directory):
        first = result["first_frame"] if "first_frame" in result else result["intervals"][0][0]
        self.summary = {
            "garment_status": "intersections",
            "report": str(directory / "contacts.json"),
            "first_frame": first,
            "frames_checked": result["frames_checked"],
            "affected_frames": result["affected_frames"],
        }
        between = result.get("between_affected", 0)
        note = f" and {between} intervals between frames" if between else ""
        super().__init__(f"garment intersections in {result['affected_frames']} frames{note}, first {first}")


def _sources(take, meshes, movie):
    return {
        "run": sha256(take / "run.json"),
        "video": sha256(movie),
        "topology": sha256(meshes / "topology.npz"),
        "poses": sha256(meshes / "poses.npy"),
    }


def _index(topology, n):
    ids = topology.pop("frames")
    if ids.dtype.kind not in "iu" or not np.array_equal(ids, np.arange(1, n + 1)):
        raise ValueError("expected every frame once, in order, starting at 1")
    clothes = sorted(set(topology) - set(ARMS))
    if (
        not all(key in topology for key in ARMS)
        or not clothes
        or not all(re.fullmatch("cloth_[a-zA-Z0-9_]+", k) for k in clothes)
    ):
        raise ValueError("both arms (arm_L, arm_R) and named cloth_* surfaces required")
    return [(arm, cloth) for cloth in clothes for arm in ARMS] + [ARMS]


def _points(xyz, shape):
    if (
        not xyz.size
        or xyz.shape != shape
        or xyz.dtype.kind != "f"
        or xyz.dtype.itemsize not in (4, 8)
        or not np.isfinite(xyz).all()
        or np.max(np.abs(xyz)) > 1e5
    ):
        raise ValueError("expected finite world-space vertices in metres")


def record_surfaces(take: Path, movie: Path, meshes: Path, topology: dict, poses):
    """Renderer adapter. Yield (one-based frame, evaluated world-space V×3) in presentation order."""
    run = verify(take)
    n = run["frames"]
    if "target" not in run["state_sha256"]:
        raise ValueError("a retargeted take is required")
    if not movie.is_file() or not movie.stat().st_size:
        raise ValueError("a local video is required")
    source = sha256(take / "run.json"), sha256(movie)
    ids = np.arange(1, n + 1)
    _index({**topology, "frames": ids}, n)
    meshes.mkdir(exist_ok=False, parents=True)
    np.savez(meshes / "topology.npz", frames=ids, **topology)
    mmap = None
    count = 0
    try:
        for i, xyz in poses:
            count += 1
            if type(i) is not int or i != count or i > n:
                raise ValueError("missing, repeated or out-of-order mesh frame")
            xyz = np.asarray(xyz)
            if mmap is None:
                _points(xyz, (len(xyz), 3))
                mmap = np.lib.format.open_memmap(
                    meshes / "poses.npy", mode="w+", dtype=xyz.dtype, shape=(n, *xyz.shape)
                )
            _points(xyz, mmap.shape[1:])
            if xyz.dtype != mmap.dtype:
                raise ValueError("inconsistent evaluated vertex type")
            mmap[i - 1] = xyz
        if count != n or mmap is None:
            raise ValueError("incomplete mesh capture")
        mmap.flush()
    finally:
        del mmap
    hashes = _sources(take, meshes, movie)
    if source != (hashes["run"], hashes["video"]):
        raise ValueError("take or video changed while recording surfaces")
    write(
        meshes / "surfaces.json",
        {"schema_version": SCHEMA, "fps": run["fps"], "frames": n, "sha256": hashes},
    )


def _clock(movie, frames, fps):
    command = [
        find_ffmpeg("full clip verification"),
        "-nostdin",
        "-hide_banner",
        "-xerror",
        "-threads",
        "3",
        "-protocol_whitelist",
        "file,pipe",
        "-f",
        "mov",
        "-i",
        str(movie),
        "-map",
        "0:v",
        "-vf",
        "showinfo=checksum=0",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(frames + 1),
        "-f",
        "null",
        "-",
    ]
    with tempfile.TemporaryFile("w+", encoding="utf8", errors="replace") as log:
        result = subprocess.run(command, timeout=900, stdout=subprocess.DEVNULL, stderr=log, check=False)
        if result.returncode:
            raise ValueError("cannot decode the complete MP4")
        log.seek(0)
        lines = [s for s in log if "showinfo" in s]
    sizes = {m.groups() for line in lines if (m := re.search(r"\bs:(\d+)x(\d+)", line))}
    if len(sizes) != 1:
        raise ValueError("expected one frame size")
    return check_clock(lines, frames, tuple(map(int, sizes.pop())), rate(fps))


def _spans(frames):
    spans = []
    for i in frames:
        if not spans or spans[-1][1] + 1 != i:
            spans.append([i, i])
        else:
            spans[-1][1] = i
    return spans


def declarations(path, frames):
    """Contacts the choreography or the costume intends. Each names one pair, a frame range and a reason."""
    data = read(path)
    if data.get("schema_version") != DECLARED or set(data) != {"schema_version", "contacts"}:
        raise ValueError(f"expected contacts in schema {DECLARED}")
    rows = data["contacts"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a list of declared contacts")
    result = []
    for row in rows:
        if not isinstance(row, dict) or not {"pair", "frames", "reason"} <= set(row) <= {
            "pair", "frames", "reason", "kinds"
        }:
            raise ValueError("a declared contact needs pair, frames and reason, optionally kinds")
        pair, span, kinds = row["pair"], row["frames"], row.get("kinds", ["surface"])
        if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(p, str) for p in pair):
            raise ValueError("a declared pair names two surfaces")
        if (
            not isinstance(span, list) or len(span) != 2
            or any(type(v) is not int for v in span) or not 1 <= span[0] <= span[1] <= frames
        ):
            raise ValueError("declared frames are [first, last], one-based and inside the take")
        if not isinstance(kinds, list) or not kinds or not set(kinds) <= set(KINDS):
            raise ValueError(f"declared kinds are {' or '.join(KINDS)}")
        if not isinstance(row["reason"], str) or not row["reason"].strip():
            raise ValueError("write down why a contact is intended")
        result.append({"pair": pair, "frames": span, "kinds": kinds, "reason": row["reason"], "used": 0})
    return result


def _declared(allowed, pair, kind, first, last):
    for row in allowed:
        if (
            set(row["pair"]) == set(pair) and kind in row["kinds"]
            and row["frames"][0] <= first and last <= row["frames"][1]
        ):
            row["used"] += 1
            return True
    return False


def _refit_patches(patches, vertices, label):
    for name, part in patches.items():
        try:
            part.refit(vertices)
        except ValueError as exc:
            raise ValueError(f"{label}, {name}: {exc}") from exc


def _inspect_between(patches, pairs, results, allowed, previous, vertices, frame_idx, between, crossed):
    for k in range(1, between + 1):
        fraction = k / (between + 1)
        _refit_patches(patches, previous + (vertices - previous) * fraction, f"between frames {frame_idx - 1} and {frame_idx}")
        for (a, b), group in zip(pairs, results, strict=True):
            for hit in patches[a].contacts(patches[b]):
                declared = _declared(allowed or (), (a, b), hit["kind"], frame_idx - 1, frame_idx)
                if not declared:
                    crossed.add(frame_idx - 1)
                group.setdefault("between", []).append(
                    {"after_frame": frame_idx - 1, "fraction": round(fraction, 6), "declared": declared, **hit}
                )


def _inspect_frame(patches, pairs, results, undecided, allowed, frame_idx, failed):
    for (a, b), group, unsure in zip(pairs, results, undecided, strict=True):
        for hit in patches[a].contacts(patches[b]):
            row = {"frame": frame_idx, **hit}
            if allowed is not None:
                row["declared"] = _declared(allowed, (a, b), hit["kind"], frame_idx, frame_idx)
            if not row.get("declared"):
                failed.add(frame_idx)
            group["hits"].append(row)
        if patches[a].unsure(patches[b]) or patches[b].unsure(patches[a]):
            unsure.append(frame_idx)


def _assemble_inspect_result(n, results, undecided, failed, crossed, allowed, between):
    for group, unsure in zip(results, undecided, strict=True):
        group["intervals"] = _spans(sorted({h["frame"] for h in group["hits"]}))
        if unsure:
            group["containment_not_checked"] = _spans(unsure)
    result = {
        "frames_checked": n,
        "containment": "not_checked" if any(undecided) else "checked",
        "affected_frames": len(failed),
        "intervals": _spans(sorted(failed)),
        "pairs": results,
    }
    if failed or crossed:
        result["first_frame"] = min(failed | crossed)
    if allowed is not None:
        result["declared"] = allowed
        result["declared_frames"] = len({h["frame"] for g in results for h in g["hits"] if h["declared"]})
        result["unused_declarations"] = [i for i, row in enumerate(allowed) if not row["used"]]
    if between:
        result.update(between_samples=between, between_basis="linear_interpolation", between_affected=len(crossed))
    if allowed is None and not between:
        result.pop("first_frame", None)
    return result


def inspect(meshes, n, allowed=None, between=0):
    """Compare every pair at every frame. ``between`` adds linearly interpolated poses, an estimate of the motion."""
    topology = arrays(meshes / "topology.npz")
    pairs = _index(topology, n)
    v = np.load(meshes / "poses.npy", mmap_mode="r", allow_pickle=False)
    if not isinstance(v, np.memmap) or v.ndim != 3 or v.shape[0] != n or v.shape[2] != 3 or not v.shape[1]:
        raise ValueError("expected frame × vertex × XYZ")
    _points(v[0], v.shape[1:])
    patches = {key: Patch(faces, v[0]) for key, faces in topology.items()}
    if len(np.unique(np.concatenate([p.ids for p in patches.values()]))) != v.shape[1]:
        raise ValueError("unassigned vertices in geometry stream")
    names = {name for pair in pairs for name in pair}
    for row in allowed or ():
        if not any(set(row["pair"]) == set(pair) for pair in pairs):
            raise ValueError(f"declared pair {row['pair']} is not compared, use two of {sorted(names)}")
    results = [{"pair": list(p), "hits": []} for p in pairs]
    failed, crossed = set(), set()
    undecided = [[] for _ in pairs]
    previous = None
    for i, points in enumerate(v, 1):
        _points(points, v.shape[1:])
        vertices = np.asarray(points, dtype=np.float64)
        if previous is not None and between:
            _inspect_between(patches, pairs, results, allowed, previous, vertices, i, between, crossed)
        previous = vertices
        _refit_patches(patches, vertices, f"frame {i}")
        _inspect_frame(patches, pairs, results, undecided, allowed, i, failed)
    return _assemble_inspect_result(n, results, undecided, failed, crossed, allowed, between)


def receipt(take: Path, directory: Path):
    """Garment status of a finished handoff, only if it belongs to this take and its files are unchanged."""
    report = read(directory / "contacts.json")
    if report.get("schema_version") != REPORT:
        raise ValueError("unsupported garment report")
    if report["sha256"]["run"] != sha256(take / "run.json"):
        raise ValueError("the garment report belongs to another take")
    status = report["garment_status"]
    if status == "intersections":
        raise ValueError("the garment check found intersections that were not declared")
    if status not in ("clear", "declared_contacts"):
        raise ValueError("unknown garment status")
    if sha256(directory / "checked.mp4") != report["sha256"]["video"]:
        raise ValueError("the checked video changed after its inspection")
    containment = report.get("containment", "not_checked")
    return {"garment_status": status, "containment": containment, "garment_report": str(directory / "contacts.json")}


def handoff(take: Path, meshes: Path, movie: Path, directory: Path, *, declared: Path | None = None, between=0):
    """Recompute the check every time. Never accept a previous report as proof."""
    if type(between) is not int or not 0 <= between <= MAX_BETWEEN:
        raise ValueError(f"between is a number of extra poses from 0 to {MAX_BETWEEN}")
    run = verify(take)
    if "target" not in run["state_sha256"]:
        raise ValueError("a retargeted take is required")
    evidence = read(meshes / "surfaces.json")
    n, fps = run["frames"], run["fps"]
    if (
        evidence.get("schema_version") != SCHEMA
        or type(evidence["frames"]) is not int
        or evidence["frames"] != n
        or rate(evidence["fps"]) != rate(fps)
    ):
        raise ValueError("wrong surface version, frame count or frame rate")
    expected = _sources(take, meshes, movie)
    if evidence["sha256"] != expected:
        raise ValueError("surface evidence does not match this take, geometry and video")
    if directory.exists():
        raise ValueError("choose a new handoff directory")
    allowed = None if declared is None else declarations(declared, n)
    declared_hash = None if declared is None else sha256(declared)
    clock = _clock(movie, n, fps)
    result = inspect(meshes, n, allowed, between)
    if declared is not None and sha256(declared) != declared_hash:
        raise ValueError("declared contacts changed during garment check")
    if _sources(take, meshes, movie) != expected or read(meshes / "surfaces.json") != evidence:
        raise ValueError("inputs changed during garment check")
    verify(take)
    blocked = result["affected_frames"] != 0 or result.get("between_affected", 0) != 0
    status = "intersections" if blocked else "clear"
    if not blocked and allowed is not None and any(row["used"] for row in allowed):
        status = "declared_contacts"
    report = {
        "schema_version": REPORT,
        "scope": "declared_meshes_at_frame_times",
        "accepted": False,
        "garment_status": status,
        "sha256": expected,
        "fps": fps,
        "clock": clock,
        "frame_origin": 1,
        **({"declared_sha256": declared_hash} if declared is not None else {}),
        **result,
    }
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        work = Path(temp)
        if not blocked:
            copy = work / "checked.mp4"
            shutil.copyfile(movie, copy)
            if sha256(copy) != expected["video"]:
                raise ValueError("copied video did not match inspected input")
        write(work / "contacts.json", report)
        work.rename(directory)
    if blocked:
        raise GarmentContact(result, directory)
    return {
        "report": str(directory / "contacts.json"),
        "video": str(directory / "checked.mp4"),
        "garment_status": status,
        "containment": result["containment"],
        "frames_checked": n,
        "accepted": False,
    }
