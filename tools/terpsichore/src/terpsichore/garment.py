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
from .video import check_clock

SCHEMA = "terpsichore-surfaces/0.1"
ARMS = ("arm_L", "arm_R")


class GarmentContact(ValueError):
    """A completed scan with findings, distinct from missing or unusable evidence."""

    def __init__(self, result, directory):
        first = result["intervals"][0][0]
        self.summary = {
            "garment_status": "intersections",
            "report": str(directory / "contacts.json"),
            "first_frame": first,
            "frames_checked": result["frames_checked"],
            "affected_frames": result["affected_frames"],
        }
        super().__init__(f"garment intersections in {result['affected_frames']} frames, first {first}")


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
        if count != n:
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
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise ValueError("use uv run --group video for full clip verification") from exc
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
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


def inspect(meshes, n):
    topology = arrays(meshes / "topology.npz")
    pairs = _index(topology, n)
    v = np.load(meshes / "poses.npy", mmap_mode="r", allow_pickle=False)
    if not isinstance(v, np.memmap) or v.ndim != 3 or v.shape[0] != n or v.shape[2] != 3 or not v.shape[1]:
        raise ValueError("expected frame × vertex × XYZ")
    _points(v[0], v.shape[1:])
    patches = {key: Patch(faces, v[0]) for key, faces in topology.items()}
    if len(np.unique(np.concatenate([p.ids for p in patches.values()]))) != v.shape[1]:
        raise ValueError("unassigned vertices in geometry stream")
    results = [{"pair": list(p), "hits": []} for p in pairs]
    failed = set()
    for i, points in enumerate(v, 1):
        _points(points, v.shape[1:])
        vertices = np.asarray(points, dtype=np.float64)
        for name, part in patches.items():
            try:
                part.refit(vertices)
            except ValueError as exc:
                raise ValueError(f"frame {i}, {name}: {exc}") from exc
        for (a, b), group in zip(pairs, results, strict=True):
            hit = patches[a].contact(patches[b])
            if hit is not None:
                failed.add(i)
                group["hits"].append({"frame": i, **hit})
    for group in results:
        group["intervals"] = _spans(h["frame"] for h in group["hits"])
    return {
        "frames_checked": n,
        "affected_frames": len(failed),
        "intervals": _spans(sorted(failed)),
        "pairs": results,
    }


def handoff(take: Path, meshes: Path, movie: Path, directory: Path):
    """Recompute the check every time. Never accept a previous report as proof."""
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
    clock = _clock(movie, n, fps)
    result = inspect(meshes, n)
    if _sources(take, meshes, movie) != expected or read(meshes / "surfaces.json") != evidence:
        raise ValueError("inputs changed during garment check")
    verify(take)
    blocked = result["affected_frames"] != 0
    report = {
        "schema_version": "terpsichore-garment-check/0.1",
        "scope": "declared_meshes_at_frame_times",
        "accepted": False,
        "garment_status": "intersections" if blocked else "clear",
        "sha256": expected,
        "fps": fps,
        "clock": clock,
        "frame_origin": 1,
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
        "garment_status": "clear",
        "frames_checked": n,
        "accepted": False,
    }
