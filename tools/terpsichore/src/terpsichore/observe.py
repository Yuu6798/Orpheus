"""Observation jobs keep capture-specific parameters outside the codebase."""

import shutil
from pathlib import Path

import numpy as np

from .jobs import check_digest, new_output, read, version, write
from .motion import MAX_FRAMES, arrays, fingerprint, rate, require, sha256, state_hash
from .tracking import fuse
from .video import observe_video

OBSERVE = "terpsichore-observe/0.1"
RESULT = "terpsichore-observations/0.1"


def check_observations(record, marks, marks_hash):
    if record["schema_version"] != RESULT or record["scope"] != "local_review" or record["accepted"] is not False:
        raise ValueError("unsupported observation record")
    if record["marks_sha256"] != marks_hash or record["state_sha256"] != state_hash(marks):
        raise ValueError("observation marks changed")
    if record["frames"] != len(marks["xy"]):
        raise ValueError("inconsistent observation length")
    mode = record["measurement"]["mode"]
    if mode == "video":
        require(record["inputs"], "body_model", "whole_model", "video")
        digests = [record["job_sha256"], record["flow_sha256"], record["detections_sha256"]]
    elif mode == "cache":
        require(record["inputs"], "detections", "flow")
        digests = [record["job_sha256"], record["flow_sha256"], record["detections_sha256"]]
    elif mode == "sam3d":
        require(record["inputs"], "keypoints")
        digests = [record["keypoints_sha256"], record["priors_sha256"]]
    else:
        raise ValueError("unknown observation mode")
    rate(record["fps"])
    for value in [*digests, *record["inputs"].values()]:
        check_digest(value)


def verify_observations(folder):
    record = read(folder / "observations.json")
    path = folder / "marks.npz"
    check_observations(record, arrays(path), sha256(path))
    if record["measurement"]["mode"] == "sam3d":
        if sha256(folder / "priors.npz") != record["priors_sha256"]:
            raise ValueError("observation priors changed")
    elif record.get("cache_saved", False):
        if (
            sha256(folder / "fields.npy") != record["flow_sha256"]
            or fingerprint(arrays(folder / "detections.npz")) != record["detections_sha256"]
        ):
            raise ValueError("observation cache changed")
    return record


def observe(path: Path, folder: Path, *, keep_cache=False):
    with new_output(folder) as out:
        record = _observe(path, out, keep_cache)
    dest = folder.resolve()
    return {
        "marks": str(dest / "marks.npz"),
        "report": str(dest / "observations.json"),
        "frames": record["frames"],
        "state_sha256": record["state_sha256"],
    }


def _observe(path, out, keep_cache):
    environment = version()
    path = path.resolve(strict=True)
    spec = read(path)
    require(spec, "pixels", "fps", "frames", "inputs", "schema_version")
    fields = {"pixels", "fps", "frames", "inputs", "schema_version", "expected_inputs", "expected_marks"}
    if spec["schema_version"] != OBSERVE or set(spec) - fields:
        raise ValueError("unsupported observation job")
    n = spec["frames"]
    fps = rate(spec["fps"])
    pixels = spec["pixels"]
    if type(n) is not int or not 3 <= n <= MAX_FRAMES:
        raise ValueError("invalid number of frames")
    if (
        not isinstance(pixels, list)
        or len(pixels) != 2
        or not all(type(v) is int and 8 <= v <= 4096 and v % 4 == 0 for v in pixels)
    ):
        raise ValueError("analysis width and height must be multiples of four between 8 and 4096")
    inputs = spec["inputs"]
    require(inputs)
    names = set(inputs) - {"guides"}
    cached = names == {"detections", "flow"}
    if not cached and names != {"body_model", "whole_model", "video"}:
        raise ValueError("expected detections and flow or video and two local models")
    files = {k: (path.parent / v).resolve(strict=True) for k, v in inputs.items()}
    if not all(f.is_file() for f in files.values()):
        raise ValueError("observation inputs must be files")
    hashes = {k: sha256(f) for k, f in files.items()}
    job_hash = sha256(path)
    if "expected_inputs" in spec and spec["expected_inputs"] != hashes:
        raise ValueError("observation inputs changed")
    if "expected_marks" in spec:
        check_digest(spec["expected_marks"])
    guides = arrays(files["guides"]) if "guides" in files else {}
    if cached:
        flow = files["flow"]
        detections = arrays(files["detections"])
        measurement = {"mode": "cache"}
    else:
        flow = out / "fields.npy"
        if shutil.disk_usage(out).free < (n - 1) * pixels[0] * pixels[1] // 2 + 80_000_000:
            raise ValueError("insufficient disk space for flow cache")
        detections, meta = observe_video(files, n, pixels, fps, guides, flow)
        measurement = {"mode": "video", **meta}
        if keep_cache:
            np.savez_compressed(out / "detections.npz", **detections)
    require(detections, "raw", "full")
    if detections["raw"].shape != (4, n, 17, 4):
        raise ValueError("detection count mismatch")
    tracks = fuse(detections, np.load(flow, mmap_mode="r", allow_pickle=False), guides, pixels)
    digest = state_hash(tracks)
    if spec.get("expected_marks", digest) != digest:
        raise ValueError(f"observation state mismatch: {digest}")
    if sha256(path) != job_hash or any(sha256(p) != hashes[k] for k, p in files.items()):
        raise ValueError("observation inputs changed during the run")
    flow_hash = sha256(flow)
    if not cached and not keep_cache:
        flow.unlink()
    target = out / "marks.npz"
    np.savez_compressed(target, **tracks)
    record = {
        "schema_version": RESULT,
        "scope": "local_review",
        "accepted": False,
        "job_sha256": job_hash,
        "inputs": hashes,
        "environment": environment,
        "cache_saved": not cached and keep_cache,
        "frames": n,
        "fps": spec["fps"],
        "pixels": pixels,
        "measurement": measurement,
        "detections_sha256": fingerprint(detections),
        "flow_sha256": flow_hash,
        "marks_sha256": sha256(target),
        "state_sha256": digest,
        "reference_checked": "expected_marks" in spec,
    }
    write(out / "observations.json", record)
    return record
