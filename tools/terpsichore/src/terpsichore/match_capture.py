"""Reuse the offline pose estimator and the ordinary, editable Terpsichore solve."""

import shutil
import tempfile
from pathlib import Path

import numpy as np

from .camera import Camera
from .jobs import JOB, Job, read, write
from .match_points import observations, projection, read_points
from .motion import Motion, arrays, number, rate, require, sha256
from .observe import check_observations
from .pipeline import run, verify
from .tracking import fuse
from .video import observe_video

MODELS = {"body_model", "whole_model"}
SOLVE_INPUTS = {"priors", "controls", "bind", "profile"}
CAPTURE_FIELDS = {"camera", "body", "stage", "eye_offset_m", "min_quality", "min_confidence"}


def detect(files, sync, out):
    size = sync.pixels
    n = len(sync.frames)
    if any(v % 4 or v > 4096 for v in size):
        raise ValueError("video analysis needs dimensions divisible by 4 up to 4096")
    if shutil.disk_usage(out).free < (n - 1) * size[0] * size[1] // 2 + 80_000_000:
        raise ValueError("insufficient disk space for flow cache")
    guides = arrays(files["guides"]) if "guides" in files else {}
    with tempfile.TemporaryDirectory(dir=out) as work:
        flow_path = Path(work) / "fields.npy"
        detections, meta = observe_video(files, n, size, sync.fps, guides, flow_path, first=sync.frames.start)
        flow = np.load(flow_path, mmap_mode="r", allow_pickle=False)
        try:
            marks = fuse(detections, flow, guides, size)
        finally:
            del flow  # release the Windows mapping before removing the temporary field
    return marks, meta


def take_points(folder, sync, stage, offset, marks_hash, video_hash):
    receipt = verify(folder)
    if receipt["mode"] not in ("solve", "capture") or receipt["inputs"]["marks"] != marks_hash:
        raise ValueError("take must be a solve or capture made with these exact marks")
    if receipt["frames"] != len(sync.frames) or rate(receipt["fps"]) != sync.fps:
        raise ValueError("take clock mismatch")
    source = receipt.get("declared_source_sha256")
    if source and video_hash and source != video_hash:
        raise ValueError("video differs from take")
    actor = Motion(arrays(folder / "motion.npz"))
    camera = Camera(*actor.data["cam"], sync.pixels)
    if not np.allclose(camera.landmarks(actor), actor.data["project"], rtol=0, atol=1e-5):
        raise ValueError("take projection disagrees with the analysis pixels")
    if stage == "target":
        if "target" not in receipt["outputs"]:
            raise ValueError("target requires a retargeted take with bind")
        data = arrays(folder / "target.npz")
    else:
        data = actor.data
    result = projection(data, camera, offset)
    return result, {
        "stage": stage,
        "state_sha256": receipt["state_sha256"][stage],
        "camera": camera.parameters.tolist(),
        "eye_offset_m": offset,
    }


def capture_pair(spec, files, sync, out):
    reuse = "take" in files
    if reuse:
        require(files, "marks")
        if files["take"].name != "run.json" or {"camera", "body"} & spec.keys():
            raise ValueError("use the take's run.json and its own camera and body")
        allowed = {"marks", "observations", "take", "video", "render"}
    else:
        require(spec, "camera")
        allowed = SOLVE_INPUTS | {"edits", "video", "render"}
        if "marks" in files:
            allowed |= {"marks", "observations"}
        else:
            require(files, "video", *MODELS)
            allowed |= MODELS | {"guides"}
    if unknown := files.keys() - allowed:
        raise ValueError(f"unexpected capture inputs: {sorted(unknown)}")
    stage = spec.get("stage", "actor")
    if stage not in ("actor", "target") or (stage == "target" and not reuse and "bind" not in files):
        raise ValueError("choose actor or supply a bind for target")
    # Same default as Camera.landmarks. Override it for a different head shape.
    offset = spec.get("eye_offset_m", [0.0, -0.087, 0.098])
    if not isinstance(offset, list) or len(offset) != 3:
        raise ValueError("eye_offset_m needs three coordinates in the head's local frame")
    for v in offset:
        number(v, "eye offset", -1, 1)
    threshold = number(spec.get("min_quality", 0.5), "min_quality", 0, 1)
    confidence = number(spec.get("min_confidence", 0.25), "min_confidence", 0, 1)
    edits = read_points(files["edits"], sync.frames, sync.pixels, edits=True) if "edits" in files else {}
    if "marks" in files:
        marks = arrays(files["marks"])
        detection = {"mode": "supplied_marks", "clock": "declared"}
        if "observations" in files:
            record = read(files["observations"])
            check_observations(record, marks, sha256(files["marks"]))
            if rate(record["fps"]) != sync.fps or tuple(record["pixels"]) != sync.pixels:
                raise ValueError("observation clock or resolution differs from source")
            source = record["inputs"].get("video")
            if source and "video" in files and (source != sha256(files["video"]) or sync.frames.start != 0):
                raise ValueError("use the exact observed video from frame 0 with an observation record")
            detection.update(clock="observations", source_sha256=source)
        if "min_confidence" in spec and "net_conf" not in marks:
            raise ValueError("min_confidence needs marks with net_conf")
    else:
        marks, meta = detect(files, sync, out)
        detection = {"mode": "video", **meta}
    if edits:
        np.savez_compressed(out / "uncorrected.npz", **marks)
    require(marks, "xy", "quality", "full")
    reference = observations(marks, sync, edits, threshold, confidence)
    if reuse:
        folder, mark_path = files["take"].parent, files["marks"]
    else:
        folder, mark_path = out / "take", out / "marks.npz"
        np.savez_compressed(mark_path, **marks)
        solve_inputs = {k: str(v) for k, v in files.items() if k in SOLVE_INPUTS}
        solve = {
            "schema_version": JOB,
            "mode": "solve",
            "quality_mode": "discontinuity",
            "camera": spec["camera"],
            "pixels": list(sync.pixels),
            "fps": spec["source"]["fps"],
            "body": spec.get("body", {}),
            "inputs": {"marks": "marks.npz", **solve_inputs},
        }
        write(out / "solve.json", solve)
        run(Job(out / "solve.json"), folder)
    model, meta = take_points(
        folder, sync, stage, offset, sha256(mark_path), sha256(files["video"]) if "video" in files else None
    )
    meta.update(
        mode="take" if reuse else "solve",
        detection=detection,
        min_quality=threshold,
        min_confidence=confidence if "net_conf" in marks else None,
        fit_uses_reference=True,
        edits_applied=bool(edits),
        take_sha256=sha256(folder / "run.json"),
    )
    return reference, model, meta
