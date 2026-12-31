"""A private, reproducible comparison on one reference timeline."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from .jobs import check_digest, digest_json, new_output, read, version, write
from .match_capture import CAPTURE_FIELDS, SOLVE_INPUTS, capture_pair
from .match_metrics import measure
from .match_points import Sync, fields, read_points, save_points
from .motion import sha256
from .pipeline import verify

MATCH = "terpsichore-match/0.1"
RESULT = "terpsichore-comparison/0.1"
TABLES = (
    "reference.csv",
    "model.csv",
    "sync.csv",
    "positions.csv",
    "angles.csv",
    "events.csv",
    "signals.csv",
    "metrics.json",
)
BASE = {*TABLES, "comparison.html", "recompare.json"}
SOLVED = {"marks.npz", "solve.json", "take/run.json"}
UNITS = {
    "frames": "0-based, half-open windows. Event times and inclusive bands are on the source clock.",
    "coordinates": "pixel centres, origin top left, +x right, +y down, anatomical L/R",
    "position": "%B, relative to each fixed calibration origin. B is median ankle midpoint y minus eye y.",
    "angle": "projected degrees only. Shin from down, torso from up, positive towards image right.",
    "signals": "event px thresholds and traces use the source pixel grid. Peak bands inclusive; return bands at 65/90%.",
    "delta": "model minus reference; time resolution is one source frame. Return is an image proxy only.",
}


def inventory(files):
    return {k: sha256(v) for k, v in files.items()}


def fingerprint(outputs):
    return digest_json({name: outputs[name] for name in TABLES})


def summary(out, record):
    return {
        "report": str(out / "match.json"),
        "viewer": str(out / "comparison.html"),
        "comparison_sha256": record["comparison_sha256"],
        "frames": record["frames"],
        "scope": "local_review",
        "accepted": False,
        "garment_status": "not_checked",
        "stage": record["capture"]["stage"],
        "movie": str(out / "comparison.mp4") if record["media"] else None,
    }


def viewer(out, sync, tracks, report, charts, info, movie, beats):
    def points(series):
        return {
            k: [[round(s.x, 3), round(s.y, 3)] if s.counted and s.x is not None else None for s in v]
            for k, v in series.items()
        }

    with (out / "signals.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            key = "@" + row["id"]
            if key not in charts:
                charts[key] = [[None] * len(sync.frames) for _ in range(2)]
            series = charts[key]
            i = sync.frames.index(int(row["source_frame"]))
            for j, side in enumerate(("reference", "model")):
                if row[side]:
                    series[j][i] = float(row[side])
    review = None
    if movie and info["mode"] == "solve":
        # Sparse exceptions keep the editable view small. Never add a local path or source URL to HTML.
        review = [
            [i, key, s.method, s.x, s.y, s.reason, s.quality, s.confidence]
            for key, track in tracks[0].items()
            for i, s in enumerate(track)
            if s.method != "tracked"
        ]
    data = {
        "beats": beats,
        "frames": len(sync.frames),
        "first": sync.frames.start,
        "fps": float(sync.fps),
        "pixels": sync.pixels,
        "model": sync.model(),
        "step": sync.model_frames.step,
        "stage": info["stage"],
        "review": review,
        "movie": movie,
        "tracks": list(map(points, tracks)),
        "report": report,
        "charts": charts,
    }
    # The browser keeps unfinished point edits under this fingerprint, so another comparison never picks them up.
    data["input"] = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("comparison.html").read_text("utf8")
    (out / "comparison.html").write_text(template.replace("__COMPARISON__", payload), encoding="utf8", newline="\n")


def refit(spec, files, out, info):
    inputs = {k: str(v) for k, v in files.items() if k in SOLVE_INPUTS | {"video"}}
    inputs["marks"] = "uncorrected.npz" if info["edits_applied"] else "marks.npz"
    recipe = {k: v for k, v in spec.items() if k not in {"inputs", "expected_inputs", "expected_comparison"}}
    recipe.update(inputs=inputs, expected_inputs=inventory({k: out / v for k, v in inputs.items()}))
    write(out / "refit.json", recipe)


def artifacts(info, movie):
    names = BASE.copy()
    if info["mode"] == "solve":
        names |= SOLVED
        if movie:
            names.add("refit.json")
        if info["edits_applied"]:
            names.add("uncorrected.npz")
    elif info["mode"] not in ("paired", "take"):
        raise ValueError("unsupported comparison mode")
    if movie:
        names.add("comparison.mp4")
    return names


def _resolve_match_inputs(path: Path, spec, movie, edits):
    files = {}
    for k, name in spec["inputs"].items():
        if not isinstance(name, str) or not name or not (path.parent / name).is_file():
            raise ValueError(f"expected a local file for {k}")
        files[k] = (path.parent / name).resolve(strict=True)
    if movie and "video" not in files:
        raise ValueError("--movie requires a local reference video")
    if "render" in files and not movie:
        raise ValueError("use --movie to compare a rendered clip")
    hashes = inventory(files)
    if hashes != spec.get("expected_inputs", hashes):
        raise ValueError("comparison inputs changed")
    if edits is not None:
        if "edits" in files:
            raise ValueError("supply either --edits or inputs.edits")
        files["edits"] = edits.resolve(strict=True)
        hashes["edits"] = sha256(files["edits"])
    return files, hashes


def _load_match_tracks(spec, files, sync, out):
    if {"reference", "model"} & files.keys():
        fields(files, ["reference", "model"], ["video", "render"])
        if CAPTURE_FIELDS & spec.keys():
            raise ValueError("capture settings do not apply to external point pairs")
        ref = read_points(files["reference"], sync.frames, sync.pixels)
        model = read_points(files["model"], sync.model_frames, sync.model_pixels)
        return ref, model, {"mode": "paired", "stage": "external", "fit_uses_reference": None}
    if "model" in spec or "leg_root" in spec:
        raise ValueError("model clock and leg_root overrides are only for paired point files")
    return capture_pair(spec, files, sync, out)


def match_job(path, out, *, movie=False, edits=None):
    with new_output(out) as work:
        record = _match_job(path, work, movie=movie, edits=edits)
    return summary(out.resolve(), record)


def _match_job(path, out, *, movie, edits):
    path = path.resolve(strict=True)
    job_hash = sha256(path)
    spec = read(path)
    fields(
        spec,
        ["schema_version", "inputs", "source", "calibration"],
        {"model", "events", "leg_root", "sensitivity", "expected_inputs", "expected_comparison"} | CAPTURE_FIELDS,
    )
    if spec["schema_version"] != MATCH or not isinstance(spec["inputs"], dict):
        raise ValueError("expected terpsichore-match/0.1 with named inputs")
    sync = Sync.parse(spec["source"], spec.get("model", {}))
    sync.window(spec["calibration"], 2)
    files, hashes = _resolve_match_inputs(path, spec, movie, edits)
    ref, model, info = _load_match_tracks(spec, files, sync, out)
    save_points(out / "reference.csv", sync.frames, ref)
    save_points(out / "model.csv", sync.model_frames, model)
    metrics, charts = measure(spec, sync, ref, model, out)
    metrics["methods"] = {
        k: dict(sorted(Counter(s.method for track in tracks.values() for s in track).items()))
        for k, tracks in (("reference", ref), ("model", model))
    }
    metrics["units"] = UNITS
    write(out / "metrics.json", metrics)
    outputs = inventory({k: out / k for k in TABLES})
    digest = fingerprint(outputs)
    if digest != spec.get("expected_comparison", digest):
        raise ValueError("comparison tables differ from baseline")
    # Replay the calculation without the media, weights, rig or motion solver.
    write(
        out / "recompare.json",
        {
            "schema_version": MATCH,
            "inputs": {"reference": "reference.csv", "model": "model.csv"},
            "source": spec["source"],
            "model": sync.model(),
            "leg_root": metrics["leg_root"],
            "events": spec.get("events", []),
            **({"sensitivity": spec["sensitivity"]} if "sensitivity" in spec else {}),
            "calibration": spec["calibration"],
            "expected_inputs": {"reference": outputs["reference.csv"], "model": outputs["model.csv"]},
            "expected_comparison": digest,
        },
    )
    media = None
    if movie:
        from .match_movie import encode_pair

        media = encode_pair(out / "comparison.mp4", files, sync, model)
    viewer(out, sync, (ref, model), metrics, charts, info, media, spec["source"].get("beats"))
    if movie and info["mode"] == "solve":
        refit(spec, files, out, info)
    names = artifacts(info, movie) - set(TABLES)
    outputs.update(inventory({k: out / k for k in sorted(names)}))
    if inventory(files) != hashes or sha256(path) != job_hash:
        raise ValueError("comparison inputs changed during processing")
    record = {
        "schema_version": RESULT,
        "scope": "local_review",
        "accepted": False,
        "garment_status": "not_checked",
        "environment": version(),
        "job_sha256": job_hash,
        "inputs": hashes,
        "capture": info,
        "source": spec["source"],
        "window": list(sync.bounds),
        "frames": len(sync.frames),
        "model": sync.model(),
        "start_s": float(sync.frames.start / sync.fps),
        "stop_s": float(sync.frames.stop / sync.fps),
        "frame_ms": float(1000 / sync.fps),
        "media": media,
        "outputs": outputs,
        "comparison_sha256": digest,
    }
    write(out / "match.json", record)
    return record


def verify_match(out):
    record = read(out / "match.json")
    if (
        record["schema_version"] != RESULT
        or record["scope"] != "local_review"
        or record["accepted"] is not False
        or record["garment_status"] != "not_checked"
    ):
        raise ValueError("unsupported comparison record or scope")
    sync = Sync.parse(record["source"], record["model"])
    recipe = read(out / "recompare.json")
    if (
        record["frames"] != len(sync.frames)
        or record["window"] != list(sync.bounds)
        or recipe["source"] != record["source"]
        or recipe["model"] != record["model"]
    ):
        raise ValueError("comparison clock mismatch")
    if (
        record["start_s"] != float(sync.frames.start / sync.fps)
        or record["stop_s"] != float(sync.frames.stop / sync.fps)
        or record["frame_ms"] != float(1000 / sync.fps)
    ):
        raise ValueError("inconsistent comparison time")
    for value in (record["job_sha256"], *record["inputs"].values()):
        check_digest(value)
    info = record["capture"]
    if info["stage"] not in (("external",) if info["mode"] == "paired" else ("actor", "target")):
        raise ValueError("invalid comparison stage")
    expected = artifacts(info, record["media"] is not None)
    if set(record["outputs"]) != expected:
        raise ValueError("unexpected comparison outputs")
    for name in expected:
        if (out / name).is_symlink() or sha256(out / name) != record["outputs"][name]:
            raise ValueError(f"modified comparison file: {name}")
    if info["mode"] == "solve":
        if (out / "take").is_symlink() or info["take_sha256"] != record["outputs"]["take/run.json"]:
            raise ValueError("unexpected comparison take")
        take = verify(out / "take")
        if (
            take["frames"] != len(sync.frames)
            or take["inputs"]["marks"] != record["outputs"]["marks.npz"]
            or take["inputs"]["job"] != record["outputs"]["solve.json"]
            or take["state_sha256"][info["stage"]] != info["state_sha256"]
        ):
            raise ValueError("comparison take differs from the recorded solve")
    digest = fingerprint(record["outputs"])
    if digest != record["comparison_sha256"] or recipe["expected_comparison"] != digest:
        raise ValueError("inconsistent comparison checksum")
    return summary(out, record)
