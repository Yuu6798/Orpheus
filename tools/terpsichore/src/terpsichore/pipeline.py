"""Deterministic motion processing and file integrity verification."""

import shutil
from pathlib import Path

import numpy as np

from . import biomechanics, review
from .armfit import solve_arms
from .bodyfit import solve_body
from .camera import Camera
from .capture import capture
from .choreo import again, cast, rehearse, state
from .exchange import verify_bvh, write_bvh, write_joints
from .generation import generate
from .jobs import BASIC, EXTRA, MODES, RUN, TABLES, Job, check_digest, digest_json, new_output, read, version, write
from .motion import Motion, arrays, fingerprint, labels, numeric, rate, require, sha256, state_hash
from .observe import check_observations
from .priors import manual_visibility, observations, prepare
from .retarget import retarget
from .validation import anchors, audit, reprojection

WRITTEN = ("profile", "observations", "dance", "character")  # inputs in JSON


def solve(job, marks):
    require(marks, "xy", "quality", "full")
    n = len(marks["xy"])
    if not 3 <= n <= 6000:
        raise ValueError("solve expects 3 to 6000 frames per shot")
    xy = numeric(marks, "xy", (n, 17, 2))
    quality = numeric(marks, "quality", (n, 17))
    weight = getattr(job, "quality_weight", 1)
    mode = getattr(job, "quality_mode", "flow")
    xy, precision = observations(
        xy,
        quality,
        weight,
        job.fps,
        mode=mode,
        image_width=job.camera.pixels[0],
        visibility=manual_visibility(marks, quality),
    )
    priors = job.load("priors") if "priors" in job.files else {}
    config = prepare(xy, job.body, job.camera, job.fps, priors, precision=precision)
    fit, body_history = solve_body(xy, job.body, job.camera, config)
    arms, arm_history = solve_arms(xy, fit, job.body, job.camera, config)
    info = {
        "body_objective_per_frame": body_history,
        "arm_objective_per_frame": arm_history,
        "supplied_priors": sorted(priors),
        "warm_started": [k for k in ("initial_body", "initial_arms") if k in priors],
        "depth": "estimated_single_camera",
        "quality_weight": weight,
        "quality_mode": mode,
        "adjusted_landmarks": int(np.count_nonzero(np.any(xy != marks["xy"], axis=-1))),
        # Slots 1..4 are face landmarks unused by either solver.
        "weak_landmarks": int(np.count_nonzero(quality[:, 0] < 0.5) + np.count_nonzero(quality[:, 5:] < 0.5)),
    }
    return {"fit": fit, "arms": arms}, info


def rehearsal(job):
    """The dance of a sheet, to be worked out for the character it will be moved onto, and what the version before has kept."""
    extra = {k: read(job.files[k]) for k in ("profile", "character") if k in job.files}
    who = cast(job.body, job.load("bind") if "bind" in job.files else None, extra.get("profile"), extra.get("character"))
    sheet = read(job.files["dance"])
    if "before" not in job.files:
        return rehearse(sheet, who, job.fps), None
    before = state.unpacked(job.load("before"), who, job.fps)
    return again.version(sheet, who, job.fps, before), before


def performance(job):
    """The dance of a sheet, solved as a whole, or only where the sheet has changed since the version before."""
    dance, before = rehearsal(job)
    if before is None:
        m, report = dance.solve()
        kept = again.kept(dance, m, report) if job.keep_state else None
    else:
        times = {name.removesuffix("_s"): seconds for name, seconds in job.lookahead.items()}
        m, report, kept = again.again(dance, before, **times)
    return m, report, {"state": state.packed(kept, dance.who, job.fps)} if job.keep_state else {}


def source(job):
    camera = job.camera
    marks = None
    source_hash = job.spec.get("source_sha256")
    solved, info = {}, {}
    if job.mode in ("capture", "solve"):
        marks = job.load("marks")
        if "observations" in job.files:
            record = read(job.files["observations"])
            check_observations(record, marks, job.hashes["marks"])
            if rate(record["fps"]) != job.fps or record["pixels"] != job.spec["pixels"]:
                raise ValueError("observation clock or resolution differs from job")
            detected = record["inputs"].get("video")
            if source_hash and detected and detected != source_hash:
                raise ValueError("source video hash differs from observations")
            source_hash = detected or source_hash
        edits = job.load("controls") if "controls" in job.files else {}
        if job.mode == "solve":
            solved, info = solve(job, marks)
            fit, arms = solved["fit"], solved["arms"]
        else:
            fit, arms = job.load("fit"), job.load("arms")
        reach = {}
        m = capture(fit, arms, marks, edits, job.body, job.fps, camera, diagnostics=reach)
        if reach:
            info["reach_recovery"] = reach
    elif job.mode == "generate":
        m = generate(job.body, job.fps, **job.score, legacy=job.legacy)
    elif job.mode == "choreograph":
        m, info["choreography"], solved = performance(job)
    else:
        m = Motion(job.load("actor"))
        if m.fps != job.fps:
            raise ValueError("replay fps must match stored clock")
        if "cam" in m.data and "pixels" in job.spec:
            original = Camera(*m.data["cam"], job.spec["pixels"])
            if camera is None:
                camera = original
            elif not np.array_equal(camera.parameters, original.parameters):
                raise ValueError("camera differs from stored motion")
    if "audit" in job.files and camera is None:
        raise ValueError("marker comparison requires a camera")
    return m, marks, camera, solved, info, source_hash


def vertical_summary(vertical, support):
    negative = np.flatnonzero(vertical < 0)
    return dict(
        min_vertical_N=float(vertical.min()),
        min_vertical_frame=int(vertical.argmin()) + 1,
        negative_vertical_frames=(negative + 1).tolist(),
        negative_supported_frames=(negative[np.any(support[negative] > 0, axis=1)] + 1).tolist(),
    )


def dynamics(job, m, output, target=None):
    d = biomechanics.balance(m.points, m.rotations, m.names, float(m.fps), job.mass, loop=job.loop)
    result = {"com_m": d.com, "required_N": d.force, "required_Nm": d.moment}
    report = {"mass_kg": job.mass, "loop": job.loop, "basis": "estimated_net_wrench", "feet_only": False}
    report.update(vertical_summary(d.force[:, 2], m.support))
    if target is not None:
        # The actor's sole patches need not fit another skeleton. Only report
        # the estimated net requirement on the target, with the same mass model.
        adapted = biomechanics.balance(
            target["points"].astype(float),
            target["mat"][:, :, :3, :3].astype(float),
            target["names"].tolist(),
            float(m.fps),
            job.mass,
            loop=job.loop,
        )
        report["target"] = {
            "basis": "estimated_net_wrench",
            "support": "actor_intervals",
            **vertical_summary(adapted.force[:, 2], m.support),
        }
    if "contacts" in job.files:
        contact = job.load("contacts")
        require(contact, "points", "shares")
        patch = numeric(contact, "points", (m.count, 2, 4, 3))
        shares = numeric(contact, "shares", (m.count, 2))
        extra = []
        if any(key.startswith("extra_") for key in contact):
            require(contact, "extra_points", "extra_shares", "extra_segments")
            extra = labels({"names": contact["extra_segments"]})
            if unknown := set(extra) - set(biomechanics.EXTRA_CONTACTS):
                raise ValueError(f"unsupported contact segments: {sorted(unknown)}")
            count = len(extra)
            patch = np.concatenate((patch, numeric(contact, "extra_points", (m.count, count, 4, 3))), axis=1)
            shares = np.concatenate((shares, numeric(contact, "extra_shares", (m.count, count))), axis=1)
        c = biomechanics.contacts(d, patch, shares, job.spec.get("friction", 0.78))
        e = biomechanics.effort(d, c, m.points, m.rotations, m.names, job.spec.get("strength", 1.0), extra)
        result.update(**c, **e)
        report.update(
            feet_only=not extra,
            basis="prescribed_contacts" if extra else "prescribed_sole_contacts",
            max_force_residual_N=float(np.max(np.linalg.norm(c["force_residual"], axis=-1))),
            max_moment_residual_Nm=float(np.max(np.linalg.norm(c["moment_residual"], axis=-1))),
        )
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("nonfinite dynamics")
    np.savez_compressed(output, **result)
    return report


def tables(record):
    return {k: record["outputs"][k]["sha256"] for k in TABLES if k in record["outputs"]}


def compare(result, expected):
    if result["arrays"] != expected["arrays"]:
        raise ValueError("array mismatch after replay, check recorded dependencies")
    if tables(result) != expected["tables"]:
        raise ValueError("export mismatch after replay, check BVH and CSV files")


def _retarget_target(job, m, camera, report, hashes):
    if "bind" not in job.files:
        return None
    profile = read(job.files["profile"]) if "profile" in job.files else {}
    target, report["retarget"] = retarget(
        m, job.load("bind"), profile, anticipate=job.anticipate, loop=job.loop, camera=camera
    )
    if "framing" in job.spec:
        from .framing import advise

        framing = report["retarget"].get("wrist_alignment", {}).get("framing")
        if framing is None:
            raise ValueError("framing requires wrist and clavicle alignment")
        framing["advice"] = advise(job.spec["framing"], camera, target)
    report["retarget"]["pelvis"] = "anticipated" if job.anticipate else "legacy"
    hashes["target"] = state_hash(target)
    report["target_anchors"] = anchors(m, target["points"], target["names"].tolist())
    return target


def _write_run_outputs(job, out, paths, m, marks, camera, solved, info, target, report, source_hash):
    dance = info.get("choreography")
    for key in ("reach_recovery", "choreography"):
        if key in info:
            report[key] = info.pop(key)
    if job.mode == "solve":
        report["solve"] = info
    for key, values in solved.items():
        np.savez_compressed(out / paths[key], **values)
    np.savez_compressed(out / paths["motion"], **m.data)
    if target is not None:
        np.savez_compressed(out / paths["target"], **target)
    if marks is not None:
        reprojection(m, marks, out / paths["tracking"])
    if "audit" in job.files:
        report["audit"] = audit(m, camera, job.files["audit"], out / paths["audit"], target)
    if job.mass is not None:
        report["dynamics"] = dynamics(job, m, out / paths["balance"], target)
    report["bvh"] = write_bvh(m, out / paths["bvh"])
    write_joints(m, out / paths["joints"])
    clock = (dance["bpm"], dance["start_beat"]) if dance else None
    review.review(out / paths["review"], m, target, camera, job.mode, source_hash, clock=clock)


def run(job: Job, out: Path, *, frames=False, reference=None):
    with new_output(out) as work:
        return _run(job, work, published=out, frames=frames, reference=reference)


def _run(job, out, *, published, frames, reference):
    environment = version()
    m, marks, camera, solved, info, source_hash = source(job)
    report = {"fk_error_m": m.fk_error_m, "actor_anchors": anchors(m, m.points, m.names)}
    report["garment_status"] = "not_checked"
    hashes = {"actor": state_hash(m.data)}
    target = _retarget_target(job, m, camera, report, hashes)
    for k, v in job.expected.items():
        if hashes[k] != v:
            raise ValueError(f"reference state mismatch for {k}: {hashes[k]}")
    paths = job.outputs(frames)
    _write_run_outputs(job, out, paths, m, marks, camera, solved, info, target, report, source_hash)
    if frames:
        review.frames(out, m, target, published=published)
    if job.hashes != job.inventory():
        raise ValueError("inputs changed during the run")
    write(out / paths["report"], report)
    records = {
        name: {"file": file, "sha256": sha256(out / file), "bytes": (out / file).stat().st_size}
        for name, file in paths.items()
        if name != "manifest"
    }
    states = {"motion": fingerprint(m.data)}
    states.update({k: fingerprint(v) for k, v in solved.items()})
    if target is not None:
        states["target"] = fingerprint(target)
    if "balance" in paths:
        states["balance"] = fingerprint(arrays(out / paths["balance"]))
    record = {
        "schema_version": RUN,
        "mode": job.mode,
        "environment": environment,
        "inputs": job.hashes,
        "declared_source_sha256": source_hash,
        "scope": "local_review",
        "accepted": False,
        "coordinate_system": "metres, X right, Y away, Z up",
        "frame_origin": 1,
        "frames": m.count,
        "joints": len(m.names),
        "fps": [m.fps.numerator, m.fps.denominator],
        "seconds": float(m.count / m.fps),
        "state_sha256": hashes,
        "reference_matches": sorted(job.expected),
        "arrays": states,
        "outputs": records,
    }
    if job.frozen:
        compare(record, job.frozen)
        record["frozen_from_sha256"] = job.frozen["reference"]
    if reference is not None:
        compare(record, reference)
        record["replayed_from_sha256"] = reference["reference"]
    # Write the receipt last. A failed run never gains a success record.
    write(out / paths["manifest"], record)
    return record


def _verify_record_header(record):
    if record.get("schema_version") != RUN:
        raise ValueError("unsupported run record")
    require(
        record,
        "mode",
        "frames",
        "fps",
        "outputs",
        "arrays",
        "state_sha256",
        "inputs",
        "joints",
        "environment",
        "seconds",
        "reference_matches",
        "scope",
        "accepted",
        "frame_origin",
    )
    if record["scope"] != "local_review" or record["accepted"] is not False or record["frame_origin"] != 1:
        raise ValueError("invalid review scope or frame origin")
    if not isinstance(record["mode"], str) or record["mode"] not in MODES:
        raise ValueError("unsupported record mode")
    needed, optional = MODES[record["mode"]]
    inputs = record["inputs"]
    require(inputs, "job", *needed)
    if set(inputs) - needed - optional - {"job", "audit", "bind", "profile", "contacts"}:
        raise ValueError("unexpected recorded inputs")
    require(record["environment"], "code_sha256")
    for digest in [*inputs.values(), record["environment"]["code_sha256"]]:
        check_digest(digest)
    for key in ("frozen_from_sha256", "replayed_from_sha256", "declared_source_sha256"):
        if record.get(key) is not None:
            check_digest(record[key])


def _expected_outputs(record):
    outputs = record["outputs"]
    expected = set(BASIC) - {"manifest"}
    require(outputs, *expected)
    if record["mode"] == "solve":
        expected.update({"fit", "arms"})
    if record["mode"] in ("capture", "solve"):
        expected.add("tracking")
    if "bind" in record["inputs"]:
        expected.add("target")
    if "audit" in record["inputs"]:
        expected.add("audit")
    if "frames" in outputs:
        expected.add("frames")
    if "balance" in outputs:
        expected.add("balance")
    if "state" in outputs and record["mode"] == "choreograph":
        expected.add("state")
    if set(outputs) != expected:
        raise ValueError("unexpected set of artifacts")
    return expected


def _verify_preview_frames(folder, record):
    preview = read(folder / "frames.json")
    rows = preview["frames"]
    if preview["schema_version"] != "model3d-frames/0.1" or preview["x_fps_rational"] != record["fps"]:
        raise ValueError("preview clock mismatch")
    if len(rows) != record["frames"] or preview["missing"]:
        raise ValueError("preview count mismatch")
    for i, r in enumerate(rows, 1):
        name = f"f{i:04d}.png"
        path = folder / "preview" / name
        if (
            r["T"] != i
            or r["f"] != i
            or r["file"] != name
            or path.is_symlink()
            or path.stat().st_size != r["bytes"]
            or r["sha256"] != sha256(path)
        ):
            raise ValueError(f"preview mismatch: {name}")


def _verify_numeric_outputs(folder, record, numeric_outputs):
    outputs = record["outputs"]
    for name in numeric_outputs:
        if name not in outputs:
            continue
        data = arrays(folder / outputs[name]["file"])
        if fingerprint(data) != record["arrays"][name]:
            raise ValueError(f"{name} state differs from manifest")
        if (
            name in ("motion", "target")
            and state_hash(data) != record["state_sha256"]["actor" if name == "motion" else "target"]
        ):
            raise ValueError("state hash mismatch")
        if name == "motion":
            m = Motion(data)
            if (
                m.count != record["frames"]
                or [m.fps.numerator, m.fps.denominator] != record["fps"]
                or len(m.names) != record["joints"]
                or float(m.count / m.fps) != record["seconds"]
            ):
                raise ValueError("frame clock differs from manifest")
            verify_bvh(m, folder / outputs["bvh"]["file"])


def verify(folder: Path):
    record = read(folder / "run.json")
    _verify_record_header(record)
    outputs = record["outputs"]
    expected = _expected_outputs(record)
    allowed = {**BASIC, **EXTRA}
    for key, entry in outputs.items():
        require(entry, "file", "bytes", "sha256")
        file = entry["file"]
        if file != allowed[key]:
            raise ValueError("unsafe artifact name")
        path = folder / file
        if path.is_symlink() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"modified artifact: {file}")
    report = read(folder / "report.json")
    if ("dynamics" in report) != ("balance" in outputs):
        raise ValueError("missing or unexpected dynamics")
    numeric_outputs = ("motion", "target", "balance", "fit", "arms", "state")
    if set(record["arrays"]) != expected.intersection(numeric_outputs):
        raise ValueError("inconsistent array inventory")
    states = {"actor", "target"} if "target" in expected else {"actor"}
    if set(record["state_sha256"]) != states or not set(record["reference_matches"]) <= states:
        raise ValueError("inconsistent reference states")
    if "frames" in outputs:
        _verify_preview_frames(folder, record)
    _verify_numeric_outputs(folder, record, numeric_outputs)
    return record


def baseline(job: Job, reference: Path):
    expected = verify(reference)
    if expected["inputs"] != job.hashes or job.inventory() != job.hashes:
        raise ValueError("input hashes changed since the reference run")
    return expected, {
        "reference": sha256(reference / "run.json"),
        "arrays": expected["arrays"],
        "tables": tables(expected),
    }


def freeze(job: Job, reference: Path, out: Path):
    """Copy only the explicitly supplied data files. No recipe, program or automatic media discovery."""
    with new_output(out) as work:
        _freeze(job, reference, work)
    return Job(out / "job.json")


def _freeze(job, reference, out):
    expected, pins = baseline(job, reference)
    spec = {k: v for k, v in job.spec.items() if k != "frozen"}
    spec["inputs"] = {}
    spec["expected_states"] = expected["state_sha256"]
    for key, digest in job.data_hashes().items():
        suffix = ".csv" if key == "audit" else ".json" if key in WRITTEN else ".npz"
        dest = out / (key + suffix)
        with job.files[key].open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if sha256(dest) != digest:
            raise ValueError(f"input changed while copying: {key}")
        spec["inputs"][key] = dest.name
    spec["frozen"] = {**pins, "settings": digest_json(spec), "inputs": job.data_hashes()}
    write(out / "environment.json", expected["environment"])
    write(out / "job.json", spec)
    Job(out / "job.json")  # Check the frozen job before giving it its final name.


def replay(job: Job, reference: Path, out: Path):
    expected, pins = baseline(job, reference)
    result = run(job, out, frames="frames" in expected["outputs"], reference=pins)
    verify(out)
    return result
