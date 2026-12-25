"""SSOT measurements on registered masks. Paper, guides and anatomical landmarks belong to model3d."""

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .contract import Design, destination, read, write
from .exporters.model3d import run, surface_samples
from .layers import alpha, grey


def reference(design, frame):
    with Image.open(design.file(frame["sheet"])) as image:
        original_size = image.size
        crop = image.crop(frame["crop"]) if "crop" in frame else image
        result = crop.convert("RGBA")
    if "mask" in frame:
        with Image.open(design.file(frame["mask"])) as image:
            mask = image.crop(frame["crop"]) if "crop" in frame and image.size == original_size else image
            if mask.size != result.size:
                raise ValueError("mask size differs from source sheet or crop")
            cut = alpha(mask)
            result.putalpha(grey(mask) if cut is None else cut)
    if list(result.size) != frame["size"]:
        if not frame.get("resize", False):
            raise ValueError("sheet crop and render must have the same size or specify resize=true")
        width, height = frame["size"]
        if result.width * height != result.height * width:
            raise ValueError("sheet resizing must preserve the aspect ratio")
        result = result.resize((width, height), Image.Resampling.LANCZOS)
    return result


def compare(sheet, image, frame, view, out):
    scale = frame.get("scale", 1)
    a, b = (np.asarray(im) for im in (sheet, image))
    masks = [arr[:, :, 3] >= 128 for arr in (a, b)]
    if any(m.all() or not m.any() for m in masks):
        raise ValueError("comparison requires visible silhouettes and background")
    edges = [m & ~ndimage.binary_erosion(m) for m in masks]
    # Distances are evaluated on the two registered masks, including inner holes.
    sa, sb = [ndimage.distance_transform_edt(~e) / scale for e in edges]
    distance = np.r_[sa[edges[1]], sb[edges[0]]]
    gap = np.where(edges[0], sb, np.where(edges[1], sa, 0))
    sign = np.where(edges[0], np.where(masks[1], -1, 1), np.where(masks[0], 1, -1))
    shared = masks[0] & masks[1]
    summary: dict = dict(
        overlap=float(shared.sum() / (masks[0] | masks[1]).sum()),
        mean_px=float(distance.mean()),
        p95_px=float(np.percentile(distance, 95)),
        max_px=float(distance.max()),
        rgb_mae=float(abs(a[shared, :3].astype(float) - b[shared, :3]).mean()) if shared.any() else None,
    )
    overlay = Image.new("RGB", sheet.size, "#faf8f3")
    overlay.paste(image, mask=image.getchannel("A"))
    raw = np.array(overlay)
    raw[edges[0]] = [4, 152, 229]
    raw[edges[1]] = [226, 62, 41]
    raw[edges[0] & edges[1]] = [92, 54, 155]
    overlay = Image.fromarray(raw)
    draw = ImageDraw.Draw(overlay)
    ox, oy = frame["origin"]
    rows = []
    radius = max(6, int(min(sheet.size) * 0.05))
    for index in range(5):
        y, x = map(int, np.unravel_index(np.argmax(gap), gap.shape))
        if gap[y, x] <= 0:
            break
        delta = float(gap[y, x] * sign[y, x])
        rows.append(
            dict(
                view=view,
                number=index + 1,
                row=(y + 0.5 - oy) / scale,
                across=(x + 0.5 - ox) / scale,
                outward=delta,
            )
        )
        x0, y0 = np.clip([x + 6, y], [8, 8], np.maximum([8, 8], np.array(sheet.size) - 9))
        draw.ellipse((x0 - 7, y0 - 7, x0 + 7, y0 + 7), fill="#20293d")
        draw.text((x0, y0), str(index + 1), fill="white", anchor="mm")
        gap[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1] = 0
    board = Image.new("RGB", (3 * sheet.width, sheet.height), "#faf8f3")
    for i, im in enumerate([sheet, image, overlay]):
        board.paste(im, (i * sheet.width, 0), im.getchannel("A") if i < 2 else None)
    board.save(out / f"{view}_over.png")
    if view == "face":
        forward = {}
        for mark, r in frame.get("marks", {}).items():
            y = int(oy + r * scale)
            if not 0 <= y < sheet.height or not all(m[y].any() for m in masks):
                continue
            shift = (int(np.argmax(masks[1][y])) - int(np.argmax(masks[0][y]))) / scale
            rows.append(dict(view=view, mark=mark, row=r, forward=shift))
            forward[mark] = -shift
        summary["face_forward_px"] = forward
    return summary, rows


def model3d_measure(design, take, out, exe):
    """The original check.sheet_match and check.face_profile operations, via a separate process."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        inputs, steps, issues = {}, [], {}
        for view, frame in design.data.get("views", {}).items():
            if "sheet" not in frame:
                continue
            params: dict = dict(frame.get("model3d", {}), report_only=True)
            if view == "face" and not all("eye" in params.get(key, {}) for key in ("sheet", "render")):
                issues[view] = (
                    "check.face_profile needs views.face.model3d.{sheet,render}.eye in frame pixels. Each accepts eye, box, edge, line_width, skin."
                )
                continue
            ref = work / f"sheet_{view}.png"
            try:
                reference(design, frame).save(ref)
            except (OSError, ValueError, KeyError) as exc:
                issues[view] = str(exc)
                continue
            paths = {"sheet": ref, "render": (take / f"{view}.png").resolve()}
            inputs.update({view + k: {"path": str(p)} for k, p in paths.items()})
            steps.append(
                dict(
                    id=view,
                    operation="check.face_profile" if view == "face" else "check.sheet_match",
                    inputs={k: "$inputs." + view + k for k in paths},
                    parameters=params,
                    outputs=dict(report=f"{view}.json", overlay=f"{view}_over.png"),
                )
            )
        summary, rows = {}, []
        # Usual case: one model3d process for every direction. If a step fails,
        # run only that batch's members separately to preserve good overlays.
        batch = {}
        if len(steps) > 1:
            try:
                batch = run(exe, work, "measure", inputs, steps)
            except ValueError:
                pass
            except OSError as exc:
                return summary, rows, issues | {s["id"]: str(exc) for s in steps}
        for step in steps:
            view = step["id"]
            artifacts = batch.get(view)
            if artifacts is None:
                selected = {view + k: inputs[view + k] for k in ("sheet", "render")}
                try:
                    artifacts = run(exe, work, "measure-" + view, selected, [step])[view]
                except (OSError, ValueError) as exc:
                    issues[view] = str(exc)
                    continue
            report = read(artifacts["report"])
            write(out / f"{view}.json", report)
            (out / f"{view}_over.png").write_bytes(Path(artifacts["overlay"]).read_bytes())
            frame = design.data["views"][view]
            scale = frame.get("scale", 1)
            ox, oy = frame["origin"]
            if view == "face":
                summary["face_forward"] = {}
                d = report["render"]
                for mark, entry in report["landmarks"].items():
                    if mark == "menton":
                        continue
                    summary["face_forward"][mark] = entry["forward"]
                    rows.append(
                        dict(
                            view=view,
                            mark=mark,
                            row=(d["eye_px"][1] + entry["render"][1] / d["units_per_px"] - oy) / scale,
                            forward=-entry["forward"] / d["units_per_px"] / scale,
                        )
                    )
            else:
                summary[view] = {
                    "overlap": report["overlap"],
                    # In sheet pixels, like `compare`
                    **{key: value / scale for key, value in report["distance"].items()},
                    "places": report.get("places", {}),
                }
                for i, spot in enumerate(report["worst"]):
                    rows.append(
                        dict(
                            view=view,
                            number=i + 1,
                            across=(spot["at"][0] - ox) / scale,
                            row=(spot["at"][1] - oy) / scale,
                            outward=spot["distance_px"] * (1 if spot["outer"] == "sheet" else -1) / scale,
                        )
                    )
        return summary, rows, issues


def check_surfaces(exe, take, out, checks):
    samples = []
    issues = {}
    try:
        for sample in surface_samples(exe, take, checks):
            samples.append(sample)
    except (OSError, ValueError, KeyError) as exc:
        issues["surfaces"] = str(exc)
    failed = sum(item["passed"] is False for item in samples)
    unknown = sum(item["passed"] is None for item in samples)
    if failed or unknown:
        issues["penetration"] = f"{failed} failed, {unknown} unresolved. See surfaces.json."
    summary = dict(samples=len(samples), failed=failed, unresolved=unknown, complete="surfaces" not in issues)
    write(out / "surfaces.json", dict(accepted=False, checks=checks, summary=summary, samples=samples))
    return summary, issues


def review(design, take, out, model3d=None):
    issues = {}
    if model3d is not None:
        summary, rows, issues = model3d_measure(design, take, out, model3d)
    else:
        summary, rows = {}, []
        for view, frame in design.data.get("views", {}).items():
            if "sheet" not in frame:
                continue
            sheet = reference(design, frame)
            if sheet.getchannel("A").getextrema()[0] >= 128:
                if "model3d" in frame:
                    continue
                raise ValueError('opaque paper needs a mask, or "model3d": {} in its view and measure --model3d')
            with Image.open(take / f"{view}.png") as image:
                summary[view], fix = compare(sheet, image, frame, view, out)
            rows.extend(fix)
            if view == "face":
                summary["face_forward"] = summary[view].pop("face_forward_px")
    if checks := design.data.get("rig", {}).get("surface_checks"):
        if model3d:
            summary["surfaces"], errors = check_surfaces(model3d, take, out, checks)
            issues.update(errors)
        else:
            summary["surfaces"] = dict(complete=False, samples=0, requires="measure --model3d")
            issues["surfaces"] = "pending surface checks, run measure with --model3d PATH"
    if not summary and not issues:
        return None
    for item in rows:
        item["priority"] = abs(item.get("outward", item.get("forward", 0))) > design.data.get("line_px", 1)
    rows.sort(key=lambda item: -abs(item.get("outward", item.get("forward", 0))))
    result = dict(
        schema_version="daedalus-notes/0.1",
        summary=summary,
        fix=rows,
        accepted=False,
        issues=issues,
        technical_pass=not issues,
        method="model3d" if model3d else "registered-alpha",
        face_forward_unit="eye_chin_1000" if model3d else "ssot_px",
    )
    write(out / "notes.json", result)
    return result


def measure(take, target, model3d=None):
    from .verify import verify

    verify(take)
    with destination(target) as out:
        report = review(Design.load(take / "source/spec.json"), take, out, model3d)
        if not report:
            raise ValueError("no registered sheets, specify --model3d for paper")
        return dict(
            summary=report["summary"],
            issues=report["issues"],
            technical_pass=report["technical_pass"],
            accepted=False,
        )
