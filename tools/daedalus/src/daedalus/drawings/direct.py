"""A single-camera close-up from sparse, registered colour drawings."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from ..contract import destination, digest, hashes, read, write
from ..performance.acting import smooth
from ..performance.direct import Assets
from .layers import Finish, hand_overlay, lids, plates
from .motion import Track, points
from .registration import Sheet, join


def transitions(plan):
    """Assign at most one eyelid change to each adjacent pair."""
    rows = plan["keys"]
    result = {}
    for a, b in plan.get("transitions", []):
        if type(a) is not int or type(b) is not int or a >= b:
            raise ValueError("invalid eyelid timing")
        left = next(
            (r for r, s in zip(rows[:-1], rows[1:], strict=True) if r["frame"] <= a < b <= s["frame"]), None
        )
        if left is None or left["frame"] in result:
            raise ValueError("eyelid change outside one pair of drawings")
        result[left["frame"]] = (a, b)
    for left, right in zip(rows[:-1], rows[1:], strict=True):
        t = left["frame"]
        if left.get("closed", False) != right.get("closed", False):
            result.setdefault(t, (t, right["frame"]))
        elif t in result:
            raise ValueError("eyelid transition needs one closed and one open drawing")
    return result


def validate(plan):
    if (
        not isinstance(plan, dict)
        or plan["schema_version"] != "daedalus-drawings/0.1"
        or set(plan)
        - {
            "schema_version",
            "keys",
            "last",
            "fps",
            "strands",
            "fingers",
            "captions",
            "fade",
            "transitions",
            "omega",
            "damping",
            "match",
        }
    ):
        raise ValueError("unexpected drawings plan")
    rows = plan["keys"]
    if not isinstance(rows, list) or not 2 <= len(rows) <= 96:
        raise ValueError("expected 2 to 96 drawings")
    for name in ("strands", "fingers", "captions", "transitions"):
        if not isinstance(plan.get(name, []), list):
            raise ValueError("expected a list for " + name)
    for key in ("omega", "damping"):
        if key in plan and type(plan[key]) not in (int, float):
            raise ValueError("invalid oscillator option")
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row)
            - {"frame", "image", "head", "body", "outline", "strands", "hand", "hand_pins", "erase", "closed"}
            or ("hand_pins" in row and "hand" not in row)
            or type(row["frame"]) is not int
            or type(row.get("closed", False)) is not bool
        ):
            raise ValueError("invalid key drawing")
        if "outline" in row and len(points(row["outline"])) < 3:
            raise ValueError("expected an outline polygon")
        if "hand_pins" in row:
            pin = points(row["hand_pins"])
            if (
                not 3 <= len(pin) <= 128
                or len(np.unique(pin, axis=0)) != len(pin)
                or np.linalg.matrix_rank(pin - pin.mean(0)) != 2
            ):
                raise ValueError("expected distinct, non-collinear hand pins")
    times = [r["frame"] for r in rows]
    pin_counts = {len(r["hand_pins"]) for r in rows if "hand_pins" in r}
    if len(pin_counts) > 1:
        raise ValueError("inconsistent hand pin counts")
    for finger in plan.get("fingers", []):
        if (
            not isinstance(finger, list)
            or len(finger) < 2
            or any(type(i) is not int or i < 0 or i >= next(iter(pin_counts), 0) for i in finger)
            or len(set(finger)) != len(finger)
        ):
            raise ValueError("invalid finger chain")
    if (
        times != sorted(set(times))
        or times[0] < 0
        or type(plan["last"]) is not int
        or not times[-1] <= plan["last"] < times[0] + 901
        or plan["last"] > 10_000_000
    ):
        raise ValueError("invalid drawing times")
    if (
        type(plan["fps"]) is not int
        or not 1 <= plan["fps"] <= 120
        or type(plan.get("match", True)) is not bool
        or len(plan.get("strands", [])) > 64
    ):
        raise ValueError("invalid timing or options")
    for s in plan.get("strands", []):
        if (
            not isinstance(s, dict)
            or set(s) - {"radius_px", "gain", "pendant"}
            or type(s.get("pendant", False)) is not bool
            or any(type(s.get(k, 1)) not in (int, float) for k in ("radius_px", "gain"))
        ):
            raise ValueError("unknown strand option")
    return transitions(plan)


def between(keys, poses, art, hands, policy, track, blink, match, fingers):
    """Keep at most the current pair of registered meshes resident."""
    for i, (a, b) in enumerate(zip(keys[:-1], keys[1:], strict=True)):
        first, last = a["frame"], b["frame"]
        if last == first + 1:
            continue
        left = Sheet(art[i], a, poses[i], policy)
        right = Sheet(art[i + 1], b, poses[i + 1], policy)
        if match:
            left.register(right)
            right.register(left)
        for frame in range(first + 1, last):
            pose = track.at(frame)
            t = (frame - first) / (last - first)
            rgb, missed = join(left.draw(pose, t), right.draw(pose, 1 - t), t, (left, right))
            image = Image.fromarray(rgb)
            if first in blink:
                start, stop = blink[first]
                opening = a.get("closed", False)
                u = float(smooth((frame - start) / (stop - start)))
                amount = 1 - u if opening else u
                anchor = i + int(opening)
                closed = i + int(not opening)
                if amount >= 0.9:
                    image = lids(image, art[closed], poses[closed].head, pose.head, 0)
                else:
                    image = lids(image, art[anchor], poses[anchor].head, pose.head, amount)
            hand_overlay(image, hands[i], hands[i + 1], t, a.get("hand_pins"), b.get("hand_pins"), fingers)
            yield frame, image, missed


def drawings(plan, target):
    plan = Path(plan)
    before = digest(plan)
    data = read(plan)
    blink = validate(data)
    keys = data["keys"]
    assets = Assets(plan.parent)
    track = Track(data)
    poses = [track.at(k["frame"]) for k in keys]
    originals, art, hands = plates(assets, keys, poses)
    finish = Finish(assets, data)
    fixed = {k["frame"]: im for k, im in zip(keys, originals, strict=True)}
    sequence = between(
        keys,
        poses,
        art,
        hands,
        data.get("strands", []),
        track,
        blink,
        data.get("match", True),
        data.get("fingers", []),
    )
    start, stop = keys[0]["frame"], data["last"]
    with destination(target) as folder:
        path = folder / "frames"
        path.mkdir()
        total = hashlib.sha256()
        samples = []
        for i, frame in enumerate(range(start, stop + 1), 1):
            filled = 0
            if frame in fixed:
                image = fixed[frame]
            elif frame > keys[-1]["frame"]:
                image = originals[-1]
            else:
                current, image, filled = next(sequence)
                if frame != current:
                    raise ValueError("out-of-order inbetween")
            image = finish.apply(image, frame)
            image.save(path / f"{i:06d}.png")
            total.update(image.tobytes())
            samples.append(dict(T=i, frame=frame, key=frame in fixed, extended_pixels=filled))
        assets.verify()
        if digest(plan) != before:
            raise ValueError("drawings plan changed during rendering")
        np.savez(
            folder / "anchors.npz",
            allow_pickle=False,
            times=track.times,
            head=[p.head for p in track.poses],
            torso=[p.body for p in track.poses],
            lag=track.lag,
            **{
                f"strand_{j}": np.stack([p.strands[j] for p in track.poses])
                for j in range(len(data.get("strands", [])))
            },
        )
        summary = dict(
            accepted=False,
            frames=len(samples),
            keys=len(keys),
            fps=data["fps"],
            resolution=list(originals[0].size),
            lag_peak_px=float(np.linalg.norm(track.lag, axis=1).max()),
            max_link_error_px=track.error,
            peak_extension_px=max(s["extended_pixels"] for s in samples),
            raw_rgb_sha256=total.hexdigest(),
        )
        report = dict(
            summary,
            schema_version="daedalus-drawings-result/0.1",
            plan_sha256=before,
            inputs=assets.files,
            files=hashes(folder),
            samples=samples,
        )
        write(folder / "drawings.json", report)
    return summary
