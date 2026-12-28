"""A score of sparse poses, multiple drawings and an optional local beat table."""

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from ..contract import destination, digest, hashes, read, relative, write
from .acting import expression
from .body import Front, Side
from .motion import pulse, read_beats, solve
from .plates import cutout, polygon
from .stage import backdrop, finish, light, weather, window
from .turn import Turn


class Assets:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.files = {}

    def get(self, name):
        path = self.root / relative(name)
        if not path.resolve(strict=True).is_relative_to(self.root) or not path.is_file():
            raise ValueError("drawing outside the plan directory")
        self.files[name] = digest(path)
        return path

    def image(self, name, mode="RGBA"):
        with Image.open(self.get(name)) as image:
            if image.width * image.height > 24_000_000:
                raise ValueError("oversized drawing")
            return image.convert(mode)

    def verify(self):
        for name, checksum in self.files.items():
            if digest(self.root / relative(name)) != checksum:
                raise ValueError("input changed during rendering")


def validate(plan):
    if plan["schema_version"] != "daedalus-performance/0.1":
        raise ValueError("unsupported performance")
    allowed = {
        "schema_version",
        "size",
        "frames",
        "fps",
        "rate",
        "poses",
        "shots",
        "front",
        "side",
        "spin",
        "blinks",
        "opening",
        "fade_in",
        "beats",
        "wind",
        "breath_s",
        "lookahead",
    }
    if set(plan) - allowed:
        raise ValueError("unknown performance option")
    size = plan["size"]
    if len(size) != 2 or any(type(v) is not int or not 16 <= v <= 4096 for v in size):
        raise ValueError("invalid resolution")
    # At 30 fps, 30.5 s uses 915 exposures. Allow one more to show the endpoint itself.
    for name, lo, hi in (("fps", 1, 120), ("frames", 2, 916)):
        if type(plan[name]) is not int or not lo <= plan[name] <= hi:
            raise ValueError("invalid " + name)
    shots = plan["shots"]
    cuts = [s["start"] for s in shots]
    if (
        not cuts
        or any(type(k) is not int for k in cuts)
        or cuts != sorted(set(cuts))
        or cuts[0] != 0
        or cuts[-1] >= plan["frames"]
    ):
        raise ValueError("expected increasing shot starts beginning at zero")
    for shot in shots:
        if shot["view"] not in {"front", "side", "spin"}:
            raise ValueError("unknown view")
        if shot["view"] not in plan:
            raise ValueError("missing drawing registration")
        if not 0 <= shot.get("blur", 0) <= 64:
            raise ValueError("invalid background blur")
    return cuts + [plan["frames"]]


class Director:
    def __init__(self, plan, assets, actor):
        self.plan = plan
        self.size = tuple(plan["size"])
        self.cuts = validate(plan)
        self.actor = actor
        self.beats = read_beats(assets.get(plan["beats"]), plan["fps"], plan["frames"]) if "beats" in plan else {}
        self.accents = {
            frame: strength
            * (0.6 if frame in self.beats.get("kick_off", {}) and frame not in self.beats.get("kick_on", {}) else 1)
            for frame, strength in self.beats.get("kick", {}).items()
        }
        # A final accent can coincide with an offbeat. Keep the stronger light cue.
        for frame, strength in self.beats.get("final_hit", {}).items():
            self.accents[frame] = max(self.accents.get(frame, 0.0), strength)
        self.rigs = {}
        self.plates = []
        self.foreground = {}
        for shot in plan["shots"]:
            kind = shot["view"]
            if kind not in self.rigs:
                spec = plan[kind]
                image = assets.image(spec["file"])
                if kind == "front":
                    rig = Front(image, spec)
                elif kind == "side":
                    rig = Side(cutout(image.crop(spec["box"])), spec)
                else:
                    rig = Turn(image, spec)
                self.rigs[kind] = rig
            bg = assets.image(shot["bg"], "RGB")
            if "foreground" in shot:
                plate = shot["foreground"]
                patch = assets.image(plate["file"])
                mask = polygon(patch.size, plate["outline"])
                region = Image.fromarray(np.where(mask[..., None], np.asarray(patch), 0))
                box = region.getbbox()
                if box is None:
                    raise ValueError("empty foreground")
                region = region.crop(box)
                width = plate["width"]
                if type(width) is not int or not 1 <= width <= self.size[0] * 3:
                    raise ValueError("invalid foreground width")
                new_height = round(width * region.height / region.width)
                if not 1 <= new_height <= self.size[1] * 3:
                    raise ValueError("invalid foreground height")
                self.foreground[len(self.plates)] = region.resize((width, new_height), Image.Resampling.LANCZOS)
            if shot.get("blur"):
                bg = bg.filter(ImageFilter.GaussianBlur(shot["blur"]))
            self.plates.append(bg)

    def draw(self, frame):
        fps = self.plan["fps"]
        index = int(np.searchsorted(self.cuts, frame, side="right") - 1)
        start, end = self.cuts[index : index + 2]
        t = (frame - start) / max(1, end - start - 1)
        shot = self.plan["shots"][index]
        view = shot["view"]
        rig = self.rigs[view]
        w, h = self.size
        height = window(shot["height"], t)
        bottom = window(shot["sole_y"], t)
        centre = window(shot.get("centre_x", w / 2), t)
        if not 0 < height <= h * 6:
            raise ValueError("height outside camera range")
        scale = height / rig.height
        origin = np.array([centre, bottom]) - np.array([rig.pivot, rig.bottom]) * scale
        blink, smile = expression(self.plan, shot, frame)
        layer, eyes = rig.draw(self.actor, frame, scale, origin, self.size, blink, smile)
        if not layer.getbbox():
            raise ValueError(f"empty frame {frame}")
        kick = float(pulse(self.accents, frame, fps * 0.06))
        snare = float(pulse(self.beats.get("snare", {}), frame, fps * 0.046))
        stage = backdrop(self.plates[index], shot, t, self.size, kick, snare)
        weather(stage, shot.get("fx"), frame / fps, False)
        if index in self.foreground:
            plate = shot["foreground"]
            outcrop = self.foreground[index]
            left = round(window(plate["x"], t))
            top = round(window(plate["y"], t))
            stage.paste(outcrop, (left, top), outcrop)
        light(stage, layer, min(1, kick + 0.55 * snare), (centre, bottom, height * 0.19) if bottom < h else None)
        hidden = weather(stage, shot.get("fx"), frame / fps, True, eyes)
        return finish(stage, frame, self.plan), dict(
            frame=frame,
            view=view,
            bounds=layer.getbbox(),
            protected=eyes.getbbox(),
            removed_px=hidden,
            yaw_deg=float(self.actor.yaw[frame]),
            blink=blink,
            smile=smile,
        )


def perform(plan, target):
    plan = Path(plan)
    assets = Assets(plan.parent)
    cfg = read(assets.get(plan.name))
    cuts = validate(cfg)
    motion = solve(cfg)
    scene = Director(cfg, assets, motion)
    total = hashlib.sha256()
    samples = []
    with destination(target) as folder:
        (folder / "frames").mkdir()
        motion.save(folder / "motion.npz")
        for frame in range(cfg["frames"]):
            image, sample = scene.draw(frame)
            total.update(image.tobytes())
            name = f"frames/{frame:06}.png"
            image.save(folder / name, compress_level=3)
            samples.append(dict(sample, file=name))
        assets.verify()
        summary = dict(
            frames=len(samples),
            fps=cfg["fps"],
            resolution=cfg["size"],
            poses=len(cfg["poses"]),
            cuts=cuts[:-1],
            raw_rgb_sha256=total.hexdigest(),
            accepted=False,
        )
        report = dict(
            summary,
            schema_version="daedalus-performance-result/0.1",
            physics=motion.report,
            beats={name: sorted(events) for name, events in scene.beats.items()},
            samples=samples,
            inputs=assets.files,
            files=hashes(folder),
        )
        write(folder / "performance.json", report)
    return summary
