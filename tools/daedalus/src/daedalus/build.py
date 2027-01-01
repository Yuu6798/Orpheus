"""Build from a declarative spec and an optional trusted local assembly recipe."""

import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import partial
from types import ModuleType
from typing import Any, NamedTuple

import numpy as np

from . import films
from .blocks import Ledger
from .contract import MANIFEST, Design, destination, digest, engine, environment, hashes, read, write
from .coords import Coords
from .craft.sway import Sway
from .crew import together
from .exporters.glb import export
from .exporters.model3d import surface_plan
from .exporters.terpsichore import export_bind
from .geometry.face_plate import plate
from .geometry.hair import Dome, Guide, Lock, Strand, locks, strands
from .geometry.head import Sculpt, front_uv
from .geometry.loft import loft
from .geometry.mesh import PartMesh, combine, from_kit, save_obj
from .geometry.sdf import solid
from .layers import Layer
from .look.npr import lighting
from .look.outline import rim_tube
from .look.paint import Atlas, atlas, painted
from .measure import review
from .parts import waistband
from .physics import layer_guard
from .physics.motion_limits import parse_motion_limits, project_motion_limits
from .physics.pose import contacts
from .render import render
from .rig.bind import layer_report
from .rig.skeleton import humanoid
from .tables import Sections, measured_rows
from .viewer.builder import write_viewer


@dataclass
class Assembly:
    design: Design
    coords: Coords
    kits: dict = field(default_factory=dict)
    layers: set = field(default_factory=set)
    pictures: dict = field(default_factory=dict)
    cast: Any = None
    chains: Any = None
    _clearance: Any = None
    _drape: Any = None
    ledger: Ledger = field(default_factory=Ledger)
    _digests: dict = field(default_factory=dict)

    painted = staticmethod(painted)

    @property
    def spec(self):
        return self.design.data

    @property
    def skeleton(self):
        """The bones of this spec and of `sway`, for recipes that give shares to single vertices."""
        bones = humanoid(self.coords, self.spec.get("rig", {}))
        return self.chains.grow(bones) if self.chains else bones

    def sway(self, frame, limits=None, **options):
        """The chains of hair and cloth, a new `craft.sway.Sway`. Declare all of them before you ask for `skeleton`."""
        if self.chains is not None:
            raise ValueError("a character has one set of chains: ctx.chains")
        if isinstance(key := options.get("wind_field"), str):
            options["wind_field"] = read(self.design.file(key))
        if "layers" in options:
            raise ValueError("declare layer pairs in rig.sway_layers for recipe-free verification")
        options["layers"] = self.spec.get("rig", {}).get("sway_layers", ())
        self.chains = Sway(frame, limits, **options)
        return self.chains

    def sway_clearance(self, evaluate, *, budget=None):
        """Register checks and corrections for the main shot of this recipe.

        evaluate(skeleton, sway, bound_mesh, fps) supplies the checks and
        windows for recast.adjust.fit. It is never invoked on viewer loops.
        """
        if self._drape is not None:
            raise ValueError("choose one sway solver")
        if self._clearance is not None or not callable(evaluate):
            raise ValueError("expected one clearance evaluator")
        if self.chains is None or self.chains.laps != 1:
            raise ValueError("sway_clearance requires a non-looping sway declaration")
        self._clearance = evaluate, budget

    def sway_drape(self, evaluate, *, kernels=None):
        """Fit a two-sleeve rig on the main shot and save sparse vertex offsets.

        evaluate(skeleton, sway, bound_mesh, fps) returns a physics.drape.Plan.
        This solver replaces the ordinary sway integrator on the main shot.
        """
        if self._clearance is not None or self._drape is not None or not callable(evaluate):
            raise ValueError("expected a single main-shot sway solver")
        if self.chains is None or self.chains.laps != 1:
            raise ValueError("sway_drape requires a non-looping sway declaration")
        self._drape = evaluate, kernels

    def block(self, name, make, *args, **options):
        """The parts that make(ctx, *args) gives, as one block of the character. With a ledger they are kept until
        something that they read has changed, see `blocks`."""
        return self.ledger.block(self, name, make, args, options)

    def picture(self, name, pixels):
        """Keep a picture painted by the recipe. Materials name it: {"picture": "hair", "group": "hair"}."""
        if name in self.pictures:
            raise ValueError(f"picture {name!r} was painted twice")
        self.pictures[name] = painted(pixels)  # a copy: the recipe may go on painting on its own
        return name

    def expressions(self, cast):
        """Keep the table of faces, a `craft.moods.Cast`. The parts carry the shapes that it names."""
        if self.cast is not None:
            raise ValueError("a character has one table of expressions: ctx.cast")
        self.cast = cast

    def section(self, name, trail=()):
        if name in trail:
            raise ValueError("cycle in section references")
        rows = self.spec["sections"][name]
        if isinstance(rows, str):
            return Sections.csv(self.design.file(rows))
        if isinstance(rows, dict):
            if "base" in rows:
                return Sculpt(self.section(rows["base"], (*trail, name)), **rows["sculpt"])
            return measured_rows(
                read(self.design.file(rows["reading"])), rows["start"], rows["end"], rows.get("span", 0)
            )
        return Sections(rows)

    def make(self, desc):
        """The part of a description, or a list if rims, trims or locks belong to it."""
        made = self._make(desc)
        for part in made if isinstance(made, list) else []:
            part.owner = desc["id"]
        return made

    def _make(self, desc):
        name, kind = desc["id"], desc["type"]
        args = desc.get("options", {})
        if kind == "loft":
            part = loft(name, self.coords, self.section(desc["section"]), **args)
            if rim := desc.get("rim"):
                part.material = desc["material"]
                sides, end = args.get("sides", 32), rim.get("end", "bottom")
                if end not in ("top", "bottom"):
                    raise ValueError("a rim runs along the top or the bottom")
                base = (args.get("rows", 24) - 1) * (sides + 1) if end == "bottom" else 0
                ring = part.vertices[base : base + sides]
                return [
                    part,
                    rim_tube(name + ".rim", ring, rim["radius_px"] * self.coords.px_to_m, rim["material"]),
                ]
        elif kind == "waistband":
            return waistband(name, self.coords, self.section(desc["section"]), material=desc["material"], **args)
        elif kind == "solid":
            part = solid(name, self.coords, self.section, **args)
        elif kind == "plate":
            path = self.design.file(desc["layer"])
            self.layers.add(path)
            layer = Layer.load(path)
            part = plate(name, self.coords, self.section(desc["section"]), layer, **args)
        elif kind == "hair":
            guide = Guide(self.coords, self.section(desc["section"]), desc["hem"])
            shell = guide.shell(name, **args)
            shell.material = desc["material"]
            bundle = locks(guide, name, [Lock(**d) for d in desc.get("locks", [])], **desc.get("sampling", {}))
            for strand in bundle:
                strand.material = desc.get("lock_material", shell.material)
            return [shell, *bundle]
        elif kind == "scalp":
            guide = Guide.scalp(
                self.coords, self.section(desc["section"]), desc["hem"], clearance_px=desc.get("clearance_px", 1.5)
            )
            part = guide.shell(name, **{"uv_layout": "shared", "line": 0, **args})
        elif kind == "dome":
            part = Dome(self.coords, **desc["dome"]).shell(name, **args)
        elif kind in ("strand", "strands"):
            crown = Dome(self.coords, **desc["dome"]) if "dome" in desc else None
            if kind == "strand":
                part = Strand(**desc["curve"]).mesh(name, self.coords, guide=crown, **args)
            else:
                result = strands(name, self.coords, [Strand(**d) for d in desc["curves"]], guide=crown, **args)
                for p in result:
                    p.material = desc["material"]
                return result
        elif kind == "kit":
            part = from_kit(self.design.file(desc["file"]), name, desc["source"], self.kits, **args)
        else:
            raise ValueError(f"unknown part type {kind}")
        if "front_uv" in desc:
            part = front_uv(part, self.coords, **desc["front_uv"])
        part.material = desc["material"]
        return part

    def parts(self):
        if "recipe" not in self.spec:
            return self._parts(self.spec.get("parts", []))
        path = self.design.recipe
        module = ModuleType("daedalus_recipe")
        module.__file__ = str(path)
        sys.modules[module.__name__] = module  # a dataclass looks its module up
        try:
            exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
            self.ledger.recipe(path, module, self.design.inputs)
            assemble = getattr(module, "assemble", None)
            if not callable(assemble):
                raise ValueError("recipe must provide assemble(ctx)")
            return self._parts(assemble(self))
        finally:
            sys.modules.pop(module.__name__, None)
            self.ledger.stop()

    def _parts(self, items):
        if not isinstance(items, Iterable) or isinstance(items, (str, bytes, dict)):
            raise ValueError("expected an iterable of part descriptions or PartMesh objects")
        parts = []
        for item in items:
            made = item if isinstance(item, (PartMesh, list)) else self.make(item)
            parts.extend(made if isinstance(made, list) else [made])
        return parts

    def finish(self, key):
        def identity(path):
            if path not in self._digests:
                self._digests[path] = digest(path)
            return self._digests[path]

        path = self.design.file(key)
        blueprints = self.layers | {
            self.design.file(frame[ref])
            for frame in self.spec.get("views", {}).values()
            for ref in ("sheet", "mask")
            if ref in frame
        }
        if path in blueprints or any(identity(path) == identity(other) for other in blueprints):
            raise ValueError("a sheet or layer is a blueprint, provide a separate finished texture")
        return path


def _draped(assembly, film, skeleton, mesh, coords, config, keep):
    from .physics.drape import drape

    if film.way is not None or np.any(np.asarray(film.air) != 0):
        raise ValueError("sway_drape requires a single shot without gait wind")
    # Keep rig.chains drivers, skip the redundant main-shot sway integration.
    body, points, _ = film.swing(skeleton, coords, config, None, keep)
    evaluate, kernels = assembly._drape
    plan = evaluate(skeleton, assembly.chains, mesh, film.fps)
    take = drape(skeleton, assembly.chains, mesh, film.fps, body, plan, kernels=kernels)
    film.swayed = take.matrices[:, -len(assembly.chains.bones) :]
    return take, points


def _motion(assembly, film, skeleton, mesh, coords, config, folder, keep=films.now):
    if assembly._drape is None:
        return film.swing(skeleton, coords, config, assembly.chains, keep)
    take, points = _draped(assembly, film, skeleton, mesh, coords, config, keep)
    np.savez(folder / "cloth.npz", ids=take.ids, offsets=take.offsets)
    write(folder / "drape.json", take.audit)
    return take.matrices, points, None


def _finish_motion(assembly, film, skeleton, mesh, config, transforms, folder=None):
    """Use the same final pose for a sheet, the viewer and the published take."""
    if assembly._clearance is not None:
        from .recast.adjust import fit

        if not assembly.chains:
            raise ValueError("sway_clearance needs at least one sway chain")
        evaluate, budget = assembly._clearance
        checks, windows = evaluate(skeleton, assembly.chains, mesh, film.fps)
        transforms, clearance = fit(skeleton, assembly.chains, film.fps, transforms, checks, windows, budget=budget)
        film.swayed = transforms[:, -len(assembly.chains.bones) :]
        if folder is not None:
            write(folder / "clearance.json", clearance)
    summary = None
    if limits := parse_motion_limits(config.get("motion_limits")):
        transforms, _, summary = project_motion_limits(
            transforms, skeleton.rest, skeleton.parent, film.fps, **limits
        )
        if assembly.chains:
            film.swayed = transforms[:, -len(assembly.chains.bones) :]
        film.base = transforms[:, : film.base.shape[1]]
    return transforms, summary


def main_shot(assembly, film, skeleton, mesh, coords, config, keep=films.now):
    """Solve the main motion with any registered sway_drape or sway_clearance, returning (matrices, cloth)."""
    cloth = None
    if assembly._drape is not None:
        take, _ = _draped(assembly, film, skeleton, mesh, coords, config, keep)
        transforms = take.matrices
        cloth = (take.ids, take.offsets) if np.any(take.offsets) else None
    else:
        transforms, _, _ = film.swing(skeleton, coords, config, assembly.chains, keep)
    transforms, _ = _finish_motion(assembly, film, skeleton, mesh, config, transforms)
    return transforms, cloth


class Figure(NamedTuple):
    """A character on its bones, before any file is written."""

    assembly: Assembly
    parts: list
    paint: Atlas
    look: dict
    mesh: dict
    skeleton: Any


def figure(design, ledger):
    spec = design.data
    assembly = Assembly(design, Coords(**spec["coords"]), ledger=ledger)
    parts = assembly.parts()
    paint = atlas(spec["materials"], resolve=assembly.finish, pictures=assembly.pictures, **spec.get("atlas", {}))
    look = lighting(parts, paint.materials, spec)
    mesh = combine(parts, paint)
    if assembly.cast is None and "move_names" in mesh:
        raise ValueError("parts carry moves, but the recipe gave no table: ctx.expressions(cast)")
    skeleton = assembly.skeleton
    config = spec.get("rig", {})
    ledger.bind(mesh, parts, assembly.coords, skeleton, config)
    if layer_guard.parse(config.get("sway_layers", ())):
        if not assembly.chains or not assembly.chains.layers:
            raise ValueError("rig.sway_layers requires Sway chains")
        rest = layer_report(mesh, config.get("layer_checks", []), ())
        if any(pair["inversions"] for pair in rest):
            raise ValueError("layer inversion at rest")
    return Figure(assembly, parts, paint, look, mesh, skeleton)


def construct(design, folder, ledger):
    assembly, parts, paint, look, mesh, skeleton = figure(design, ledger)
    spec, coords = design.data, assembly.coords
    config = spec.get("rig", {})
    paint.save(folder / "paint.png", ledger.picture)
    write(folder / "materials.json", paint.materials)
    write(folder / "look.json", look)
    if assembly.cast is not None:
        assembly.cast.save(folder, mesh, paint)
    soles = export_bind(folder, skeleton, mesh)
    if "recast" in spec:
        if spec["recast"] is not True:
            raise ValueError("set recast to true to save the numerical rig")
        from .recast.rig import snapshot

        snapshot(folder, skeleton, assembly.chains)
    film = films.main(design, skeleton, mesh, keep=ledger.keep)
    others = list(films.others(design, skeleton, mesh, ledger.keep))
    if film.report:
        write(folder / "gait.json", dict(film.report, accepted=False))
    checks = config.get("surface_checks", [])
    if not isinstance(checks, list):
        raise ValueError("rig.surface_checks must be a list")
    for check in checks:
        surface_plan(check, mesh["part_names"], len(film.base))
    played = dict(source=film.source, fps=film.fps, frames=len(film.base), soles=soles, accepted=False)

    def main_motion(sk, cd, cfg, _ch, kp):
        return _motion(assembly, film, sk, mesh, cd, cfg, folder, kp)

    how = skeleton, coords, config, assembly.chains, ledger.keep
    (transforms, points, report), *_, breath = together(
        lambda solve: solve(*how), [main_motion, *(partial(films.beside, f) for f in others), films.breath]
    )
    transforms, summary = _finish_motion(assembly, film, skeleton, mesh, config, transforms, folder)
    if summary is not None:
        played["motion_limits"] = summary
    write(folder / "playback.json", played | (dict(marks=film.marks) if film.marks else {}))
    write(folder / "contact.json", dict(accepted=False, feet=contacts(skeleton, mesh, transforms)))
    if film.drivers:
        write(folder / "swing.json", film.drivers)
        np.savez(folder / "swing.npz", **{f"chain_{i}": p for i, p in enumerate(points)})
    if report:
        if audit := report.pop("lookahead", None):
            write(folder / "lookahead_audit.json", audit)
        if assembly.chains.layers:
            report["layer_guard"] = layer_guard.audit(
                assembly.chains.layers, skeleton.record(), transforms, layer_guard.tips(assembly.chains)
            )
        write(folder / "sway.json", dict(report, accepted=False))
    layers = layer_report(mesh, config.get("layer_checks", []), transforms)
    if assembly.chains and assembly.chains.layers and any(pair["inversions"] for pair in layers):
        raise ValueError("layer inversion in guarded motion")
    write(folder / "layers.json", layers)
    write(folder / "skeleton.json", skeleton.record())
    np.savez(folder / "poses.npz", matrices=transforms, fps=np.array(film.fps))
    save_obj(folder / "model.obj", mesh)
    np.savez(folder / "model.npz", **mesh)
    export(folder, mesh, skeleton, spec.get("vrm"), transforms if "motion" in spec else None, film.fps)
    views = coords.cameras(spec)
    sight = ledger.sight(ledger.runs(mesh, parts))

    def draw(job):
        file, view, frame, clay = job
        still = frame["size"], frame["origin"], frame.get("scale", 1)
        render(mesh, paint, coords, view, *still, clay=clay, seen=sight).save(folder / file)

    sides = [(view, views.get(view, views.get("front"))) for view in ("oblique", "oblique_right")]
    audit = {view: {} for view, frame in sides if frame}
    jobs = [(f"{view}.png", view, frame, None) for view, frame in views.items()]
    together(draw, jobs + [(f"clay_{view}.png", view, frame, audit[view]) for view, frame in sides if frame])
    write(folder / "normals.json", dict(views=audit, accepted=False))
    review(design, folder, folder)
    if others:
        shown = [dict(label=f.label, source=f.source, fps=f.fps, frames=len(f.base)) for f in others]
        write(folder / "motions.json", dict(motions=shown, accepted=False))
    write_viewer(folder, design, mesh, skeleton, views, [film, *others], breath, ledger.keep)
    ledger.close(look)
    return dict(parts=len(parts), vertices=len(mesh["vertices"]), triangles=len(mesh["faces"]))


def build(spec, target, expected_context=None, ledger=None):
    """ledger: a folder that keeps what the blocks of the recipe gave, see `blocks`. The files are the same with it."""
    book = Ledger(ledger)
    original = Design.load(spec)
    context = original.context()
    if expected_context is not None and context != expected_context:
        raise ValueError("recipe inputs, engine or environment changed")
    with destination(target) as folder:
        design = original.copy(folder / "source")
        if context != design.context():
            raise ValueError("input changed during snapshot")
        structure = construct(design, folder, book)
        if context != design.context() or context != original.context():
            raise ValueError("recipe, engine or inputs changed during build")
        manifest = dict(
            schema_version=MANIFEST,
            environment=environment(),
            code=engine(),
            inputs=design.inputs(),
            files=hashes(folder),
            structure=structure,
            accepted=False,
        )
        write(folder / "manifest.json", manifest)
    return dict(accepted=False, **structure, **(dict(ledger=book.told()) if ledger else {}))
