"""Build, check, repeat and freeze a take."""

import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import gates
from .contract import (
    BIND,
    CONTACTS,
    CUES,
    ENGINE,
    FREEZE,
    PROJECT,
    PROJECT_ROOT,
    REPORT,
    RUN,
    arrays,
    destination,
    engine,
    environment,
    hashes,
    plain,
    read,
    write,
)  # fmt: skip
from .direct import direct
from .export import cues_file, fighter_files
from .preview import preview, sheet
from .score import ActionScore, load_score
from .skeleton import Rig
from .viewer import page
from .weapons import WeaponSpec

SPEC_FILE = "spec.frozen.json"
# From this many lengths of an arm on a weapon is hard to handle, and what goes wrong then.
LONG = dict(
    katana=(1.9, "From {limit} on only steep cuts can be drawn well"),
    spear=(3.2, "From {limit} on elbows may fold too far, and hands may lose the shaft in fast moves"),
)


def _rigs(score, folder, binds):
    """The skeletons of finished characters. Paths in a recipe are seen from its folder."""
    names = [a.name for a in score.actors]
    chosen = {}
    for entry in binds or ():
        name, found, path = str(entry).partition("=")
        name, path = (name, path) if found and name in names else (names[0], str(entry))
        chosen[name] = Path(path)
    for actor in score.actors:
        if actor.name not in chosen and actor.bind_path:
            chosen[actor.name] = folder / actor.bind_path
    return {name: Rig.load(path) for name, path in chosen.items()}


def _weapons(score, rigs, fit):
    """Make the weapons as long as the arms of their owners need them, or say which one is too long for them."""
    notes = []
    for actor in score.actors:
        if actor.weapon is None:
            continue
        rig = rigs.get(actor.name) or Rig.default(actor.height_m)
        weapon, (limit, trouble) = actor.weapon, LONG[actor.weapon.kind]
        if fit:
            actor.weapon = weapon.fitted(rig.reach)
        elif weapon.length_m > limit * sum(rig.arm):
            notes.append(
                f"{actor.name}: {weapon.name} is {weapon.length_m / sum(rig.arm):.1f} times as long as the arm. "
                f"{trouble.format(limit=limit)}. --fit-weapons makes it {weapon.length_m * rig.reach:.2f} m"
            )
    return notes


def build(source, target, bind=None, fit_weapons=False):
    """Calculate a score and write everything about it into a new folder."""
    if isinstance(source, ActionScore):
        score, folder = ActionScore.from_spec_dict(source.check().to_spec_dict()), Path.cwd()
    else:
        score, folder = load_score(source), Path(source).resolve().parent
    rigs = _rigs(score, folder, bind)
    notes = _weapons(score, rigs, fit_weapons)
    performance = direct(score, rigs)
    notes += performance.remarks
    with destination(target) as work:
        for name, fighter in performance.fighters.items():
            fighter_files(work / "actors" / name, fighter, score.fps)
        spec = score.to_spec_dict()
        for entry in spec["actors"]:
            entry["bind"] = f"actors/{entry['name']}/bind.json" if entry["name"] in rigs else None
        write(work / SPEC_FILE, spec)
        cues_file(work / "action_cues.json", performance.cues, score.fps, score.frames)
        takes = _takes(work, spec)
        report = _measure(takes, spec, read(work / "action_cues.json")["cues"])
        write(work / "report.json", report)
        (work / "action_viewer.html").write_text(
            page(takes, spec, performance.cues), encoding="utf-8", newline="\n"
        )
        sheet(takes, _moments(performance.cues, score.frames)).save(work / "preview.png")
        write(work / "run.json", dict(
            schema_version=RUN, accepted=False, engine=engine(), environment=environment(), files=hashes(work),
        ))  # fmt: skip
    return _summary(report) | dict(
        frames=score.frames, actors=[a.name for a in score.actors], cues=len(performance.cues)
    ) | (dict(notes=notes) if notes else {})  # fmt: skip


def _moments(cues, frames, count=24):
    """Frames worth looking at: what happens, and the largest gaps in between filled up evenly."""
    found = sorted({c["frame"] for c in cues} | {0, frames - 1})[:count]
    while len(found) < min(count, frames):
        wide, i = max((b - a, -i) for i, (a, b) in enumerate(zip(found, found[1:], strict=False)))
        found.insert(1 - i, found[-i] + wide // 2)
    return found


def _takes(folder, spec):
    """Everything as it stands in the files, one per fighter."""
    out = {}
    for entry in spec["actors"]:
        place = folder / "actors" / entry["name"]
        notes, bind = read(place / "contacts.json"), read(place / "bind.json")
        if notes["schema_version"] != CONTACTS or bind["schema_version"] != BIND:
            raise ValueError(f"{entry['name']}: unknown file version")
        weapon = WeaponSpec.from_dict(entry["weapon"]) if entry["weapon"] else None
        out[entry["name"]] = gates.Take(
            entry["name"], Rig.load(place / "bind.json"), arrays(place / "motion.npz"), notes["contacts"], notes["warps"],
            weapon, arrays(place / "props.npz") if weapon else None, notes["cuts"],
        )  # fmt: skip
    return out


def _measure(takes, spec, cues):
    found = {}
    for name, take in takes.items():
        stops, cuts = gates.asked(spec, name)
        rows = dict(
            bones=gates.bones(take), pins=gates.pins(take), skating=gates.skating(take), floor=gates.floor(take),
            joints=gates.joints(take), smooth=gates.smooth(take), stops=gates.stops(take, stops),
        )  # fmt: skip
        if take.weapon is not None:
            rows |= dict(
                palms=gates.palms(take), scabbard=gates.scabbard(take), edge=gates.edge(take, take.cuts, cuts),
                clearance=gates.clearance(take),
            )  # fmt: skip
        found[name] = rows
    hits, clashes = [], []
    for hit in spec["hits"]:
        mine = [c for c in cues if c["actor"] == hit["attacker"]]
        frame = round(hit["impact_s"] * spec["fps"])

        def near(kinds, mine=mine, frame=frame):
            return min((c for c in mine if c["kind"] in kinds), key=lambda c: abs(c["frame"] - frame), default=None)

        field = near(("polygon_field_detonation",))
        strike = near(("aerial_slam_impact", "meteor_spear_crater_impact", "anchor_planted"))
        if strike is not None and "origin_m" not in strike:
            strike = strike | dict(origin_m=strike["anchor_xyz_m"])
        hits.append(gates.blow(takes[hit["attacker"]], takes[hit["victim"]], hit, frame, field, strike))
    for clash in spec["clashes"]:
        frame = round(clash["clash_s"] * spec["fps"])
        clashes.append(gates.crossing(takes[clash["actor_a"]], takes[clash["actor_b"]], clash, frame))
    strays = []
    for a in takes.values():
        for b in takes.values():
            if a is b or a.weapon is None:
                continue
            blows = [
                h for h in spec["hits"] if (h["attacker"], h["victim"], h["cause"]) == (a.name, b.name, "weapon")
            ]
            strays += gates.through(
                a, b, [(round(h["impact_s"] * spec["fps"]), h["hitstop_frames"]) for h in blows]
            )
    marks = [g["pass"] for rows in found.values() for g in rows.values()] + [h["pass"] for h in (*hits, *clashes)]
    marks.append(not strays)
    return dict(
        schema_version=REPORT, accepted=False, technical_pass=all(m is not False for m in marks), actors=found, hits=hits,
        clashes=clashes, strays=strays, limits=gates.LIMITS | dict(joints=gates.JOINT_LIMITS),
    )  # fmt: skip


def _summary(report):
    """What is wrong, in one line each."""
    failed, open_ = [], []
    for name, rows in report["actors"].items():
        for gate, g in rows.items():
            if g["pass"] is False:
                failed.append(f"{name}.{gate}")
            if "too short" in g.get("reason", ""):
                open_.append(f"{name}.{gate}: {g['reason']}")
    for row in (*report["hits"], *report["clashes"]):
        if not row["pass"]:
            failed.append(f"{'hit' if 'victim' in row else 'clash'} at frame {row['frame']}")
    for row in report["strays"]:
        failed.append(f"weapon of {row['weapon_of']} in {row['body_of']}, frames {row['first']}-{row['last']}")
    return dict(technical_pass=report["technical_pass"], accepted=False, failed=failed, not_measured=open_)


def verify(take, strict=False):
    """Check that nothing was changed, and measure everything again from the files."""
    take = Path(take)
    if (take / "freeze.json").is_file() and not (take / "run.json").exists():
        return _verify_frozen(take, strict)
    run = read(take / "run.json")
    if run["schema_version"] != RUN or run["accepted"] is not False:
        raise ValueError("invalid run.json or acceptance flag")
    files = hashes(take)
    files.pop("run.json")
    if changed := _changes(run["files"], files):
        raise ValueError(f"files were changed after the build: {changed}")
    spec, cues = read(take / SPEC_FILE), read(take / "action_cues.json")
    if cues["schema_version"] != CUES or cues["accepted"] is not False:
        raise ValueError("invalid action_cues.json")
    ActionScore.from_spec_dict(spec)
    report = plain(_measure(_takes(take, spec), spec, cues["cues"]))
    same = read(take / "report.json")
    out = _summary(report) | dict(
        files=len(files), engine_changed=_changes(run["engine"], engine()),
        environment_changed=_changes(run["environment"], environment()),
    )  # fmt: skip
    if not out["engine_changed"] and not out["environment_changed"] and same != report:
        raise ValueError("report.json says something else than the files of the take")
    if strict:
        out["technical_pass"] = out["technical_pass"] and not out["not_measured"]
    return out


def _changes(before, after):
    return sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))


def replay(source, target):
    """Calculate a take again and compare every byte."""
    source = Path(source)
    verify(source)
    build(source / SPEC_FILE, target)
    changed = _changes(hashes(source), hashes(Path(target)))
    largest = {}
    for name in changed:
        if name.endswith(".npz") and (source / name).is_file() and (Path(target) / name).is_file():
            a, b = arrays(source / name), arrays(Path(target) / name)
            largest[name] = {
                k: float(np.abs(a[k] - b[k]).max()) for k in a.keys() & b.keys() if a[k].dtype.kind == "f" == b[k].dtype.kind
                and a[k].shape == b[k].shape
            }  # fmt: skip
    return dict(
        technical_pass=not changed,
        identical=not changed,
        accepted=False,
        changed=changed,
        largest_difference=largest,
    )


def freeze(source, target):
    """Keep a take together with the engine and the lock file it was made with. Only if it can be repeated exactly."""
    source = Path(source)
    with tempfile.TemporaryDirectory() as scratch:
        again = replay(source, Path(scratch) / "again")
        if not again["identical"]:
            raise ValueError(f"a freeze needs a byte-identical replay, these files differ: {again['changed']}")
    with destination(target) as work:
        shutil.copytree(source, work / "take")
        for name in engine():
            place = work / "src/athena" / name
            place.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ENGINE / name, place)
        for name in PROJECT:
            shutil.copyfile(PROJECT_ROOT / name, work / name)
        write(work / "freeze.json", dict(
            schema_version=FREEZE, accepted=False, environment=environment(), files=hashes(work),
        ))  # fmt: skip
    return dict(identical=True, accepted=False, take="take")


def _verify_frozen(folder, strict):
    record = read(folder / "freeze.json")
    if record["schema_version"] != FREEZE or record["accepted"] is not False:
        raise ValueError("invalid freeze.json or acceptance flag")
    files = hashes(folder, installed=True)
    files.pop("freeze.json")
    if changed := _changes(record["files"], files):
        raise ValueError(f"frozen files were changed: {changed}")
    return verify(folder / "take", strict) | dict(frozen_files=len(files))


def show(take, target, frames=None, view="quarter", size=None, sequence=False):
    """Draw some frames of a take onto one sheet, or every frame into a folder."""
    take = Path(take)
    spec = read(take / SPEC_FILE)
    takes = _takes(take, spec)
    if sequence:
        with destination(target) as work:
            count = preview(takes, work, view, size or (640, 640), frames)
        return dict(frames=count, accepted=False)
    target = Path(target)
    if target.exists():
        raise ValueError(f"output must be new: {target.name}")
    chosen = frames or _moments(read(take / "action_cues.json")["cues"], round(spec["duration_s"] * spec["fps"]))
    sheet(takes, chosen, view, size or (240, 300)).save(target)
    return dict(frames=len(chosen), accepted=False)


def demo(target):
    from .demo import build_score

    return build(build_score(), target)


def execute(command, **options):
    """One entry for the command line and for other programs."""
    if command == "build":
        return build(options["score"], options["target"], options.get("bind"), options.get("fit_weapons", False))
    if command == "demo":
        return demo(options["target"])
    if command == "verify":
        return verify(options["take"], options.get("strict", False))
    if command == "replay":
        return replay(options["take"], options["target"])
    if command == "freeze":
        return freeze(options["take"], options["target"])
    if command == "preview":
        return show(
            options["take"], options["target"], options.get("frames"), options.get("view", "quarter"), options.get("size"),
            options.get("sequence", False),
        )  # fmt: skip
    raise ValueError(f"unknown command {command}")
