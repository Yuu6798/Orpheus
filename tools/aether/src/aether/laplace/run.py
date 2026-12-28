"""From a spec to the frames of a film.

The light on the figure is measured in some frames only. In the frames between them it is worked out from the past
and from the future, and measured where the two do not agree, see between. The record says for every frame how much
had to be measured."""

import json
import math
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..contract import (
    _file,
    canonical,
    digest,
    engine,
    environment,
    hashes,
    keys,
    load_npz,
    read,
    relative,
    write,
)
from ..deform import _acting, _rate
from ..raster import cameras
from . import figure as figures
from . import film, light, place
from .between import Moment
from .scene import Scene

SPEC = "aether-laplace/0.1"
RECORD = "aether-laplace-run/0.1"
TABLES = dict(place=place.PLACE, light=place.LIGHT, film=place.FILM, predict=place.PREDICT)
USUAL = dict(every=2 / 15, check=1 / 30)  # seconds
GLOW = np.array([0.045, 0.030, 0.018])


@dataclass(frozen=True)
class Job:
    values: dict
    files: dict[str, Path]
    take: Path
    poses: str
    shots: list

    @classmethod
    def load(cls, spec):
        path = Path(spec).resolve(strict=True)
        data = read(path)
        keys(data, ("schema_version", "accepted", "take", "poses", "cameras", *TABLES), "spec")
        if data.get("schema_version") != SPEC or data.get("accepted", False) is not False:
            raise ValueError(f"expected {SPEC} with no acceptance")
        values = {key: place.settled(table, data.get(key, {}), key) for key, table in TABLES.items()}
        base, take = path.parent, relative(data["take"]).as_posix()
        poses = relative(data.get("poses", "poses.npz")).as_posix()
        names = [data["cameras"], *(f"{take}/{f}" for f in ("model.npz", "look.json", "skeleton.json", poses))]
        names.append(f"{take}/materials.json")
        table = read(_file(base, names[-1]))
        names += sorted({f"{take}/{relative(row.get('image', 'paint.png')).as_posix()}" for row in table.values()})
        if (base / take / "acting.npz").is_file():
            names.append(f"{take}/acting.npz")
        files = {"spec.json": path, **{name: _file(base, name) for name in names}}
        return cls(values, files, base / take, poses, cameras(files[data["cameras"]]))

    def inputs(self):
        return {name: digest(path) for name, path in self.files.items()}


class Track:
    """The cameras of one shot, for any moment: from frame to frame they go straight on."""

    def __init__(self, rows):
        self.first, self.size = rows[0].T - 1, rows[0].size
        self.eye = np.array([c.position for c in rows], float)
        self.right = np.array([c.basis[:, 0] for c in rows], float)
        self.ahead = np.array([c.basis[:, 2] for c in rows], float)
        self.rest = np.array([[c.focal, *c.principal] for c in rows], float)

    def __call__(self, at):
        x, n = at - self.first, len(self.eye)
        i = min(max(math.floor(x), 0), max(n - 2, 0))
        j, u = min(i + 1, n - 1), x - i
        eye, right, ahead, rest = (a[i] + (a[j] - a[i]) * u for a in (self.eye, self.right, self.ahead, self.rest))
        ahead = film.unit(ahead)
        right = film.unit(right - (right @ ahead) * ahead)
        return film.View(eye, right, np.cross(right, ahead), ahead, float(rest[0]), (rest[1], rest[2]))


def shots(rows):
    """Runs of frames that one camera takes without a cut."""
    out = []
    for c in rows:
        if out and c.T == out[-1][-1].T + 1 and c.shot_id == out[-1][-1].shot_id:
            out[-1].append(c)
        else:
            out.append([c])
    return out


class Film:
    """Everything that is needed to paint any frame of a job."""

    def __init__(self, job):
        values, rows = job.values, job.shots
        self.figure = f = figures.take(job.take, job.poses)
        if not math.isclose(rows[0].fps, f.fps, rel_tol=1e-5):
            raise ValueError("cameras and poses must have the same frame rate")
        if rows[-1].T > len(f.bones):
            raise ValueError(f"poses missing T={rows[-1].T}")
        self.size, self.fps, self.runs = rows[0].size, f.fps, [Track(r) for r in shots(rows)]
        if min(self.size) < 16 or self.size[0] % 2 or self.size[1] % 2:
            raise ValueError("the picture needs an even width and height of 16 or more")
        self.weights = self._acting(job, f)
        lamps, shown = values["light"], values["film"]
        some = [c for r in self.runs for c in self._some(r, 0.05 * f.body)]
        self.place, self.round, self.now = place.build(
            f,
            [v for _, v in some],
            [k for k, _ in some],
            values["place"],
            lamps,
            first=rows[0].T - 1,
            last=rows[-1].T,
        )
        self.lamps, self.shown = lamps, shown
        self.sitter = film.Sitter(f)
        self.predict = dict(values["predict"])
        for key, seconds in USUAL.items():
            self.predict[key] = self.predict[key] or max(1, round(seconds * self.fps))
        self.scenes = [
            Scene(
                self.sitter,
                self.place,
                self.size,
                track,
                self._moments(track),
                shown["samples"],
                shutter=shown["shutter_deg"] / 360,
                line=lambda view, away, high: film.lines(high / view.focal * away / f.high),
                soft=shown["soft"],
                **self.predict,
            )
            for track in self.runs
        ]

    @staticmethod
    def _some(track, step):
        """Cameras so close to one another that nothing gets between the figure and the camera in the meantime."""
        out, last = [], len(track.eye) - 1
        for k in range(last + 1):
            view = track(track.first + k)
            if not out or k in (out[-1][0] + 12, last) or np.linalg.norm(view.eye - out[-1][1].eye) > step:
                out.append((k, view))
        return [(track.first + k, view) for k, view in out]

    @staticmethod
    def _acting(job, f):
        path = job.take / "acting.npz"
        if not path.is_file():
            return None
        names = np.array(list(f.moves))
        data = load_npz(path)
        return names.tolist(), _acting(path, names, len(f.bones), _rate(data["fps"]) if "fps" in data else f.fps)

    def _moments(self, track):
        """The light from the front goes round with the camera, as far as the spec says."""
        n = len(track.eye)
        yaw = np.unwrap([math.atan2(-a[0], a[1]) for a in track.ahead])
        follow, turn = self.lamps["follow"], math.radians(self.lamps["turn_deg"])

        def moment(k):
            a = turn + follow * yaw[min(max(k - track.first, 0), n - 1)]
            c, s = math.cos(a), math.sin(a)
            ways = [np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]) for v in self.figure.lights]
            face = {}
            if self.weights is not None:
                face = {name: float(w) for name, w in zip(self.weights[0], self.weights[1][k], strict=True) if w}
            return Moment(face, np.array([*ways, self.place.sky.way]), self.round, self.now, track(k).row())

        return moment

    def picture(self, total, T):
        glow, corner = GLOW * self.shown["glow"], self.shown["corner"]
        return film.develop(total, T, glow=tuple(glow), above=1.0, corner=corner)

    def frames(self, wanted):
        """The wanted frames, as (T, picture, what was measured)."""
        for scene, track in zip(self.scenes, self.runs, strict=True):
            first, last = track.first, track.first + len(track.eye) - 1
            for k, total, asked in scene.frames(first, last, {T - 1 for T in wanted}):
                yield k + 1, self.picture(total, k + 1), asked


@contextmanager
def continued(target, seal):
    """Like contract.destination, but what an interrupted run has finished is used by the next one with the same
    inputs, engine and environment."""
    target = Path(target).absolute()
    if target.is_symlink() or target.is_junction() or (target.exists() and any(target.iterdir())):
        raise ValueError(f"output must be new or empty: {target}")
    work = target.with_name(f".{target.name}.laplace-tmp")
    note = work / "seal.json"
    if work.exists():
        if not note.is_file() or read(note) != seal:
            raise ValueError(f"an unfinished run with other inputs is in the way, remove it first: {work}")
    else:
        work.mkdir(parents=True)
        write(note, seal)
    try:
        yield work
    except BaseException:
        if not (work / "progress.jsonl").is_file():  # nothing that would be worth going on from
            shutil.rmtree(work)
        raise
    note.unlink()
    if target.is_dir():
        target.rmdir()
    work.rename(target)


def _finished(folder, notes):
    """Rows of the frames that an earlier run has written completely."""
    rows = {}
    if notes.is_file():
        for line in notes.read_text("utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:  # the power went out while it was written
                continue
            path = folder / row["file"]
            if path.is_file() and digest(path) == row["sha256"]:
                rows[row["T"]] = row
    return rows


def _machine():
    import llvmlite
    import numba

    return dict(environment(), numba=numba.__version__, llvmlite=llvmlite.__version__)


def run(spec, target, against=None, proof=0, frames=None):
    """Paints the film of a spec. against: an earlier output of the same spec, whose files must come out again.
    proof: at so many frames between measured ones, all light is measured as well and the pictures are compared.
    frames: only these T, for a quick look."""
    job = Job.load(spec)
    every_t = [c.T for c in job.shots]
    wanted = every_t if frames is None else sorted(set(frames))
    if strange := sorted(set(wanted) - set(every_t)):
        raise ValueError(f"no camera for T={strange}")
    if type(proof) is not int or proof < 0:
        raise ValueError("proof must be a number of frames")
    seal = dict(schema_version=RECORD, accepted=False, inputs=job.inputs(), code=engine(), environment=_machine())
    seal = json.loads(canonical(seal))
    began, painted = time.perf_counter(), 0
    with continued(target, seal) as folder:
        notes = folder / "progress.jsonl"
        rows = {T: row for T, row in _finished(folder, notes).items() if T in wanted}
        show = Film(job)
        (folder / "frames_beauty").mkdir(exist_ok=True)
        total = len(wanted)
        first = {c.T: c for c in job.shots}
        ready = time.perf_counter()
        for T, picture, asked in show.frames(set(wanted) - set(rows)):
            name = f"frames_beauty/{T:04d}.png"
            half = folder / "frames_beauty/half.tmp"
            Image.fromarray(picture).save(half, format="PNG", compress_level=4)
            half.replace(folder / name)
            source = first[T].source_frame
            row = dict(T=T, f=T if source is None else source, file=name, sha256=digest(folder / name))
            row["bytes"] = (folder / name).stat().st_size
            row["light"] = {key: round(float(v), 5) for key, v in asked.items()}
            with notes.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(canonical(row) + "\n")
            rows[T] = row
            painted += 1
            if painted == 1 or painted % 10 == 0:
                each = (time.perf_counter() - ready) / painted
                left = (total - len(rows)) * each / 60
                print(
                    f"{len(rows)}/{total}: {each:.1f} s a frame, {left:.0f} min left", file=sys.stderr, flush=True
                )
        rows = [rows[T] for T in wanted]
        beauty = [{k: row[k] for k in ("T", "f", "file", "sha256", "bytes")} for row in rows]
        missing = sorted(set(every_t) - set(wanted))
        record = dict(schema_version="model3d-frames/0.1", accepted=False, directory=".", missing=missing)
        write(folder / "frames.json", dict(record, resolution=list(show.size), fps=show.fps, frames=beauty))
        write(folder / "finish.json", dict(schema_version="dance-finish/0.1", frames="frames.json"))
        measured = [row["light"]["asked"] for row in rows]
        summary = dict(
            frames=len(rows),
            resolution=list(show.size),
            fps=show.fps,
            every=show.predict["every"],
            check=show.predict["check"],
            whole=sum(v == 1 for v in measured),
            measured=round(float(np.mean(measured)), 4),
        )
        if proof:
            summary["proof"] = _proof(show, proof)
        light_rows = [dict(T=row["T"], **row["light"]) for row in rows]
        notes.unlink()
        files = hashes(folder)
        files.pop("seal.json")
        write(
            folder / "laplace.json", dict(seal, values=job.values, summary=summary, light=light_rows, files=files)
        )
    result = dict(summary, seconds=round(time.perf_counter() - began, 1), painted=painted, accepted=False)
    if against is not None:
        before, after = read(Path(against) / "laplace.json"), read(Path(target) / "laplace.json")
        names = set(before["files"]) | set(after["files"])
        changed = sorted(n for n in names if before["files"].get(n) != after["files"].get(n))
        same = before["inputs"] == after["inputs"]
        result.update(identical=not changed and same, changed=changed, technical_pass=not changed and same)
    return result


def _proof(show, count):
    """How far the pictures are from those with all light measured, where the figure is seen."""
    every, out = show.predict["every"], []
    between = [
        (scene, track, k)
        for scene, track in zip(show.scenes, show.runs, strict=True)
        for k in range(track.first, track.first + len(track.eye) - 1)
        if (k - track.first) % every
    ]
    if not between:
        raise ValueError("a proof needs frames between measured ones")
    some = [between[i] for i in sorted({round(v) for v in np.linspace(0, len(between) - 1, count + 2)[1:-1]})]
    whole = np.empty((len(show.figure.rest), light.WIDTH), np.float32)
    for scene, track, k in some:
        last = track.first + len(track.eye) - 1
        a = track.first + (k - track.first) // every * every
        _, total, _ = next(scene.frames(a, min(a + every, last), [k]))
        one = show.picture(total, k + 1).astype(int)
        seen = scene.shown.copy()
        m = scene.moment(k)
        scene.sitter.stand(k, scene.shutter, m.face)
        scene.sitter.lamps(m.ways)
        scene.sitter.shine(whole)
        scene.sitter.surround(m.round, whole)
        two = show.picture(scene.paint(k, m, whole), k + 1).astype(int)
        d = np.abs(one - two).max(-1)[seen]
        out.append(
            dict(
                T=k + 1,
                pixels=int(seen.sum()),
                mean=round(float(d.mean()), 4),
                over_8=round(float((d > 8).mean()), 6),
                over_24=round(float((d > 24).mean()), 6),
                p999=round(float(np.percentile(d, 99.9)), 2),
            )
        )
    return out
