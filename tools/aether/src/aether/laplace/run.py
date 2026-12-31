"""From a spec to the frames of a film.

The light on the figure is measured in some frames only. In the frames between them it is worked out from the past
and from the future, and measured where the two do not agree, see between. The record says for every frame how much
had to be measured."""

import json
import math
import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import llvmlite
import numba
import numpy as np
from PIL import Image

from .._storage import ContentAddressedStore
from ..contract import (
    _file,
    canonical,
    digest,
    engine,
    environment,
    hashes,
    keys,
    read,
    relative,
    write,
)
from ..deform import _acting
from ..raster import cameras
from ..waiting import Pace, publish
from . import cache, film, light, place
from . import figure as figures
from .between import Moment
from .scene import Scene

SPEC = "aether-laplace/0.1"
RECORD = "aether-laplace-run/0.1"
SEAL, NOTES = "seal.json", "progress.jsonl"  # of a run that is not finished yet
TABLES = dict(place=place.PLACE, light=place.LIGHT, film=place.FILM, predict=place.PREDICT)
USUAL = dict(every=2 / 15, check=1 / 30)  # seconds
GLOW = np.array([0.045, 0.030, 0.018])


@dataclass(frozen=True)
class Job:
    values: dict
    files: dict[str, Path]
    take: Path
    poses: Path
    shots: list
    static_keys: tuple[str, ...]
    cloth: Path | None = None
    poses_key: str = ""
    cloth_key: str | None = None

    @classmethod
    def load(cls, spec):
        path = Path(spec).resolve(strict=True)
        data = read(path)
        keys(data, ("schema_version", "accepted", "take", "poses", "cloth", "cameras", *TABLES), "spec")
        if data.get("schema_version") != SPEC or data.get("accepted", False) is not False:
            raise ValueError(f"expected {SPEC} with no acceptance")
        values = {key: place.settled(table, data.get(key, {}), key) for key, table in TABLES.items()}
        base, take = path.parent, relative(data["take"]).as_posix()

        def sidecar(name):
            rel = relative(data.get(name, "poses.npz")).as_posix()
            # Keep the take-local convention. Explicit contact outputs may live beside the take.
            if name not in data or (base / take / rel).is_file():
                return f"{take}/{rel}"
            return rel

        poses_key = sidecar("poses")
        cloth_key = sidecar("cloth") if "cloth" in data else None
        static = [f"{take}/{f}" for f in ("model.npz", "look.json", "skeleton.json", "materials.json")]
        table = read(_file(base, static[-1]))
        static += sorted({f"{take}/{relative(row.get('image', 'paint.png')).as_posix()}" for row in table.values()})
        names = [*static, data["cameras"], poses_key]
        if (base / take / "acting.npz").is_file():
            names.append(f"{take}/acting.npz")
        if cloth_key is not None:
            if cloth_key.casefold() in {n.casefold() for n in names}:
                raise ValueError("expected a separate cloth sidecar")
            names.append(cloth_key)
        files = {"spec.json": path, **{name: _file(base, name) for name in names}}
        return cls(
            values=values,
            files=files,
            take=base / take,
            poses=files[poses_key],
            shots=cameras(files[data["cameras"]]),
            static_keys=tuple(static),
            cloth=None if cloth_key is None else files[cloth_key],
            poses_key=poses_key,
            cloth_key=cloth_key,
        )

    def inputs(self):
        return {name: digest(path) for name, path in self.files.items()}


class Track:
    """The cameras of one shot, for any moment: from frame to frame they go straight on."""

    def __init__(self, rows):
        self.first, self.size = rows[0].T - 1, rows[0].size
        self.eye = np.array([c.position for c in rows], float)
        self.right = np.array([c.basis[:, 0] for c in rows], float)
        self.ahead = np.array([c.basis[:, 2] for c in rows], float)
        self.yaw = np.unwrap([math.atan2(-a[0], a[1]) for a in self.ahead])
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
        self.figure = f = figures.take(
            job.take,
            job.poses,
            cloth=job.cloth,
            joint_pivots=values["film"]["joint_pivots"],
            capsules=bool(values["predict"]["capsules"]),
        )
        if not math.isclose(rows[0].fps, f.fps, rel_tol=1e-5):
            raise ValueError("cameras and poses must have the same frame rate")
        if rows[-1].T > len(f.bones):
            raise ValueError(f"poses missing T={rows[-1].T}")
        self.size, self.fps, self.runs = rows[0].size, f.fps, [Track(r) for r in shots(rows)]
        if min(self.size) < 16 or self.size[0] % 2 or self.size[1] % 2:
            raise ValueError("the picture needs an even width and height of 16 or more")
        self.weights = self._acting(job, f)
        lamps, shown = values["light"], values["film"]
        if min(r.eye[:, 2].min() for r in self.runs) < 0.05 * f.body:
            raise ValueError("a camera must stay a hand's breadth above the water, which lies at the height 0")
        frames = [c.T - 1 for c in rows]
        self.place, self.round, self.now = place.build(
            f,
            [track(track.first + k) for track in self.runs for k in range(len(track.eye))],
            frames,
            values["place"],
            lamps,
            starts=[track.first for track in self.runs],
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
    def _acting(job, f):
        path = job.take / "acting.npz"
        if not path.is_file():
            return None
        names = np.array(list(f.moves))
        return names.tolist(), _acting(path, names, len(f.bones), f.fps)

    def _moments(self, track):
        """The light from the front goes round with the camera, as far as the spec says."""
        n = len(track.eye)
        follow, turn = self.lamps["follow"], math.radians(self.lamps["turn_deg"])

        def moment(k):
            a = turn + follow * track.yaw[min(max(k - track.first, 0), n - 1)]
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
    if work.exists():
        if not (work / SEAL).is_file() or read(work / SEAL) != seal:
            raise ValueError(f"an unfinished run with other inputs is in the way, remove it first: {work}")
    else:
        work.mkdir(parents=True)
        write(work / SEAL, seal)
    try:
        yield work
        if target.is_dir():
            target.rmdir()
        publish(work, target)
    except BaseException:
        if not (work / NOTES).is_file():  # nothing that would be worth going on from
            shutil.rmtree(work)
        raise
    for name in (SEAL, NOTES):  # not before: a film without its name is still a film to go on from
        (target / name).unlink()


def _finished(folder):
    """Rows of the frames that an earlier run has written completely."""
    rows, notes = {}, folder / NOTES
    (folder / "frames_beauty").mkdir(exist_ok=True)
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
    return dict(environment(), numba=numba.__version__, llvmlite=llvmlite.__version__)


def _patient():
    """Threads of the usual kind wait for each other in a busy loop. Beside other work on the same machine, every one of
    the many short loops of a frame then lasts until all its threads have had their turn: pictures of the shadows that
    take 0.2 seconds took 5. The other kind sleeps while it waits. The pictures are the same."""
    options = vars(numba.config)
    if options["THREADING_LAYER"] == "default":  # nobody has asked for one
        options["THREADING_LAYER"] = "workqueue"


def _store(job, target, against, cas_dir, limit):
    root = cas_dir if cas_dir is not None else os.environ.get("ORPHEUS_CAS_DIR", "").strip() or None
    if root is None:
        return None
    store = ContentAddressedStore(root, namespace="aether-laplace-v1", max_entries=limit)
    target = Path(target).absolute()
    protected = [job.take, target, target.with_name(f".{target.name}.laplace-tmp")]
    if against is not None:
        protected.append(Path(against))
    if any(store.base.resolve().is_relative_to(path.resolve()) for path in protected):
        raise ValueError("keep the Laplace cache outside the take and film outputs")
    return store


def _record(folder, camera, light_row):
    """Commit a complete PNG before its progress line, whether painted or restored."""
    T, source = camera.T, camera.source_frame
    name = f"frames_beauty/{T:04d}.png"
    path = folder / name
    publish(path.with_name("half.tmp"), path)
    row = dict(T=T, f=T if source is None else source, file=name, sha256=digest(path))
    row.update(bytes=path.stat().st_size, light=light_row)
    with (folder / NOTES).open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(canonical(row) + "\n")
    return row


def _paint(job, show, folder, seal, wanted, store):
    rows = _finished(folder)
    cameras_by_t = {c.T: c for c in job.shots}
    half = folder / "frames_beauty/half.tmp"
    reused = 0
    if store is not None:
        for_t = cache.frame_keys(job, show, seal, set(wanted) - rows.keys())
        for T, key in for_t.items():
            cached = cache.unpack(store.get_bytes(key, suffix=".bin"), show.size)
            if cached is not None:
                png, asked = cached
                half.write_bytes(png)
                rows[T] = _record(folder, cameras_by_t[T], asked)
                reused += 1
    pace = Pace(len(wanted), len(rows))
    for T, picture, asked in show.frames(set(wanted) - rows.keys()):
        Image.fromarray(picture).save(half, format="PNG", compress_level=4)
        light_row = {key: round(float(v), 5) for key, v in asked.items()}
        rows[T] = _record(folder, cameras_by_t[T], light_row)
        if store is not None:
            payload = cache.pack((folder / rows[T]["file"]).read_bytes(), light_row)
            store.put_bytes(for_t[T], payload, suffix=".bin")
        pace.step()
    return [rows[T] for T in wanted], pace.new, reused


def run(spec, target, against=None, proof=0, frames=None, *, cas_dir=None, cas_max_entries=512):
    """Paints the film of a spec. against: an earlier output of the same spec, whose files must come out again.
    proof: at so many frames between measured ones, all light is measured as well and the pictures are compared.
    frames: only these T, for a quick look. cas_dir or ORPHEUS_CAS_DIR enables reuse between runs."""
    _patient()
    job = Job.load(spec)
    every_t = [c.T for c in job.shots]
    wanted = every_t if frames is None else sorted(set(frames))
    if strange := sorted(set(wanted) - set(every_t)):
        raise ValueError(f"no camera for T={strange}")
    if type(proof) is not int or proof < 0:
        raise ValueError("proof must be a number of frames")
    reference = None if against is None else (Path(against), read(Path(against) / "laplace.json"))
    if reference and not (isinstance(reference[1], dict) and reference[1].get("schema_version") == RECORD):
        raise ValueError(f"{against} is not an output of aether laplace")
    if Path(target).resolve().is_relative_to(job.take.resolve()):
        raise ValueError("keep the film output outside the take")
    store = _store(job, target, against, cas_dir, cas_max_entries)
    seal = dict(schema_version=RECORD, accepted=False, inputs=job.inputs(), only=None if frames is None else wanted)
    seal = json.loads(canonical(dict(seal, code=engine(), environment=_machine())))
    whole = Pace()
    with continued(target, seal) as folder:
        show = Film(job)
        some = _some_between(show, proof)
        rows, painted, reused_count = _paint(job, show, folder, seal, wanted, store)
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
            summary["proof"] = _proof(show, some)
        light_rows = [dict(T=row["T"], **row["light"]) for row in rows]
        files = {name: value for name, value in hashes(folder).items() if name not in (SEAL, NOTES, "laplace.json")}
        record = dict(seal, values=job.values, summary=summary, light=light_rows, files=files)
        write(folder / "laplace.json", record)
    result = dict(
        summary,
        seconds=whole.seconds(),
        painted=painted,
        **({"reused": reused_count} if store is not None else {}),
        accepted=False,
    )
    if reference:
        changed = _changed(*reference, record)
        same = not changed and reference[1]["inputs"] == seal["inputs"]
        result.update(identical=same, changed=changed, technical_pass=same)
    return result


def _some_between(show, count):
    """Frames between measured ones for a proof, spread evenly: (scene, track, frame)."""
    every = show.predict["every"]
    rows = [
        (scene, track, k)
        for scene, track in zip(show.scenes, show.runs, strict=True)
        for k in range(track.first, track.first + len(track.eye) - 1)
        if (k - track.first) % every
    ]
    if count and not rows:
        raise ValueError("a proof needs frames between measured ones")
    count = min(count, len(rows))
    return [rows[(2 * i + 1) * len(rows) // (2 * count)] for i in range(count)]


def apart(one, two, seen):
    """How far two pictures are from each other where the figure is seen, 0..255. Nothing to say where it is not."""
    d = np.abs(one.astype(int) - two.astype(int)).max(-1)[seen]
    if not len(d):
        return dict(pixels=0)
    return dict(
        pixels=len(d),
        mean=round(float(d.mean()), 4),
        over_8=round(float((d > 8).mean()), 6),
        over_24=round(float((d > 24).mean()), 6),
        p999=round(float(np.percentile(d, 99.9)), 2),
    )


def _proof(show, some):
    """Compare with full measurements. Solve each swept interval only once per shot."""
    out = []
    whole = np.empty((len(show.figure.rest), light.WIDTH), np.float32)
    for scene, group in groupby(some, key=lambda row: row[0]):
        rows = list(group)
        track = rows[0][1]
        last = track.first + len(track.eye) - 1
        for k, total, _ in scene.frames(track.first, last, {row[2] for row in rows}):
            one, seen = show.picture(total, k + 1), scene.shown.copy()
            m = scene.moment(k)
            scene.sitter.stand(k, scene.shutter, m.face, (track.first, last))
            scene.sitter.lamps(m.ways)
            scene.sitter.shine(whole)
            scene.sitter.surround(m.round, whole)
            out.append(dict(T=k + 1, **apart(one, show.picture(scene.paint(k, m, whole), k + 1), seen)))
    return out


def _changed(folder, earlier, record):
    """Files that are not what an earlier output holds, or that it has lost: its files are read again."""
    names = earlier["files"].keys() | record["files"].keys()
    real = {name: digest(path) for name in names if (path := folder / relative(name)).is_file()}
    return sorted(name for name in names if name not in real or real[name] != record["files"].get(name))
