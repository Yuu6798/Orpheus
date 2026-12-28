"""Private file contract. All paths in a spec are relative to its folder."""

import hashlib
import json
import ntpath
import platform
import sys
import tempfile
import time
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import numpy as np

from . import __version__
from .coords import VIEWS

SPEC = "daedalus-spec/0.1"
MANIFEST = "daedalus-manifest/0.1"
ENGINE = Path(__file__).resolve().parent
PROJECT_ROOT = ENGINE / "distribution" if (ENGINE / "distribution/uv.lock").is_file() else ENGINE.parents[1]


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write(path, data):
    Path(path).write_bytes((canonical(data) + "\n").encode())


def read(path):
    def obj(items):
        if len(items) != len(dict(items)):
            raise ValueError(f"duplicate JSON key in {Path(path).name}")
        return dict(items)

    result = json.loads(Path(path).read_text("utf-8-sig"), object_pairs_hook=obj)
    canonical(result)  # reject NaN and Infinity, including overflows
    return result


def relative(name):
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or ":" in name
        or PureWindowsPath(name).anchor
        or any(p in ("", ".", "..") or p[-1] in " ." or ntpath.isreserved(p) for p in name.split("/"))
    ):
        raise ValueError(f"unsafe relative path {name!r}")
    return Path(name)


def hashes(folder, *, installed=False):
    def fail(error):
        raise error

    out = {}
    for root, dirs, files in folder.walk(on_error=fail):
        if installed:
            if root == folder and ".venv" in dirs:
                dirs.remove(".venv")
            if root.is_relative_to(folder / "src") and "__pycache__" in dirs:
                dirs.remove("__pycache__")
        for name in dirs + files:
            p = root / name
            if p.is_symlink() or p.is_junction():
                raise ValueError(f"links not allowed in a take: {name}")
        for name in files:
            p = root / name
            out[p.relative_to(folder).as_posix()] = digest(p)
    return out


def validate_views(views):
    if not isinstance(views, dict) or not views or set(views) - set(VIEWS):
        raise ValueError(f"expected registered camera names from {list(VIEWS)}")
    for name, frame in views.items():
        if not isinstance(frame, dict):
            raise ValueError(f"invalid camera: {name}")
        size, origin, scale = frame.get("size"), frame.get("origin"), frame.get("scale", 1)
        if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v < 1 for v in size):
            raise ValueError(f"{name}.size needs two positive integers")
        if not isinstance(origin, list) or len(origin) != 2 or any(type(v) not in (int, float) for v in origin):
            raise ValueError(f"{name}.origin needs two numbers")
        if type(scale) not in (int, float) or scale <= 0:
            raise ValueError(f"{name}.scale must be positive")
        if "follow_head" in frame and type(frame["follow_head"]) is not bool:
            raise ValueError(f"{name}.follow_head must be boolean")
        if "crop" in frame:
            box = frame["crop"]
            if (
                not isinstance(box, list)
                or len(box) != 4
                or any(type(n) is not int for n in box)
                or box[0] >= box[2]
                or box[1] >= box[3]
            ):
                raise ValueError(f"{name}.crop needs a nonempty pixel rectangle")
        if not isinstance(frame.get("model3d", {}), dict):
            raise ValueError(f"{name}.model3d needs an object")


def engine():
    """Hash and freeze exactly the same source files as the wheel, including the viewer."""
    config = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    files = {}
    for entry in config["tool"]["hatch"]["build"]["only-include"]:
        name = relative(entry).relative_to("src/daedalus")
        path = ENGINE / name
        if not path.resolve(strict=True).is_relative_to(ENGINE):
            raise ValueError(f"engine path outside package: {name}")
        files[name.as_posix()] = digest(path)
    return files


def environment():
    import PIL
    import scipy

    return dict(
        daedalus=__version__,
        python=platform.python_version(),
        os=sys.platform,
        machine=platform.machine(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pillow=PIL.__version__,
    )


def publish(work, target, patience=10.0, step=0.25):
    """Give a finished folder its name. Windows refuses that while a virus scanner still reads a new file in it."""
    until = time.monotonic() + patience
    while True:
        try:
            return work.rename(target)
        except PermissionError:
            if time.monotonic() > until:
                raise
            time.sleep(step)


@contextmanager
def destination(target):
    """Publish a complete new directory only after all calculations succeed."""
    target = Path(target).absolute()
    if (
        target.is_symlink()
        or target.is_junction()
        or (target.exists() and (not target.is_dir() or any(target.iterdir())))
    ):
        raise ValueError(f"output must be new or empty: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".daedalus-") as tmp:
        work = Path(tmp) / "take"
        work.mkdir()
        yield work
        if target.is_dir():
            target.rmdir()
        publish(work, target)


@dataclass(frozen=True)
class Design:
    path: Path
    data: dict
    files: dict[str, Path]

    @classmethod
    def load(cls, spec):
        path = Path(spec).resolve(strict=True)
        data = read(path)
        if not isinstance(data, dict) or data.get("schema_version") != SPEC:
            raise ValueError(f"expected {SPEC}")
        if "views" in data:
            validate_views(data["views"])
        for field in ("files", "materials", "sections", "atlas", "rig", "look"):
            if not isinstance(data.get(field, {}), dict):
                raise ValueError(f"{field} must be an object")
        files = {"spec.json": path}
        names = list(data.get("files", {}).values())
        if "recipe" in data:
            names.append(data.get("files", {}).get(data["recipe"], data["recipe"]))
        for material, style in data.get("materials", {}).items():
            if not isinstance(style, dict):
                raise ValueError(f"material {material} must be an object")
            if "texture" in style:
                key = style["texture"]
                names.append(data.get("files", {}).get(key, key))
        for name in names:
            dep = (path.parent / relative(name)).resolve(strict=True)
            if not dep.is_relative_to(path.parent) or not dep.is_file() or name.casefold() == "spec.json":
                raise ValueError(f"invalid input {name}")
            files[name] = dep
        if len({name.casefold() for name in files}) != len(files):
            raise ValueError("case-insensitive path collision")
        return cls(path, data, files)

    def file(self, key):
        return self.files[self.data.get("files", {}).get(key, key)]

    @property
    def recipe(self):
        return self.file(self.data["recipe"])

    def inputs(self):
        return {k: digest(v) for k, v in self.files.items()}

    def context(self):
        return hashlib.sha256(canonical([self.inputs(), engine(), environment()]).encode()).hexdigest()

    def copy(self, folder):
        for name, source in self.files.items():
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
        return Design.load(folder / "spec.json")
